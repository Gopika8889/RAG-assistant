"""Heading-aware recursive chunker with token bounds, overlap, and deterministic IDs."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass

import tiktoken
from llama_index.core.node_parser import SentenceSplitter

from app.ingestion.parsers import detect_instruction_like_text
from app.ingestion.schemas import ChunkMetadata, DocumentChunk, ParsedBlock, ParsedDocument

_FALLBACK_TOKEN_RE = re.compile(r"\s*[A-Za-z0-9_]+|\s*[^\w\s]+|\s+")


class _OfflineRegexTokenizer:
    """Lossless deterministic fallback tokenizer when tiktoken cache is unavailable offline."""

    def encode(self, text: str, disallowed_special: tuple[str, ...] = ()) -> list[str]:
        del disallowed_special
        return _FALLBACK_TOKEN_RE.findall(text)

    def decode(self, tokens: list[str]) -> str:
        return "".join(tokens)


def _load_tokenizer(encoding_name: str):
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:
        return _OfflineRegexTokenizer()


@dataclass(frozen=True)
class _ChunkDraft:
    """Internal draft holding chunk text and primary provenance."""

    text: str
    page: int
    section_title: str
    token_count: int


def compute_chunk_id(doc_id: str, chunk_index: int, content: str) -> str:
    """Compute a deterministic SHA-256 chunk ID from doc_id, chunk_index, and content."""
    raw = f"{doc_id}::{chunk_index}::{content}".encode()
    return hashlib.sha256(raw).hexdigest()[:32]


class HeadingAwareRecursiveChunker:
    """Splits a ParsedDocument into 500-800 token chunks with 10-15% overlap."""

    def __init__(
        self,
        *,
        min_tokens: int = 500,
        target_tokens: int = 680,
        max_tokens: int = 800,
        overlap_tokens: int | None = None,
        overlap_ratio: float = 0.125,
        encoding_name: str = "cl100k_base",
    ) -> None:
        if not (min_tokens <= target_tokens <= max_tokens):
            raise ValueError("Require min_tokens <= target_tokens <= max_tokens.")
        if overlap_tokens is not None and (overlap_tokens < 0 or overlap_tokens >= min_tokens):
            raise ValueError("overlap_tokens must be >= 0 and < min_tokens.")
        if not (0.0 <= overlap_ratio <= 0.30):
            raise ValueError("overlap_ratio must be between 0.0 and 0.30.")

        self.min_tokens = min_tokens
        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens_fixed = overlap_tokens
        self.overlap_ratio = overlap_ratio
        self.overlap_tokens = (
            overlap_tokens if overlap_tokens is not None else round(target_tokens * overlap_ratio)
        )
        self._encoding = _load_tokenizer(encoding_name)
        self._splitter = SentenceSplitter(
            chunk_size=target_tokens,
            chunk_overlap=self.overlap_tokens,
            tokenizer=self.encode,
        )

    def encode(self, text: str) -> list[int | str]:
        """Encode text into token IDs."""
        return self._encoding.encode(text, disallowed_special=())

    def decode(self, tokens: list[int | str]) -> str:
        """Decode tokens back to text."""
        return self._encoding.decode(tokens)

    def count_tokens(self, text: str) -> int:
        """Return exact token count for a string."""
        return len(self.encode(text))

    def _split_block_recursively(
        self,
        block: ParsedBlock,
        max_unit_tokens: int,
    ) -> list[ParsedBlock]:
        """Split a block along paragraph/sentence boundaries into pieces <= max_unit_tokens."""
        if self.count_tokens(block.text) <= max_unit_tokens:
            return [block]

        granularity = max(40, min(max_unit_tokens, self.target_tokens // 3))
        fine_splitter = SentenceSplitter(
            chunk_size=granularity,
            chunk_overlap=0,
            tokenizer=self.encode,
        )
        pieces = fine_splitter.split_text(block.text)
        return [
            ParsedBlock(page=block.page, section_title=block.section_title, text=piece.strip())
            for piece in pieces
            if piece.strip()
        ]

    def _split_text_even_pair(self, combined_text: str) -> tuple[str, str]:
        """Split combined text into two balanced parts with overlap_tokens between them."""
        tokens = self.encode(combined_text)
        total = len(tokens)
        mid = (total + self.overlap_tokens) // 2
        first_end = min(self.max_tokens, max(self.min_tokens, mid))
        first_txt = self.decode(tokens[:first_end]).strip()
        overlap = self._overlap_prefix(first_txt)
        rest_txt = self.decode(tokens[first_end:])
        if overlap and rest_txt and not rest_txt[0].isspace():
            second_txt = f"{overlap} {rest_txt}".strip()
        else:
            second_txt = f"{overlap}{rest_txt}".strip()
        return first_txt, second_txt

    def _overlap_count_for(self, token_count: int) -> int:
        """Compute overlap token count for a chunk of length token_count."""
        if self.overlap_tokens_fixed is not None:
            return self.overlap_tokens_fixed
        return round(token_count * self.overlap_ratio)

    def _overlap_prefix(self, previous_text: str) -> str:
        """Extract the trailing overlap window from the previous chunk."""
        tokens = self.encode(previous_text)
        overlap_n = self._overlap_count_for(len(tokens))
        if overlap_n <= 0:
            return ""
        if len(tokens) <= overlap_n:
            return previous_text
        return self.decode(tokens[-overlap_n:]).strip()

    def chunk_document(self, parsed_doc: ParsedDocument) -> list[DocumentChunk]:
        """Chunk one ParsedDocument without mixing content from any other document."""
        sub_unit_cap = max(60, self.target_tokens // 3)
        units: list[ParsedBlock] = []
        for block in parsed_doc.blocks:
            units.extend(self._split_block_recursively(block, max_unit_tokens=sub_unit_cap))

        if not units:
            return []

        doc_text = "\n\n".join(u.text for u in units)
        total_doc_tokens = self.count_tokens(doc_text)
        step_budget = max(1, self.max_tokens - self.overlap_tokens)
        est_chunks = max(1, math.ceil(max(0, total_doc_tokens - self.overlap_tokens) / step_budget))
        if est_chunks == 1:
            pack_cap = self.max_tokens
        else:
            even_size = math.ceil(
                (total_doc_tokens + (est_chunks - 1) * self.overlap_tokens) / est_chunks
            )
            pack_cap = min(self.max_tokens, max(self.min_tokens, even_size + 25))

        drafts: list[_ChunkDraft] = []
        current_parts: list[str] = []
        current_page = units[0].page
        current_section = units[0].section_title
        pending_overlap = ""

        def _flush_current() -> None:
            nonlocal pending_overlap
            if not current_parts:
                return
            combined = "\n\n".join(current_parts).strip()
            tokens = self.count_tokens(combined)
            drafts.append(
                _ChunkDraft(
                    text=combined,
                    page=current_page,
                    section_title=current_section,
                    token_count=tokens,
                )
            )
            pending_overlap = self._overlap_prefix(combined)
            current_parts.clear()

        for unit in units:
            if not current_parts:
                current_page = unit.page
                current_section = unit.section_title
                if pending_overlap:
                    current_parts.append(pending_overlap)
                current_parts.append(unit.text)
                continue

            candidate = "\n\n".join([*current_parts, unit.text])
            candidate_tokens = self.count_tokens(candidate)
            if candidate_tokens <= pack_cap or (
                self.count_tokens("\n\n".join(current_parts)) < self.min_tokens
                and candidate_tokens <= self.max_tokens
            ):
                current_parts.append(unit.text)
            else:
                _flush_current()
                current_page = unit.page
                current_section = unit.section_title
                if pending_overlap:
                    overlap_plus_unit = f"{pending_overlap}\n\n{unit.text}"
                    if self.count_tokens(overlap_plus_unit) <= self.max_tokens:
                        current_parts.append(pending_overlap)
                current_parts.append(unit.text)

        _flush_current()

        # Rebalance trailing under-sized chunk when the document has >= 2 chunks
        if len(drafts) >= 2 and drafts[-1].token_count < self.min_tokens:
            last = drafts.pop()
            prev = drafts.pop()
            overlap_of_prev = self._overlap_prefix(prev.text)
            tail_body = last.text
            if overlap_of_prev and tail_body.startswith(overlap_of_prev):
                tail_body = tail_body[len(overlap_of_prev) :].lstrip()
            merged_text = f"{prev.text}\n\n{tail_body}".strip()
            merged_tokens = self.count_tokens(merged_text)

            if merged_tokens <= self.max_tokens:
                drafts.append(
                    _ChunkDraft(
                        text=merged_text,
                        page=prev.page,
                        section_title=prev.section_title,
                        token_count=merged_tokens,
                    )
                )
            else:
                first_txt, second_txt = self._split_text_even_pair(merged_text)
                drafts.append(
                    _ChunkDraft(
                        text=first_txt,
                        page=prev.page,
                        section_title=prev.section_title,
                        token_count=self.count_tokens(first_txt),
                    )
                )
                drafts.append(
                    _ChunkDraft(
                        text=second_txt,
                        page=last.page,
                        section_title=last.section_title,
                        token_count=self.count_tokens(second_txt),
                    )
                )

        if len(drafts) >= 2 and any(
            d.token_count < self.min_tokens or d.token_count > self.max_tokens for d in drafts
        ):
            doc_tokens = self.encode(doc_text)
            n_chunks = max(
                2,
                math.ceil(max(0, len(doc_tokens) - self.overlap_tokens) / step_budget),
            )
            step = math.ceil((len(doc_tokens) - self.overlap_tokens) / n_chunks)
            chunk_len = min(self.max_tokens, step + self.overlap_tokens)
            if chunk_len >= self.min_tokens:
                rebalanced: list[_ChunkDraft] = []
                start = 0
                for idx in range(n_chunks):
                    end = (
                        len(doc_tokens)
                        if idx == n_chunks - 1
                        else min(len(doc_tokens), start + chunk_len)
                    )
                    piece_txt = self.decode(doc_tokens[start:end]).strip()
                    if idx > 0 and rebalanced:
                        prev_overlap = self._overlap_prefix(rebalanced[-1].text)
                        rest_start = start + self.overlap_tokens
                        rest_txt = self.decode(doc_tokens[rest_start:end])
                        if prev_overlap and rest_txt and not rest_txt[0].isspace():
                            piece_txt = f"{prev_overlap} {rest_txt}".strip()
                        else:
                            piece_txt = f"{prev_overlap}{rest_txt}".strip()
                    src_unit = units[min(len(units) - 1, (idx * len(units)) // n_chunks)]
                    rebalanced.append(
                        _ChunkDraft(
                            text=piece_txt,
                            page=src_unit.page,
                            section_title=src_unit.section_title,
                            token_count=self.count_tokens(piece_txt),
                        )
                    )
                    start = end - self.overlap_tokens
                if all(self.min_tokens <= d.token_count <= self.max_tokens for d in rebalanced):
                    drafts = rebalanced

        manifest = parsed_doc.manifest
        chunks: list[DocumentChunk] = []
        for idx, draft in enumerate(drafts):
            chunk_id = compute_chunk_id(manifest.doc_id, idx, draft.text)
            metadata = ChunkMetadata(
                doc_id=manifest.doc_id,
                source_file=manifest.source_file,
                page=draft.page,
                section_title=draft.section_title,
                department=manifest.department,
                access_level=manifest.access_level,
                doc_version=manifest.doc_version,
                effective_date=manifest.effective_date,
                is_superseded=manifest.is_superseded,
                chunk_index=idx,
                contains_instruction_like_text=detect_instruction_like_text(draft.text),
            )
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=draft.text,
                    token_count=draft.token_count,
                    metadata=metadata,
                )
            )
        return chunks

    def chunk_corpus(self, documents: list[ParsedDocument]) -> list[DocumentChunk]:
        """Chunk each document independently and return all chunks."""
        all_chunks: list[DocumentChunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks
