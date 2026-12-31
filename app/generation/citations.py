"""Citation parsing and grounding validation against retrieved chunks."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel

from app.retrieval.schemas import RetrievedChunk

_CITATION_RE = re.compile(r"\[([^\[\],]+?),\s*p\.?\s*(\d+)\]", re.IGNORECASE)


class Citation(BaseModel):
    """Structured citation returned in /ask responses."""

    source_file: str
    page: int
    section_title: str
    snippet: str
    effective_date: str


class CitationValidationResult(BaseModel):
    """Outcome of validating inline model citations against retrieved chunks."""

    cleaned_answer: str
    citations: list[Citation]
    dropped_citations: list[str]


def _make_snippet(text: str, max_len: int = 200) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3].rstrip() + "..."


def parse_and_validate_citations(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
) -> CitationValidationResult:
    """Validate inline [source_file, p.X] citations and drop fabricated references."""
    chunk_lookup: dict[tuple[str, int], RetrievedChunk] = {}
    for chunk in retrieved_chunks:
        key = (Path(chunk.source_file).name.lower(), chunk.page)
        chunk_lookup.setdefault(key, chunk)

    valid_citations: list[Citation] = []
    seen_keys: set[tuple[str, int]] = set()
    dropped: list[str] = []

    def _replace_match(match: re.Match[str]) -> str:
        raw_marker = match.group(0)
        cited_file = Path(match.group(1).strip()).name.lower()
        cited_page = int(match.group(2))
        matched = chunk_lookup.get((cited_file, cited_page))
        if matched is None:
            dropped.append(raw_marker)
            return ""

        dedup_key = (matched.source_file.lower(), matched.page)
        if dedup_key not in seen_keys:
            seen_keys.add(dedup_key)
            valid_citations.append(
                Citation(
                    source_file=matched.source_file,
                    page=matched.page,
                    section_title=matched.section_title,
                    snippet=_make_snippet(matched.text),
                    effective_date=matched.effective_date,
                )
            )
        return f"[{matched.source_file}, p.{matched.page}]"

    cleaned = _CITATION_RE.sub(_replace_match, answer)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned).strip()

    return CitationValidationResult(
        cleaned_answer=cleaned,
        citations=valid_citations,
        dropped_citations=dropped,
    )
