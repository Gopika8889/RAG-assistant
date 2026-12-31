"""Post-generation hallucination and claim-support verification."""

from __future__ import annotations

import json
import re
from typing import Literal, Protocol

from pydantic import BaseModel

from app.generation.llm import LLMBackendError, LLMClient
from app.generation.prompts import INSUFFICIENT_CONTEXT_TEXT
from app.retrieval.schemas import RetrievedChunk

HallucinationMethod = Literal["nli", "llm_judge", "off"]

_CITATION_MARKER_RE = re.compile(r"\s*\[[^\[\],]+?,\s*p\.?\s*\d+\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class HallucinationResult(BaseModel):
    """Support verification report for a generated answer."""

    method: str
    support_score: float
    supported: bool
    unsupported_sentences: list[str]


class HallucinationChecker(Protocol):
    """Protocol for hallucination / faithfulness checkers."""

    def verify(self, answer: str, chunks: list[RetrievedChunk]) -> HallucinationResult:
        """Check whether answer sentences are grounded in retrieved chunks."""


def split_answer_sentences(answer: str) -> list[str]:
    """Strip inline citation tags and split answer into substantive sentences."""
    cleaned = _CITATION_MARKER_RE.sub("", answer).strip()
    if not cleaned or cleaned == INSUFFICIENT_CONTEXT_TEXT:
        return []
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    return [s for s in sentences if len(s) >= 8]


class NLIHallucinationChecker:
    """Sentence-level entailment checker via cross-encoder/nli-deberta-v3-small."""

    def __init__(
        self,
        *,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        entailment_threshold: float = 0.5,
    ) -> None:
        self.model_name = model_name
        self.entailment_threshold = entailment_threshold
        self._tokenizer = None
        self._model = None
        self._entailment_idx: int = 1

    def _init_model(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.eval()
        id2label = getattr(self._model.config, "id2label", {}) or {}
        for idx, label in id2label.items():
            if "entail" in str(label).lower():
                self._entailment_idx = int(idx)
                break

    def _premise_windows(self, chunk: RetrievedChunk) -> list[str]:
        """Split a chunk into overlapping ~320-token premise windows with metadata header."""
        header = f"Acme Corp policy {chunk.doc_id} effective {chunk.effective_date}. "
        token_ids: list[int] = self._tokenizer.encode(chunk.text, add_special_tokens=False)
        window_size = 320
        stride = 200
        if len(token_ids) <= window_size:
            return [f"{header}{chunk.text}"]
        windows: list[str] = []
        for start in range(0, len(token_ids), stride):
            slice_ids = token_ids[start : start + window_size]
            if not slice_ids:
                break
            body = self._tokenizer.decode(slice_ids, skip_special_tokens=True)
            windows.append(f"{header}{body}")
            if start + window_size >= len(token_ids):
                break
        return windows or [f"{header}{chunk.text}"]

    def verify(self, answer: str, chunks: list[RetrievedChunk]) -> HallucinationResult:
        """Score each answer sentence against retrieved chunks via windowed NLI entailment."""
        sentences = split_answer_sentences(answer)
        if not sentences:
            return HallucinationResult(
                method="nli",
                support_score=1.0,
                supported=True,
                unsupported_sentences=[],
            )
        if not chunks:
            return HallucinationResult(
                method="nli",
                support_score=0.0,
                supported=False,
                unsupported_sentences=sentences,
            )

        self._init_model()
        import torch

        all_premises: list[str] = []
        for chunk in chunks:
            all_premises.extend(self._premise_windows(chunk))

        sentence_scores: list[float] = []
        unsupported: list[str] = []

        for sent in sentences:
            max_entail = 0.0
            for start in range(0, len(all_premises), 16):
                batch_premises = all_premises[start : start + 16]
                pairs = [(premise, sent) for premise in batch_premises]
                encoded = self._tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                with torch.no_grad():
                    logits = self._model(**encoded).logits
                    probs = torch.softmax(logits, dim=-1)[:, self._entailment_idx]
                    max_entail = max(max_entail, float(probs.max().item()))

            sentence_scores.append(max_entail)
            if max_entail < self.entailment_threshold:
                unsupported.append(sent)

        avg_score = round(sum(sentence_scores) / len(sentence_scores), 4)
        return HallucinationResult(
            method="nli",
            support_score=avg_score,
            supported=len(unsupported) == 0,
            unsupported_sentences=unsupported,
        )


class LLMJudgeHallucinationChecker:
    """Strict-JSON LLM-as-judge grounding verifier."""

    _JUDGE_SYSTEM = (
        "You are a strict factual verification judge. Given CONTEXT chunks and an ANSWER, "
        "determine if every factual sentence in ANSWER is directly supported by CONTEXT. "
        'Respond ONLY with valid JSON: {"supported": bool, "support_score": float, '
        '"unsupported_sentences": [str]}.'
    )

    def __init__(self, *, llm_client: LLMClient, threshold: float = 0.7) -> None:
        self._llm = llm_client
        self.threshold = threshold

    def verify(self, answer: str, chunks: list[RetrievedChunk]) -> HallucinationResult:
        """Ask the LLM judge for strict JSON sentence support verification."""
        sentences = split_answer_sentences(answer)
        if not sentences:
            return HallucinationResult(
                method="llm_judge",
                support_score=1.0,
                supported=True,
                unsupported_sentences=[],
            )
        if not chunks:
            return HallucinationResult(
                method="llm_judge",
                support_score=0.0,
                supported=False,
                unsupported_sentences=sentences,
            )

        context_text = "\n\n".join(
            f"[{c.source_file}, p.{c.page}]: {c.text}" for c in chunks
        )
        user_prompt = f"CONTEXT:\n{context_text}\n\nANSWER:\n{answer}"
        try:
            raw = self._llm.generate(
                system=self._JUDGE_SYSTEM,
                user=user_prompt,
                temperature=0.0,
                max_tokens=256,
            )
            parsed = json.loads(raw)
            score = float(parsed.get("support_score", 0.0))
            unsupported = [str(s) for s in parsed.get("unsupported_sentences", [])]
            supported = (
                bool(parsed.get("supported", False))
                and not unsupported
                and score >= self.threshold
            )
            return HallucinationResult(
                method="llm_judge",
                support_score=round(max(0.0, min(1.0, score)), 4),
                supported=supported,
                unsupported_sentences=unsupported,
            )
        except (LLMBackendError, ValueError, TypeError):
            return HallucinationResult(
                method="llm_judge",
                support_score=0.0,
                supported=False,
                unsupported_sentences=sentences,
            )


class NoOpHallucinationChecker:
    """Disabled hallucination check for ablation runs (HALLUCINATION_METHOD=off)."""

    def verify(self, answer: str, chunks: list[RetrievedChunk]) -> HallucinationResult:
        del answer, chunks
        return HallucinationResult(
            method="off",
            support_score=1.0,
            supported=True,
            unsupported_sentences=[],
        )


def build_hallucination_checker(
    method: HallucinationMethod,
    *,
    llm_client: LLMClient | None = None,
    nli_model: str = "cross-encoder/nli-deberta-v3-small",
    nli_threshold: float = 0.5,
) -> HallucinationChecker:
    """Factory returning the configured HallucinationChecker."""
    if method == "off":
        return NoOpHallucinationChecker()
    if method == "llm_judge":
        if llm_client is None:
            raise ValueError("llm_client is required when hallucination_method='llm_judge'.")
        return LLMJudgeHallucinationChecker(llm_client=llm_client)
    return NLIHallucinationChecker(model_name=nli_model, entailment_threshold=nli_threshold)
