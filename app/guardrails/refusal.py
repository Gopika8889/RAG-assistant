"""Confidence scoring and deterministic refusal helpers."""

from __future__ import annotations

from dataclasses import dataclass

from app.generation.prompts import INSUFFICIENT_CONTEXT_TEXT
from app.retrieval.schemas import RetrievedChunk

LOW_CONFIDENCE_REASON = "low_retrieval_confidence"
PROMPT_INJECTION_REASON = "prompt_injection_detected"
UNSUPPORTED_ANSWER_REASON = "unsupported_answer"
OUTPUT_POLICY_VIOLATION_REASON = "output_policy_violation"


@dataclass(frozen=True)
class ConfidenceEvaluation:
    """Result of evaluating top reranker score against confidence_threshold."""

    confidence: float
    passed: bool
    reason: str | None = None


def compute_top_confidence(chunks: list[RetrievedChunk]) -> float:
    """Extract top confidence score in [0, 1] from reranker (or fallback) scores."""
    if not chunks:
        return 0.0
    top = chunks[0]
    if top.rerank_score is not None:
        return max(0.0, min(1.0, float(top.rerank_score)))
    if top.vector_score is not None:
        return max(0.0, min(1.0, float(top.vector_score)))
    return 0.0


def evaluate_confidence(
    chunks: list[RetrievedChunk],
    *,
    threshold: float,
) -> ConfidenceEvaluation:
    """Return whether top retrieval confidence meets the configured threshold."""
    score = compute_top_confidence(chunks)
    if not chunks or score < threshold:
        return ConfidenceEvaluation(
            confidence=score,
            passed=False,
            reason=LOW_CONFIDENCE_REASON,
        )
    return ConfidenceEvaluation(confidence=score, passed=True)


def standard_refusal_message() -> str:
    """Return the canonical safe refusal text."""
    return INSUFFICIENT_CONTEXT_TEXT
