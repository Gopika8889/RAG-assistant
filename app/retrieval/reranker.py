"""Cross-encoder reranking interface and BAAI/bge-reranker-base implementation."""

from __future__ import annotations

from typing import Protocol

from app.retrieval.schemas import RetrievedChunk


class Reranker(Protocol):
    """Protocol for cross-encoder rerankers (mockable in tests)."""

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_n: int = 5,
        superseded_penalty: float = 0.5,
    ) -> list[RetrievedChunk]:
        """Score (query, chunk) pairs and return top_n chunks ordered by rerank_score."""


class BgeReranker:
    """Cross-encoder reranker backed by transformers for BAAI/bge-reranker-base.

    Uses transformers AutoModelForSequenceClassification directly to avoid
    sentence-transformers' sklearn dependency blocked by Windows Application Control.
    """

    def __init__(self, model_name: str = "BAAI/bge-reranker-base", batch_size: int = 16) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._tokenizer = None
        self._model = None

    def _init_model(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.eval()

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_n: int = 5,
        superseded_penalty: float = 0.5,
    ) -> list[RetrievedChunk]:
        """Score candidate chunks against query and return top_n descending."""
        if not chunks or top_n <= 0:
            return []

        self._init_model()
        import torch

        scores: list[float] = []
        pairs = [(query, chunk.text) for chunk in chunks]
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            encoded = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self._model(**encoded).logits.view(-1)
                probs = torch.sigmoid(logits).cpu().tolist()
                scores.extend(float(p) for p in probs)

        reranked: list[RetrievedChunk] = []
        for chunk, raw_score in zip(chunks, scores, strict=True):
            adjusted = (
                raw_score * (1.0 - superseded_penalty) if chunk.is_superseded else raw_score
            )
            reranked.append(chunk.model_copy(update={"rerank_score": round(adjusted, 6)}))

        reranked.sort(key=lambda c: (-(c.rerank_score or 0.0), c.chunk_id))
        return reranked[:top_n]
