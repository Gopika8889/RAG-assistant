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

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        batch_size: int = 16,
        *,
        sliding_window: bool = True,
        window_tokens: int = 450,
        window_stride: int = 250,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.sliding_window = sliding_window
        self.window_tokens = window_tokens
        self.window_stride = window_stride
        self._tokenizer = None
        self._model = None

    def _init_model(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.eval()

    def _chunk_windows(self, text: str) -> list[str]:
        """Split long chunk text into ~window_tokens passages when sliding_window is enabled."""
        if not self.sliding_window:
            return [text]
        token_ids: list[int] = self._tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) <= self.window_tokens:
            return [text]
        windows: list[str] = []
        for start in range(0, len(token_ids), self.window_stride):
            slice_ids = token_ids[start : start + self.window_tokens]
            if not slice_ids:
                break
            windows.append(self._tokenizer.decode(slice_ids, skip_special_tokens=True))
            if start + self.window_tokens >= len(token_ids):
                break
        return windows or [text]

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

        pairs: list[tuple[str, str]] = []
        chunk_window_ranges: list[tuple[int, int]] = []
        for chunk in chunks:
            start_idx = len(pairs)
            for window_text in self._chunk_windows(chunk.text):
                pairs.append((query, window_text))
            chunk_window_ranges.append((start_idx, len(pairs)))

        pair_scores: list[float] = []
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
                pair_scores.extend(float(p) for p in probs)

        scores = [
            max(pair_scores[start_idx:end_idx]) for start_idx, end_idx in chunk_window_ranges
        ]

        reranked: list[RetrievedChunk] = []
        for chunk, raw_score in zip(chunks, scores, strict=True):
            adjusted = (
                raw_score * (1.0 - superseded_penalty) if chunk.is_superseded else raw_score
            )
            reranked.append(chunk.model_copy(update={"rerank_score": round(adjusted, 6)}))

        reranked.sort(key=lambda c: (-(c.rerank_score or 0.0), c.chunk_id))
        return reranked[:top_n]
