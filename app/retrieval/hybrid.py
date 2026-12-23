"""Reciprocal Rank Fusion (RRF) for merging dense and lexical retrieval rankings."""

from __future__ import annotations

from app.retrieval.schemas import RetrievedChunk


def reciprocal_rank_fusion(
    vector_results: list[RetrievedChunk],
    bm25_results: list[RetrievedChunk],
    *,
    rrf_k: int = 60,
    top_k: int = 20,
    superseded_penalty: float = 0.5,
) -> list[RetrievedChunk]:
    """Merge vector and BM25 rankings using Reciprocal Rank Fusion.

    Pure function with deterministic tie-breaking on chunk_id.
    When superseded chunks are present (include_superseded=True), their RRF score is
    scaled by (1 - superseded_penalty) so active policies remain prioritized.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive.")
    if top_k <= 0:
        return []

    fused_scores: dict[str, float] = {}
    merged_chunks: dict[str, RetrievedChunk] = {}

    for rank, chunk in enumerate(vector_results, start=1):
        fused_scores[chunk.chunk_id] = fused_scores.get(chunk.chunk_id, 0.0) + (
            1.0 / (rrf_k + rank)
        )
        merged_chunks[chunk.chunk_id] = chunk

    for rank, chunk in enumerate(bm25_results, start=1):
        fused_scores[chunk.chunk_id] = fused_scores.get(chunk.chunk_id, 0.0) + (
            1.0 / (rrf_k + rank)
        )
        existing = merged_chunks.get(chunk.chunk_id)
        if existing is None:
            merged_chunks[chunk.chunk_id] = chunk
        else:
            merged_chunks[chunk.chunk_id] = existing.model_copy(
                update={"bm25_score": chunk.bm25_score}
            )

    ranked_results: list[RetrievedChunk] = []
    for cid, base_score in fused_scores.items():
        chunk = merged_chunks[cid]
        final_score = (
            base_score * (1.0 - superseded_penalty) if chunk.is_superseded else base_score
        )
        ranked_results.append(chunk.model_copy(update={"rrf_score": round(final_score, 8)}))

    ranked_results.sort(key=lambda c: (-(c.rrf_score or 0.0), c.chunk_id))
    return ranked_results[:top_k]
