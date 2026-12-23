"""RBAC-filtered BM25 lexical retriever with per-role isolated index caching."""

from __future__ import annotations

import re
from dataclasses import dataclass

from chromadb.api.models.Collection import Collection
from rank_bm25 import BM25Okapi

from app.core.security import Role
from app.retrieval.schemas import RetrievedChunk
from app.retrieval.vector_store import build_rbac_where_filter, metadata_to_retrieved_chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization for BM25 indexing and querying."""
    return _TOKEN_RE.findall(text.lower())


@dataclass
class _RoleBM25Index:
    """Isolated BM25 index containing only chunks permitted for one role."""

    bm25: BM25Okapi | None
    chunks: list[RetrievedChunk]


class RBACBM25Retriever:
    """BM25 retriever that filters chunks by RBAC BEFORE building and scoring indexes."""

    def __init__(self, *, collection: Collection) -> None:
        self._collection = collection
        self._cache: dict[tuple[Role, bool], _RoleBM25Index] = {}

    def _get_or_build_index(self, *, role: Role, include_superseded: bool) -> _RoleBM25Index:
        if role is None:
            raise ValueError("role is mandatory for RBAC-filtered BM25 retrieval.")
        validated_role = Role(role)
        cache_key = (validated_role, include_superseded)
        if cache_key in self._cache:
            return self._cache[cache_key]

        where_filter = build_rbac_where_filter(
            validated_role,
            include_superseded=include_superseded,
        )
        raw = self._collection.get(
            where=where_filter,
            include=["documents", "metadatas"],
        )

        ids: list[str] = raw.get("ids") or []
        docs: list[str] = raw.get("documents") or []
        metadatas: list[dict] = raw.get("metadatas") or []

        chunks = [
            metadata_to_retrieved_chunk(chunk_id=cid, text=doc, metadata=meta)
            for cid, doc, meta in zip(ids, docs, metadatas, strict=False)
        ]

        if not chunks:
            role_index = _RoleBM25Index(bm25=None, chunks=[])
        else:
            tokenized_corpus = [
                tokenize_for_bm25(f"{c.section_title} {c.text}") for c in chunks
            ]
            role_index = _RoleBM25Index(bm25=BM25Okapi(tokenized_corpus), chunks=chunks)

        self._cache[cache_key] = role_index
        return role_index

    def indexed_chunk_ids(
        self,
        *,
        role: Role,
        include_superseded: bool = False,
    ) -> list[str]:
        """Expose chunk IDs indexed for a given role for RBAC isolation testing."""
        role_index = self._get_or_build_index(
            role=role,
            include_superseded=include_superseded,
        )
        return [chunk.chunk_id for chunk in role_index.chunks]

    def clear_cache(self) -> None:
        """Invalidate cached per-role BM25 indexes (e.g., after re-ingestion)."""
        self._cache.clear()

    def retrieve(
        self,
        query: str,
        *,
        role: Role,
        top_k: int = 20,
        include_superseded: bool = False,
    ) -> list[RetrievedChunk]:
        """Score allowed chunks with BM25 and return top_k non-zero matches."""
        if role is None:
            raise ValueError("role is mandatory for RBAC-filtered BM25 retrieval.")
        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        role_index = self._get_or_build_index(
            role=role,
            include_superseded=include_superseded,
        )
        if role_index.bm25 is None or not role_index.chunks:
            return []

        scores = role_index.bm25.get_scores(query_tokens)
        scored_pairs = [
            (idx, float(score))
            for idx, score in enumerate(scores)
            if float(score) > 0.0
        ]
        scored_pairs.sort(key=lambda item: item[1], reverse=True)

        results: list[RetrievedChunk] = []
        for idx, score in scored_pairs[:top_k]:
            chunk = role_index.chunks[idx].model_copy(
                update={"bm25_score": round(score, 6)},
            )
            results.append(chunk)
        return results
