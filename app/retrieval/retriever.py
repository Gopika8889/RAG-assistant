"""Unified RBAC-enforced Retriever composing vector, BM25, RRF, reranker, and rewriter."""

from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb.api.models.Collection import Collection

from app.core.config import Settings
from app.core.security import Role
from app.ingestion.indexer import DEFAULT_COLLECTION_NAME, BgeEmbeddingProvider, EmbeddingProvider
from app.retrieval.bm25 import RBACBM25Retriever
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.query_rewriting import ChatTurn, QueryRewriter, RuleBasedQueryRewriter
from app.retrieval.reranker import BgeReranker, Reranker
from app.retrieval.schemas import RetrievalMode, RetrievedChunk
from app.retrieval.vector_store import ChromaVectorRetriever


class Retriever:
    """Orchestrates query rewriting, RBAC-filtered retrieval, RRF fusion, and reranking."""

    def __init__(
        self,
        *,
        collection: Collection,
        embedder: EmbeddingProvider,
        reranker: Reranker | None = None,
        rewriter: QueryRewriter | None = None,
        vector_top_k: int = 20,
        bm25_top_k: int = 20,
        hybrid_candidates: int = 20,
        rerank_top_n: int = 5,
        rrf_k: int = 60,
        superseded_penalty: float = 0.5,
    ) -> None:
        self._collection = collection
        self._vector = ChromaVectorRetriever(collection=collection, embedder=embedder)
        self._bm25 = RBACBM25Retriever(collection=collection)
        self._reranker = reranker
        self._rewriter = rewriter or RuleBasedQueryRewriter()
        self.vector_top_k = vector_top_k
        self.bm25_top_k = bm25_top_k
        self.hybrid_candidates = hybrid_candidates
        self.rerank_top_n = rerank_top_n
        self.rrf_k = rrf_k
        self.superseded_penalty = superseded_penalty

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        embedder: EmbeddingProvider | None = None,
        reranker: Reranker | None = None,
        rewriter: QueryRewriter | None = None,
        collection: Collection | None = None,
    ) -> Retriever:
        """Build a Retriever wired from application Settings with injectable overrides."""
        resolved_collection = collection
        if resolved_collection is None:
            client = chromadb.PersistentClient(path=str(Path(settings.chroma_persist_dir)))
            resolved_collection = client.get_collection(name=settings.chroma_collection_name)

        return cls(
            collection=resolved_collection,
            embedder=embedder or BgeEmbeddingProvider(model_name=settings.embedding_model),
            reranker=reranker
            or BgeReranker(
                model_name=settings.reranker_model,
                sliding_window=settings.reranker_sliding_window,
                window_tokens=settings.reranker_window_tokens,
                window_stride=settings.reranker_window_stride,
            ),
            rewriter=rewriter or RuleBasedQueryRewriter(),
            vector_top_k=settings.vector_top_k,
            bm25_top_k=settings.bm25_top_k,
            hybrid_candidates=settings.hybrid_candidates,
            rerank_top_n=settings.rerank_top_n,
            rrf_k=settings.rrf_k,
            superseded_penalty=settings.superseded_penalty,
        )

    @property
    def bm25_retriever(self) -> RBACBM25Retriever:
        """Expose underlying RBACBM25Retriever for index inspection."""
        return self._bm25

    def retrieve(
        self,
        query: str,
        *,
        role: Role,
        mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
        chat_history: list[ChatTurn] | None = None,
        include_superseded: bool = False,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Execute RBAC-filtered retrieval in the requested mode.

        `role` is mandatory with no default; omitting or passing None raises ValueError.
        """
        if role is None:
            raise ValueError("role is mandatory for RBAC-enforced retrieval.")
        validated_role = Role(role)

        effective_query = self._rewriter.rewrite(query, chat_history)
        if not effective_query:
            return []

        if mode == RetrievalMode.VECTOR_ONLY:
            return self._vector.retrieve(
                effective_query,
                role=validated_role,
                top_k=top_k or self.vector_top_k,
                include_superseded=include_superseded,
            )

        if mode == RetrievalMode.BM25_ONLY:
            return self._bm25.retrieve(
                effective_query,
                role=validated_role,
                top_k=top_k or self.bm25_top_k,
                include_superseded=include_superseded,
            )

        vec_results = self._vector.retrieve(
            effective_query,
            role=validated_role,
            top_k=self.vector_top_k,
            include_superseded=include_superseded,
        )
        bm25_results = self._bm25.retrieve(
            effective_query,
            role=validated_role,
            top_k=self.bm25_top_k,
            include_superseded=include_superseded,
        )
        fused = reciprocal_rank_fusion(
            vec_results,
            bm25_results,
            rrf_k=self.rrf_k,
            top_k=top_k or self.hybrid_candidates
            if mode == RetrievalMode.HYBRID
            else self.hybrid_candidates,
            superseded_penalty=self.superseded_penalty,
        )

        if mode == RetrievalMode.HYBRID:
            return fused

        if self._reranker is None:
            raise RuntimeError("HYBRID_RERANK mode requires a configured Reranker.")

        return self._reranker.rerank(
            effective_query,
            fused,
            top_n=top_k or self.rerank_top_n,
            superseded_penalty=self.superseded_penalty,
        )


def open_default_collection(
    persist_dir: str | Path = "./data/chroma",
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Collection:
    """Open the persistent ChromaDB collection for CLI tools."""
    client = chromadb.PersistentClient(path=str(Path(persist_dir)))
    return client.get_collection(name=collection_name)
