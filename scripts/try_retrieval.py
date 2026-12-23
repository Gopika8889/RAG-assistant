"""Manual CLI script to test RBAC-enforced retrieval against the persistent ChromaDB index."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from pydantic import ValidationError

from app.core.config import get_settings
from app.core.security import Role
from app.ingestion.indexer import DEFAULT_COLLECTION_NAME, BgeEmbeddingProvider
from app.retrieval.reranker import BgeReranker
from app.retrieval.retriever import Retriever, open_default_collection
from app.retrieval.schemas import RetrievalMode


def _resolve_retrieval_config() -> dict[str, object]:
    """Resolve retrieval settings from Settings or environment fallbacks."""
    try:
        settings = get_settings()
        return {
            "chroma_persist_dir": settings.chroma_persist_dir,
            "collection_name": settings.chroma_collection_name,
            "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model,
            "vector_top_k": settings.vector_top_k,
            "bm25_top_k": settings.bm25_top_k,
            "hybrid_candidates": settings.hybrid_candidates,
            "rerank_top_n": settings.rerank_top_n,
            "rrf_k": settings.rrf_k,
            "superseded_penalty": settings.superseded_penalty,
        }
    except ValidationError:
        return {
            "chroma_persist_dir": os.getenv("CHROMA_PERSIST_DIR", "./data/chroma"),
            "collection_name": os.getenv("CHROMA_COLLECTION_NAME", DEFAULT_COLLECTION_NAME),
            "embedding_model": os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            "reranker_model": os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base"),
            "vector_top_k": int(os.getenv("VECTOR_TOP_K", "20")),
            "bm25_top_k": int(os.getenv("BM25_TOP_K", "20")),
            "hybrid_candidates": int(os.getenv("HYBRID_CANDIDATES", "20")),
            "rerank_top_n": int(os.getenv("RERANK_TOP_N", "5")),
            "rrf_k": int(os.getenv("RRF_K", "60")),
            "superseded_penalty": float(os.getenv("SUPERSEDED_PENALTY", "0.5")),
        }


def main() -> None:
    """CLI entrypoint for inspecting RBAC retrieval results."""
    parser = argparse.ArgumentParser(description="Query Acme Corp RAG retrieval pipeline.")
    parser.add_argument(
        "--role",
        required=True,
        choices=[r.value for r in Role],
        help="Caller RBAC role (employee, manager, hr_admin).",
    )
    parser.add_argument("--query", required=True, help="Question to retrieve context for.")
    parser.add_argument(
        "--mode",
        default=RetrievalMode.HYBRID_RERANK.value,
        choices=[m.value for m in RetrievalMode],
        help="Retrieval mode.",
    )
    parser.add_argument(
        "--include-superseded",
        action="store_true",
        help="Include superseded historical policy versions.",
    )
    args = parser.parse_args()

    cfg = _resolve_retrieval_config()
    collection = open_default_collection(
        persist_dir=Path(str(cfg["chroma_persist_dir"])),
        collection_name=str(cfg["collection_name"]),
    )
    retriever = Retriever(
        collection=collection,
        embedder=BgeEmbeddingProvider(model_name=str(cfg["embedding_model"])),
        reranker=BgeReranker(model_name=str(cfg["reranker_model"])),
        vector_top_k=int(cfg["vector_top_k"]),
        bm25_top_k=int(cfg["bm25_top_k"]),
        hybrid_candidates=int(cfg["hybrid_candidates"]),
        rerank_top_n=int(cfg["rerank_top_n"]),
        rrf_k=int(cfg["rrf_k"]),
        superseded_penalty=float(cfg["superseded_penalty"]),
    )

    role = Role(args.role)
    mode = RetrievalMode(args.mode)
    results = retriever.retrieve(
        args.query,
        role=role,
        mode=mode,
        include_superseded=args.include_superseded,
    )

    print(
        f"=== Retrieval Results (role={role.value}, mode={mode.value}, "
        f"include_superseded={args.include_superseded}) ==="
    )
    if not results:
        print("No matching chunks found.")
        return

    for idx, chunk in enumerate(results, start=1):
        scores = (
            f"rerank={chunk.rerank_score} | rrf={chunk.rrf_score} | "
            f"vec={chunk.vector_score} | bm25={chunk.bm25_score}"
        )
        print(
            f"[{idx}] {chunk.doc_id} ({chunk.access_level.value}) | "
            f"file={chunk.source_file} p.{chunk.page} | section={chunk.section_title} | "
            f"effective={chunk.effective_date} superseded={chunk.is_superseded}"
        )
        print(f"    scores: {scores}")
        snippet = " ".join(chunk.text.split())[:180]
        print(f"    snippet: {snippet}...")


if __name__ == "__main__":
    main()
