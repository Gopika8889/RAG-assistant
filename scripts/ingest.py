"""CLI script to parse, chunk, embed, and index Acme Corp documents into ChromaDB."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from pydantic import ValidationError

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.ingestion.chunker import HeadingAwareRecursiveChunker
from app.ingestion.indexer import BgeEmbeddingProvider, ChromaIndexer, IngestionSummary
from app.ingestion.loaders import load_corpus

logger = get_logger(__name__)


def _resolve_ingest_config() -> tuple[str, str, str]:
    """Resolve Chroma persist dir, embedding model, and log level from Settings or env."""
    try:
        settings = get_settings()
        return settings.chroma_persist_dir, settings.embedding_model, settings.log_level
    except ValidationError:
        return (
            os.getenv("CHROMA_PERSIST_DIR", "./data/chroma"),
            os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            os.getenv("LOG_LEVEL", "INFO"),
        )


def run_ingestion(
    *,
    raw_dir: Path,
    persist_dir: Path,
    embedding_model: str,
    reset: bool = False,
) -> IngestionSummary:
    """Execute full ingestion pipeline from raw documents to persistent ChromaDB."""
    documents = load_corpus(raw_dir)
    chunker = HeadingAwareRecursiveChunker()
    chunks = chunker.chunk_corpus(documents)

    embedder = BgeEmbeddingProvider(model_name=embedding_model)
    indexer = ChromaIndexer(persist_dir=persist_dir, embedder=embedder)
    summary = indexer.index_chunks(
        chunks,
        documents_processed=len(documents),
        reset=reset,
    )
    logger.info(
        "Ingestion pipeline completed",
        extra={"extra_fields": summary.model_dump()},
    )
    return summary


def main() -> None:
    """CLI entrypoint for document ingestion."""
    parser = argparse.ArgumentParser(description="Ingest Acme Corp policies into ChromaDB.")
    parser.add_argument(
        "--path",
        type=Path,
        default=Path("data/raw"),
        help="Path to raw documents directory containing manifest.json.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and rebuild the ChromaDB collection from scratch.",
    )
    args = parser.parse_args()

    chroma_dir, embedding_model, log_level = _resolve_ingest_config()
    configure_logging(log_level)

    summary = run_ingestion(
        raw_dir=args.path,
        persist_dir=Path(chroma_dir),
        embedding_model=embedding_model,
        reset=args.reset,
    )

    print("=== Acme Corp Ingestion Summary ===")
    print(f"Documents processed : {summary.documents_processed}")
    print(f"Total chunks        : {summary.total_chunks}")
    print(f"Added chunks        : {summary.added_chunks}")
    print(f"Unchanged chunks    : {summary.unchanged_chunks}")
    print(f"Deleted stale chunks: {summary.deleted_chunks}")
    print(f"Flagged injection   : {summary.flagged_injection_chunks}")
    print("Chunks by access level:")
    for role_name, count in sorted(summary.chunks_by_access_level.items()):
        print(f"  - {role_name}: {count}")


if __name__ == "__main__":
    main()
