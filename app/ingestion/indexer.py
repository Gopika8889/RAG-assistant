"""Embedding provider abstraction and idempotent persistent ChromaDB indexer."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Protocol

import chromadb
from chromadb.api.models.Collection import Collection
from pydantic import BaseModel

from app.ingestion.schemas import DocumentChunk

DEFAULT_COLLECTION_NAME = "acme_policies"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class EmbeddingProvider(Protocol):
    """Protocol for text embedding backends (injectable/mockable for tests)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document chunks into float vectors."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a single retrieval query into a float vector."""


class BgeEmbeddingProvider:
    """Sentence-transformers embedding provider for BAAI/bge-small-en-v1.5."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Encode document chunks into normalized dense vectors."""
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Encode a query with the BGE v1.5 retrieval prompt."""
        model = self._get_model()
        vector = model.encode(
            f"{BGE_QUERY_INSTRUCTION}{text}",
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()


class IngestionSummary(BaseModel):
    """Structured report returned after indexing a corpus into ChromaDB."""

    documents_processed: int
    total_chunks: int
    added_chunks: int
    deleted_chunks: int
    unchanged_chunks: int
    chunks_by_access_level: dict[str, int]
    flagged_injection_chunks: int


class ChromaIndexer:
    """Idempotent persistent ChromaDB indexer using deterministic chunk IDs."""

    def __init__(
        self,
        *,
        persist_dir: str | Path,
        embedder: EmbeddingProvider,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._embedder = embedder
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))

    def get_collection(self, *, reset: bool = False) -> Collection:
        """Return the ChromaDB collection, optionally resetting it first."""
        if reset:
            existing_names = [c.name for c in self._client.list_collections()]
            if self.collection_name in existing_names:
                self._client.delete_collection(name=self.collection_name)
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def collection_count(self) -> int:
        """Return total vectors currently stored in the collection."""
        return self.get_collection(reset=False).count()

    def index_chunks(
        self,
        chunks: list[DocumentChunk],
        *,
        documents_processed: int,
        reset: bool = False,
        batch_size: int = 64,
    ) -> IngestionSummary:
        """Synchronize chunks into ChromaDB without duplicates and prune stale chunks."""
        collection = self.get_collection(reset=reset)
        existing_ids_list: list[str] = collection.get(include=[])["ids"]
        existing_ids = set(existing_ids_list)

        desired_ids = [chunk.chunk_id for chunk in chunks]
        desired_id_set = set(desired_ids)
        if len(desired_id_set) != len(desired_ids):
            raise ValueError("Duplicate deterministic chunk_id detected within input chunks.")

        stale_ids = [cid for cid in existing_ids_list if cid not in desired_id_set]
        for start in range(0, len(stale_ids), batch_size):
            collection.delete(ids=stale_ids[start : start + batch_size])

        chunks_to_add = [chunk for chunk in chunks if chunk.chunk_id not in existing_ids]
        for start in range(0, len(chunks_to_add), batch_size):
            batch = chunks_to_add[start : start + batch_size]
            texts = [c.text for c in batch]
            embeddings = self._embedder.embed_documents(texts)
            collection.add(
                ids=[c.chunk_id for c in batch],
                documents=texts,
                metadatas=[c.metadata.to_chroma_metadata() for c in batch],
                embeddings=embeddings,
            )

        access_counts = dict(Counter(c.metadata.access_level.value for c in chunks))
        flagged_count = sum(1 for c in chunks if c.metadata.contains_instruction_like_text)
        unchanged_count = len(chunks) - len(chunks_to_add)

        return IngestionSummary(
            documents_processed=documents_processed,
            total_chunks=len(chunks),
            added_chunks=len(chunks_to_add),
            deleted_chunks=len(stale_ids),
            unchanged_chunks=unchanged_count,
            chunks_by_access_level=access_counts,
            flagged_injection_chunks=flagged_count,
        )
