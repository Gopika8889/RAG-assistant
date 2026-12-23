"""RBAC-enforced ChromaDB vector retriever."""

from __future__ import annotations

from typing import Any

from chromadb.api.models.Collection import Collection

from app.core.security import Role, allowed_document_roles
from app.ingestion.indexer import EmbeddingProvider
from app.retrieval.schemas import RetrievedChunk


def build_rbac_where_filter(role: Role, *, include_superseded: bool = False) -> dict[str, Any]:
    """Build a mandatory ChromaDB metadata filter for the caller's role."""
    if role is None:
        raise ValueError("role is mandatory for RBAC-filtered retrieval.")
    validated_role = Role(role)
    allowed_roles = allowed_document_roles(validated_role)
    role_clause: dict[str, Any] = {"access_level": {"$in": allowed_roles}}
    if include_superseded:
        return role_clause
    return {"$and": [role_clause, {"is_superseded": False}]}


def metadata_to_retrieved_chunk(
    *,
    chunk_id: str,
    text: str,
    metadata: dict[str, Any],
    vector_score: float | None = None,
    bm25_score: float | None = None,
) -> RetrievedChunk:
    """Construct a RetrievedChunk from raw ChromaDB document text and metadata."""
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        source_file=str(metadata["source_file"]),
        page=int(metadata["page"]),
        section_title=str(metadata["section_title"]),
        doc_id=str(metadata["doc_id"]),
        access_level=Role(str(metadata["access_level"])),
        doc_version=str(metadata["doc_version"]),
        effective_date=str(metadata["effective_date"]),
        is_superseded=bool(metadata["is_superseded"]),
        contains_instruction_like_text=bool(metadata.get("contains_instruction_like_text", False)),
        vector_score=vector_score,
        bm25_score=bm25_score,
    )


class ChromaVectorRetriever:
    """Dense vector retriever enforcing RBAC metadata filters at Chroma query time."""

    def __init__(self, *, collection: Collection, embedder: EmbeddingProvider) -> None:
        self._collection = collection
        self._embedder = embedder

    def retrieve(
        self,
        query: str,
        *,
        role: Role,
        top_k: int = 20,
        include_superseded: bool = False,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k chunks allowed for role using BGE query embeddings."""
        if not query.strip():
            return []
        where_filter = build_rbac_where_filter(role, include_superseded=include_superseded)
        query_embedding = self._embedder.embed_query(query)

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        chunks: list[RetrievedChunk] = []
        for cid, text, meta, dist in zip(ids, docs, metadatas, distances, strict=False):
            similarity = round(max(0.0, 1.0 - float(dist)), 6)
            chunks.append(
                metadata_to_retrieved_chunk(
                    chunk_id=cid,
                    text=text,
                    metadata=meta,
                    vector_score=similarity,
                )
            )
        return chunks
