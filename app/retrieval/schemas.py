"""Typed schemas for retrieval modes and retrieved policy chunks."""

from enum import StrEnum

from pydantic import BaseModel, Field

from app.core.security import Role


class RetrievalMode(StrEnum):
    """Supported retrieval pipeline modes for production and ablation runs."""

    VECTOR_ONLY = "vector_only"
    BM25_ONLY = "bm25_only"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class RetrievedChunk(BaseModel):
    """Retrieved document chunk carrying full provenance and retrieval/rerank scores."""

    chunk_id: str
    text: str
    source_file: str
    page: int = Field(..., ge=1)
    section_title: str
    doc_id: str
    access_level: Role
    doc_version: str
    effective_date: str
    is_superseded: bool = False
    contains_instruction_like_text: bool = False
    vector_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
