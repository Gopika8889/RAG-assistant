"""Typed schemas for ingestion manifests, parsed document blocks, and chunks."""

from typing import Literal

from llama_index.core.schema import TextNode
from pydantic import BaseModel, Field

from app.core.security import Role


class ManifestEntry(BaseModel):
    """Metadata record describing one document in data/raw/manifest.json."""

    doc_id: str = Field(..., min_length=1)
    source_file: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    format: Literal["pdf", "docx", "md"]
    department: str = Field(..., min_length=1)
    access_level: Role
    doc_version: str = Field(..., min_length=1)
    effective_date: str = Field(..., min_length=1)
    is_superseded: bool = False


class ParsedBlock(BaseModel):
    """Logical section or table block extracted from a document page."""

    page: int = Field(..., ge=1)
    section_title: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)


class ParsedDocument(BaseModel):
    """Parsed document preserving manifest metadata and ordered section blocks."""

    manifest: ManifestEntry
    blocks: list[ParsedBlock]


class ChunkMetadata(BaseModel):
    """Metadata stored alongside every indexed chunk in ChromaDB."""

    doc_id: str
    source_file: str
    page: int = Field(..., ge=1)
    section_title: str
    department: str
    access_level: Role
    doc_version: str
    effective_date: str
    is_superseded: bool
    chunk_index: int = Field(..., ge=0)
    contains_instruction_like_text: bool = False

    def to_chroma_metadata(self) -> dict[str, str | int | bool]:
        """Convert metadata to ChromaDB-compatible primitive types."""
        return {
            "doc_id": self.doc_id,
            "source_file": self.source_file,
            "page": self.page,
            "section_title": self.section_title,
            "department": self.department,
            "access_level": self.access_level.value,
            "doc_version": self.doc_version,
            "effective_date": self.effective_date,
            "is_superseded": self.is_superseded,
            "chunk_index": self.chunk_index,
            "contains_instruction_like_text": self.contains_instruction_like_text,
        }


class DocumentChunk(BaseModel):
    """Chunked text payload with deterministic ID, token count, and full metadata."""

    chunk_id: str
    text: str
    token_count: int = Field(..., ge=1)
    metadata: ChunkMetadata

    def to_llama_node(self) -> TextNode:
        """Convert this chunk into a LlamaIndex TextNode."""
        return TextNode(
            id_=self.chunk_id,
            text=self.text,
            metadata=self.metadata.to_chroma_metadata(),
        )
