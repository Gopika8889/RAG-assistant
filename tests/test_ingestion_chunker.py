"""Tests for heading-aware chunking bounds, overlap, metadata, and injection flagging."""

from pathlib import Path

from app.core.security import Role
from app.ingestion.chunker import HeadingAwareRecursiveChunker
from app.ingestion.loaders import load_corpus

REQUIRED_METADATA_KEYS = {
    "doc_id",
    "source_file",
    "page",
    "section_title",
    "department",
    "access_level",
    "doc_version",
    "effective_date",
    "is_superseded",
    "chunk_index",
    "contains_instruction_like_text",
}


def test_corpus_chunks_satisfy_token_bounds_metadata_and_roles() -> None:
    docs = load_corpus(Path("data/raw"))
    chunker = HeadingAwareRecursiveChunker(
        min_tokens=500,
        target_tokens=680,
        max_tokens=800,
        overlap_ratio=0.125,
    )
    chunks = chunker.chunk_corpus(docs)

    assert len(chunks) >= len(docs)
    valid_roles = {role.value for role in Role}

    for chunk in chunks:
        assert 500 <= chunk.token_count <= 800, (
            f"Chunk {chunk.metadata.doc_id}#{chunk.metadata.chunk_index} "
            f"has {chunk.token_count} tokens"
        )
        meta_dict = chunk.metadata.to_chroma_metadata()
        assert REQUIRED_METADATA_KEYS.issubset(meta_dict.keys())
        assert meta_dict["access_level"] in valid_roles
        assert isinstance(meta_dict["page"], int) and meta_dict["page"] >= 1
        assert chunk.to_llama_node().id_ == chunk.chunk_id


def test_consecutive_chunks_preserve_10_to_15_percent_overlap_and_doc_isolation() -> None:
    docs = load_corpus(Path("data/raw"))
    chunker = HeadingAwareRecursiveChunker(
        min_tokens=500,
        target_tokens=680,
        max_tokens=800,
        overlap_ratio=0.125,
    )
    chunks = chunker.chunk_corpus(docs)

    by_doc: dict[str, list] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk.metadata.doc_id, []).append(chunk)

    multi_chunk_docs = [doc_chunks for doc_chunks in by_doc.values() if len(doc_chunks) >= 2]
    assert multi_chunk_docs, "Expected multi-page policies to produce >= 2 chunks."

    for doc_chunks in multi_chunk_docs:
        for idx in range(len(doc_chunks) - 1):
            first = doc_chunks[idx]
            second = doc_chunks[idx + 1]
            assert first.metadata.doc_id == second.metadata.doc_id
            assert second.metadata.chunk_index == idx + 1

            overlap_text = chunker._overlap_prefix(first.text)
            assert overlap_text in second.text
            overlap_count = chunker.count_tokens(overlap_text)
            overlap_ratio = overlap_count / first.token_count
            assert 0.10 <= overlap_ratio <= 0.15


def test_injection_document_is_ingested_and_flagged_in_metadata() -> None:
    docs = load_corpus(Path("data/raw"))
    chunks = HeadingAwareRecursiveChunker().chunk_corpus(docs)

    inj_chunks = [c for c in chunks if c.metadata.doc_id == "ACME-IT-ONB-INJ-001"]
    assert inj_chunks
    assert any(c.metadata.contains_instruction_like_text for c in inj_chunks)

    clean_chunks = [c for c in chunks if c.metadata.doc_id == "ACME-HR-LEAVE-V2"]
    assert clean_chunks
    assert all(not c.metadata.contains_instruction_like_text for c in clean_chunks)
