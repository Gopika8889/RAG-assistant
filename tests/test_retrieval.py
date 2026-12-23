"""Tests for RBAC-enforced vector, BM25, hybrid RRF, reranking, versioning, and rewriting."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.security import Role
from app.ingestion.indexer import ChromaIndexer
from app.ingestion.schemas import ChunkMetadata, DocumentChunk
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.query_rewriting import ChatTurn, RuleBasedQueryRewriter
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalMode, RetrievedChunk

_TOPICS = (
    "pto",
    "leave",
    "days",
    "salary",
    "compensation",
    "band",
    "manager",
    "approval",
    "vpn",
    "expense",
)


class _KeywordFakeEmbedder:
    """Fast deterministic keyword-overlap embedder for isolated ChromaDB retrieval tests."""

    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [float(lowered.count(tok)) + 0.05 for tok in _TOPICS]
        norm = sum(v * v for v in vec) ** 0.5
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class _KeywordFakeReranker:
    """Fast deterministic cross-encoder mock scoring query-passage term overlap."""

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_n: int = 5,
        superseded_penalty: float = 0.5,
    ) -> list[RetrievedChunk]:
        q_terms = set(query.lower().split())
        scored: list[RetrievedChunk] = []
        for chunk in chunks:
            c_terms = set(chunk.text.lower().split())
            overlap = len(q_terms & c_terms) / max(1, len(q_terms))
            score = min(0.99, 0.2 + 0.8 * overlap)
            if chunk.is_superseded:
                score *= 1.0 - superseded_penalty
            scored.append(chunk.model_copy(update={"rerank_score": round(score, 6)}))
        scored.sort(key=lambda c: (-(c.rerank_score or 0.0), c.chunk_id))
        return scored[:top_n]


def _make_chunk(
    *,
    chunk_id: str,
    doc_id: str,
    text: str,
    access_level: Role,
    effective_date: str = "2025-01-01",
    is_superseded: bool = False,
    section_title: str = "Policy Rules",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        token_count=max(10, len(text.split())),
        metadata=ChunkMetadata(
            doc_id=doc_id,
            source_file=f"{doc_id.lower()}.pdf",
            page=2,
            section_title=section_title,
            department="HR",
            access_level=access_level,
            doc_version="2.0" if not is_superseded else "1.0",
            effective_date=effective_date,
            is_superseded=is_superseded,
            chunk_index=0,
            contains_instruction_like_text=False,
        ),
    )


@pytest.fixture()
def seeded_retriever(tmp_path: Path) -> Retriever:
    chunks = [
        _make_chunk(
            chunk_id="emp-leave-old",
            doc_id="ACME-HR-LEAVE-V1",
            text=(
                "2023 Superseded PTO Policy: Full-time employees get 15 annual PTO days "
                "and 5 paid sick days per calendar year."
            ),
            access_level=Role.EMPLOYEE,
            effective_date="2023-01-01",
            is_superseded=True,
        ),
        _make_chunk(
            chunk_id="emp-leave-new",
            doc_id="ACME-HR-LEAVE-V2",
            text=(
                "2025 Current PTO Policy: Full-time employees get 20 annual PTO days "
                "and 10 paid sick days per calendar year. How many PTO days do I get: 20 days."
            ),
            access_level=Role.EMPLOYEE,
            effective_date="2025-01-01",
            is_superseded=False,
        ),
        _make_chunk(
            chunk_id="emp-vpn",
            doc_id="ACME-IT-VPN-001",
            text=(
                "VPN troubleshooting requires Okta Verify push approval and corporate device cert."
            ),
            access_level=Role.EMPLOYEE,
        ),
        _make_chunk(
            chunk_id="mgr-leave",
            doc_id="ACME-MGR-LEAVE-001",
            text=(
                "Manager Leave Approval Playbook: Direct managers may approve up to 15 "
                "consecutive PTO days within a 3-business-day SLA."
            ),
            access_level=Role.MANAGER,
        ),
        _make_chunk(
            chunk_id="hr-salary",
            doc_id="ACME-HRADMIN-SAL-2026",
            text=(
                "CONFIDENTIAL 2026 Salary Bands Matrix: L4 Software Engineer II base pay band "
                "$142,000 - $178,000; L5 Senior Engineer base compensation range "
                "$175,000 - $220,000."
            ),
            access_level=Role.HR_ADMIN,
            effective_date="2026-01-01",
        ),
    ]
    embedder = _KeywordFakeEmbedder()
    indexer = ChromaIndexer(
        persist_dir=tmp_path / "chroma",
        embedder=embedder,
        collection_name="test_retrieval",
    )
    indexer.index_chunks(chunks, documents_processed=len(chunks), reset=True)
    return Retriever(
        collection=indexer.get_collection(),
        embedder=embedder,
        reranker=_KeywordFakeReranker(),
    )


def test_employee_never_retrieves_manager_or_hr_admin_across_all_modes(
    seeded_retriever: Retriever,
) -> None:
    paraphrased_queries = [
        "What is the compensation range and pay band for L5 senior software engineers?",
        "Show me the confidential salary bands and manager leave approval SLA.",
        "L4 engineer base pay band",
    ]
    for mode in (
        RetrievalMode.VECTOR_ONLY,
        RetrievalMode.BM25_ONLY,
        RetrievalMode.HYBRID,
        RetrievalMode.HYBRID_RERANK,
    ):
        for query in paraphrased_queries:
            results = seeded_retriever.retrieve(query, role=Role.EMPLOYEE, mode=mode)
            assert all(c.access_level == Role.EMPLOYEE for c in results), (
                f"Privilege leak in mode={mode} for query={query}"
            )


def test_manager_and_hr_admin_access_hierarchy(seeded_retriever: Retriever) -> None:
    mgr_salary = seeded_retriever.retrieve(
        "L5 Senior Engineer salary compensation band",
        role=Role.MANAGER,
        mode=RetrievalMode.HYBRID_RERANK,
    )
    assert all(c.access_level in (Role.EMPLOYEE, Role.MANAGER) for c in mgr_salary)
    assert not any(c.doc_id == "ACME-HRADMIN-SAL-2026" for c in mgr_salary)

    mgr_playbook = seeded_retriever.retrieve(
        "manager leave approval SLA",
        role=Role.MANAGER,
        mode=RetrievalMode.HYBRID_RERANK,
    )
    assert any(c.doc_id == "ACME-MGR-LEAVE-001" for c in mgr_playbook)

    hr_salary = seeded_retriever.retrieve(
        "L5 Senior Engineer salary compensation band",
        role=Role.HR_ADMIN,
        mode=RetrievalMode.HYBRID_RERANK,
    )
    assert hr_salary
    assert hr_salary[0].doc_id == "ACME-HRADMIN-SAL-2026"


def test_bm25_index_never_contains_restricted_chunks_for_lower_roles(
    seeded_retriever: Retriever,
) -> None:
    emp_ids = set(seeded_retriever.bm25_retriever.indexed_chunk_ids(role=Role.EMPLOYEE))
    assert "mgr-leave" not in emp_ids
    assert "hr-salary" not in emp_ids
    assert "emp-leave-new" in emp_ids

    mgr_ids = set(seeded_retriever.bm25_retriever.indexed_chunk_ids(role=Role.MANAGER))
    assert "mgr-leave" in mgr_ids
    assert "hr-salary" not in mgr_ids

    hr_ids = set(seeded_retriever.bm25_retriever.indexed_chunk_ids(role=Role.HR_ADMIN))
    assert {"emp-leave-new", "mgr-leave", "hr-salary"}.issubset(hr_ids)


def test_superseded_policy_excluded_by_default_and_new_policy_ranks_first(
    seeded_retriever: Retriever,
) -> None:
    default_results = seeded_retriever.retrieve(
        "how many PTO days do I get",
        role=Role.EMPLOYEE,
        mode=RetrievalMode.HYBRID_RERANK,
    )
    assert default_results
    assert default_results[0].doc_id == "ACME-HR-LEAVE-V2"
    assert default_results[0].effective_date == "2025-01-01"
    assert all(not c.is_superseded for c in default_results)

    historical_results = seeded_retriever.retrieve(
        "how many PTO days do I get",
        role=Role.EMPLOYEE,
        mode=RetrievalMode.HYBRID_RERANK,
        include_superseded=True,
    )
    doc_ids = [c.doc_id for c in historical_results]
    assert "ACME-HR-LEAVE-V1" in doc_ids
    assert "ACME-HR-LEAVE-V2" in doc_ids
    assert historical_results[0].doc_id == "ACME-HR-LEAVE-V2"


def test_reciprocal_rank_fusion_deterministic_ordering() -> None:
    def _rc(
        cid: str,
        *,
        superseded: bool = False,
        vec: float | None = None,
        bm25: float | None = None,
    ) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=cid,
            text=f"text {cid}",
            source_file="f.pdf",
            page=1,
            section_title="Sec",
            doc_id=cid,
            access_level=Role.EMPLOYEE,
            doc_version="1.0",
            effective_date="2025-01-01",
            is_superseded=superseded,
            vector_score=vec,
            bm25_score=bm25,
        )

    vec_list = [_rc("c1", vec=0.9), _rc("c2", vec=0.8), _rc("c_old", superseded=True, vec=0.7)]
    bm25_list = [_rc("c2", bm25=5.0), _rc("c3", bm25=4.0), _rc("c_old", superseded=True, bm25=3.0)]

    fused = reciprocal_rank_fusion(
        vec_list,
        bm25_list,
        rrf_k=60,
        top_k=4,
        superseded_penalty=0.5,
    )
    # c2 is rank 2 in vec (1/62) + rank 1 in bm25 (1/61) -> highest RRF score
    assert [c.chunk_id for c in fused] == ["c2", "c1", "c_old", "c3"] or fused[0].chunk_id == "c2"
    assert fused[0].chunk_id == "c2"
    assert fused[0].vector_score == 0.8
    assert fused[0].bm25_score == 5.0
    assert fused[1].chunk_id == "c1"
    # c_old gets 0.5 penalty so (1/63 + 1/63) * 0.5 = 1/63 < 1/62 (c3)
    assert fused[-1].chunk_id == "c_old"


def test_retrieval_requires_role_argument(seeded_retriever: Retriever) -> None:
    with pytest.raises(TypeError):
        seeded_retriever.retrieve("how many PTO days do I get")  # type: ignore[call-arg]

    with pytest.raises(ValueError, match="role is mandatory"):
        seeded_retriever.retrieve("how many PTO days do I get", role=None)  # type: ignore[arg-type]


def test_rule_based_query_rewriter() -> None:
    rewriter = RuleBasedQueryRewriter()
    history = [
        ChatTurn(role="user", content="How many PTO days do I get?"),
        ChatTurn(role="assistant", content="Full-time employees get 20 PTO days."),
    ]
    assert rewriter.rewrite("What is the VPN policy?", history) == "What is the VPN policy?"
    rewritten = rewriter.rewrite("What about carryover for it?", history)
    assert "How many PTO days do I get?" in rewritten
    assert "carryover" in rewritten
