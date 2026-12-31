"""Sub-step 4a tests: LLM clients, prompts, citations, query rewriting, and /ask."""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.dependencies import (
    get_hallucination_checker,
    get_llm_client,
    get_retriever,
)
from app.core.security import Role, hash_password
from app.db.repository import UserRepository
from app.generation.citations import parse_and_validate_citations
from app.generation.llm import FakeLLMClient, LLMBackendError, OllamaClient
from app.generation.prompts import INSUFFICIENT_CONTEXT_TEXT, build_system_prompt, build_user_prompt
from app.generation.rewriter import LLMQueryRewriter
from app.guardrails.hallucination import NoOpHallucinationChecker
from app.retrieval.query_rewriting import ChatTurn
from app.retrieval.schemas import RetrievalMode, RetrievedChunk


class _RecordingFakeRetriever:
    """Fake Retriever recording role/query/mode arguments without loading Chroma."""

    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.calls: list[dict[str, object]] = []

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
        self.calls.append(
            {
                "query": query,
                "role": role,
                "mode": mode,
                "include_superseded": include_superseded,
                "top_k": top_k,
            }
        )
        return self.chunks


def _sample_chunk(
    *,
    doc_id: str = "ACME-HR-LEAVE-V2",
    source_file: str = "hr_annual_leave_policy_v2_2025.pdf",
    page: int = 1,
    score: float = 0.92,
    access_level: Role = Role.EMPLOYEE,
    text: str = "Full-time employees accrue 20 days of annual PTO effective 2025-01-01.",
    effective_date: str = "2025-01-01",
    is_superseded: bool = False,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{doc_id}-c0",
        text=text,
        source_file=source_file,
        page=page,
        section_title="2. Policy Rules and Entitlement Matrix",
        doc_id=doc_id,
        access_level=access_level,
        doc_version="2.0",
        effective_date=effective_date,
        is_superseded=is_superseded,
        rerank_score=score,
    )


def _login_user(client: TestClient, db_session: Session, username: str, role: Role) -> str:
    UserRepository(db_session).create_user(
        username=username,
        email=f"{username}@acmecorp.example",
        hashed_password=hash_password("Pass!2026"),
        role=role,
    )
    resp = client.post("/auth/login", json={"username": username, "password": "Pass!2026"})
    assert resp.status_code == 200
    return str(resp.json()["access_token"])


def test_prompts_and_citation_validation() -> None:
    sys_prompt = build_system_prompt()
    assert INSUFFICIENT_CONTEXT_TEXT in sys_prompt
    assert "UNTRUSTED DATA" in sys_prompt
    assert "effective_date" in sys_prompt

    chunks = [_sample_chunk(page=2)]
    user_prompt = build_user_prompt("How many PTO days?", chunks)
    assert "<<<UNTRUSTED_DATA_BEGIN chunk=1>>>" in user_prompt
    assert "effective_date: 2025-01-01" in user_prompt

    raw_answer = (
        "Employees get 20 PTO days [hr_annual_leave_policy_v2_2025.pdf, p.2] "
        "and a unicorn bonus [invented_policy.pdf, p.99]."
    )
    res = parse_and_validate_citations(raw_answer, chunks)
    assert "[invented_policy.pdf, p.99]" not in res.cleaned_answer
    assert res.dropped_citations == ["[invented_policy.pdf, p.99]"]
    assert len(res.citations) == 1
    assert res.citations[0].source_file == "hr_annual_leave_policy_v2_2025.pdf"
    assert res.citations[0].page == 2
    assert res.citations[0].effective_date == "2025-01-01"


def test_ollama_client_handles_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_connect(*args, **kwargs):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(httpx.Client, "post", _raise_connect)
    client = OllamaClient(base_url="http://localhost:11434", model="llama3.2:3b")
    with pytest.raises(LLMBackendError, match="Could not connect to Ollama"):
        client.generate(system="sys", user="usr")


def test_llm_query_rewriter_with_fallback() -> None:
    history = [
        ChatTurn(role="user", content="How many PTO days do I get?"),
        ChatTurn(role="assistant", content="You receive 20 annual PTO days."),
    ]
    llm = FakeLLMClient(response_text="How many PTO days carry over per year?")
    rewriter = LLMQueryRewriter(llm_client=llm)
    assert rewriter.rewrite("What about carryover for it?", history) == (
        "How many PTO days carry over per year?"
    )

    class _FailingLLM:
        def generate(self, **kwargs) -> str:
            raise LLMBackendError("timeout")

    fallback_rewriter = LLMQueryRewriter(llm_client=_FailingLLM())
    fallback_out = fallback_rewriter.rewrite("What about carryover for it?", history)
    assert "How many PTO days do I get?" in fallback_out
    assert "carryover" in fallback_out


def test_ask_grounded_answer_and_invalid_citation_dropped(
    app: FastAPI,
    client: TestClient,
    db_session: Session,
) -> None:
    token = _login_user(client, db_session, "alice.emp", Role.EMPLOYEE)
    chunks = [_sample_chunk(page=1, score=0.95)]
    fake_retriever = _RecordingFakeRetriever(chunks)
    fake_llm = FakeLLMClient(
        response_text=(
            "Full-time employees accrue 20 PTO days [hr_annual_leave_policy_v2_2025.pdf, p.1] "
            "[bogus_file.pdf, p.7]."
        )
    )
    app.dependency_overrides[get_retriever] = lambda: fake_retriever
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    app.dependency_overrides[get_hallucination_checker] = lambda: NoOpHallucinationChecker()

    resp = client.post(
        "/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": "How many PTO days do I get?", "role": "hr_admin"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is False
    assert "[bogus_file.pdf, p.7]" not in body["answer"]
    assert "invalid_citations_dropped" in body["guardrails_triggered"]
    assert len(body["citations"]) == 1
    assert body["citations"][0]["source_file"] == "hr_annual_leave_policy_v2_2025.pdf"
    # Security: role came from JWT/DB (employee), never from request body ("hr_admin")
    assert fake_retriever.calls[0]["role"] == Role.EMPLOYEE


def test_ask_low_confidence_refuses_without_calling_llm(
    app: FastAPI,
    client: TestClient,
    db_session: Session,
) -> None:
    token = _login_user(client, db_session, "alice.emp", Role.EMPLOYEE)
    low_chunks = [_sample_chunk(score=0.005)]
    fake_retriever = _RecordingFakeRetriever(low_chunks)
    fake_llm = FakeLLMClient()
    app.dependency_overrides[get_retriever] = lambda: fake_retriever
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    app.dependency_overrides[get_hallucination_checker] = lambda: NoOpHallucinationChecker()

    resp = client.post(
        "/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": "What are the L5 salary bands?"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is True
    assert body["refusal_reason"] == "low_retrieval_confidence"
    assert body["answer"] == INSUFFICIENT_CONTEXT_TEXT
    assert len(fake_llm.calls) == 0


def test_ask_requires_auth_and_maps_llm_error_to_503(
    app: FastAPI,
    client: TestClient,
    db_session: Session,
) -> None:
    assert client.post("/ask", json={"question": "What is PTO?"}).status_code == 401

    token = _login_user(client, db_session, "alice.emp", Role.EMPLOYEE)

    class _DownLLM:
        def generate(self, **kwargs) -> str:
            raise LLMBackendError("Ollama unreachable")

    app.dependency_overrides[get_retriever] = lambda: _RecordingFakeRetriever([_sample_chunk()])
    app.dependency_overrides[get_llm_client] = lambda: _DownLLM()
    app.dependency_overrides[get_hallucination_checker] = lambda: NoOpHallucinationChecker()

    resp = client.post(
        "/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": "How many PTO days do I get?"},
    )
    assert resp.status_code == 503
