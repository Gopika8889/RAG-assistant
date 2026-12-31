"""Request and response schemas for the /ask RAG endpoint."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.generation.citations import Citation
from app.retrieval.query_rewriting import ChatTurn


class AskRequest(BaseModel):
    """Payload accepted by POST /ask (caller role is ALWAYS derived from JWT/DB, never body)."""

    question: str = Field(..., min_length=1, max_length=2000)
    chat_history: list[ChatTurn] = Field(default_factory=list)
    include_superseded: bool = False


class AskResponse(BaseModel):
    """Structured RAG response with citations, confidence, refusal status, and guardrails."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    refused: bool = False
    refusal_reason: str | None = None
    guardrails_triggered: list[str] = Field(default_factory=list)
    latency_ms: float
    request_id: str
