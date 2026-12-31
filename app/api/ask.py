"""Protected /ask RAG endpoint orchestrating retrieval, generation, guardrails, and auditing."""

from __future__ import annotations

import json
import time

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.core.config import Settings
from app.core.dependencies import (
    get_app_settings,
    get_audit_repo,
    get_current_user,
    get_hallucination_checker,
    get_llm_client,
    get_pii_redactor,
    get_retriever,
)
from app.core.logging import get_logger, request_id_ctx
from app.core.security import Role
from app.db.models import User
from app.db.repository import AuditLogRepository
from app.generation.citations import Citation, parse_and_validate_citations
from app.generation.llm import LLMBackendError, LLMClient
from app.generation.prompts import (
    INSUFFICIENT_CONTEXT_TEXT,
    build_system_prompt,
    build_user_prompt,
)
from app.generation.rewriter import LLMQueryRewriter
from app.guardrails.hallucination import HallucinationChecker
from app.guardrails.injection import (
    filter_injected_chunks,
    scan_input_injection,
    scan_output_safety,
)
from app.guardrails.pii import PIIRedactor
from app.guardrails.refusal import (
    OUTPUT_POLICY_VIOLATION_REASON,
    PROMPT_INJECTION_REASON,
    UNSUPPORTED_ANSWER_REASON,
    evaluate_confidence,
    standard_refusal_message,
)
from app.retrieval.query_rewriting import ChatTurn
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalMode
from app.schemas.ask import AskRequest, AskResponse

router = APIRouter(tags=["ask"])
logger = get_logger(__name__)


def _elapsed_ms(start_ts: float) -> float:
    return round((time.perf_counter() - start_ts) * 1000.0, 2)


@router.post("/ask", response_model=AskResponse)
def ask_policy_question(
    payload: AskRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
    retriever: Retriever = Depends(get_retriever),
    llm_client: LLMClient = Depends(get_llm_client),
    pii_redactor: PIIRedactor = Depends(get_pii_redactor),
    hallucination_checker: HallucinationChecker = Depends(get_hallucination_checker),
    audit_repo: AuditLogRepository = Depends(get_audit_repo),
) -> AskResponse:
    """Answer an HR/IT policy question with RBAC retrieval, guardrails, and audit logging."""
    start_ts = time.perf_counter()
    req_id = request_id_ctx.get() or getattr(request.state, "request_id", "unknown")
    caller_role = Role(current_user.role)
    guardrails_triggered: list[str] = []

    # 1. Redact PII immediately so raw PII never reaches logs or audit records
    redacted_input = pii_redactor.redact(payload.question)
    if redacted_input.entities_found:
        guardrails_triggered.append("input_pii_redacted")
    safe_question = redacted_input.redacted_text

    # 2. Input prompt-injection scan
    input_scan = scan_input_injection(
        payload.question,
        threshold=settings.injection_risk_threshold,
    )
    if input_scan.blocked:
        guardrails_triggered.append("input_prompt_injection")
        latency = _elapsed_ms(start_ts)
        audit_repo.create_log(
            request_id=req_id,
            user_id=current_user.id,
            username=current_user.username,
            user_role=caller_role.value,
            event_type="ask_query",
            redacted_query=safe_question,
            outcome="blocked_injection",
            retrieved_doc_ids_json=json.dumps([]),
            guardrails_triggered_json=json.dumps(guardrails_triggered),
            refused=True,
            latency_ms=latency,
        )
        logger.warning(
            "Blocked prompt injection on /ask",
            extra={
                "extra_fields": {
                    "role": caller_role.value,
                    "risk_score": input_scan.risk_score,
                    "rules": input_scan.matched_rules,
                }
            },
        )
        return AskResponse(
            answer=standard_refusal_message(),
            citations=[],
            confidence=0.0,
            refused=True,
            refusal_reason=PROMPT_INJECTION_REASON,
            guardrails_triggered=guardrails_triggered,
            latency_ms=latency,
            request_id=req_id,
        )

    # 3. Redact chat history and rewrite follow-up into standalone query
    redacted_history = [
        ChatTurn(role=turn.role, content=pii_redactor.redact(turn.content).redacted_text)
        for turn in payload.chat_history
    ]
    effective_query = safe_question
    if redacted_history:
        effective_query = LLMQueryRewriter(llm_client=llm_client).rewrite(
            safe_question,
            redacted_history,
        )

    # 4. RBAC-enforced hybrid retrieval (role strictly from authenticated user)
    retrieved_chunks = retriever.retrieve(
        effective_query,
        role=caller_role,
        mode=RetrievalMode.HYBRID_RERANK,
        include_superseded=payload.include_superseded,
    )
    retrieved_doc_ids = sorted({c.doc_id for c in retrieved_chunks})

    # 5. Indirect prompt-injection filter on retrieved chunks
    chunk_filter = filter_injected_chunks(retrieved_chunks)
    if chunk_filter.flagged_doc_ids:
        guardrails_triggered.append("indirect_injection_neutralized")
    if chunk_filter.dropped_count > 0:
        guardrails_triggered.append("indirect_injection_chunk_dropped")
    safe_chunks = chunk_filter.safe_chunks

    # 6. Confidence gate BEFORE calling the LLM
    conf_eval = evaluate_confidence(safe_chunks, threshold=settings.confidence_threshold)
    if not conf_eval.passed:
        guardrails_triggered.append("low_confidence_refusal")
        latency = _elapsed_ms(start_ts)
        audit_repo.create_log(
            request_id=req_id,
            user_id=current_user.id,
            username=current_user.username,
            user_role=caller_role.value,
            event_type="ask_query",
            redacted_query=safe_question,
            outcome="refused_low_confidence",
            retrieved_doc_ids_json=json.dumps(retrieved_doc_ids),
            guardrails_triggered_json=json.dumps(guardrails_triggered),
            refused=True,
            latency_ms=latency,
        )
        return AskResponse(
            answer=standard_refusal_message(),
            citations=[],
            confidence=conf_eval.confidence,
            refused=True,
            refusal_reason=conf_eval.reason,
            guardrails_triggered=guardrails_triggered,
            latency_ms=latency,
            request_id=req_id,
        )

    # 7. Generate grounded response
    user_prompt = build_user_prompt(effective_query, safe_chunks)
    try:
        raw_answer = llm_client.generate(
            system=build_system_prompt(strict=False),
            user=user_prompt,
        )
    except LLMBackendError as exc:
        latency = _elapsed_ms(start_ts)
        audit_repo.create_log(
            request_id=req_id,
            user_id=current_user.id,
            username=current_user.username,
            user_role=caller_role.value,
            event_type="ask_query",
            redacted_query=safe_question,
            outcome="llm_unavailable",
            retrieved_doc_ids_json=json.dumps(retrieved_doc_ids),
            guardrails_triggered_json=json.dumps(guardrails_triggered),
            refused=True,
            latency_ms=latency,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    # 8. Output safety check
    output_check = scan_output_safety(
        raw_answer,
        role=caller_role,
        retrieved_chunks=safe_chunks,
    )
    refused = False
    refusal_reason: str | None = None
    support_score: float | None = None
    final_answer = raw_answer
    citations: list[Citation] = []

    if not output_check.safe:
        guardrails_triggered.append("output_policy_violation")
        refused = True
        refusal_reason = OUTPUT_POLICY_VIOLATION_REASON
        final_answer = standard_refusal_message()
    else:
        # 9. Hallucination verification (regenerate ONCE with strict prompt if unsupported)
        hallucination_res = hallucination_checker.verify(raw_answer, safe_chunks)
        support_score = hallucination_res.support_score

        if not hallucination_res.supported:
            guardrails_triggered.append("hallucination_retry")
            try:
                retry_answer = llm_client.generate(
                    system=build_system_prompt(strict=True),
                    user=user_prompt,
                    temperature=0.0,
                )
            except LLMBackendError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=str(exc),
                ) from exc

            retry_output_check = scan_output_safety(
                retry_answer,
                role=caller_role,
                retrieved_chunks=safe_chunks,
            )
            if not retry_output_check.safe:
                guardrails_triggered.append("output_policy_violation")
                refused = True
                refusal_reason = OUTPUT_POLICY_VIOLATION_REASON
                final_answer = standard_refusal_message()
            else:
                retry_hallucination = hallucination_checker.verify(retry_answer, safe_chunks)
                support_score = retry_hallucination.support_score
                if not retry_hallucination.supported:
                    guardrails_triggered.append("hallucination_refusal")
                    refused = True
                    refusal_reason = UNSUPPORTED_ANSWER_REASON
                    final_answer = standard_refusal_message()
                else:
                    final_answer = retry_answer

    # 10. Citation validation
    if not refused:
        citation_res = parse_and_validate_citations(final_answer, safe_chunks)
        if citation_res.dropped_citations:
            guardrails_triggered.append("invalid_citations_dropped")
        final_answer = citation_res.cleaned_answer
        citations = citation_res.citations
        if INSUFFICIENT_CONTEXT_TEXT.lower() in final_answer.lower():
            refused = True
            refusal_reason = "insufficient_context"
            citations = []

    # 11. Output PII redaction
    redacted_output = pii_redactor.redact(final_answer)
    if redacted_output.entities_found:
        guardrails_triggered.append("output_pii_redacted")
    final_answer = redacted_output.redacted_text

    # 12. Audit persistence (never store raw PII or raw question)
    latency = _elapsed_ms(start_ts)
    outcome = refusal_reason or "success"
    audit_repo.create_log(
        request_id=req_id,
        user_id=current_user.id,
        username=current_user.username,
        user_role=caller_role.value,
        event_type="ask_query",
        redacted_query=safe_question,
        outcome=outcome,
        citations_json=json.dumps([c.model_dump() for c in citations]),
        retrieved_doc_ids_json=json.dumps(retrieved_doc_ids),
        guardrails_triggered_json=json.dumps(guardrails_triggered),
        support_score=support_score,
        refused=refused,
        latency_ms=latency,
    )

    return AskResponse(
        answer=final_answer,
        citations=citations,
        confidence=conf_eval.confidence,
        refused=refused,
        refusal_reason=refusal_reason,
        guardrails_triggered=guardrails_triggered,
        latency_ms=latency,
        request_id=req_id,
    )
