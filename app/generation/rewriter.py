"""LLM-backed conversational query rewriter with rule-based fallback."""

from __future__ import annotations

from app.core.logging import get_logger
from app.generation.llm import LLMBackendError, LLMClient
from app.retrieval.query_rewriting import ChatTurn, QueryRewriter, RuleBasedQueryRewriter

logger = get_logger(__name__)

_REWRITE_SYSTEM_PROMPT = (
    "Rewrite the follow-up user question into a concise standalone search query using the "
    "prior conversation turns. Preserve all policy terms, roles, and numbers. Return ONLY "
    "the standalone question without quotes or explanations."
)


class LLMQueryRewriter:
    """Rewrites follow-up questions using an LLMClient with RuleBasedQueryRewriter fallback."""

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        fallback: QueryRewriter | None = None,
    ) -> None:
        self._llm = llm_client
        self._fallback = fallback or RuleBasedQueryRewriter()

    def rewrite(self, query: str, chat_history: list[ChatTurn] | None = None) -> str:
        """Rewrite query with chat_history via LLM, falling back to rule-based on failure."""
        cleaned = query.strip()
        if not cleaned or not chat_history:
            return cleaned

        history_lines = [
            f"{turn.role}: {turn.content.strip()}"
            for turn in chat_history[-4:]
            if turn.content.strip()
        ]
        if not history_lines:
            return cleaned

        user_prompt = (
            "Conversation history:\n"
            + "\n".join(history_lines)
            + f"\n\nLatest question: {cleaned}\nStandalone question:"
        )
        try:
            rewritten = self._llm.generate(
                system=_REWRITE_SYSTEM_PROMPT,
                user=user_prompt,
                temperature=0.0,
                max_tokens=128,
            ).strip()
            if rewritten:
                return rewritten
        except LLMBackendError as exc:
            logger.warning(
                "LLM query rewrite failed; using rule-based fallback",
                extra={"extra_fields": {"error": str(exc)}},
            )
        return self._fallback.rewrite(cleaned, chat_history)
