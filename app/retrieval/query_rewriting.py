"""Conversational query rewriting interface with a deterministic rule-based fallback."""

from __future__ import annotations

import re
from typing import Literal, Protocol

from pydantic import BaseModel

_FOLLOWUP_RE = re.compile(
    r"\b(it|its|they|them|their|that|those|these|this|same|also|too|instead)\b"
    r"|^(what about|how about|and for|what if|can managers|does it|is it)\b",
    re.IGNORECASE,
)


class ChatTurn(BaseModel):
    """Single conversational turn used for follow-up query rewriting."""

    role: Literal["user", "assistant"]
    content: str


class QueryRewriter(Protocol):
    """Interface for turning follow-up questions into standalone retrieval queries."""

    def rewrite(self, query: str, chat_history: list[ChatTurn] | None = None) -> str:
        """Return a standalone query incorporating prior context if needed."""


class RuleBasedQueryRewriter:
    """Deterministic fallback rewriter using the last user turn for follow-up queries."""

    def rewrite(self, query: str, chat_history: list[ChatTurn] | None = None) -> str:
        """Anchor follow-up queries to the most recent user turn when references appear."""
        cleaned = query.strip()
        if not cleaned or not chat_history:
            return cleaned

        last_user_turns = [
            turn.content.strip()
            for turn in chat_history
            if turn.role == "user" and turn.content.strip()
        ]
        if not last_user_turns:
            return cleaned

        word_count = len(cleaned.split())
        if _FOLLOWUP_RE.search(cleaned) or word_count <= 4:
            previous = last_user_turns[-1]
            if previous.lower() in cleaned.lower():
                return cleaned
            return f"{previous} {cleaned}"
        return cleaned
