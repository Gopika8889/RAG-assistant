"""Unit tests for configuration validation and PII-safe JSON logging."""

import json
import logging

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.logging import JsonFormatter, LogRedactionFilter, request_id_ctx


def test_settings_rejects_short_or_placeholder_jwt_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JWT_SECRET_KEY", "short")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

    monkeypatch.setenv("JWT_SECRET_KEY", "replace-with-a-32-plus-char-random-secret")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_normalizes_log_level(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JWT_SECRET_KEY", "valid-test-secret-key-at-least-32-chars")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    settings = Settings(_env_file=None)
    assert settings.log_level == "DEBUG"

    monkeypatch.setenv("LOG_LEVEL", "verbose")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_json_logger_redacts_pii_and_includes_request_id() -> None:
    formatter = JsonFormatter()
    redaction_filter = LogRedactionFilter()

    token = request_id_ctx.set("req-12345")
    try:
        record = logging.LogRecord(
            name="app.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="User jane.doe@acmecorp.com with SSN 123-45-6789 sent Bearer abc.def.ghi",
            args=(),
            exc_info=None,
        )
        record.extra_fields = {"query": "Check john@example.com"}

        assert redaction_filter.filter(record) is True
        parsed = json.loads(formatter.format(record))
    finally:
        request_id_ctx.reset(token)

    assert parsed["request_id"] == "req-12345"
    assert "jane.doe@acmecorp.com" not in parsed["message"]
    assert "123-45-6789" not in parsed["message"]
    assert "abc.def.ghi" not in parsed["message"]
    assert "[REDACTED_EMAIL]" in parsed["message"]
    assert "[REDACTED_SSN]" in parsed["message"]
    assert "[REDACTED_TOKEN]" in parsed["message"]
    assert parsed["query"] == "Check [REDACTED_EMAIL]"
