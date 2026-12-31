"""PII detection and redaction using Presidio with a Windows-WDAC-safe fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

import phonenumbers
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig, RecognizerResult

from app.core.logging import get_logger, set_log_redactor

logger = get_logger(__name__)

_DEFAULT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "acme",
        "acme corp",
        "workday",
        "concur",
        "okta",
        "lattice",
        "serviceportal",
        "crowdstrike",
        "fido2",
        "yubikey",
        "iso 27001",
        "soc 2",
        "401(k)",
        "pto",
        "hrbp",
        "fmla",
        "ada",
        "gdpr",
        "ccpa",
        "cobra",
        "hipaa",
    }
)

_EMPLOYEE_ID_RE = re.compile(r"\bEMP-\d{4,8}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE_FALLBACK_RE = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
)
_IP_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
)
_CREDIT_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_TOKEN_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


@dataclass(frozen=True)
class PIIRedactionResult:
    """Result of PII redaction containing masked text and detected entity types."""

    redacted_text: str
    entities_found: list[str]


class PIIRedactor(Protocol):
    """Protocol for PII detection and redaction backends."""

    backend_name: str

    def redact(self, text: str) -> PIIRedactionResult:
        """Detect and mask PII entities in text."""


class _BaseAnonymizerMixin:
    """Shared Presidio AnonymizerEngine wrapper and allowlist filter."""

    def __init__(self, allowlist: frozenset[str] = _DEFAULT_ALLOWLIST) -> None:
        self._allowlist = {term.lower() for term in allowlist}
        self._anonymizer = AnonymizerEngine()

    def _is_allowlisted(self, span: str) -> bool:
        return span.strip().lower() in self._allowlist

    def _anonymize(self, text: str, results: list[RecognizerResult]) -> PIIRedactionResult:
        filtered = [r for r in results if not self._is_allowlisted(text[r.start : r.end])]
        if not filtered:
            return PIIRedactionResult(redacted_text=text, entities_found=[])

        operators = {
            r.entity_type: OperatorConfig("replace", {"new_value": f"<{r.entity_type}>"})
            for r in filtered
        }
        anonymized = self._anonymizer.anonymize(
            text=text,
            analyzer_results=filtered,
            operators=operators,
        )
        found = sorted({r.entity_type for r in filtered})
        return PIIRedactionResult(redacted_text=anonymized.text, entities_found=found)


class PresidioPIIRedactor(_BaseAnonymizerMixin):
    """Full Microsoft Presidio AnalyzerEngine + AnonymizerEngine backend (Docker/Linux)."""

    backend_name = "presidio_spacy"

    def __init__(self, allowlist: frozenset[str] = _DEFAULT_ALLOWLIST) -> None:
        super().__init__(allowlist=allowlist)
        import spacy
        from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        model_name = (
            "en_core_web_sm"
            if spacy.util.is_package("en_core_web_sm")
            else "en_core_web_lg"
            if spacy.util.is_package("en_core_web_lg")
            else None
        )
        if model_name is None:
            raise ImportError(
                "No local spaCy English model (en_core_web_sm/lg) is installed."
            )

        nlp_engine = NlpEngineProvider(
            nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": model_name}],
            }
        ).create_engine()
        self._analyzer = AnalyzerEngine(nlp_engine=nlp_engine)
        emp_recognizer = PatternRecognizer(
            supported_entity="EMPLOYEE_ID",
            patterns=[
                Pattern(name="employee_id_pattern", regex=r"\bEMP-\d{4,8}\b", score=0.95)
            ],
        )
        self._analyzer.registry.add_recognizer(emp_recognizer)

    def redact(self, text: str) -> PIIRedactionResult:
        """Analyze text via Presidio AnalyzerEngine and mask non-allowlisted PII."""
        if not text:
            return PIIRedactionResult(redacted_text=text, entities_found=[])
        results = self._analyzer.analyze(
            text=text,
            language="en",
            allow_list=list(self._allowlist),
        )
        return self._anonymize(text, results)


class RegexPhonenumbersPIIRedactor(_BaseAnonymizerMixin):
    """Regex + phonenumbers + Presidio Anonymizer fallback when spaCy is blocked by WDAC.

    Note: This fallback detects structured PII (emails, phones, SSNs, credit cards,
    IPv4 addresses, Bearer tokens, and EMP-xxxxx employee IDs) without NER for person names.
    """

    backend_name = "regex_phonenumbers_fallback"

    def redact(self, text: str) -> PIIRedactionResult:
        """Detect structured PII via regex and phonenumbers and mask with AnonymizerEngine."""
        if not text:
            return PIIRedactionResult(redacted_text=text, entities_found=[])

        results: list[RecognizerResult] = []

        for match in _EMPLOYEE_ID_RE.finditer(text):
            results.append(
                RecognizerResult("EMPLOYEE_ID", match.start(), match.end(), 0.95)
            )
        for match in _EMAIL_RE.finditer(text):
            results.append(
                RecognizerResult("EMAIL_ADDRESS", match.start(), match.end(), 0.95)
            )
        for match in _SSN_RE.finditer(text):
            results.append(RecognizerResult("US_SSN", match.start(), match.end(), 0.95))

        phone_spans: list[tuple[int, int]] = []
        for num_match in phonenumbers.PhoneNumberMatcher(text, "US"):
            phone_spans.append((num_match.start, num_match.end))
            results.append(
                RecognizerResult("PHONE_NUMBER", num_match.start, num_match.end, 0.90)
            )
        for match in _PHONE_FALLBACK_RE.finditer(text):
            overlaps = any(
                not (match.end() <= s or match.start() >= e) for s, e in phone_spans
            )
            if not overlaps:
                results.append(
                    RecognizerResult("PHONE_NUMBER", match.start(), match.end(), 0.85)
                )

        for match in _IP_RE.finditer(text):
            results.append(RecognizerResult("IP_ADDRESS", match.start(), match.end(), 0.80))

        for match in _CREDIT_CARD_RE.finditer(text):
            digits = re.sub(r"\D", "", match.group(0))
            if _luhn_valid(digits):
                results.append(
                    RecognizerResult("CREDIT_CARD", match.start(), match.end(), 0.90)
                )

        for match in _TOKEN_RE.finditer(text):
            results.append(
                RecognizerResult(
                    "AUTH_TOKEN",
                    match.start(0) + len(match.group(1)),
                    match.end(),
                    0.95,
                )
            )

        return self._anonymize(text, results)


def build_pii_redactor(*, prefer_presidio_spacy: bool = True) -> PIIRedactor:
    """Instantiate PresidioPIIRedactor when available, else fallback cleanly."""
    if prefer_presidio_spacy:
        try:
            redactor: PIIRedactor = PresidioPIIRedactor()
            logger.info(
                "PII redactor initialized",
                extra={"extra_fields": {"backend": redactor.backend_name}},
            )
            return redactor
        except Exception as exc:
            logger.warning(
                "Presidio AnalyzerEngine unavailable; using regex/phonenumbers fallback",
                extra={
                    "extra_fields": {
                        "backend": RegexPhonenumbersPIIRedactor.backend_name,
                        "reason": str(exc),
                    }
                },
            )

    fallback = RegexPhonenumbersPIIRedactor()
    logger.info(
        "PII redactor initialized",
        extra={"extra_fields": {"backend": fallback.backend_name}},
    )
    return fallback


def install_log_pii_redactor(redactor: PIIRedactor) -> None:
    """Attach the active PIIRedactor to the structured JSON logging hook."""
    set_log_redactor(lambda message: redactor.redact(message).redacted_text)
