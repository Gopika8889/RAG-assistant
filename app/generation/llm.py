"""Provider-agnostic LLM client interface with Ollama, watsonx.ai, and Fake backends."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import httpx

from app.core.config import Settings


class LLMBackendError(Exception):
    """Raised when an LLM backend fails due to timeout, connection, or config error."""


class LLMClient(Protocol):
    """Provider-agnostic text generation interface."""

    def generate(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> str:
        """Generate a completion given system and user messages."""


class OllamaClient:
    """HTTP client for a local Ollama server (/api/chat)."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2:3b",
        timeout_seconds: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def generate(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> str:
        """Call Ollama /api/chat and return assistant text, raising LLMBackendError on failure."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(f"{self.base_url}/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.TimeoutException as exc:
            raise LLMBackendError(
                f"Ollama request timed out after {self.timeout_seconds}s."
            ) from exc
        except httpx.ConnectError as exc:
            raise LLMBackendError(
                f"Could not connect to Ollama at {self.base_url}."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise LLMBackendError(
                f"Ollama returned HTTP {exc.response.status_code}."
            ) from exc
        except ValueError as exc:
            raise LLMBackendError("Invalid JSON response from Ollama.") from exc

        message = data.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMBackendError("Ollama returned an empty response.")
        return content.strip()


class WatsonxClient:
    """Optional IBM watsonx.ai client (imports ibm_watsonx_ai lazily)."""

    def __init__(
        self,
        *,
        api_key: str | None,
        project_id: str | None,
        url: str,
        model_id: str,
    ) -> None:
        self.api_key = api_key
        self.project_id = project_id
        self.url = url
        self.model_id = model_id
        self._model = None

    def _init_model(self):
        if self._model is not None:
            return self._model
        if not self.api_key or not self.project_id:
            raise LLMBackendError(
                "WATSONX_API_KEY and WATSONX_PROJECT_ID must be configured for watsonx backend."
            )
        try:
            from ibm_watsonx_ai import Credentials
            from ibm_watsonx_ai.foundation_models import ModelInference
        except ImportError as exc:
            raise LLMBackendError(
                "ibm-watsonx-ai package is not installed; cannot use watsonx backend."
            ) from exc

        creds = Credentials(url=self.url, api_key=self.api_key)
        self._model = ModelInference(
            model_id=self.model_id,
            credentials=creds,
            project_id=self.project_id,
        )
        return self._model

    def generate(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> str:
        """Generate a completion via IBM watsonx.ai ModelInference."""
        model = self._init_model()
        prompt = f"<|system|>\n{system}\n<|user|>\n{user}\n<|assistant|>\n"
        try:
            response = model.generate_text(
                prompt=prompt,
                params={"temperature": temperature, "max_new_tokens": max_tokens},
            )
        except Exception as exc:
            raise LLMBackendError(f"watsonx.ai generation failed: {exc}") from exc

        if not isinstance(response, str) or not response.strip():
            raise LLMBackendError("watsonx.ai returned an empty response.")
        return response.strip()


class FakeLLMClient:
    """Deterministic in-memory LLM double for unit/integration tests and offline demos."""

    def __init__(
        self,
        *,
        response_text: str = (
            "Employees receive 20 PTO days [hr_annual_leave_policy_v2_2025.pdf, p.1]."
        ),
        responder: Callable[[str, str], str] | None = None,
    ) -> None:
        self.response_text = response_text
        self.responder = responder
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> str:
        """Record the call and return either dynamic responder output or fixed response_text."""
        self.calls.append(
            {
                "system": system,
                "user": user,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if self.responder is not None:
            return self.responder(system, user)
        return self.response_text


def build_llm_client(settings: Settings) -> LLMClient:
    """Instantiate the configured LLMClient from Settings."""
    backend = settings.llm_backend
    if backend == "fake":
        return FakeLLMClient()
    if backend == "ollama":
        return OllamaClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
        )
    if backend == "watsonx":
        api_key = (
            settings.watsonx_api_key.get_secret_value()
            if settings.watsonx_api_key is not None
            else None
        )
        return WatsonxClient(
            api_key=api_key,
            project_id=settings.watsonx_project_id,
            url=settings.watsonx_url,
            model_id=settings.watsonx_model_id,
        )
    raise ValueError(f"Unsupported LLM_BACKEND: {backend}")
