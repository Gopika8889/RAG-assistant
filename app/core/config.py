"""Application configuration loaded from environment variables and .env files."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings with environment variable overrides."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Acme Corp Enterprise RAG Assistant"
    app_env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"

    jwt_secret_key: SecretStr = Field(
        ...,
        description="Signing key for JWT access tokens. Must be provided via env or .env.",
    )
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = Field(default=60, ge=1, le=1440)

    database_url: str = "sqlite:///./data/rag_assistant.db"

    llm_provider: Literal["ollama", "watsonx", "mock"] = "ollama"
    llm_backend: Literal["ollama", "watsonx", "fake"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_timeout_seconds: float = Field(default=60.0, ge=1.0, le=600.0)
    watsonx_api_key: SecretStr | None = None
    watsonx_project_id: str | None = None
    watsonx_url: str = "https://us-south.ml.cloud.ibm.com"
    watsonx_model_id: str = "ibm/granite-3-8b-instruct"

    chroma_persist_dir: str = "./data/chroma"
    chroma_collection_name: str = "acme_policies"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_sliding_window: bool = True
    reranker_window_tokens: int = Field(default=450, ge=100, le=500)
    reranker_window_stride: int = Field(default=250, ge=50, le=450)
    retrieval_top_k: int = Field(default=10, ge=1, le=50)
    rerank_top_k: int = Field(default=4, ge=1, le=20)
    vector_top_k: int = Field(default=20, ge=1, le=100)
    bm25_top_k: int = Field(default=20, ge=1, le=100)
    hybrid_candidates: int = Field(default=20, ge=1, le=100)
    rerank_top_n: int = Field(default=5, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    superseded_penalty: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    min_confidence_score: float = Field(default=0.20, ge=0.0, le=1.0)
    injection_risk_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    hallucination_method: Literal["nli", "llm_judge", "off"] = "nli"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    nli_entailment_threshold: float = Field(default=0.50, ge=0.0, le=1.0)

    @field_validator("jwt_secret_key")
    @classmethod
    def validate_jwt_secret(cls, value: SecretStr) -> SecretStr:
        """Reject empty or placeholder JWT secrets."""
        raw = value.get_secret_value().strip()
        if len(raw) < 16 or raw.startswith("replace-with"):
            raise ValueError(
                "JWT_SECRET_KEY must be at least 16 characters and not a placeholder value."
            )
        return value

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        """Normalize log level strings to uppercase."""
        normalized = value.strip().upper()
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if normalized not in valid:
            raise ValueError(f"LOG_LEVEL must be one of {sorted(valid)}.")
        return normalized


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
