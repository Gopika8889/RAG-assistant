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
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "granite3.2:8b"
    watsonx_api_key: SecretStr | None = None
    watsonx_project_id: str | None = None
    watsonx_url: str = "https://us-south.ml.cloud.ibm.com"
    watsonx_model_id: str = "ibm/granite-3-8b-instruct"

    chroma_persist_dir: str = "./data/chroma"
    chroma_collection_name: str = "acme_policies"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    retrieval_top_k: int = Field(default=10, ge=1, le=50)
    rerank_top_k: int = Field(default=4, ge=1, le=20)
    vector_top_k: int = Field(default=20, ge=1, le=100)
    bm25_top_k: int = Field(default=20, ge=1, le=100)
    hybrid_candidates: int = Field(default=20, ge=1, le=100)
    rerank_top_n: int = Field(default=5, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    superseded_penalty: float = Field(default=0.5, ge=0.0, le=1.0)
    min_confidence_score: float = Field(default=0.35, ge=0.0, le=1.0)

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
