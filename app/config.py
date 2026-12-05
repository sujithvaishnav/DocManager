"""Application settings loaded from environment variables or .env file."""

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration for the Document Intelligence & Search System."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Document Intelligence & Search System"
    environment: str = "development"
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    # Database
    database_path: str = "data/app.db"

    # Duplicate detection
    duplicate_similarity_threshold: float = Field(default=0.85, ge=0.0, le=1.0)

    # BM25 field weights & ranking parameters
    bm25_weight_name: float = Field(default=3.0, ge=0.0)
    bm25_weight_description: float = Field(default=2.0, ge=0.0)
    bm25_weight_category: float = Field(default=1.5, ge=0.0)
    bm25_weight_content: float = Field(default=1.0, ge=0.0)
    bm25_norm_k: float = Field(default=5.0, gt=0.0)
    min_score_threshold: float = Field(default=0.10, ge=0.0, lt=1.0)
    default_search_limit: int = Field(default=10, ge=1, le=100)

    # Hybrid & Semantic Search
    embedding_model_name: str = "all-MiniLM-L6-v2"
    hybrid_alpha: float = Field(default=0.50, ge=0.0, le=1.0)
    min_semantic_threshold: float = Field(default=0.28, ge=0.0, le=1.0)

    # Frontend
    api_base_url: str = "http://127.0.0.1:8000"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
