"""Application configuration loaded from environment variables."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    app_name: str = "rag-platform"
    app_env: str = "development"
    log_level: str = "INFO"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Dev mode
    use_sqlite_dev: bool = True

    # Postgres
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "rag_user"
    postgres_password: str = "rag_password"
    postgres_db: str = "rag_platform"

    # SQLite
    sqlite_path: str = "./data/rag_platform.db"

    # OpenAI
    openai_api_key: str = ""
    openai_embedding_model: str = "text-embedding-3-small"
    openai_embedding_dim: int = 1536
    openai_llm_model: str = "gpt-4o-mini"

    # Storage
    upload_dir: str = "./data/uploads"

    # Retrieval tuning
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 80
    top_k_vector: int = 20
    top_k_bm25: int = 20
    top_k_final: int = 8
    hybrid_vector_weight: float = 0.6
    hybrid_bm25_weight: float = 0.4

    @property
    def database_url(self) -> str:
        if self.use_sqlite_dev:
            Path(self.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{self.sqlite_path}"
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def is_mock_mode(self) -> bool:
        """True when OpenAI key is missing — pipeline runs with stub LLM/embeddings."""
        return not bool(self.openai_api_key.strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
