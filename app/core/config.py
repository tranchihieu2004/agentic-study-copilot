from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings for 100% local-only CS Study Copilot."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Local LLM (llama.cpp + Qwen2.5-7B-Instruct GGUF)
    llm_model: str = "qwen2.5:7b"
    llm_model_path: str = "model/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    llm_temperature: float = 0.1
    llm_num_ctx: int = 4096
    llm_n_threads: int = 4
    llm_max_tokens: int = 512  # QA and OCR description answers
    llm_structured_max_tokens: int = 256  # keeps a malformed-JSON attempt cheap on CPU

    # RAG prompt budget, measured on the rendered chat prompt
    rag_prompt_token_budget: int = 2500
    rag_chunk_token_cap: int = 700  # largest parent section expanded in place of its child
    rag_min_score: float | None = None  # E5 cosine similarity cutoff; None = off

    # Local Embedding & OCR
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_dim: int = 384
    ocr_lang: str = "vi"
    vietocr_dir: str = "model/vietocr"
    enable_ocr_llm_description: bool = False

    # Local Data & Ingestion Directories
    data_raw_dir: str = "data/raw"
    data_parsed_dir: str = "data/parsed_md"
    data_images_dir: str = "data/extracted_images"
    ocr_cache_dir: str = "data/ocr_cache"

    # Ingestion Pipeline Versions & Chunking
    parser_version: str = "1.2"
    chunking_version: str = "1.1"
    chunk_size_tokens: int = 400
    chunk_overlap_tokens: int = 70

    # PostgreSQL + pgvector (Source of Truth)
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "cs_study_copilot"
    postgres_user: str = "postgres"
    postgres_password: str = "postgres"

    @property
    def database_url(self) -> str:
        """SQLAlchemy psycopg3 connection URL."""
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def psycopg_conninfo(self) -> str:
        """Raw psycopg3 connection string (for LangGraph PostgresSaver)."""
        return (
            f"host={self.postgres_host} port={self.postgres_port} "
            f"dbname={self.postgres_db} user={self.postgres_user} "
            f"password={self.postgres_password}"
        )


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
