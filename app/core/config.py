from functools import lru_cache
from typing import Literal

from psycopg.conninfo import make_conninfo
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings for the local-first CS Study Copilot."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM backend: local llama.cpp (offline default) or an OpenAI-compatible API
    llm_backend: Literal["llamacpp", "api"] = "llamacpp"
    llm_api_model: str = ""
    llm_api_base_url: str = ""
    llm_api_key: SecretStr = SecretStr("")  # set via env / .env only

    # Local LLM (llama.cpp + Qwen3-8B GGUF)
    llm_model: str = "qwen3:8b"
    llm_model_path: str = "model/Qwen3-8B-Q4_K_M.gguf"

    # Qwen3 sampling: non-thinking is the default for plain calls
    llm_temperature: float = 0.7
    llm_top_p: float = 0.8
    llm_top_k: int = 20
    llm_min_p: float = 0.0
    llm_presence_penalty: float = 0.0  # the GGUF card suggests 1.5 against repetition
    llm_structured_temperature: float = 0.1
    llm_enable_thinking_default: bool = False  # used by invoke_text() only
    llm_thinking_temperature: float = 0.6
    llm_thinking_top_p: float = 0.95
    llm_thinking_top_k: int = 20
    llm_thinking_min_p: float = 0.0
    llm_thinking_max_tokens: int = 1024  # reasoning + answer; bounds CPU time
    llm_num_ctx: int = 4096
    llm_n_threads: int = 4
    llm_n_batch: int = 8  # prompt tokens per decode call; LangChain's default
    llm_max_tokens: int = 512  # QA and OCR description answers
    llm_structured_max_tokens: int = 256  # keeps a malformed-JSON attempt cheap on CPU

    # Graph builds only: applied before the model loads, so questions keep the values above
    graph_llm_n_batch: int = 256  # about 2x faster prompt evaluation; replies differ from 8
    graph_llm_num_ctx: int = 8192
    graph_extractor_version: str = "3b.3"  # bump when extraction changes: drops checkpoints
    graph_window_tokens: int = 900  # fixed prefix the edge judge reuses
    graph_merge_top_k: int = 8  # E5 neighbours per new name, only with --merge-strategy e5

    # RAG prompt budget, measured on the rendered chat prompt
    rag_prompt_token_budget: int = 2500
    rag_chunk_token_cap: int = 700  # largest parent section expanded in place of its child
    rag_min_score: float | None = None  # E5 cosine similarity cutoff; None = off

    # Grading and answering. "gate" scores passages until one passes and then keeps them
    # all: inventing an answer with a false citation is worse here than refusing one
    # answerable question more than "batch" (one call) does. "pointwise" scores every one
    rag_grader: Literal["batch", "pointwise", "gate"] = "gate"
    rag_min_passage_score: int = 2  # pointwise scores 0-3; a passage is kept from this one
    rag_grade_temperature: float = 0.0
    rag_answer_temperature: float = 0.0  # non-thinking answers from course passages

    # "router" costs one LLM call per question to pick vector, graph or hybrid
    rag_retriever: Literal["vector", "hybrid", "router"] = "vector"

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
        """Raw psycopg3 connection string (for LangGraph PostgresSaver), safely quoted."""
        return make_conninfo(
            host=self.postgres_host,
            port=self.postgres_port,
            dbname=self.postgres_db,
            user=self.postgres_user,
            password=self.postgres_password,
        )


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
