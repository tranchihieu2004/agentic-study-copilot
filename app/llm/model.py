from functools import lru_cache
from pathlib import Path

from langchain_community.chat_models import ChatLlamaCpp

from app.core.config import get_settings


@lru_cache
def get_llm(temperature: float | None = None, num_ctx: int | None = None) -> ChatLlamaCpp:
    """Return a cached local Qwen2.5-7B-Instruct ChatLlamaCpp instance."""
    settings = get_settings()
    model_path = Path(settings.llm_model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"GGUF model not found at: {model_path.resolve()}")

    return ChatLlamaCpp(
        model_path=str(model_path),
        temperature=settings.llm_temperature if temperature is None else temperature,
        n_ctx=settings.llm_num_ctx if num_ctx is None else num_ctx,
        n_threads=settings.llm_n_threads,
        verbose=False,
    )
