from functools import lru_cache
from pathlib import Path

from langchain_community.chat_models import ChatLlamaCpp
from langchain_core.messages import BaseMessage

from app.core.config import get_settings

_CHATML_ROLES = {"system": "system", "human": "user", "ai": "assistant"}


@lru_cache(maxsize=1)
def _load_llm() -> ChatLlamaCpp:
    """Load the GGUF weights exactly once per process."""
    settings = get_settings()
    model_path = Path(settings.llm_model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"GGUF model not found at: {model_path.resolve()}")

    return ChatLlamaCpp(
        model_path=str(model_path),
        temperature=settings.llm_temperature,
        n_ctx=settings.llm_num_ctx,
        n_threads=settings.llm_n_threads,
        max_tokens=settings.llm_max_tokens,
        verbose=False,
    )


def get_llm(temperature: float | None = None) -> ChatLlamaCpp:
    """Return the local Qwen2.5-7B-Instruct chat model.

    A different temperature yields a shallow copy that shares the same llama.cpp
    client, so the weights are never loaded twice. A per-call override also
    works: `get_llm().invoke(messages, temperature=0.0)`.
    """
    llm = _load_llm()
    if temperature is None or temperature == llm.temperature:
        return llm
    return llm.model_copy(update={"temperature": temperature})


def _tokenize_len(text: str, special: bool) -> int:
    client = _load_llm().client
    return len(client.tokenize(text.encode("utf-8"), add_bos=False, special=special))


def count_tokens(text: str) -> int:
    """Count tokens of plain text with Qwen's own tokenizer."""
    return _tokenize_len(text, special=False)


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Cut text down to at most `max_tokens` Qwen tokens."""
    client = _load_llm().client
    tokens = client.tokenize(text.encode("utf-8"), add_bos=False, special=False)
    if len(tokens) <= max_tokens:
        return text
    return client.detokenize(tokens[: max(max_tokens, 0)]).decode("utf-8", errors="ignore")


def count_chat_prompt_tokens(messages: list[BaseMessage]) -> int:
    """Count prompt tokens for chat messages, including Qwen's ChatML wrapping."""
    wrapped = "".join(
        f"<|im_start|>{_CHATML_ROLES[m.type]}\n{m.content}<|im_end|>\n" for m in messages
    )
    return _tokenize_len(f"{wrapped}<|im_start|>assistant\n", special=True)
