import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_community.chat_models import ChatLlamaCpp
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from llama_cpp import Llama, llama_chat_format

from app.core.config import get_settings

_CHATML_ROLES = {"system": "system", "human": "user", "ai": "assistant"}
# What Qwen3's template appends to the generation prompt when thinking is off
_NO_THINK_PREFILL = "<think>\n\n</think>\n\n"
_THINK_RE = re.compile(r"<think>(.*?)(?:</think>|\Z)", re.DOTALL)
# Sampling and template options an OpenAI-compatible API does not accept
_LOCAL_ONLY_KWARGS = ("top_k", "min_p", "repeat_penalty", "grammar")
# Fallback when there is no local tokenizer; deliberately overestimates
_CHARS_PER_TOKEN = 2

_thinking: ContextVar[bool] = ContextVar("llm_thinking", default=False)


class _LocalChat(ChatLlamaCpp):
    """ChatLlamaCpp plus the sampling parameters it does not expose."""

    min_p: float = 0.0
    presence_penalty: float = 0.0

    @property
    def _default_params(self) -> dict[str, Any]:
        return {
            **super()._default_params,
            "min_p": self.min_p,
            "presence_penalty": self.presence_penalty,
        }


def _chat_template(client: Any) -> str:
    return client.metadata.get("tokenizer.chat_template", "")


def _install_thinking_switch(client: Any) -> None:
    """Render the GGUF template with `enable_thinking`, which llama-cpp-python never passes.

    Without this Qwen3 thinks by default. Templates lacking the flag (Qwen2.5) are left alone.
    """
    template = _chat_template(client)
    if "enable_thinking" not in template:
        return
    eos_id, bos_id = client.token_eos(), client.token_bos()
    formatter = llama_chat_format.Jinja2ChatFormatter(
        template=template,
        eos_token=client._model.token_get_text(eos_id),
        bos_token=client._model.token_get_text(bos_id) if bos_id != -1 else "",
        stop_token_ids=[eos_id],
    )
    client.chat_handler = llama_chat_format.chat_formatter_to_chat_completion_handler(
        lambda **kwargs: formatter(enable_thinking=_thinking.get(), **kwargs)
    )


@contextmanager
def _thinking_mode(enabled: bool) -> Iterator[None]:
    token = _thinking.set(enabled)
    try:
        yield
    finally:
        _thinking.reset(token)


@lru_cache(maxsize=1)
def _load_llm() -> ChatLlamaCpp:
    """Load the GGUF weights exactly once per process."""
    settings = get_settings()
    model_path = Path(settings.llm_model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"GGUF model not found at: {model_path.resolve()}")

    llm = _LocalChat(
        model_path=str(model_path),
        temperature=settings.llm_temperature,
        top_p=settings.llm_top_p,
        top_k=settings.llm_top_k,
        min_p=settings.llm_min_p,
        presence_penalty=settings.llm_presence_penalty,
        n_ctx=settings.llm_num_ctx,
        n_threads=settings.llm_n_threads,
        n_batch=settings.llm_n_batch,
        max_tokens=settings.llm_max_tokens,
        verbose=False,
    )
    _install_thinking_switch(llm.client)
    return llm


def use_graph_build_runtime() -> None:
    """Switch this process to the graph build's context and batch size.

    Must run before the model is first loaded.
    """
    settings = get_settings()
    if settings.llm_backend == "api":
        raise RuntimeError("Graph builds need LLM_BACKEND=llamacpp: the grammar bounds the output")
    wanted = (settings.graph_llm_num_ctx, settings.graph_llm_n_batch)
    if (settings.llm_num_ctx, settings.llm_n_batch) == wanted:
        return
    if _load_llm.cache_info().currsize:
        raise RuntimeError("The model is already loaded; start the graph build in a new process")
    settings.llm_num_ctx, settings.llm_n_batch = wanted


@lru_cache(maxsize=1)
def _load_vocab() -> Llama:
    return Llama(model_path=get_settings().llm_model_path, vocab_only=True, verbose=False)


def count_tokens_offline(text: str) -> int:
    """`count_tokens` without loading the weights, for planning."""
    if _is_api():
        return count_tokens(text)
    return len(_load_vocab().tokenize(text.encode("utf-8"), add_bos=False, special=False))


@lru_cache(maxsize=1)
def _load_api_llm() -> BaseChatModel:
    """OpenAI-compatible client; imported lazily so offline installs need no extra package."""
    settings = get_settings()
    if not settings.llm_api_model:
        raise ValueError("LLM_BACKEND=api requires LLM_API_MODEL.")
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise ImportError("LLM_BACKEND=api requires: pip install langchain-openai") from exc

    options: dict[str, Any] = {
        "model": settings.llm_api_model,
        "temperature": settings.llm_temperature,
        "top_p": settings.llm_top_p,
        "max_tokens": settings.llm_max_tokens,
    }
    if settings.llm_api_base_url:
        options["base_url"] = settings.llm_api_base_url
    if key := settings.llm_api_key.get_secret_value():
        options["api_key"] = key
    return ChatOpenAI(**options)


def get_llm(temperature: float | None = None) -> BaseChatModel:
    """Return the configured chat model (local llama.cpp unless LLM_BACKEND=api).

    A different temperature yields a shallow copy that shares the same client,
    so the weights are never loaded twice. A per-call override also works:
    `get_llm().invoke(messages, temperature=0.0)`. Direct calls never think;
    use `invoke_text(..., thinking=True)` for that.
    """
    llm = _load_api_llm() if get_settings().llm_backend == "api" else _load_llm()
    if temperature is None or temperature == llm.temperature:
        return llm
    return llm.model_copy(update={"temperature": temperature})


def strip_thinking(output: str | BaseMessage) -> tuple[str, str | None]:
    """Split model output into (answer, reasoning)."""
    reasoning: list[str] = []
    if isinstance(output, BaseMessage):
        if extra := output.additional_kwargs.get("reasoning_content"):
            reasoning.append(str(extra))
        output = str(output.content)
    # Some templates open the block in the prompt, leaving only the closing tag
    if "</think>" in output and "<think>" not in output:
        output = f"<think>{output}"
    reasoning += _THINK_RE.findall(output)
    thought = "\n".join(part.strip() for part in reasoning if part.strip())
    return _THINK_RE.sub("", output).strip(), thought or None


def reset_prompt_cache() -> None:
    """Forget the cached prompt prefix before a call that must not depend on the last one.

    llama.cpp reuses it, and the same greedy prompt then sometimes reads differently.
    """
    if not _is_api():
        _load_llm().client.reset()


def invoke_text(
    prompt: str | list[BaseMessage],
    *,
    thinking: bool | None = None,
    llm: BaseChatModel | None = None,
    **kwargs: Any,
) -> tuple[str, str | None]:
    """Plain completion as (answer, reasoning); `thinking=None` uses the configured default.

    The answer is empty when thinking used up the whole token cap.
    """
    settings = get_settings()
    llm = llm or get_llm()
    thinking = settings.llm_enable_thinking_default if thinking is None else thinking
    if thinking:
        kwargs = {
            "temperature": settings.llm_thinking_temperature,
            "top_p": settings.llm_thinking_top_p,
            "top_k": settings.llm_thinking_top_k,
            "min_p": settings.llm_thinking_min_p,
            "max_tokens": settings.llm_thinking_max_tokens,
            **kwargs,
        }
    if not isinstance(llm, ChatLlamaCpp):
        kwargs = {k: v for k, v in kwargs.items() if k not in _LOCAL_ONLY_KWARGS}
    with _thinking_mode(thinking):
        return strip_thinking(llm.invoke(prompt, **kwargs))


def _is_api() -> bool:
    return get_settings().llm_backend == "api"


def _tokenize_len(text: str, special: bool) -> int:
    client = _load_llm().client
    return len(client.tokenize(text.encode("utf-8"), add_bos=False, special=special))


def count_tokens(text: str) -> int:
    """Count tokens of plain text with the GGUF's own (offline) tokenizer."""
    if _is_api():
        return math.ceil(len(text) / _CHARS_PER_TOKEN)
    return _tokenize_len(text, special=False)


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Cut text down to at most `max_tokens` Qwen tokens."""
    if _is_api():
        return text[: max(max_tokens, 0) * _CHARS_PER_TOKEN]
    client = _load_llm().client
    tokens = client.tokenize(text.encode("utf-8"), add_bos=False, special=False)
    if len(tokens) <= max_tokens:
        return text
    return client.detokenize(tokens[: max(max_tokens, 0)]).decode("utf-8", errors="ignore")


def count_chat_prompt_tokens(messages: list[BaseMessage]) -> int:
    """Count prompt tokens for chat messages, including Qwen's ChatML wrapping."""
    if _is_api():
        return sum(count_tokens(str(m.content)) + 8 for m in messages)
    wrapped = "".join(
        f"<|im_start|>{_CHATML_ROLES[m.type]}\n{m.content}<|im_end|>\n" for m in messages
    )
    wrapped += "<|im_start|>assistant\n"
    if "enable_thinking" in _chat_template(_load_llm().client):
        wrapped += _NO_THINK_PREFILL
    return _tokenize_len(wrapped, special=True)
