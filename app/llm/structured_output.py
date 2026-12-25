import json
import logging
import re
from functools import lru_cache
from typing import TypeVar

import llama_cpp
from langchain_community.chat_models import ChatLlamaCpp
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from llama_cpp.llama_grammar import LlamaGrammar
from pydantic import BaseModel, ValidationError

from app.core.config import get_settings
from app.llm.model import strip_thinking

T = TypeVar("T", bound=BaseModel)
Prompt = str | list[BaseMessage]

logger = logging.getLogger(__name__)


@lru_cache(maxsize=32)
def _compile_grammar(schema: type[BaseModel], client: llama_cpp.Llama) -> LlamaGrammar | None:
    """GBNF for the schema, or None (warned once) when llama.cpp cannot use it."""
    try:
        grammar = LlamaGrammar.from_json_schema(
            json.dumps(schema.model_json_schema()), verbose=False
        )
        # from_string does not validate, so let llama.cpp parse it before generation
        sampler = llama_cpp.llama_sampler_init_grammar(
            client._model.vocab, grammar._grammar.encode("utf-8"), b"root"
        )
        if not sampler:
            raise ValueError("llama.cpp rejected the generated GBNF")
        llama_cpp.llama_sampler_free(sampler)
        return grammar
    except Exception as exc:
        logger.warning(
            "No grammar for %s (%s); using the tool-call path", schema.__name__, exc
        )
        return None


def _retry_note(finish_reason: str | None, error: Exception | None) -> str:
    """What to tell the model so a retry is not an identical request."""
    if finish_reason == "length":
        return "Your previous reply was cut off. Use far shorter values."
    if isinstance(error, ValidationError):
        detail = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'json'}: {e['msg']}" for e in error.errors()[:3]
        )
    else:
        detail = str(error)
    return f"Your previous reply was invalid ({detail[:200]}). Correct it."


def _invoke_with_grammar(
    llm: ChatLlamaCpp,
    schema: type[T],
    prompt: Prompt,
    grammar: LlamaGrammar,
    attempts: int,
    cap: int,
) -> T:
    messages = [HumanMessage(content=prompt)] if isinstance(prompt, str) else list(prompt)
    hint = "Respond ONLY with a JSON object matching this schema: " + json.dumps(
        schema.model_json_schema()
    )
    note = ""
    for _ in range(attempts):
        request = [*messages, HumanMessage(content=f"{hint}{note}")]
        reply = llm.invoke(request, grammar=grammar, max_tokens=cap)
        try:
            return schema.model_validate_json(strip_thinking(reply)[0])
        except ValidationError as exc:  # truncated at the cap, or a rule GBNF cannot express
            last_error = exc
            note = "\n" + _retry_note(reply.response_metadata.get("finish_reason"), exc)
    raise RuntimeError(f"Structured output failed after {attempts} attempts: {last_error}")


def _append_instruction(prompt: Prompt, instruction: str) -> Prompt:
    if isinstance(prompt, str):
        return f"{prompt}\n\n{instruction}"
    last = prompt[-1]
    return [*prompt[:-1], last.model_copy(update={"content": f"{last.content}\n\n{instruction}"})]


def _extract_json_block(text: str) -> str:
    """Extract JSON object from raw model text (handles markdown code fences)."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)
    braced = re.search(r"\{.*\}", text, re.DOTALL)
    if braced:
        return braced.group(0)
    return text.strip()


def invoke_structured(
    llm: BaseChatModel,
    schema: type[T],
    prompt: Prompt,
    max_retries: int = 2,
    max_tokens: int | None = None,
    thinking: bool = False,
) -> T:
    """Structured output with a light retry/fallback.

    `thinking` is accepted for symmetry with invoke_text() but is always off here:
    a grammar constrains the reply from its first token, leaving no room to think.
    """
    if thinking:
        logger.warning("Structured output ignores thinking=True")
    settings = get_settings()
    cap = max_tokens or settings.llm_structured_max_tokens
    # A temperature the caller chose wins over the structured default
    if getattr(llm, "temperature", None) == settings.llm_temperature:
        llm = llm.model_copy(update={"temperature": settings.llm_structured_temperature})
    if isinstance(llm, ChatLlamaCpp):
        grammar = _compile_grammar(schema, llm.client)
        if grammar is not None:
            return _invoke_with_grammar(llm, schema, prompt, grammar, max_retries + 1, cap)

    # API backend, or a schema llama.cpp cannot express as GBNF
    structured_llm = llm.with_structured_output(schema, include_raw=True)
    last_error: Exception | None = None
    request = prompt

    for _ in range(max_retries):
        result = None
        try:
            result = structured_llm.invoke(request, max_tokens=cap)
            if result["parsing_error"] is not None:
                raise result["parsing_error"]
            return schema.model_validate(result["parsed"])
        except Exception as exc:
            last_error = exc
            raw = result["raw"] if result else None
            finish = raw.response_metadata.get("finish_reason") if raw else None
            request = _append_instruction(prompt, _retry_note(finish, exc))

    # Fallback: ask raw LLM for JSON and parse with Pydantic
    json_hint = _append_instruction(
        prompt,
        "Respond ONLY with a valid JSON object matching "
        f"fields: {list(schema.model_fields.keys())}.",
    )
    raw_text, _ = strip_thinking(llm.invoke(json_hint, max_tokens=cap))
    try:
        parsed = json.loads(_extract_json_block(raw_text))
        return schema.model_validate(parsed)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise RuntimeError(
            f"Structured output failed after {max_retries} retries and JSON fallback: {last_error}"
        ) from exc
