import json
import re
from typing import TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ValidationError

from app.core.config import get_settings

T = TypeVar("T", bound=BaseModel)
Prompt = str | list[BaseMessage]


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
) -> T:
    """Invoke local LLM with structured output and lightweight retry/fallback."""
    cap = max_tokens or get_settings().llm_structured_max_tokens
    structured_llm = llm.with_structured_output(schema)
    last_error: Exception | None = None

    for _ in range(max_retries):
        try:
            result = structured_llm.invoke(prompt, max_tokens=cap)
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except Exception as exc:
            last_error = exc

    # Fallback: ask raw LLM for JSON and parse with Pydantic
    json_hint = _append_instruction(
        prompt,
        "Respond ONLY with a valid JSON object matching "
        f"fields: {list(schema.model_fields.keys())}.",
    )
    raw_response = llm.invoke(json_hint, max_tokens=cap)
    raw_text = (
        raw_response.content
        if isinstance(raw_response.content, str)
        else str(raw_response.content)
    )
    try:
        parsed = json.loads(_extract_json_block(raw_text))
        return schema.model_validate(parsed)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise RuntimeError(
            f"Structured output failed after {max_retries} retries and JSON fallback: {last_error}"
        ) from exc
