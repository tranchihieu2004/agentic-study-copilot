import json
import re
from typing import TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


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
    prompt: str,
    max_retries: int = 2,
) -> T:
    """Invoke local LLM with structured output and lightweight retry/fallback."""
    structured_llm = llm.with_structured_output(schema)
    last_error: Exception | None = None

    for _ in range(max_retries):
        try:
            result = structured_llm.invoke(prompt)
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except Exception as exc:
            last_error = exc

    # Fallback: ask raw LLM for JSON and parse with Pydantic
    json_hint = (
        f"{prompt}\n\nRespond ONLY with a valid JSON object matching "
        f"fields: {list(schema.model_fields.keys())}."
    )
    raw_response = llm.invoke(json_hint)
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
