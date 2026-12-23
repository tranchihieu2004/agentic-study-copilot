"""Verify one model load, per-call temperature forwarding, and exact prompt token counts."""

import llama_cpp
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from app.core.config import get_settings
from app.llm.model import count_chat_prompt_tokens, count_tokens, get_llm, truncate_to_tokens
from app.llm.structured_output import invoke_structured

_load_count = 0
_original_init = llama_cpp.Llama.__init__


def _counting_init(self, *args, **kwargs) -> None:
    global _load_count
    _load_count += 1
    _original_init(self, *args, **kwargs)


class _Probe(BaseModel):
    answer: str


def main() -> None:
    llama_cpp.Llama.__init__ = _counting_init

    base = get_llm()
    cold = get_llm(temperature=0.0)
    warm = get_llm(temperature=0.7)

    print(f"[1/3] Model loads: {_load_count}, shared client: {base.client is cold.client is warm.client}")
    assert _load_count == 1
    assert base.client is cold.client is warm.client
    assert get_llm(temperature=base.temperature) is base

    seen: list[float] = []
    caps: list[int] = []
    original_create = base.client.create_chat_completion

    def _spy(*args, **kwargs):
        caps.append(kwargs["max_tokens"])
        kwargs["max_tokens"] = 1  # keep the CPU run short
        seen.append(kwargs["temperature"])
        return original_create(*args, **kwargs)

    base.client.create_chat_completion = _spy

    base.invoke("Hi")
    cold.invoke("Hi")
    warm.invoke("Hi")
    base.invoke("Hi", temperature=0.33)
    try:
        cold.with_structured_output(_Probe).invoke("Hi")
    except Exception:
        pass  # a 1-token completion cannot be parsed; only the parameters matter here

    print(f"[2/3] Temperatures received by llama.cpp: {seen}")
    assert seen == [base.temperature, 0.0, 0.7, 0.33, 0.0]

    settings = get_settings()
    assert caps == [settings.llm_max_tokens] * 5, caps
    caps.clear()
    seen.clear()
    try:
        invoke_structured(cold, _Probe, "Hi")
    except RuntimeError:
        pass  # expected with 1-token completions; all three attempts are still observed
    print(f"      max_tokens: chat={settings.llm_max_tokens}, structured attempts={caps}, temps={seen}")
    assert caps == [settings.llm_structured_max_tokens] * 3 and seen == [0.0] * 3

    assert count_tokens(truncate_to_tokens("Binary search tree " * 50, 20)) <= 20

    messages = [
        SystemMessage(content="You are a Computer Science study assistant. Trả lời bằng tiếng Việt."),
        HumanMessage(content="Context:\n| A | B |\n```python\nx = 1\n```\n\nQuestion: Cây B+ là gì?"),
    ]
    response = original_create(
        messages=[
            {"role": "system", "content": messages[0].content},
            {"role": "user", "content": messages[1].content},
        ],
        max_tokens=1,
    )
    reported = response["usage"]["prompt_tokens"]
    predicted = count_chat_prompt_tokens(messages)
    print(f"[3/3] Prompt tokens: counted={predicted}, reported by llama.cpp={reported}")
    assert count_tokens("Binary search") > 0
    assert reported == predicted
    assert _load_count == 1
    print("LLM singleton verification PASSED.")


if __name__ == "__main__":
    main()
