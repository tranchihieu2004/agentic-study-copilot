"""Spike: GBNF grammar from Pydantic schemas for Router / Grader structured output.

Default run is offline (vocab-only load, no inference). `--run-model` benchmarks real Qwen:
  plain   raw completion, no constraint
  grammar raw completion with an explicit GBNF grammar
  current invoke_structured() (forced tool call, which llama-cpp-python already constrains)
"""

import argparse
import json
import time
from typing import Literal

import llama_cpp
from langchain_community.chat_models import ChatLlamaCpp
from langchain_core.messages import HumanMessage, SystemMessage
from llama_cpp import llama_chat_format
from llama_cpp.llama_grammar import LlamaGrammar
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.llm.model import get_llm
from app.llm.prompts import ROUTER_PROMPT
from app.llm.structured_output import invoke_structured

MAX_RETRIES = 2


class RouterOutput(BaseModel):
    route: Literal["vector", "graph", "hybrid"]
    reason: str = Field(max_length=120)


class BatchGradeOutput(BaseModel):
    relevant_ids: list[int] = Field(max_length=8, description="Numbers of relevant passages")
    reason: str = Field(max_length=120)


def build_grammar(schema: type[BaseModel]) -> LlamaGrammar:
    # Raises on an unsupported schema; response_format would silently fall back to any JSON
    return LlamaGrammar.from_json_schema(json.dumps(schema.model_json_schema()), verbose=False)


def _grade_prompt(question: str, passages: list[str]) -> list:
    numbered = "\n".join(f"{i}. {p}" for i, p in enumerate(passages, start=1))
    return [
        SystemMessage(content="Pick the passages that help answer the question."),
        HumanMessage(content=f"Question: {question}\nPassages:\n{numbered}"),
    ]


def cases() -> list[tuple[type[BaseModel], list]]:
    router = [
        (RouterOutput, ROUTER_PROMPT.format_messages(query=query))
        for query in (
            "What is a B+ Tree index?",
            "Khái niệm nào là tiên quyết để học Geometric SMOTE?",
            "Compare undersampling and oversampling and how they relate to SMOTE.",
        )
    ]
    grader = [
        (BatchGradeOutput, _grade_prompt(question, passages))
        for question, passages in (
            (
                "What is undersampling?",
                [
                    "Undersampling removes majority-class samples to balance the data.",
                    "A deadlock occurs when processes wait on each other forever.",
                    "Random undersampling may discard useful information.",
                ],
            ),
            ("Deadlock là gì?", ["SMOTE tạo mẫu tổng hợp.", "B+ Tree là một cấu trúc chỉ mục."]),
        )
    ]
    return [case for pair in zip(router, grader) for case in pair] + router[len(grader):]


def offline_checks() -> bool:
    results: list[bool] = []

    def check(label: str, ok: bool) -> None:
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'} {label}")

    model = llama_cpp.Llama(
        model_path=get_settings().llm_model_path, vocab_only=True, verbose=False
    )
    vocab = model._model.vocab
    for schema in (RouterOutput, BatchGradeOutput):
        grammar = build_grammar(schema)
        sampler = llama_cpp.llama_sampler_init_grammar(
            vocab, grammar._grammar.encode("utf-8"), b"root"
        )
        check(f"{schema.__name__}: GBNF generated and parsed by llama.cpp", bool(sampler))
        if sampler:
            llama_cpp.llama_sampler_free(sampler)

    seen: dict = {}

    class FakeClient:
        verbose = False

        def tokenize(self, *_, **__):
            return [0]


        def create_chat_completion(self, messages, **params):
            seen.update(params)
            message = {"role": "assistant", "content": "{}"}
            if params.get("stream"):
                return iter([{"choices": [{"delta": message}]}])
            return {"choices": [{"message": message}]}

        def create_completion(self, **params):
            seen.update(params)
            return {
                "id": "x",
                "created": 0,
                "model": "x",
                "choices": [{"text": "{}", "finish_reason": "stop", "logprobs": None}],
                "usage": {},
            }

    client = FakeClient()
    base = ChatLlamaCpp.model_construct(model_path="x", client=client, temperature=0.7)
    view = base.model_copy(update={"temperature": 0.1})
    grammar = build_grammar(RouterOutput)
    for streaming in (True, False):
        seen.clear()
        view.model_copy(update={"streaming": streaming}).invoke(
            "q", grammar=grammar, max_tokens=64
        )
        check(
            f"streaming={streaming}: grammar, temperature, max_tokens forwarded",
            view.client is client
            and seen.get("grammar") is grammar
            and seen.get("temperature") == 0.1
            and seen.get("max_tokens") == 64,
        )
    seen.clear()
    view.invoke("q")
    check("grammar does not stick to the next call", "grammar" not in seen)

    handler = llama_chat_format.chat_formatter_to_chat_completion_handler(
        lambda **_: llama_chat_format.ChatFormatterResponse(prompt="p")
    )
    handler(
        llama=client,
        messages=[],
        response_format={"type": "json_object", "schema": RouterOutput.model_json_schema()},
    )
    check(
        "response_format schema becomes a grammar in the chat handler",
        '\\"route\\"' in getattr(seen.get("grammar"), "_grammar", ""),
    )
    return all(results)


def benchmark(limit: int | None) -> None:
    # Non-streaming so llama.cpp reports token usage; the weights stay shared
    llm = get_llm(temperature=0.1).model_copy(update={"streaming": False})
    real_call = llm.client.create_chat_completion
    calls: list[dict] = []

    def counted(*args, **kwargs):
        llm.client.reset()  # no prompt-cache reuse, so every arm pays the same prompt cost
        response = real_call(*args, **kwargs)
        calls.append(response.get("usage", {}))
        return response

    llm.client.create_chat_completion = counted
    cap = get_settings().llm_structured_max_tokens
    selected = cases()[:limit]

    for mode in ("plain", "grammar", "current"):
        calls.clear()
        valid = first_try = 0
        start = time.perf_counter()
        for schema, messages in selected:
            before = len(calls)
            try:
                if mode == "current":
                    invoke_structured(llm, schema, messages)
                else:
                    hint = HumanMessage(
                        content="Respond ONLY with a JSON object matching this schema: "
                        + json.dumps(schema.model_json_schema())
                    )
                    extra = {"grammar": build_grammar(schema)} if mode == "grammar" else {}
                    for attempt in range(MAX_RETRIES + 1):
                        reply = llm.invoke([*messages, hint], max_tokens=cap, **extra)
                        try:
                            schema.model_validate_json(reply.content.strip())
                            break
                        except ValueError:
                            if attempt == MAX_RETRIES:
                                raise
                valid += 1
                first_try += len(calls) - before == 1
            except (RuntimeError, ValueError) as exc:
                print(f"  {mode}: {schema.__name__} failed: {str(exc)[:100]}")
        print(
            f"{mode:8} valid={valid}/{len(selected)} first_try={first_try} "
            f"retries={len(calls) - len(selected)} "
            f"prompt_tok={sum(c.get('prompt_tokens', 0) for c in calls)} "
            f"output_tok={sum(c.get('completion_tokens', 0) for c in calls)} "
            f"seconds={time.perf_counter() - start:.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-model", action="store_true", help="Benchmark real Qwen (slow)")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N cases")
    args = parser.parse_args()
    if args.run_model:
        benchmark(args.limit)
    elif not offline_checks():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
