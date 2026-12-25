"""Spike: Qwen3 structured output (thinking off) and plain answers (thinking off vs on).

Default run is offline (vocab-only load, no inference). `--run-model` runs real Qwen3.
"""

import argparse
import time

import llama_cpp
from langchain_core.messages import HumanMessage

from app.core.config import get_settings
from app.llm import model as llm_model
from app.llm.structured_output import invoke_structured
from scripts.spike_grammar import cases

QUESTION = "Explain in two sentences why a B+ Tree suits database indexes."


def offline_check() -> bool:
    client = llama_cpp.Llama(
        model_path=get_settings().llm_model_path, vocab_only=True, verbose=False
    )
    if "enable_thinking" not in llm_model._chat_template(client):
        print("FAIL this GGUF has no thinking switch; set LLM_MODEL_PATH to the Qwen3 file")
        return False
    llm_model._install_thinking_switch(client)
    prompts: list[str] = []

    def fake_completion(**params):
        prompts.append(client.detokenize(params["prompt"], special=True).decode("utf-8"))
        choice = {"text": "", "finish_reason": "stop", "logprobs": None}
        return {"id": "x", "created": 0, "model": "x", "choices": [choice], "usage": {}}

    client.create_completion = fake_completion
    for thinking in (False, True):
        with llm_model._thinking_mode(thinking):
            client.create_chat_completion(messages=[{"role": "user", "content": "Hi"}])
    off, on = prompts
    ok = off.endswith("<think>\n\n</think>\n\n") and on.endswith("assistant\n")
    print(f"{'PASS' if ok else 'FAIL'} thinking off prefills an empty block, on leaves it open")
    return ok


def benchmark(limit: int | None) -> None:
    # Non-streaming so llama.cpp reports token usage; the weights stay shared
    llm = llm_model.get_llm().model_copy(update={"streaming": False})
    real_call = llm.client.create_chat_completion
    calls: list[dict] = []

    def counted(*args, **kwargs):
        llm.client.reset()  # no prompt-cache reuse between measurements
        response = real_call(*args, **kwargs)
        calls.append(response.get("usage", {}))
        return response

    llm.client.create_chat_completion = counted

    def stats(seconds: float) -> str:
        prompt = sum(c.get("prompt_tokens", 0) for c in calls)
        output = sum(c.get("completion_tokens", 0) for c in calls)
        return (
            f"prompt_tok={prompt} output_tok={output} seconds={seconds:.1f} "
            f"tok/s={output / seconds:.2f}"
        )

    selected = cases()[:limit]
    valid = first_try = 0
    start = time.perf_counter()
    for schema, messages in selected:
        before = len(calls)
        try:
            invoke_structured(llm, schema, messages)
            valid += 1
            first_try += len(calls) - before == 1
        except RuntimeError as exc:
            print(f"  {schema.__name__} failed: {str(exc)[:100]}")
    print(
        f"structured valid={valid}/{len(selected)} first_try={first_try} "
        f"retries={len(calls) - len(selected)} {stats(time.perf_counter() - start)}"
    )

    for thinking in (False, True):
        calls.clear()
        start = time.perf_counter()
        answer, reasoning = llm_model.invoke_text(
            [HumanMessage(content=QUESTION)], thinking=thinking, llm=llm
        )
        leaked = "<think>" in answer or "</think>" in answer
        print(
            f"thinking={thinking!s:5} answered={bool(answer)} tags_leaked={leaked} "
            f"reasoning_chars={len(reasoning or '')} {stats(time.perf_counter() - start)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-model", action="store_true", help="Run real Qwen3 (slow)")
    parser.add_argument("--limit", type=int, default=None, help="First N structured cases")
    args = parser.parse_args()
    print(f"model={get_settings().llm_model_path}")
    if args.run_model:
        benchmark(args.limit)
    elif not offline_check():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
