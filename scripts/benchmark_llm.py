"""Benchmark tokens/s and RAM usage of local Qwen2.5-7B-Instruct GGUF via llama.cpp."""

import os
import time
from pathlib import Path

import psutil
from llama_cpp import Llama

from app.core.config import get_settings


def _get_process_ram_mb() -> float:
    """Return current Python process RSS memory in MB."""
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def run_benchmark() -> None:
    settings = get_settings()
    model_path = Path(settings.llm_model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"GGUF model not found at: {model_path.resolve()}")

    ram_before = _get_process_ram_mb()
    load_start = time.perf_counter()
    llm = Llama(
        model_path=str(model_path),
        n_ctx=settings.llm_num_ctx,
        n_threads=settings.llm_n_threads,
        verbose=False,
    )
    load_elapsed = time.perf_counter() - load_start
    ram_loaded = _get_process_ram_mb()

    prompt = "Explain binary search time complexity in 3 short sentences."
    gen_start = time.perf_counter()
    output = llm.create_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=settings.llm_temperature,
        max_tokens=128,
    )
    gen_elapsed = time.perf_counter() - gen_start

    usage = output.get("usage", {})
    completion_tokens = usage.get("completion_tokens", 0)
    tokens_per_sec = completion_tokens / gen_elapsed if gen_elapsed > 0 else 0.0
    ram_after = _get_process_ram_mb()

    print("=== llama.cpp Qwen2.5-7B-Instruct Benchmark ===")
    print(f"Model path:       {model_path}")
    print(f"Context (n_ctx):  {settings.llm_num_ctx} | Threads: {settings.llm_n_threads}")
    print(f"Load time:        {load_elapsed:.2f} s")
    print(f"Tokens generated: {completion_tokens}")
    print(f"Gen time:         {gen_elapsed:.2f} s")
    print(f"Speed:            {tokens_per_sec:.2f} tokens/s")
    print(f"Process RAM:      {ram_before:.1f} MB -> {ram_loaded:.1f} MB (loaded) -> {ram_after:.1f} MB")


if __name__ == "__main__":
    run_benchmark()
