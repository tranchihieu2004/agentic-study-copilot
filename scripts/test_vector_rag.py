"""End-to-end verification with the real Qwen2.5-7B: retrieval, budget, language, citations.

Run `python -m scripts.test_ingestion` first.
"""

import re
import time

from app.core.config import get_settings
from app.database.repositories.course_repo import CourseRepository
from app.database.session import get_db_session
from app.llm.model import count_chat_prompt_tokens, count_tokens, get_llm, truncate_to_tokens
from app.llm.prompts import detect_language, insufficient_context_reply
from app.retrieval.citations import source_label
from app.retrieval.context_builder import build_context
from app.nodes.graph import answer_with_vector_rag
from app.retrieval.rag_qa import build_messages, prompt_budget
from app.retrieval.vector_retriever import RetrievedChunk

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_BRACKET_RE = re.compile(r"\[[^\[\]\n]*(?:\.md|\.pdf|page|slide|file)[^\[\]\n]*\]")

# (language, question, pattern the answer must contain to be factually right)
ANSWERABLE = [
    ("vi", "Thuật toán Dijkstra có xử lý được trọng số âm không?", r"không"),
    ("vi", "Binary Search độ phức tạp bao nhiêu?", r"log"),
    ("vi", "binary search la gi", r"sắp xếp"),
    (
        "en",
        "What is the time complexity of Binary Search and can Dijkstra handle negative weights?",
        r"(?s)log.*(cannot|not|non-negative)",
    ),
]
UNANSWERABLE = [
    ("vi", "Giao thức TCP bắt tay ba bước hoạt động thế nào?"),
    ("en", "How does the TCP three-way handshake work?"),
]


def _check_oversized_prompt() -> None:
    """Real tokenizer, real template, content far larger than the budget."""
    query = "Ngăn xếp là gì?"
    text = "A stack is a last-in, first-out data structure; push and pop run in O(1). "
    hits = [
        RetrievedChunk(i, 1, "big.pdf", i, None, "text", text * 300, 1.0) for i in (1, 2, 3)
    ]
    blocks = build_context(
        hits,
        load_parent=lambda _hit: None,
        load_neighbors=lambda _hit: [],
        count_tokens=count_tokens,
        truncate=truncate_to_tokens,
        prompt_tokens=lambda b: count_chat_prompt_tokens(build_messages(query, b)),
        budget=prompt_budget(),
        chunk_cap=get_settings().rag_chunk_token_cap,
    )
    messages = build_messages(query, blocks)
    response = get_llm().client.create_chat_completion(
        messages=[
            {"role": "system", "content": messages[0].content},
            {"role": "user", "content": messages[1].content},
        ],
        max_tokens=1,
    )
    reported = response["usage"]["prompt_tokens"]
    settings = get_settings()
    print(
        f"Oversized input ({sum(count_tokens(h.content) for h in hits)} tokens): llama.cpp saw "
        f"{reported} prompt tokens; budget {prompt_budget()}, + {settings.llm_max_tokens} output "
        f"<= n_ctx {settings.llm_num_ctx}"
    )
    assert reported == count_chat_prompt_tokens(messages) <= prompt_budget()
    assert reported + settings.llm_max_tokens <= settings.llm_num_ctx


def _ask(lang: str, query: str, course_id: int):
    t0 = time.perf_counter()
    result = answer_with_vector_rag(query=query, course_id=course_id, top_k=4)
    prompt_size = count_chat_prompt_tokens(build_messages(query, result.sources))
    print(
        f"\n--- [{lang}] {query}\n    prompt={prompt_size} tok | answer={count_tokens(result.answer)} tok"
        f" | {time.perf_counter() - t0:.0f}s\n{result.answer}"
    )
    assert prompt_size <= prompt_budget()
    assert count_tokens(result.answer) < get_settings().llm_max_tokens, "answer was cut off"
    return result


def main() -> None:
    with get_db_session() as session:
        course = CourseRepository(session).get_by_code("CS101")
        if course is None:
            raise RuntimeError("Course CS101 not found. Run `python -m scripts.test_ingestion` first.")
        course_id = course.id

    _check_oversized_prompt()

    failures: list[str] = []

    def check(condition: bool, label: str) -> None:
        if not condition:
            failures.append(label)
            print(f"    FAIL: {label}")

    for lang, query, fact in ANSWERABLE:
        result = _ask(lang, query, course_id)
        labels = {source_label(s.file_name, s.page_number, s.section_path) for s in result.sources}
        cited = set(_BRACKET_RE.findall(result.answer))
        check(not _CJK_RE.search(result.answer), f"CJK characters: {query}")
        check(detect_language(result.answer) == lang, f"wrong language: {query}")
        check(bool(re.search(fact, result.answer)), f"expected fact missing: {query}")
        check(bool(cited) and cited <= labels, f"citations {cited or 'missing'}: {query}")

    for lang, query in UNANSWERABLE:
        result = _ask(lang, query, course_id)
        check(not _CJK_RE.search(result.answer), f"CJK characters: {query}")
        check(
            result.answer.strip(' "\'') == insufficient_context_reply(query),
            f"did not report insufficient context: {query}",
        )

    for lang, query in UNANSWERABLE:
        empty = answer_with_vector_rag(query=query, course_id=-1)
        check(
            empty.sources == [] and empty.answer == insufficient_context_reply(query),
            f"empty retrieval reply: {query}",
        )
    print("\nEmpty retrieval: fixed reply in the question's language, no LLM call")

    assert not failures, failures
    print("Vector RAG verification PASSED.")


if __name__ == "__main__":
    main()
