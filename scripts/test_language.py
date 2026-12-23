"""Verify the zero-LLM question language detector (pure CPU)."""

import unicodedata

from app.llm.prompts import (
    detect_language,
    insufficient_context_reply,
    language_directive,
    ocr_language_directive,
)

CASES = {
    "vi": [
        "Cây B+ là gì?",
        "Độ phức tạp của Binary Search?",
        "so sanh TCP va UDP",
        "quick sort la gi",
        "giai thich deadlock",
        "Dijkstra co xu ly duoc trong so am khong?",
        "Giải thích SMOTE",
        unicodedata.normalize("NFD", "Ngăn xếp hoạt động thế nào?"),
        "二叉树 là gì?",
    ],
    "en": [
        "What is a B+ Tree index in databases?",
        "Compare Dijkstra and Bellman-Ford",
        "How do I use vi editor?",
        "Explain the algorithm by Nguyễn",
        "What does 栈 mean?",
        "binary search tree",
    ],
    "zh": ["什么是二叉树?", "请解释 Dijkstra 算法的时间复杂度"],
    "other": [
        "二分探索とは何ですか",
        "Qu'est-ce qu'une pile à données ?",
        "Qu'est-ce qu'une fenêtre ?",
    ],
}


def main() -> None:
    failures = [
        (question, expected, detect_language(question))
        for expected, questions in CASES.items()
        for question in questions
        if detect_language(question) != expected
    ]
    total = sum(map(len, CASES.values()))
    for question, expected, got in failures:
        print(f"  FAIL {question!r}: expected {expected}, got {got}")
    print(f"{total - len(failures)}/{total} language cases correct")
    assert not failures

    assert "tiếng Việt" in language_directive("Cây B+ là gì?")
    assert "English" in language_directive("What is a heap?")
    assert insufficient_context_reply("heap la gi").startswith("Không")

    english = ["", "   ", "→ ∑ ≤ ≥ 1 2 3", "O(n log n)  x = a + b", "α β γ", "二叉树",
               "Client sends SYN packet to the server and waits đ"]
    for text in english:
        assert "English" in ocr_language_directive(text), repr(text)
    vietnamese = [
        "Cây nhị phân tìm kiếm: chèn một nút mới",
        # Real PaddleOCR output, with letters missing
        "Cây nh phân tìm kim\nNút trái nh hơn nút gc\nNút phi ln hơn nút gc",
    ]
    for text in vietnamese:
        assert "tiếng Việt" in ocr_language_directive(text), repr(text)
    assert "English" in ocr_language_directive("Algorithme de tri à bulles, complexité élevée")
    print(f"OCR directive: {len(english) + 1} English fallbacks, {len(vietnamese)} Vietnamese cases correct")
    print("Language helper verification PASSED.")


if __name__ == "__main__":
    main()
