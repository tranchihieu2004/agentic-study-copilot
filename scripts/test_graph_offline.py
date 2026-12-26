"""Offline checks for graph naming rules and evidence anchoring (no DB, no LLM)."""

import unicodedata

from app.core.graph_schema import (
    NODE_TYPES,
    RELATION_TYPES,
    SYMMETRIC_RELATIONS,
    VERIFICATION_VALUES,
    display_name,
    name_key,
    order_edge,
    ordered_name_pair,
    squashed_key,
)
from app.ingestion.evidence import Segment, anchor_evidence

FAILED: list[str] = []


def check(label: str, ok: bool) -> None:
    print(f"{'PASS' if ok else 'FAIL'} {label}")
    if not ok:
        FAILED.append(label)


def rejects(label: str, fn) -> None:
    try:
        fn()
    except ValueError:
        check(label, True)
    else:
        check(label, False)


def nfd(text: str) -> str:
    return unicodedata.normalize("NFD", text)


def test_names() -> None:
    name = "Dữ liệu không cân bằng"
    check("NFD and NFC spellings share one key", nfd(name) != name and name_key(nfd(name)) == name_key(name))
    check("key is lowercased, whitespace collapsed, diacritics kept",
          name_key("  Đệ\tQUY \n đuôi ") == "đệ quy đuôi")
    check("diacritics keep different words apart", name_key("bạn") != name_key("bàn"))
    check("paired bold and code marks are removed",
          display_name("**SMOTE**") == "SMOTE" and name_key("`malloc` (**C**)") == "malloc (c)")
    check("A*, C++, __init__ and 2**n**2 survive",
          [name_key(n) for n in ("A*", "C++", "__init__", "2**n**2")]
          == ["a*", "c++", "__init__", "2**n**2"])
    check("soft hyphens and zero-width characters are dropped",
          name_key("Under\u00adsamp\u200bling") == "undersampling")
    rejects("an empty name is rejected", lambda: name_key(" \u200b "))
    rejects("a name over 255 characters is rejected", lambda: name_key("a" * 256))

    broken, clean = "Vấn đềcần giải quyết", "Vấn đề cần giải quyết"
    check("broken PDF spacing keeps two name keys", name_key(broken) != name_key(clean))
    check("but one squashed key, to propose the pair to the judge",
          squashed_key(broken) == squashed_key(clean)
          and squashed_key("Dữliệu") == squashed_key(nfd("Dữ liệu")))
    check("squashed key keeps opposites apart",
          squashed_key("Undersampling") != squashed_key("Oversampling"))

    check("name pairs use code-point order (COLLATE \"C\"), not the locale's",
          ordered_name_pair("đệ quy", "Zeta") == ("zeta", "đệ quy"))
    check("name pairs do not depend on argument order",
          ordered_name_pair("BFS", "DFS") == ordered_name_pair("dfs", "bfs") == ("bfs", "dfs"))
    rejects("a pair of one name is rejected", lambda: ordered_name_pair("Stack", " stack "))


def test_vocabulary() -> None:
    check("symmetric relations are stored low id first",
          all(order_edge(r, 9, 2) == (2, 9) == order_edge(r, 2, 9) for r in SYMMETRIC_RELATIONS))
    check("directed relations keep their direction",
          order_edge("causes", 9, 2) == (9, 2) and order_edge("is_a", 2, 9) == (2, 9))
    check("vocabulary fits its columns and is lowercase",
          set(SYMMETRIC_RELATIONS) < set(RELATION_TYPES)
          and all(r == r.lower() and len(r) <= 50 for r in RELATION_TYPES + NODE_TYPES)
          and all(len(v) <= 16 for v in VERIFICATION_VALUES))


# Shaped like slides 6-8 of the OS101 deck: headings and bullets repeat across pages
SLIDES = [
    Segment("S1", 6, "Resampling",
            "## Resampling\n– Undersampling ◆Xóa bỏ ngẫu nhiên dữ liệu của lớp đa số "
            "◆Mất thông tin đáng giá ◆Dẫn đến underfitting"),
    Segment("S2", 7, "Resampling", "## Resampling\n– Undersampling\n◆Tomek links"),
    Segment("S3", 8, "Resampling", "## Resampling\n– Undersampling"),
    Segment("S4", 9, "Resampling",
            "- Oversampling:\n- Làm tăng dữ liệu của lớp thiểu số\n- ◆Nhân mẫu\n"
            "- Đơn giản\n- Không mất thông tin\n- Mô hình có thể bị overfitting"),
    Segment("S5", 3, None,
            "|**Degree**|**Share**|\n|---|---|\n|Mild|20-40% of the data set|\n"
            "|Moderate|1-20% of the data set|"),
]


def anchor(quote: str, tag: str = "S1", segments: list[Segment] = SLIDES):
    return anchor_evidence(quote, tag, segments)


def test_evidence() -> None:
    repeated = "Resampling – Undersampling"
    check("a repeated line is attributed to the claimed slide",
          [anchor(repeated, t).page_number for t in ("S1", "S2", "S3")] == [6, 7, 8])
    check("a repeated line under a wrong tag is ambiguous, not guessed",
          anchor(repeated, "S4") is None and anchor(repeated, "S99") is None)
    found = anchor("Mất thông tin đáng giá", "S3")
    check("a line unique to one slide survives a wrong tag",
          found is not None and (found.tag, found.page_number, found.match) == ("S1", 6, "exact"))

    for label, quote in (("empty", ""), ("blank", "  \n "), ("one word", "Undersampling"),
                         ("stop words", "of the"), ("symbols", "◆ – | ** --")):
        check(f"{label} quote is rejected", anchor(quote) is None and anchor(quote, "S4") is None)
    check("a short two-word bullet still counts",
          anchor("Đơn giản", "S4").span == "Đơn giản")

    found = anchor("xóa bỏ   NGẪU nhiên dữ liệu", "S1")
    check("case and spacing differences are exact, and the span is the source's",
          found.match == "exact" and found.span == "Xóa bỏ ngẫu nhiên dữ liệu")
    broken = [Segment("S1", 1, None, "# Vấn đềcần giải quyết với Dữliệu")]
    found = anchor("Dữ liệu không", "S1", broken)
    check("a quote the source does not contain is rejected", found is None)
    found = anchor("cần giải quyết với Dữ liệu", "S1", broken)
    check("repaired spacing still finds the broken source text",
          found.match == "exact" and found.span == "đềcần giải quyết với Dữliệu")

    source = nfd("Cây nhị phân tìm kiếm cân bằng.")
    found = anchor("nhị phân tìm kiếm", "S1", [Segment("S1", 1, None, source)])
    check("an NFC quote finds NFD source and returns the source bytes",
          found.span == nfd("nhị phân tìm kiếm") and found.span in source)

    found = anchor("Moderate | 1-20% of the data set", "S5")
    check("a table row matches without its bold and pipe marks",
          found.match == "exact" and found.span == "Moderate|1-20% of the data set")
    found = anchor("Mô hình có thể bị overfiting", "S4")
    check("a near copy is labelled fuzzy and returns the source wording",
          found.match == "fuzzy" and found.span == "Mô hình có thể bị overfitting")
    check("a changed number is not a fuzzy match",
          anchor("Moderate 1-30% of the data set", "S5") is None)
    check("an invented sentence is rejected",
          anchor("SMOTE tạo dữ liệu tổng hợp bằng nội suy", "S4") is None)
    found = anchor("ver sampling: Làm tăng dữ liệu", "S4")
    check("a match starting inside a word is widened to the whole word",
          found.span.startswith("Oversampling:"))

    context = [Segment("S1", 5, None, "Binary search halves the range.", context_only=True),
               Segment("S2", 6, None, "Dijkstra uses a priority queue.")]
    check("overlap context is never a source of evidence",
          anchor("halves the range", "S1", context) is None
          and anchor("priority queue", "S1", context).page_number == 6)
    negated = anchor("mất thông tin", "S4")
    check("a span that drops a negation still carries its whole line",
          negated.span == "mất thông tin" and negated.line == "- Không mất thông tin")
    every = [anchor(q, t) for q, t in ((repeated, "S2"), ("Mô hình có thể bị overfiting", "S4"))]
    check("every returned span is copied from its segment",
          all(a.span in next(s.text for s in SLIDES if s.tag == a.tag) for a in every))


def main() -> None:
    test_names()
    test_vocabulary()
    test_evidence()
    if FAILED:
        raise SystemExit(f"{len(FAILED)} check(s) FAILED")
    print("Graph offline verification PASSED.")


if __name__ == "__main__":
    main()
