"""Graph builder rules: pure logic, no LLM, no DB, no model files."""

import unicodedata

from app.core.graph_schema import (
    EXTRACTION_RELATIONS,
    EXTRACTION_ROLES,
    NODE_TYPES,
    RELATION_TYPES,
    ROLE_NODE_TYPES,
    SYMMETRIC_RELATIONS,
)
from app.ingestion import graph_rules as rules
from app.llm import prompts

FAILED: list[str] = []


def check(label: str, ok: bool) -> None:
    print(f"{'PASS' if ok else 'FAIL'} {label}")
    if not ok:
        FAILED.append(label)


def test_vocabulary() -> None:
    check("every extraction role maps to a DB node type",
          set(ROLE_NODE_TYPES) == set(EXTRACTION_ROLES)
          and set(ROLE_NODE_TYPES.values()) <= set(NODE_TYPES))
    check("the relation prompt lists exactly the extraction labels",
          all(f"- {r}: " in prompts.GRAPH_RELATION_TASK for r in EXTRACTION_RELATIONS)
          and "- is_a: " not in prompts.GRAPH_RELATION_TASK
          and "- part_of: " not in prompts.GRAPH_RELATION_TASK)
    check("every stored relation has a claim sentence",
          set(prompts.GRAPH_CLAIMS) == set(RELATION_TYPES))


def test_text() -> None:
    noisy = "## H\n\n- a b\n\n\n\nhttps://x.test/y\n\n9\n\n[Mô tả sơ đồ từ ảnh p.png]:\n---"
    check("URLs, page numbers and OCR headers are removed",
          rules.clean_text(noisy) == "## H\n\n- a b")
    check("grounding ignores case, spacing, bold and Unicode form",
          rules.contains("Xử lý **Dữliệu** lớn",
                         unicodedata.normalize("NFD", "dữ liệu LỚN")))
    check("a name that is absent is not grounded", not rules.contains("Ngăn xếp", "hàng đợi"))
    check("splitting needs two lines",
          rules.split_lines("one line only\n\n") is None
          and rules.split_lines("a\nb\nc\nd") == ("a\nb", "c\nd"))
    check("windows fill up to the limit; an oversized segment stands alone",
          rules.plan_windows([400, 400, 200, 1500, 10], 900) == [[0, 1], [2], [3], [4]]
          and rules.plan_windows([], 900) == [])


def test_acronyms() -> None:
    long = "Synthetic Minority over-sampling Technique"
    found = {
        f"data using SMOTE({long})": (long, "SMOTE"),
        f"the {long} (SMOTE) makes data": (long, "SMOTE"),
        "the Transmission Control Protocol (TCP)": ("Transmission Control Protocol", "TCP"),
        "DNS (Domain Name System) maps names": ("Domain Name System", "DNS"),
        "◆DFS(Depth First Search)": ("Depth First Search", "DFS"),
    }
    for text, pair in found.items():
        check(f"acronym found: {text[:40]}", rules.find_acronyms(text) == [pair])
    for text in (
        "f(x) is a function", "O(n log n) time", "Oversampling (SMOTE)",
        "Tạo dữ liệu tổng hợp (synthetic data)", "TCP (see the next chapter)",
        "Precision (P)",
    ):
        check(f"not an acronym: {text}", rules.find_acronyms(text) == [])
    check("a short form with two expansions maps to neither",
          rules.alias_map([("Depth First Search", "DFS"), ("Distributed File System", "DFS"),
                           ("Domain Name System", "DNS")]) == {"dns": "Domain Name System"})


def test_terms() -> None:
    text = ("– Undersampling ◆Mất thông tin đáng giá ◆Dẫn đến underfitting\n"
            "- Tạo dữ liệu (synthetic data) bằng SMOTE(Synthetic Minority over-sampling "
            "Technique) nhưng có thể không giữ được phân bố ban đầu")
    tagged = rules.tag_terms(
        [("Undersampling", "method"), ("overfitting", "outcome"),
         ("Mất thông tin đáng giá", "outcome"), ("underfitting", "outcome"),
         ("SMOTE(Synthetic Minority over-sampling Technique)", "method"),
         ("Tạo dữ liệu (synthetic data)", "method"),
         ("có thể không giữ được phân bố ban đầu", "concept"),
         ("UNDERSAMPLING", "concept")],
        text,
    )
    accepted = [t["name"] for t in tagged.accepted]
    check("grounded names are kept once, ungrounded ones are excluded",
          accepted.count("Undersampling") == 1 and tagged.ungrounded == ["overfitting"])
    check("a long outcome and a sentence are flagged, a short outcome is not",
          [t["name"] for t in tagged.flagged]
          == ["Mất thông tin đáng giá", "có thể không giữ được phân bố ban đầu"]
          and "underfitting" in accepted)
    check("'SHORT(long form)' becomes the long form with an alias",
          "Synthetic Minority over-sampling Technique" in accepted
          and ("Synthetic Minority over-sampling Technique", "SMOTE") in tagged.acronyms)
    check("'A (B)' splits into two names offered to the merge judge",
          {"Tạo dữ liệu", "synthetic data"} <= set(accepted)
          and tagged.pairs == [("Tạo dữ liệu", "synthetic data")])


def test_refinements() -> None:
    flagged = [
        {"name": "Mất thông tin đáng giá", "role": "outcome"},
        {"name": "có thể không giữ được phân bố ban đầu", "role": "concept"},
        {"name": "Gây ra lỗi tràn bộ đệm", "role": "outcome"},
    ]
    accepted, rejected, unrefined = rules.check_refinements(flagged, [
        ("Mất thông tin đáng giá", "Mất  thông tin"),
        ("Mất thông tin đáng giá", "information loss"),
        ("Mất thông tin đáng giá", "Mất thông tin đáng giá"),
        ("có thể không giữ được phân bố ban đầu", "phân bố ban đầu"),
        ("không có trong danh sách", "danh sách"),
    ])
    check("only a term grounded inside its own phrase is accepted, keeping the role",
          [(t["name"], t["role"], t["from"]) for t in accepted]
          == [("Mất thông tin", "outcome", "Mất thông tin đáng giá")])
    check("inventions, unchanged clauses, lost negations and unknown phrases are rejected",
          [r["why"] for r in rejected] == [
              "not inside the phrase", "still a clause", "negating word lost", "unknown phrase"])
    check("a phrase without an accepted term stays excluded",
          unrefined == ["có thể không giữ được phân bố ban đầu", "Gây ra lỗi tràn bộ đệm"])
    check("a term that keeps the negation is accepted", rules.check_refinements(
        flagged[1:2], [(flagged[1]["name"], "không giữ được phân bố")])[1] == [])


def test_heads_and_support() -> None:
    inline = "## Resampling\n\n– Undersampling ◆Xóa bỏ dữ liệu ◆Dẫn đến underfitting"
    nested = ("## Resampling\n\n- Oversampling:\n\n- Làm tăng dữ liệu\n\n   - ◆Nhân mẫu\n\n"
              "      - Đơn giản\n\n      - Mô hình có thể bị overfitting")
    check("a list item with a colon or sub-items is a head",
          rules.list_head(inline) == "Undersampling" and rules.list_head(nested) == "Oversampling"
          and rules.list_head("– Undersampling\n\n◆Tomek links") == "Undersampling")
    check("the first of flat siblings is not a head",
          rules.list_head("- Stack\n- Queue\n- Tree") is None
          and rules.list_head("plain prose line") is None)
    check("the breadcrumb is the last heading and the first dash bullet",
          rules.breadcrumb("**Phương pháp** > Resampling", inline)
          == "[## Resampling > – Undersampling]")

    def support(form: str, text: str, span: str, line: str) -> str | None:
        return rules.endpoint_support([form], text, span, line, "Phương pháp > Resampling")

    bullet = "      - Đơn giản"
    check("endpoint in the quote or on its line",
          support("underfitting", inline, "Dẫn đến underfitting", inline.split("\n")[-1])
          == "quote"
          and support("Undersampling", inline, "Dẫn đến underfitting", inline.split("\n")[-1])
          == "line")
    check("endpoint on a less indented parent line",
          support("Nhân mẫu", nested, "Đơn giản", bullet) == "ancestor")
    check("endpoint from the list head or the section path",
          support("Oversampling", nested, "Đơn giản", bullet) == "heading"
          and support("Resampling", nested, "Đơn giản", bullet) == "heading")
    check("a sibling further down does not support an endpoint",
          support("overfitting", nested, "Đơn giản", bullet) is None)


def test_edges() -> None:
    check("top-down labels swap back, others stay",
          rules.orient("Resampling", "has_subtype", "Undersampling")
          == ("Undersampling", "is_a", "Resampling")
          and rules.orient("cell", "has_part", "nucleus") == ("nucleus", "part_of", "cell")
          and rules.orient("a", "uses", "b") == ("a", "uses", "b"))
    check("self-loops and non-property targets of has_property are refused",
          rules.edge_problem("TCP", "uses", "tcp", None) == "self-loop"
          and rules.edge_problem("A", "has_property", "B", "method") is not None
          and rules.edge_problem("A", "has_property", "B", None) is not None
          and rules.edge_problem("A", "has_property", "B", "property") is None)

    wrong = []
    for relation in RELATION_TYPES:
        for verdict in ("SUPPORTED", "REVERSED", "WRONG_RELATION", "UNSUPPORTED", None):
            expected = relation not in SYMMETRIC_RELATIONS and (
                verdict in ("REVERSED", "UNSUPPORTED")
                or (verdict == "WRONG_RELATION" and relation in ("is_a", "part_of"))
            )
            if rules.should_flip(relation, verdict) != expected:
                wrong.append((relation, verdict))
    check(f"flip matrix over {len(RELATION_TYPES)} relations (wrong: {wrong})", not wrong)

    settle = rules.settle
    check("supported: exact or fuzzy by the anchor",
          settle("uses", "exact", True, "SUPPORTED", None) == (False, "supported")
          and settle("uses", "fuzzy", True, "SUPPORTED", None) == (False, "supported_fuzzy"))
    check("a flip is stored only when the flipped claim is SUPPORTED",
          settle("is_a", "exact", True, "WRONG_RELATION", "SUPPORTED") == (True, "supported_flip")
          and all(settle("uses", "exact", True, "REVERSED", v) is None
                  for v in ("REVERSED", "UNSUPPORTED", "WRONG_RELATION", None)))
    check("a relation that may not flip stays rejected",
          settle("uses", "exact", True, "WRONG_RELATION", "SUPPORTED") is None
          and settle("related_to", "exact", True, "UNSUPPORTED", "SUPPORTED") is None)
    check("without a judge edges are unjudged; a failed judge call rejects",
          settle("uses", "exact", False, None, None) == (False, "unjudged")
          and settle("uses", "exact", True, None, None) is None)
    check("confidence order",
          list(rules.CONFIDENCE.values()) == [0.9, 0.7, 0.6, 0.4])


def test_entity_resolution() -> None:
    names = ["Không mất thông tin", "mất thông tin", "SMOTE",
             "Synthetic Minority Over-sampling Technique", "Dữliệu", "Dữ liệu"]
    flat = [[0.9] * len(names) for _ in names]
    pairs = rules.merge_candidates(names, flat, range(len(names)), top_k=8)
    check("opposite negations are never offered", (0, 1) not in pairs and pairs)
    check("equal spelling without spaces, then acronym expansions, come first",
          pairs[:2] == [(4, 5), (2, 3)])
    check("existing-only pairs are not offered",
          all(0 in pair for pair in rules.merge_candidates(names[1:4], flat, [0], top_k=8)))
    check("top_k bounds the neighbours",
          len(rules.merge_candidates(["a1", "b1", "c1", "d1"], flat, [0], top_k=1)) == 1)

    check("SAME pairs chain", rules.cluster(3, [(0, 1), (1, 2)], []) == [0, 0, 0])
    check("a chain never joins a pair judged apart",
          rules.cluster(3, [(0, 1), (1, 2)], [(0, 2)]) == [0, 0, 2])


def main() -> None:
    for test in (test_vocabulary, test_text, test_acronyms, test_terms, test_refinements,
                 test_heads_and_support, test_edges, test_entity_resolution):
        test()
    if FAILED:
        raise SystemExit(f"{len(FAILED)} check(s) failed: {FAILED}")
    print("Graph rule checks PASSED.")


if __name__ == "__main__":
    main()
