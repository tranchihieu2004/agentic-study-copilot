"""Graph builder rules: pure logic, no LLM, no DB, no model files."""

import unicodedata

from app.core.graph_schema import (
    EXTRACTION_RELATIONS,
    EXTRACTION_ROLES,
    NODE_TYPES,
    RELATION_TYPES,
    ROLE_NODE_TYPES,
    SYMMETRIC_RELATIONS,
    name_key,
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
        {"name": "Starvation is not a deadlock", "role": "outcome"},
        {"name": "Mô hình không bị overfitting nữa", "role": "concept"},
        {"name": "Gây ra lỗi tràn bộ đệm", "role": "outcome"},
    ]
    accepted, rejected, unrefined = rules.check_refinements(flagged, [
        ("Mất thông tin đáng giá", "Mất  thông tin"),
        ("Mất thông tin đáng giá", "information loss"),
        ("Mất thông tin đáng giá", "Mất thông tin đáng giá"),
        ("Starvation is not a deadlock", "starvation"),
        ("Starvation is not a deadlock", "deadlock"),
        ("Mô hình không bị overfitting nữa", "overfitting"),
        ("Mô hình không bị overfitting nữa", "không bị overfitting"),
        ("không có trong danh sách", "danh sách"),
    ])
    check("several terms per phrase are kept when grounded, with the phrase's role",
          [(t["name"], t["role"]) for t in accepted] == [
              ("Mất thông tin", "outcome"), ("starvation", "outcome"),
              ("không bị overfitting", "concept")])
    check("inventions, unchanged clauses, lost negations and unknown phrases are rejected",
          [r["why"] for r in rejected] == [
              "not inside the phrase", "still a clause", "negating word lost",
              "negating word lost", "unknown phrase"])
    check("a phrase without an accepted term stays excluded",
          unrefined == ["Gây ra lỗi tràn bộ đệm"])


def test_negation() -> None:
    check("negation is one flag across languages",
          rules.is_negated("Không trưng dụng") and rules.is_negated("No preemption")
          and rules.is_negated(unicodedata.normalize("NFD", "không mất"))
          and not rules.is_negated("Mutual exclusion") and not rules.is_negated("notation"))
    lost = [("không mất thông tin", "mất thông tin"), ("Không thể mất dữ liệu", "mất dữ liệu"),
            ("It is not a deadlock", "deadlock"),
            ("Mô hình không bị overfitting", "overfitting")]
    kept = [("Starvation is not a deadlock", "Starvation"), ("does not lose data", "not lose data"),
            ("không giữ được phân bố ban đầu", "phân bố ban đầu"), ("Mất thông tin", "thông tin")]
    check("a term directly governed by a negator may not drop it",
          all(rules.negation_lost(p, t) for p, t in lost))
    check("a negation elsewhere in the clause does not reject a term",
          not any(rules.negation_lost(p, t) for p, t in kept))


def test_structural_labels() -> None:
    labels = ["Hậu quả", "HẬU QUẢ:", unicodedata.normalize("NFD", "Nguyên nhân"), "**Khái niệm**",
              "3. Tổng quan", "II) Summary", "2.1 Ví dụ (tt)", "Introduction", "Examples"]
    concepts = ["Resampling", "Deadlock", "Hậu quả của deadlock", "hàm mục tiêu",
                "Root causes analysis", "Ngăn ngừa bế tắc", "Cách xử lý"]
    check("section labels are recognised as whole labels, numbered or continued",
          all(map(rules.is_structural_label, labels)))
    check("concept headings and longer phrases are not section labels",
          not any(map(rules.is_structural_label, concepts)))
    check("a '## Hậu quả' heading is not an endpoint, the concept above it is",
          rules.endpoint_names("Deadlock > Hậu quả", "## Hậu quả\n\n- chờ đợi") == ["Deadlock"])
    check("'## Resampling' and '## Deadlock' stay endpoints",
          rules.endpoint_names("Resampling", "## Resampling") == ["Resampling"]
          and rules.endpoint_names("Deadlock", "## Deadlock") == ["Deadlock"])
    check("a structural list head is not an endpoint either",
          rules.endpoint_names("Deadlock", "- Hậu quả:\n- lãng phí") == ["Deadlock"])
    terms = rules.tag_terms([("Hậu quả", "outcome"), ("lãng phí", "property")],
                            "## Hậu quả\n\n- lãng phí")
    check("a section label from the names pass is excluded and recorded",
          [t["name"] for t in terms.accepted] == ["lãng phí"] and terms.structural == ["Hậu quả"])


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
    check("a bare label owning indented children is a head",
          rules.list_head("## Ch\n\n- Hậu quả:\n   - lãng phí\n   - chờ đợi") == "Hậu quả"
          and rules.list_head("- Hậu quả:\n- lãng phí") == "Hậu quả")
    check("'Term: definition' siblings have no head",
          rules.list_head("- Stack: LIFO\n- Queue: FIFO") is None
          and rules.list_head("## H\n\n- Loại trừ (Mutual exclusion): một\n- Chờ: hai") is None)
    check("a definition that owns indented children is a head",
          rules.list_head("- Stack: LIFO\n   - push\n- Queue: FIFO") == "Stack")
    check("the breadcrumb names a list item only when it is a head",
          rules.breadcrumb("**Phương pháp** > Resampling", inline)
          == "[## Resampling > – Undersampling]"
          and rules.breadcrumb("Cấu trúc", "- Stack: LIFO\n- Queue: FIFO") == "[## Cấu trúc]")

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


def test_linked_pairs() -> None:
    forms = [["Loại trừ tương hỗ"], ["Mutual exclusion"], ["Không trưng dụng"], ["No preemption"],
             ["bế tắc"], ["deadlock"], ["Ngăn ngừa bế tắc"], ["Tránh bế tắc"],
             ["Deadlock prevention"]]
    text = ("- Loại trừ tương hỗ (Mutual exclusion): một\n"
            "- No preemption (Không trưng dụng): hai\n"
            "- Ngăn ngừa bế tắc: ba\n- Tránh bế tắc: bốn\n"
            "Trong tiếng Việt, deadlock thường được gọi là bế tắc.")
    check("'A (B)' and 'B (A)' link a pair; sharing a sentence does not",
          rules.linked_pairs([text], forms) == [(0, 1), (2, 3)])
    check("the longest name before the bracket is the linked one",
          rules.linked_pairs(["- Ngăn ngừa bế tắc (Deadlock prevention)"], forms) == [(6, 8)])
    check("a link needs a whole word, the whole bracket and equal negation",
          rules.linked_pairs(["a subprocess (P)"], [["process"], ["P"]]) == []
          and rules.linked_pairs(["bế tắc (see deadlock)"], forms) == []
          and rules.linked_pairs(["mất thông tin (không mất thông tin)"],
                                 [["mất thông tin"], ["không mất thông tin"]]) == [])
    check("any spelling of a name can carry the link",
          rules.linked_pairs(["– giảm mẫu (undersampling)"],
                             [["giảm mẫu"], ["Under-sampling", "Undersampling"]]) == [(0, 1)])
    banned = ("deadlock", "bế tắc", "starv", "banker", "semaphore", "mutex", "resource",
              "underfitting", "overfitting", "sampling", "smote")
    check("the refinement prompt uses no course vocabulary",
          not [w for w in banned if w in prompts.GRAPH_REFINE_TASK.lower()])


def test_entity_resolution() -> None:
    names = ["Không mất thông tin", "mất thông tin", "SMOTE",
             "Synthetic Minority Over-sampling Technique", "Dữliệu", "Dữ liệu"]
    flat = [[0.9] * len(names) for _ in names]
    pairs = rules.merge_candidates(names, flat, range(len(names)), top_k=8)
    check("opposite negations are never offered", (0, 1) not in pairs and pairs)
    two = [[1.0, 1.0], [1.0, 1.0]]
    check("negated names in two languages can be offered, a negated-positive pair never",
          rules.merge_candidates(["Không trưng dụng", "No preemption"], two, [0, 1], 8) == [(0, 1)]
          and rules.merge_candidates(["mất thông tin", "không mất thông tin"], two, [0, 1], 8) == [])
    check("equal spelling without spaces, then acronym expansions, come first",
          pairs[:2] == [(4, 5), (2, 3)])
    check("existing-only pairs are not offered",
          all(0 in pair for pair in rules.merge_candidates(names[1:4], flat, [0], top_k=8)))
    check("top_k bounds the neighbours",
          len(rules.merge_candidates(["a1", "b1", "c1", "d1"], flat, [0], top_k=1)) == 1)

    check("SAME pairs chain", rules.cluster(3, [(0, 1), (1, 2)], []) == [0, 0, 0])
    check("a chain never joins a pair judged apart",
          rules.cluster(3, [(0, 1), (1, 2)], [(0, 2)]) == [0, 0, 2])


def test_term_filter() -> None:
    kind = rules.classify_term
    short = ["A*", "C", "C#", "C++", "lá", "if", "in", "do", "IO", "ô", "pH"]
    check("short names are never dropped for their length", all(kind(n) == "term" for n in short))
    terms = ["int[][]", "O(n)", "O(n log n)", "f(x)", "Node.js", "ASP.NET", "IEEE 802.11",
             "Đệ quy", "tìm kiếm theo chiều rộng", "mô tả đồ thị", "method"]
    check("terms that look technical stay", all(kind(n) == "term" for n in terms))
    code = ["tf.matmul", "a.length", ".class", "train_data", "MAX_VERTICES", "a[i] = 0",
            "d1 = new Diem()", "batch_size=32", "++", "&&"]
    check("identifiers, statements and operators are code", all(kind(n) == "code" for n in code))
    noise = ["model", "Tham số", "x", "x1", "wj", "w, b", "10", "4,", "2 lớp", "12/05/2024",
             "www.example.test", "a@example.test", "v.v."]
    check("variables, counts, filler and addresses are noise",
          all(kind(n) == "noise" for n in noise))

    text = "Giải thuật A* viết bằng C gọi model.fit với x1, model, Kế thừa: rồi dừng"
    tagged = rules.tag_terms(
        [(n, "concept") for n in ("A*", "C", "model.fit", "x1", "model", "Kế thừa:")], text)
    check("code and noise leave the entities but stay on record",
          [t["name"] for t in tagged.accepted] == ["A*", "C", "Kế thừa"]
          and tagged.code == ["model.fit"] and tagged.noise == ["x1", "model"])
    check("a code heading is not an endpoint",
          rules.endpoint_names("Đồ thị > model.fit", "nội dung") == ["Đồ thị"])
    accepted, rejected, _ = rules.check_refinements(
        [{"name": "gọi model.fit để huấn luyện mạng nơron nhiều tầng", "role": "method"}],
        [("gọi model.fit để huấn luyện mạng nơron nhiều tầng", "model.fit")])
    check("a refined code name is rejected", not accepted and rejected[0]["why"] == "code")
    check("leftover picture markup is noise",
          rules.classify_term("99<br>80 <!-- End of picture text -->") == "noise")


def test_person_names() -> None:
    pages = {(1, 1): "**Lê Thị Mẫu** _le.mau@example.test_ CAN THO", (1, 2): "Đỗ Văn Thử\nx@example.test",
             (1, 3): "- mục tiêu\ny@example.test", (1, 4): "TS. Phan Văn Giả z@example.test"}
    people = rules.person_keys(pages.values())
    check("names before an e-mail, above it, or after a title are found",
          all(rules.is_person(n, people)
              for n in ("Lê Thị Mẫu", "Đỗ Văn Thử", "Phan Văn Giả", "TS. Phan Văn Giả")))
    check("terms are not people",
          not any(rules.is_person(n, people)
                  for n in ("mục tiêu", "GSM Network Layer", "Random Forest", "cổng vào")))


def test_header_byline() -> None:
    pages = {(1, n): "Thực hành ABC - Lê Thị Mẫu\nĐồ thị - Cây Khung" for n in (1, 2, 3)}
    pages[(1, 4)] = "Ôn tập - Trần Văn Thử"
    people = rules.person_keys(pages.values())
    check("a repeated header byline is a person", rules.is_person("Lê Thị Mẫu", people))
    check("a repeated topic or a one-off tail is not",
          not rules.is_person("Cây Khung", people) and not rules.is_person("Trần Văn Thử", people))


def test_name_keys() -> None:
    same = [("hoá", "hóa"), ("Hoà bình", "hòa bình"), ("Tuỳ chọn", "tùy chọn"),
            ("khoẻ", "khỏe"), ("Trừu Tượng Hoá", "trừu tượng hóa")]
    check("tone placement does not change the key",
          all(name_key(a) == name_key(b) for a, b in same))
    apart = [("C", "C++"), ("C", "C#"), ("int", "int[][]"), ("p[i]", "pi[]"), ("FC", "f(C)"),
             ("hoa", "hoá"), ("toán", "tòan"), ("quý", "qúy"), ("A", "A*")]
    check("punctuation, tones and closed syllables still separate names",
          all(name_key(a) != name_key(b) for a, b in apart))
    check("a decomposed spelling gets the same key",
          name_key(unicodedata.normalize("NFD", "Hoá")) == name_key("hóa"))


def main() -> None:
    for test in (test_vocabulary, test_text, test_acronyms, test_terms, test_refinements,
                 test_negation, test_structural_labels, test_heads_and_support, test_edges,
                 test_linked_pairs,
                 test_entity_resolution, test_term_filter, test_name_keys,
                 test_person_names, test_header_byline):
        test()
    if FAILED:
        raise SystemExit(f"{len(FAILED)} check(s) failed: {FAILED}")
    print("Graph rule checks PASSED.")


if __name__ == "__main__":
    main()
