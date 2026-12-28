"""Graph builder end to end against PostgreSQL with a scripted LLM and embedder.

Uses throwaway courses and removes them afterwards. No model is loaded.
"""

import hashlib
import logging
import re
import uuid
from collections import Counter
from unittest.mock import patch

from sqlalchemy import select

from app.core.config import get_settings
from app.core.graph_schema import LIST_CAP
from app.database.models.document import Course
from app.database.models.graph import (
    GraphBuildWindow,
    GraphEdge,
    GraphErDecision,
    GraphNode,
    GraphNodeAlias,
    GraphNodeMention,
)
from app.database.repositories.chunk_repo import ChunkRepository
from app.database.repositories.course_repo import CourseRepository
from app.database.repositories.document_repo import DocumentRepository
from app.database.repositories.graph_repo import GraphRepository
from app.database.session import get_db_session
from app.ingestion import graph_builder
from app.ingestion.graph_builder import BuildOptions, Clients, build_course_graph
from app.llm import model as llm_model
from app.llm.structured_output import TruncatedOutputError

PREFIX = "ZZ_BUILDER_"
LONG = "Synthetic Minority over-sampling Technique"
SECTION = "Phương pháp > Resampling"
UNDER = ("## Resampling\n\n– Undersampling ◆Xóa bỏ dữ liệu của lớp đa số "
         "◆Mất thông tin đáng giá ◆Dẫn đến underfitting")
OVER = (f"## Resampling\n\n– Oversampling ◆Creating synthetic data using SMOTE({LONG})\n\n"
        "https://example.test/page\n\n2")

VOCABULARY = {
    "Undersampling": "method", "Oversampling": "method", "lớp đa số": "concept",
    "Mất thông tin đáng giá": "outcome", "underfitting": "outcome", "SMOTE": "acronym",
    LONG: "method", "synthetic data": "concept", "giảm mẫu": "method", "majority": "concept",
}
# (segment marker, quote, source, label, target) as a model would return them
RELATIONS = (
    ("Undersampling", "Dẫn đến underfitting", "underfitting", "causes", "Undersampling"),
    ("Undersampling", "◆Mất thông tin đáng giá", "Undersampling", "causes", "Mất thông tin"),
    ("Undersampling", "– Undersampling ◆Xóa bỏ", "Resampling", "has_subtype", "Undersampling"),
    ("Undersampling", "nothing like this is written", "Undersampling", "uses", "lớp đa số"),
    ("Undersampling", "Dẫn đến underfitting", "Undersampling", "has_property", "underfitting"),
    ("SMOTE", f"using SMOTE({LONG})", "Oversampling", "uses", LONG),
    ("SMOTE", f"SMOTE({LONG})", "SMOTE", "example_of", LONG),
    ("SMOTE", "Oversampling ◆Creating synthetic data", "Resampling", "has_subtype",
     "Oversampling"),
)

FAILED: list[str] = []


def check(label: str, ok: bool) -> None:
    print(f"{'PASS' if ok else 'FAIL'} {label}")
    if not ok:
        FAILED.append(label)


class FakeLLM:
    """Answers each structured call from the prompt it is given."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []  # (schema name, user prompt)
        self.drafts: list[str] = []
        self.verdicts: dict[str, str] = {
            "underfitting causes or can lead to Undersampling": "REVERSED",
        }
        self.same: set[frozenset[str]] = set()
        self.one_sided: set[tuple[str, str]] = set()
        self.truncate = lambda name, segment: False
        self.fail_claims: set[str] = set()
        self.fail_merges: set[tuple[str, str]] = set()
        self.terms_override = None
        self.relations = RELATIONS
        self.description = "Một mô tả ngắn."

    def count(self, name: str) -> int:
        return sum(n == name for n, _ in self.calls)

    def merge_orders(self, a: str, b: str) -> list[str]:
        """Which of the two orders of this pair the merge judge was asked, by first name."""
        wanted = {f"Name 1: {a}\nName 2: {b}": a, f"Name 1: {b}\nName 2: {a}": b}
        return [
            first for schema, user in self.calls if schema == "MergeOutput"
            for tail, first in wanted.items() if user.endswith(tail)
        ]

    def clients(self) -> Clients:
        return Clients(
            structured=self.structured,
            text=self.text,
            embed=lambda texts: [_vector(t) for t in texts],
            count=lambda text: len(text) // 4,
        )

    def text(self, messages) -> str:
        self.drafts.append(messages[-1].content)
        return "DRAFT-MARKER"

    def structured(self, schema, messages, max_tokens, schema_in_system=False):
        user = messages[-1].content
        name = schema.__name__
        self.calls.append((name, user))
        segment = user.split("Segment:\n", 1)[-1].split("\n", 1)[-1]
        segment = re.split(r"\n\n(?:Phrases|Entities|Terms already|Earlier analysis|List |Relation |"
                           r"The phrases)", segment)[0]
        if self.truncate(name, segment):
            raise TruncatedOutputError("cut")
        if name == "Terms":
            if self.terms_override:
                return schema(terms=self.terms_override(user, segment))
            found = [(t, r) for t, r in VOCABULARY.items() if t in segment]
            if "Undersampling" in segment:
                found.append(("overfitting", "outcome"))  # not on the slide
            if "Terms already listed" in user:
                found = [("lớp đa số", "concept")] if "lớp đa số" in segment else []
            return schema(terms=[{"name": t, "role": r} for t, r in found])
        if name == "Refinements":
            items = []
            if "- Mất thông tin đáng giá" in user:
                items = [{"from": "Mất thông tin đáng giá", "term": "Mất thông tin"},
                         {"from": "Mất thông tin đáng giá", "term": "information loss"}]
            return schema.model_validate({"refinements": items})
        if name == "Relations":
            tag = re.search(r"\[(S\d+) \| slide", user)[1]
            listed = user.split("Entities:\n", 1)[1].split("\n\n", 1)[0]
            names = {line[2:] for line in listed.splitlines()}
            return schema(relations=[
                {"segment_tag": tag, "evidence": quote, "source": s, "relation": r, "target": t}
                for marker, quote, s, r, t in self.relations
                if marker in segment and {s, t} <= names
            ])
        if name == "JudgeOutput":
            claim = re.search(r"^Claim: (.+)$", user, re.MULTILINE)[1]
            if claim in self.fail_claims:
                raise RuntimeError("scripted judge failure")
            return schema(verdict=self.verdicts.get(claim, "SUPPORTED"))
        if name == "MergeOutput":
            first, second = re.findall(r"^Name \d: (.+)$", user, re.MULTILINE)
            if (first, second) in self.fail_merges:
                raise RuntimeError("scripted merge failure")
            same = frozenset((first, second)) in self.same or (first, second) in self.one_sided
            return schema(verdict="SAME" if same else "DISTINCT")
        return schema(description=self.description)


def _vector(text: str) -> list[float]:
    seed = hashlib.sha256(text.lower().encode()).digest()
    values = [seed[i % 32] - 127.5 for i in range(384)]
    norm = sum(v * v for v in values) ** 0.5
    return [v / norm for v in values]


def offered(llm: FakeLLM) -> list[set[str]]:
    """The entity list of each relation call, in order."""
    return [
        {line[2:] for line in user.split("Entities:\n", 1)[1].split("\n\n", 1)[0].splitlines()}
        for schema, user in llm.calls if schema == "Relations"
    ]


def new_course(
    *documents: list[tuple[str, str, int]], section: str = SECTION
) -> tuple[str, list[int]]:
    """A throwaway course; each document is a list of (content_type, content, page)."""
    code = f"{PREFIX}{uuid.uuid4().hex[:8]}"
    ids = []
    with get_db_session() as session:
        course = CourseRepository(session).get_or_create(code=code, name=code)
        for chunks in documents:
            name = f"{uuid.uuid4().hex}.md"
            doc = DocumentRepository(session).create_document(
                course.id, name, name, "md", name[:32]
            )
            ids.append(doc.id)
            for index, (content_type, content, page) in enumerate(chunks):
                ChunkRepository(session).create_chunk(
                    doc.id, course.id, page, index, content, section_path=section,
                    content_type="text" if content_type == "parent" else content_type,
                    metadata_json={"is_parent": True} if content_type == "parent" else {},
                )
    return code, ids


SLIDES = [
    ("parent", "## Resampling parent text giảm mẫu", 1),
    ("heading", "# Phương pháp", 1),
    ("text", UNDER, 1),
    ("text", OVER, 2),
    ("diagram_ocr", "majority minority", 2),
]


def rows(code: str, model: type) -> list:
    with get_db_session() as session:
        course = CourseRepository(session).get_by_code(code)
        found = session.scalars(select(model).where(model.course_id == course.id).order_by(model.id))
        return list(found)


def edges(code: str) -> set[tuple[str, str, str, str]]:
    names = {n.id: n.canonical_name for n in rows(code, GraphNode)}
    return {
        (names[e.source_node_id], e.relationship_type, names[e.target_node_id], e.verification)
        for e in rows(code, GraphEdge)
    }


def graph_ids(code: str) -> tuple:
    return tuple(
        [r.id for r in rows(code, model)]
        for model in (GraphNode, GraphEdge, GraphNodeMention, GraphNodeAlias)
    )


def build(code: str, llm: FakeLLM, **options):
    return build_course_graph(code, options=BuildOptions(**options), clients=llm.clients())


class _Warnings(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def test_plan() -> None:
    code, _ = new_course(SLIDES)
    llm = FakeLLM()
    plans = graph_builder.load_plans(code, None, BuildOptions(), llm.clients().count)
    text = graph_builder.format_plan(plans, BuildOptions())
    check("the plan skips parents, headings and diagrams",
          [len(w) for w in plans[0].windows] == [2] and plans[0].skipped_diagrams == 1)
    check("noise lines are not part of a segment",
          "https://" not in plans[0].windows[0][1].text)
    check("the plan counts calls without making any or writing anything",
          "names 2;" in text and "relations at most 2" in text and not llm.calls
          and not rows(code, GraphBuildWindow) and not rows(code, GraphNode))


def test_build_resume_and_atomic_publish() -> None:
    code, (document_id,) = new_course(SLIDES)
    llm = FakeLLM()
    stats = build(code, llm)

    expected = {
        ("Undersampling", "causes", "underfitting", "supported_flip"),
        ("Undersampling", "causes", "Mất thông tin", "supported"),
        ("Undersampling", "is_a", "Resampling", "supported"),
        ("Oversampling", "uses", LONG, "supported"),
        ("Oversampling", "is_a", "Resampling", "supported"),
    }
    check(f"stored edges: flip applied, top-down swapped, acronym canonical ({edges(code) ^ expected})",
          edges(code) == expected)
    check("unanchored and non-property edges are dropped and counted",
          stats["dropped.quote not anchored"] == 1
          and stats["dropped.has_property target is not a property"] == 1)
    check("an acronym is offered under one spelling, so it cannot be related to itself",
          all(len({"SMOTE", LONG} & names) <= 1 for names in offered(llm))
          and any(LONG in names for names in offered(llm))
          and stats["dropped.self-loop"] == 0)
    check("every edge has evidence, confidence, document and page",
          all(e.evidence and e.confidence in (0.9, 0.6) and e.source_document_id == document_id
              and e.source_page in (1, 2) for e in rows(code, GraphEdge)))
    node_names = {n.canonical_name for n in rows(code, GraphNode)}
    check("ungrounded, clause-like and diagram names never become nodes",
          not {"overfitting", "Mất thông tin đáng giá", "information loss", "majority"} & node_names)
    aliases = {(a.alias, a.kind) for a in rows(code, GraphNodeAlias)}
    check("the acronym is stored as an abbreviation alias with its own casing",
          ("SMOTE", "abbreviation") in aliases and "SMOTE" not in node_names)
    types = {n.canonical_name: n.node_type for n in rows(code, GraphNode)}
    check("outcome and acronym roles are published as valid node types",
          types["underfitting"] == "concept" and types["Undersampling"] == "method")

    windows = rows(code, GraphBuildWindow)
    payload = windows[0].payload
    first = payload["segments"]["S1"]
    check("the checkpoint keeps raw roles, flags, rejected refinements and verdicts",
          windows[0].stage == "published"
          and {"name": "underfitting", "role": "outcome"} in first["accepted"]
          and first["flagged"][0]["name"] == "Mất thông tin đáng giá"
          and first["ungrounded"] == ["overfitting"]
          and first["rejected_refinements"][0]["why"] == "not inside the phrase"
          and any(e["flipped_verdict"] == "SUPPORTED" for e in payload["edges"]))
    check("one refinement call, one relation call per segment, one flip",
          llm.count("Refinements") == 1 and llm.count("Relations") == 2
          and stats["flips.tried"] == 1 and stats["flips.accepted"] == 1)
    check("without a text link no pair reaches the merge judge",
          llm.count("MergeOutput") == 0 and stats["merge.candidates"] == 0)
    check("nodes get a description and an embedding",
          all(n.description and n.embedding is not None for n in rows(code, GraphNode)))
    judge_prompts = [u for n, u in llm.calls if n == "JudgeOutput"]
    check("the judge sees both segments of the window as a fixed prefix",
          len({u.split("\n\nClaim:")[0] for u in judge_prompts}) == 1)

    llm.calls.clear()
    again = build(code, llm, resume=True)
    check("resume repeats no extraction, judge or merge call",
          {n for n, _ in llm.calls} <= {"DescriptionOutput"} and again["calls.made"] == 0
          and again["calls.reused"] > 0)
    check("republishing gives the same graph", edges(code) == expected)

    before = graph_ids(code)
    llm.calls.clear()
    with patch.object(GraphRepository, "add_edge", side_effect=RuntimeError("injected")):
        try:
            build(code, llm, resume=True)
            failed = False
        except RuntimeError as exc:
            failed = "injected" in str(exc)
    check("a failure during publish keeps the previous graph and the checkpoints",
          failed and graph_ids(code) == before and len(rows(code, GraphBuildWindow)) == 1)

    with get_db_session() as session:
        GraphRepository(session).remove_document_graph(document_id, keep_windows=True)
    check("keep_windows removes the graph and keeps the checkpoints",
          not rows(code, GraphNode) and len(rows(code, GraphBuildWindow)) == 1)
    llm.calls.clear()
    build(code, llm)
    check("without --resume the calls are made again",
          llm.count("Terms") == 2 and llm.count("Relations") == 2)
    with get_db_session() as session:
        stats_removed = GraphRepository(session).remove_document_graph(document_id)
    check("by default cleanup still drops the checkpoints",
          stats_removed.windows == 1 and not rows(code, GraphBuildWindow))


def test_options() -> None:
    code, _ = new_course(SLIDES)
    llm = FakeLLM()
    stats = build(code, llm, refine=False, judge=False)
    check("--no-refine excludes flagged phrases without a call",
          llm.count("Refinements") == 0 and stats["names.CLAUSE_BLOAT"] == 1
          and "Mất thông tin" not in {n.canonical_name for n in rows(code, GraphNode)})
    check("--no-judge stores unjudged edges at 0.4",
          llm.count("JudgeOutput") == 0 and rows(code, GraphEdge)
          and all(e.verification == "unjudged" and e.confidence == 0.4
                  for e in rows(code, GraphEdge)))

    code, _ = new_course(SLIDES)
    llm = FakeLLM()
    build(code, llm, include_diagrams=True)
    diagram = [m for m in rows(code, GraphNodeMention) if m.surface_name == "majority"]
    check("--include-diagrams takes names only: a mention without evidence, no relation call",
          diagram and diagram[0].evidence is None and llm.count("Relations") == 2
          and not any("majority minority" in u for n, u in llm.calls if n != "Terms"))

    code, _ = new_course(SLIDES)
    llm = FakeLLM()
    build(code, llm, thinking_draft=True, glean_rounds=2)
    after_names = [u for n, u in llm.calls if n in ("Relations", "JudgeOutput", "Refinements")]
    check("the draft is written once per window and only feeds the names pass",
          len(llm.drafts) == 1
          and all("DRAFT-MARKER" in u for n, u in llm.calls
                  if n == "Terms" and "Terms already listed" not in u)
          and not any("DRAFT-MARKER" in u for u in after_names))
    check("gleaning stops after a round that adds nothing", llm.count("Terms") == 4)
    try:
        BuildOptions(glean_rounds=3)
        check("glean rounds are capped at 2", False)
    except ValueError:
        check("glean rounds are capped at 2", True)


def test_truncation_and_cap() -> None:
    handler = _Warnings()
    builder_log = logging.getLogger("app.ingestion.graph_builder")
    builder_log.setLevel(logging.WARNING)  # main() silences the root logger
    builder_log.addHandler(handler)
    two_lines = "– Undersampling ◆Dẫn đến underfitting\n– Oversampling ◆Creating synthetic data"
    code, _ = new_course([("text", two_lines, 1)])
    llm = FakeLLM()
    llm.truncate = lambda name, segment: name == "Terms" and "\n" in segment
    stats = build(code, llm)
    names = {n.canonical_name for n in rows(code, GraphNode)}
    check("a truncated reply splits the segment and keeps both halves",
          stats["splits"] == 1 and {"Undersampling", "Oversampling"} <= names)
    check("the split is logged", any("truncated: splitting" in m for m in handler.messages))

    handler.messages.clear()
    code, _ = new_course([("text", "– Undersampling ◆Dẫn đến underfitting", 1)])
    llm = FakeLLM()
    llm.truncate = lambda name, segment: name == "Terms"
    stats = build(code, llm)
    errors = rows(code, GraphBuildWindow)[0].payload["errors"]
    check("an unsplittable truncated line is logged, recorded and skipped",
          stats["unsplittable"] == 1 and errors
          and any("cannot be split" in m for m in handler.messages))

    handler.messages.clear()
    words = [f"term{i:02d}" for i in range(LIST_CAP + 6)]
    text = " ".join(words[:15]) + "\n" + " ".join(words[15:])
    code, _ = new_course([("text", text, 1)])
    llm = FakeLLM()
    llm.terms_override = lambda user, segment: [
        {"name": w, "role": "concept"} for w in words if w in segment
    ][:LIST_CAP]
    stats = build(code, llm)
    check("a list at the cap is logged and split, so nothing is lost",
          stats["splits"] == 1 and any("item cap: splitting" in m for m in handler.messages)
          and {n.canonical_name for n in rows(code, GraphNode)} == set(words))

    handler.messages.clear()
    code, _ = new_course([("text", " ".join(words), 1)])
    llm = FakeLLM()
    llm.terms_override = lambda user, segment: [
        {"name": w, "role": "concept"} for w in words[:LIST_CAP]
    ]
    build(code, llm)
    check("a full list that cannot be split is kept and warned about",
          len(rows(code, GraphNode)) == LIST_CAP
          and any("cannot be split: kept 24" in m for m in handler.messages))
    builder_log.removeHandler(handler)
    builder_log.setLevel(logging.NOTSET)


def test_judge_failure() -> None:
    code, _ = new_course(SLIDES)
    llm = FakeLLM()
    claim = "Undersampling causes or can lead to Mất thông tin"
    llm.fail_claims = {claim}
    stats = build(code, llm)
    check("a failed judge call drops the edge instead of storing it unjudged",
          stats["judge.failed"] == 1
          and not any(e[2] == "Mất thông tin" for e in edges(code)))
    check("a dropped edge from a failed call is not counted as a rejection",
          stats["dropped.judge call failed"] == 1 and stats["dropped.judge rejected"] == 0)
    llm.fail_claims = set()
    llm.calls.clear()
    build(code, llm, resume=True)
    check("resume asks only the failed judge call again",
          llm.count("JudgeOutput") == 1 and any(e[2] == "Mất thông tin" for e in edges(code)))

    code, _ = new_course(SLIDES)
    llm = FakeLLM()
    llm.verdicts = {claim: "UNSUPPORTED"}
    llm.fail_claims = {"Mất thông tin causes or can lead to Undersampling"}
    stats = build(code, llm)
    check("a failed flip call counts as a failure, not a rejection",
          stats["dropped.judge call failed"] == 1 and stats["dropped.judge rejected"] == 0)
    llm.fail_claims = set()
    llm.verdicts["Mất thông tin causes or can lead to Undersampling"] = "UNSUPPORTED"
    stats = build(code, llm, resume=True)
    summary = graph_builder.format_outcomes(stats)
    check("a genuine rejection is counted and summarized apart from failures",
          stats["dropped.judge rejected"] == 1 and stats["dropped.judge call failed"] == 0
          and "1 edge(s) rejected, 0 dropped because a call failed" in summary)


def test_merge_across_documents() -> None:
    second = [("text", "– giảm mẫu (Undersampling) lớp đa số", 3)]
    code, (first_id, second_id) = new_course(SLIDES, second)
    llm = FakeLLM()
    build_course_graph(code, first_id, BuildOptions(), llm.clients())
    node = next(n for n in rows(code, GraphNode) if n.canonical_name == "Undersampling")

    llm.calls.clear()
    llm.same = {frozenset(("giảm mẫu", "Undersampling"))}
    stats = build_course_graph(code, second_id, BuildOptions(), llm.clients())
    nodes = {n.canonical_name: n.id for n in rows(code, GraphNode)}
    check("an exact name joins the existing node without asking",
          nodes["Undersampling"] == node.id
          and not any("Name 1: Undersampling\nName 2: Undersampling" in u for _, u in llm.calls))
    check("a first SAME is confirmed in the swapped order",
          llm.merge_orders("giảm mẫu", "Undersampling") == ["giảm mẫu", "Undersampling"])
    check("two SAME answers merge a new name into the existing node as an alias",
          "giảm mẫu" not in nodes and stats["merge.SAME"] == 1
          and ("giảm mẫu", node.id, second_id)
          in {(a.alias, a.node_id, a.source_document_id) for a in rows(code, GraphNodeAlias)})
    check("the decision is saved", "SAME" in {d.verdict for d in rows(code, GraphErDecision)})

    llm.calls.clear()
    build_course_graph(code, second_id, BuildOptions(resume=True), llm.clients())
    check("a saved decision is not asked again",
          llm.count("MergeOutput") == 0
          and {n.canonical_name: n.id for n in rows(code, GraphNode)}["Undersampling"] == node.id)

    code, (first_id, second_id) = new_course(SLIDES, second)
    llm = FakeLLM()
    llm.one_sided = {("giảm mẫu", "Undersampling")}
    build_course_graph(code, first_id, BuildOptions(), llm.clients())
    stats = build_course_graph(code, second_id, BuildOptions(), llm.clients())
    check("one SAME out of two is UNSURE and does not merge",
          "giảm mẫu" in {n.canonical_name for n in rows(code, GraphNode)}
          and stats["merge.UNSURE"] == 1 and stats["merge.SAME"] == 0
          and len(llm.merge_orders("giảm mẫu", "Undersampling")) == 2)

    code, (first_id, second_id) = new_course(SLIDES, second)
    llm = FakeLLM()
    llm.one_sided = {("Undersampling", "giảm mẫu")}  # only the order that is now skipped
    build_course_graph(code, first_id, BuildOptions(), llm.clients())
    llm.calls.clear()
    stats = build_course_graph(code, second_id, BuildOptions(), llm.clients())
    check("a first DISTINCT skips the swapped order and does not merge",
          llm.merge_orders("giảm mẫu", "Undersampling") == ["giảm mẫu"]
          and llm.count("MergeOutput") == stats["merge.short_circuit"]
          and "giảm mẫu" in {n.canonical_name for n in rows(code, GraphNode)})

    code, (first_id, second_id) = new_course(SLIDES, second)
    llm = FakeLLM()
    llm.fail_merges = {("giảm mẫu", "Undersampling")}
    build_course_graph(code, first_id, BuildOptions(), llm.clients())
    llm.calls.clear()
    stats = build_course_graph(code, second_id, BuildOptions(), llm.clients())
    check("a failed merge call is counted apart from DISTINCT and skips the second order",
          stats["merge.failed"] == 1 and stats["merge.short_circuit"] == stats["merge.DISTINCT"]
          and llm.merge_orders("giảm mẫu", "Undersampling") == ["giảm mẫu"]
          and "giảm mẫu" in {n.canonical_name for n in rows(code, GraphNode)})
    check("an undecided pair saves no decision",
          ("giảm mẫu", "undersampling") not in
          {(d.name_key_a, d.name_key_b) for d in rows(code, GraphErDecision)})


def test_merge_strategy() -> None:
    code, _ = new_course(SLIDES)
    llm = FakeLLM()
    stats = build(code, llm, merge_strategy="e5")
    check("e5 is opt-in; a pair that is not SAME the first way is asked once",
          llm.count("MergeOutput") == stats["merge.candidates"]
          == stats["merge.short_circuit"] > 0)

    unlinked = [("text", "– giảm mẫu ◆Undersampling lớp đa số", 3)]
    results = {}
    for strategy in ("text", "e5"):
        code, (first_id, second_id) = new_course(SLIDES, unlinked)
        llm = FakeLLM()
        llm.same = {frozenset(("giảm mẫu", "Undersampling"))}
        build_course_graph(code, first_id, BuildOptions(), llm.clients())
        llm.calls.clear()
        build_course_graph(code, second_id, BuildOptions(merge_strategy=strategy), llm.clients())
        results[strategy] = (llm.count("MergeOutput") > 0,
                             "giảm mẫu" in {n.canonical_name for n in rows(code, GraphNode)})
    check("by default two names that only share a segment are neither asked nor merged",
          results["text"] == (False, True))
    check("with e5 the same pair is asked and merged", results["e5"] == (True, False))
    try:
        BuildOptions(merge_strategy="cosine")
        check("an unknown merge strategy is refused", False)
    except ValueError:
        check("an unknown merge strategy is refused", True)


def test_linked_pairs_before_relations() -> None:
    code, _ = new_course([
        ("text", "– giảm mẫu (Undersampling) lớp đa số", 1),
        ("text", "– giảm mẫu ◆Dẫn đến underfitting", 2),
        # makes "Undersampling" the node name, so page 2 only has its alias
        ("text", "– Undersampling lớp đa số", 3),
        ("text", "– Undersampling", 4),
    ])
    llm = FakeLLM()
    llm.same = {frozenset(("giảm mẫu", "Undersampling"))}
    llm.relations = (
        ("giảm mẫu (", "giảm mẫu (Undersampling)", "giảm mẫu", "has_property", "Undersampling"),
        ("underfitting", "giảm mẫu ◆Dẫn đến underfitting", "giảm mẫu", "causes", "underfitting"),
    )
    stats = build(code, llm)
    order = [schema for schema, _ in llm.calls]
    check("linked pairs are judged before any relation call",
          max(i for i, n in enumerate(order) if n == "MergeOutput") < order.index("Relations"))
    check("a merged translation pair is offered as one name, so no edge can join the two",
          all(len({"giảm mẫu", "Undersampling"} & names) <= 1 for names in offered(llm))
          and stats["dropped.has_property target is not a property"] == 0
          and stats["dropped.self-loop after merge"] == 0)
    check("an edge quoting only the merged alias is stored on the canonical node",
          edges(code) == {("Undersampling", "causes", "underfitting", "supported")})

    text = "– Oversampling (SMOTE) lớp đa số"
    code, _ = new_course([("text", text, 1)])
    llm = FakeLLM()
    llm.relations = (("Oversampling", text, "Oversampling", "has_subtype", "SMOTE"),)
    stats = build(code, llm)
    check("a linked pair the judge rejects stays two names and can still be related",
          llm.count("MergeOutput") == 1 and {"SMOTE", "Oversampling"} <= offered(llm)[0]
          and edges(code) == {("SMOTE", "is_a", "Oversampling", "supported")})


def test_structural_headings() -> None:
    def terms(user: str, segment: str) -> list[dict]:
        wanted = ("Hậu quả", "Resampling", "Deadlock", "underfitting")
        return [{"name": t, "role": "concept"} for t in wanted if t in segment]

    built = {}
    for heading in ("Hậu quả", "Resampling", "Deadlock"):
        text = f"## {heading}\n\n– Dẫn đến underfitting"
        code, _ = new_course([("text", text, 1)], section=f"Chương 3 > {heading}")
        llm = FakeLLM()
        llm.terms_override = terms
        llm.relations = (("underfitting", "Dẫn đến underfitting", "underfitting", "causes",
                          heading),)
        stats = build(code, llm)
        built[heading] = (
            {n.canonical_name for n in rows(code, GraphNode)}, edges(code),
            offered(llm), stats["names.STRUCTURAL"],
        )
    nodes, stored, listed, structural = built["Hậu quả"]
    check("a structural heading is neither a node nor an offered endpoint",
          "Hậu quả" not in nodes and not stored and structural == 1
          and not any("Hậu quả" in names for names in listed))
    for heading in ("Resampling", "Deadlock"):
        nodes, stored, _, structural = built[heading]
        check(f"the concept heading '{heading}' stays an entity and an endpoint",
              heading in nodes and structural == 0
              and stored == {("underfitting", "causes", heading, "supported")})


def test_summary() -> None:
    summary = graph_builder.format_outcomes(Counter({"dropped.self-loop after merge": 1}))
    check("self-loops after merging are summarized apart from filtered edges",
          "0 dropped by filters, 1 self-loop(s) after merging" in summary)
    code, _ = new_course([("text", "– giảm mẫu lớp đa số", 1)])
    llm = FakeLLM()
    stats = build(code, llm)
    summary = graph_builder.format_outcomes(stats)
    check("description calls and time are counted and summarized",
          stats["descriptions.calls"] == llm.count("DescriptionOutput") > 0
          and stats["descriptions.seconds"] >= 0
          and f"{stats['descriptions.calls']} LLM call(s)" in summary)


def test_description_language() -> None:
    code, _ = new_course(SLIDES)
    llm = FakeLLM()
    llm.description = "一种方法"
    build(code, llm)
    check("a description that drifts into Chinese is dropped, the embedding is kept",
          all(n.description is None and n.embedding is not None for n in rows(code, GraphNode)))


def test_runtime_switch() -> None:
    settings = get_settings().model_copy(update={"llm_num_ctx": 4096, "llm_n_batch": 8})

    class Loaded:
        currsize = 0

    with (
        patch.object(llm_model, "get_settings", return_value=settings),
        patch.object(llm_model._load_llm, "cache_info", return_value=Loaded),
    ):
        Loaded.currsize = 1
        try:
            llm_model.use_graph_build_runtime()
            refused = False
        except RuntimeError:
            refused = True
        check("the runtime cannot change once the model is loaded", refused)
        Loaded.currsize = 0
        llm_model.use_graph_build_runtime()
    check("graph builds use n_ctx 8192 and n_batch 256",
          (settings.llm_num_ctx, settings.llm_n_batch) == (8192, 256))
    check("questions keep the default n_batch 8", get_settings().llm_n_batch == 8)


def main() -> None:
    logging.basicConfig(level=logging.CRITICAL)
    try:
        for test in (test_plan, test_build_resume_and_atomic_publish, test_options,
                     test_truncation_and_cap, test_judge_failure, test_merge_across_documents,
                     test_merge_strategy, test_linked_pairs_before_relations,
                     test_structural_headings, test_summary, test_description_language,
                     test_runtime_switch):
            print(f"--- {test.__name__}")
            test()
    finally:
        with get_db_session() as session:
            for course in session.scalars(select(Course).where(Course.code.startswith(PREFIX))):
                session.delete(course)
    if FAILED:
        raise SystemExit(f"{len(FAILED)} check(s) failed: {FAILED}")
    print("Graph builder checks PASSED.")


if __name__ == "__main__":
    main()
