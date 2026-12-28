"""Build the course knowledge graph from ingested chunks.

Extraction runs per segment (one child chunk). Every LLM reply is checkpointed per
window before the next call, so an interrupted build resumes without repeating work.
A document's graph is replaced in one transaction, with no LLM call inside it.
"""

import hashlib
import json
import logging
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from app.core.config import get_settings
from app.core.graph_schema import (
    LIST_CAP,
    ROLE_NODE_TYPES,
    SYMMETRIC_RELATIONS,
    display_name,
    name_key,
)
from app.database.repositories.chunk_repo import ChunkRepository
from app.database.repositories.course_repo import CourseRepository
from app.database.repositories.graph_repo import GraphRepository
from app.database.session import get_db_session
from app.ingestion import graph_rules as rules
from app.ingestion.evidence import Segment, anchor_evidence
from app.ingestion.vector_builder import get_embedder
from app.llm import prompts, schemas
from app.llm.model import count_tokens_offline, get_llm, invoke_text
from app.llm.structured_output import TruncatedOutputError, grammar_safe, invoke_structured

logger = logging.getLogger(__name__)

# Output caps per call kind
_NAMES_CAP, _RELATIONS_CAP, _REFINE_CAP = 1536, 2048, 1024
_VERDICT_CAP, _DESCRIPTION_CAP = 64, 256
_MAX_GLEAN_ROUNDS = 2
# "text": ask only about pairs the slides link; "e5": also the nearest E5 neighbours
MERGE_STRATEGIES = ("text", "e5")
_TRUNCATED = {"truncated": True}


@dataclass(frozen=True, slots=True)
class BuildOptions:
    thinking_draft: bool = False
    glean_rounds: int = 0
    refine: bool = True
    judge: bool = True
    include_diagrams: bool = False
    resume: bool = False
    merge_strategy: str = "text"

    def __post_init__(self) -> None:
        if not 0 <= self.glean_rounds <= _MAX_GLEAN_ROUNDS:
            raise ValueError(f"glean_rounds must be 0..{_MAX_GLEAN_ROUNDS}")
        if self.merge_strategy not in MERGE_STRATEGIES:
            raise ValueError(f"merge_strategy must be one of {MERGE_STRATEGIES}")


@dataclass(slots=True)
class Clients:
    """What the builder calls out to; tests replace every one of them."""

    structured: Callable[..., BaseModel]  # (schema, messages, max_tokens=, schema_in_system=)
    text: Callable[[list[BaseMessage]], str]  # thinking draft
    embed: Callable[[list[str]], list[list[float]]]
    count: Callable[[str], int]


def default_clients() -> Clients:
    def structured(
        schema: type[BaseModel],
        messages: list[BaseMessage],
        max_tokens: int,
        schema_in_system: bool = False,
    ) -> BaseModel:
        return invoke_structured(
            get_llm(),
            schema,
            messages,
            max_tokens=max_tokens,
            raise_on_truncation=True,
            schema_in_system=schema_in_system,
        )

    return Clients(
        structured=structured,
        text=lambda messages: invoke_text(messages, thinking=True)[0],
        embed=lambda texts: get_embedder().embed_passages(texts),
        count=count_tokens_offline,
    )


@dataclass(frozen=True, slots=True)
class Unit:
    """One segment: a child chunk with its noise lines removed."""

    tag: str
    chunk_id: int
    page: int
    section_path: str | None
    text: str
    diagram: bool  # diagram labels give names only, never evidence


@dataclass(slots=True)
class DocumentPlan:
    document_id: int
    course_id: int
    file_name: str
    windows: list[list[Unit]]
    skipped_diagrams: int


def _render(units: Sequence[Unit]) -> str:
    return "\n\n".join(
        f"[{u.tag} | slide {u.page} | {display_name(u.section_path or '')}]\n{u.text}"
        for u in units
    )


def load_plans(
    course_code: str,
    document_id: int | None,
    options: BuildOptions,
    count: Callable[[str], int],
) -> list[DocumentPlan]:
    """Segments and windows of the documents to build. Reads only; no LLM."""
    with get_db_session() as session:
        course = CourseRepository(session).get_by_code(course_code)
        if course is None:
            raise ValueError(f"Course '{course_code}' not found")
        documents = sorted(course.documents, key=lambda d: d.id)
        if document_id is not None:
            documents = [d for d in documents if d.id == document_id]
            if not documents:
                raise ValueError(f"Document {document_id} is not in course '{course_code}'")

        plans = []
        for document in documents:
            found: list[tuple[Any, str, bool]] = []
            skipped = 0
            for chunk in ChunkRepository(session).get_chunks_for_document(document.id):
                # A parent repeats its children; a heading is carried by section_path
                if chunk.metadata_json.get("is_parent") or chunk.content_type == "heading":
                    continue
                diagram = chunk.content_type == "diagram_ocr"
                if diagram and not options.include_diagrams:
                    skipped += 1
                    continue
                if text := rules.clean_text(chunk.content):
                    found.append((chunk, text, diagram))

            def unit(number: int, item: tuple[Any, str, bool]) -> Unit:
                chunk, text, diagram = item
                return Unit(
                    f"S{number}", chunk.id, chunk.page_number, chunk.section_path, text, diagram
                )

            sizes = [count(_render([unit(0, item)])) for item in found]
            windows = [
                [unit(number, found[i]) for number, i in enumerate(indexes, start=1)]
                for indexes in rules.plan_windows(sizes, get_settings().graph_window_tokens)
            ]
            plans.append(
                DocumentPlan(document.id, course.id, document.file_name, windows, skipped)
            )
        return plans


def format_plan(plans: Sequence[DocumentPlan], options: BuildOptions) -> str:
    """Segment and call counts of a build, for --plan."""
    lines = []
    for plan in plans:
        units = [u for window in plan.windows for u in window]
        text_units = sum(not u.diagram for u in units)
        lines.append(
            f"Document #{plan.document_id} {plan.file_name}: {len(plan.windows)} window(s), "
            f"{len(units)} segment(s) ({len(units) - text_units} diagram), "
            f"{plan.skipped_diagrams} diagram segment(s) skipped"
        )
        calls = [f"names {len(units) * (1 + options.glean_rounds)}"
                 + (" at most" if options.glean_rounds else "")]
        if options.thinking_draft:
            calls.append(f"draft {len(plan.windows)}")
        if options.refine:
            calls.append(f"refinement at most {len(units)}")
        pairs = "text-linked pair" if options.merge_strategy == "text" else "candidate pair"
        calls.append(f"merge 1 per {pairs}, 2 if the first says SAME")
        calls.append(f"relations at most {text_units}")
        calls.append("judge 1 per edge, +1 if flipped" if options.judge else "judge off")
        calls.append("description 1 per node")
        lines.append("  LLM calls: " + "; ".join(calls))
    return "\n".join(lines) if lines else "No documents."


class _Window:
    """Checkpoint row of one window: cached LLM replies plus a readable record."""

    def __init__(
        self, plan: DocumentPlan, index: int, options: BuildOptions, model: str
    ) -> None:
        self.plan, self.index, self.model = plan, index, model
        self.units = plan.windows[index]
        self.version = get_settings().graph_extractor_version
        source = [
            [u.text, u.page, u.section_path, u.diagram] for u in self.units
        ] + [[options.thinking_draft, options.glean_rounds, options.refine, options.judge]]
        self.input_hash = hashlib.sha256(
            json.dumps(source, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        self.calls: dict[str, dict] = {}
        self.reusable = False
        self.record: dict[str, Any] = {"segments": {}, "edges": [], "errors": []}
        self.stage = "names"
        with get_db_session() as session:
            row = GraphRepository(session).get_window(plan.document_id, index, self.version)
            if row is not None and row.input_hash == self.input_hash and row.llm_model == model:
                # Kept even without --resume, so a later resume never loses finished work
                self.calls = dict(row.payload.get("calls", {}))
                self.reusable = options.resume

    def save(self, stage: str | None = None, error: str | None = None) -> None:
        self.stage = stage or self.stage
        with get_db_session() as session:
            GraphRepository(session).save_window(
                self.plan.course_id,
                self.plan.document_id,
                self.index,
                self.version,
                self.input_hash,
                self.model,
                self.stage,
                {"calls": self.calls, **self.record},
                error,
            )


@dataclass(slots=True)
class _Entity:
    name: str
    roles: Counter = field(default_factory=Counter)
    mentions: list[dict] = field(default_factory=list)  # page, surface, role, line, path
    heading: dict | None = None  # where a heading-only name stands, until an edge uses it


def _entity_key(name: str, aliases: dict[str, str]) -> str:
    """Key of the entity a written name belongs to: acronyms count as their long form."""
    return name_key(aliases.get(name_key(name), name))


@dataclass(frozen=True, slots=True)
class _Nodes:
    """Which node each written name stands for, settled before relations are asked."""

    aliases: dict[str, str]  # acronym key -> long form
    final: dict[str, str]  # entity key -> node name
    forms: dict[str, set[str]]  # node key -> every spelling in the document

    def name(self, written: str) -> str:
        long = self.aliases.get(name_key(written), written)
        return self.final.get(name_key(long), long)

    def key(self, written: str) -> str:
        return name_key(self.name(written))

    def offered(self, written: list[str]) -> list[str]:
        """One spelling per node, so two names of one thing can never be related."""
        groups: dict[str, list[str]] = {}
        for name in written:
            groups.setdefault(self.key(name), []).append(name)
        return [
            next((n for n in group if name_key(n) == key), group[0])
            for key, group in groups.items()
        ]


class GraphBuilder:
    def __init__(self, options: BuildOptions, clients: Clients | None = None) -> None:
        self.options = options
        self.clients = clients or default_clients()
        settings = get_settings()
        self.model = Path(settings.llm_model_path).name[:64]
        self.merge_top_k = settings.graph_merge_top_k
        self.stats: Counter[str] = Counter()

    # --- calls ---------------------------------------------------------------

    def _cached(self, window: _Window, label: str, key_parts: Any, ask: Callable[[], Any]) -> Any:
        """The reply of one call, from the checkpoint or saved there right after."""
        key = hashlib.sha256(
            json.dumps(key_parts, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        if window.reusable and key in window.calls:
            self.stats["calls.reused"] += 1
            return window.calls[key]["value"]
        started = time.perf_counter()
        value = ask()
        seconds = round(time.perf_counter() - started, 1)
        window.calls[key] = {"label": label, "value": value, "seconds": seconds}
        self.stats["calls.made"] += 1
        self.stats["seconds"] += round(seconds)
        logger.info("window %d %s: %.1fs", window.index, label, seconds)
        window.save()
        return value

    def _ask(
        self,
        window: _Window,
        label: str,
        schema: type[BaseModel],
        system: str,
        user: str,
        cap: int,
        schema_in_system: bool = False,
    ) -> dict:
        """Structured call as a dict, or `_TRUNCATED` when the reply hit the cap."""

        def ask() -> dict:
            messages = [SystemMessage(content=system), HumanMessage(content=user)]
            try:
                reply = self.clients.structured(
                    schema, messages, max_tokens=cap, schema_in_system=schema_in_system
                )
            except TruncatedOutputError:
                return _TRUNCATED
            return reply.model_dump(mode="json")

        return self._cached(window, label, [system, user, schema.model_json_schema()], ask)

    def _split_call(
        self,
        window: _Window,
        label: str,
        text: str,
        ask: Callable[[str, str], list[tuple] | None],
    ) -> list[tuple]:
        """Items of `ask(label, text)`; a cut or full list splits the text and asks again."""
        items = ask(label, text)
        if items is not None and len(items) < LIST_CAP:
            return items
        reason = "was truncated" if items is None else f"reached the {LIST_CAP}-item cap"
        halves = rules.split_lines(text)
        if halves is None:
            kept = 0 if items is None else len(items)
            logger.warning(
                "window %d %s %s and cannot be split: kept %d item(s)",
                window.index, label, reason, kept,
            )
            self.stats["unsplittable"] += 1
            window.record["errors"].append(f"{label}: {reason}, unsplittable, kept {kept}")
            return items or []
        logger.warning("window %d %s %s: splitting", window.index, label, reason)
        self.stats["splits"] += 1
        found = list(items or [])
        for number, half in enumerate(halves, start=1):
            found += self._split_call(window, f"{label}.{number}", half, ask)
        return list(dict.fromkeys(found))

    # --- extraction -----------------------------------------------------------

    @staticmethod
    def _segment_prompt(unit: Unit, text: str, task: str, *extra: str) -> str:
        label = (
            f"[{unit.tag} | slide {unit.page}{' | diagram labels' if unit.diagram else ''}]"
        )
        crumb = rules.breadcrumb(unit.section_path, unit.text)
        parts = [f"Context: {crumb}", f"Segment:\n{label}\n{text}", *(e for e in extra if e)]
        return "\n\n".join([*parts, task])

    def _draft(self, window: _Window) -> str:
        if not self.options.thinking_draft:
            return ""
        user = f"Slides:\n{_render(window.units)}\n\n{prompts.GRAPH_DRAFT_TASK}"

        def ask() -> str:
            return self.clients.text(
                [SystemMessage(content=prompts.GRAPH_SYSTEM), HumanMessage(content=user)]
            )

        draft = self._cached(window, "draft", [prompts.GRAPH_SYSTEM, user], ask)
        return f"Earlier analysis (may contain mistakes; the slide decides):\n{draft}" if draft else ""

    def _names(self, window: _Window, unit: Unit, draft: str) -> rules.TaggedTerms:
        schema = schemas.names_schema()

        def asker(task: str, *extra: str) -> Callable[[str, str], list[tuple] | None]:
            def ask(label: str, text: str) -> list[tuple] | None:
                user = self._segment_prompt(unit, text, task, *extra)
                reply = self._ask(
                    window, label, schema, prompts.GRAPH_SYSTEM, user, _NAMES_CAP
                )
                if reply.get("truncated"):
                    return None
                return [(t["name"], t["role"]) for t in reply["terms"]]

            return ask

        raw = self._split_call(
            window, f"{unit.tag} names", unit.text, asker(prompts.GRAPH_NAMES_TASK, draft)
        )
        for round_number in range(1, self.options.glean_rounds + 1):
            listed = "Terms already listed:\n" + "\n".join(f"- {name}" for name, _ in raw)
            task = f"{prompts.GRAPH_NAMES_TASK}\n{prompts.GRAPH_GLEAN_TASK}"
            more = self._split_call(
                window, f"{unit.tag} glean {round_number}", unit.text, asker(task, listed)
            )
            known = {rules.squash(name) for name, _ in raw}
            new = [item for item in more if rules.squash(item[0]) not in known]
            if not new:
                break
            raw += new
        return rules.tag_terms(raw, unit.text)

    def _refine(self, window: _Window, unit: Unit, terms: rules.TaggedTerms) -> None:
        """Replace clause-like names with short terms grounded inside them."""
        if not terms.flagged:
            return
        self.stats["names.CLAUSE_BLOAT"] += len(terms.flagged)
        if not self.options.refine:
            return

        def ask(label: str, phrases: list[dict]) -> list[tuple[str, str]]:
            originals = {grammar_safe(p["name"]): p["name"] for p in phrases}
            listed = "Phrases:\n" + "\n".join(f"- {safe}" for safe in originals)
            user = self._segment_prompt(unit, unit.text, prompts.GRAPH_REFINE_TASK, listed)
            reply = self._ask(
                window, label, schemas.refinements_schema(tuple(originals)),
                prompts.GRAPH_SYSTEM, user, _REFINE_CAP,
            )
            items = None if reply.get("truncated") else reply["refinements"]
            if items is not None and len(items) < LIST_CAP:
                return [(originals[i["from"]], i["term"]) for i in items]
            logger.warning("window %d %s was cut or full", window.index, label)
            if len(phrases) == 1:
                self.stats["unsplittable"] += 1
                window.record["errors"].append(f"{label}: cut or full for one phrase")
                return [(originals[i["from"]], i["term"]) for i in items or []]
            self.stats["splits"] += 1
            middle = len(phrases) // 2
            return ask(f"{label}.1", phrases[:middle]) + ask(f"{label}.2", phrases[middle:])

        accepted, rejected, unrefined = rules.check_refinements(
            terms.flagged, ask(f"{unit.tag} refine", terms.flagged)
        )
        known = {name_key(t["name"]) for t in terms.accepted}
        for term in accepted:
            if name_key(term["name"]) not in known:
                known.add(name_key(term["name"]))
                terms.accepted.append(term)
        self.stats["refinement.accepted"] += len(accepted)
        self.stats["refinement.rejected"] += len(rejected)
        self.stats["refinement.unrefined"] += len(unrefined)
        window.record["segments"][unit.tag]["rejected_refinements"] = rejected

    def _relations(
        self, window: _Window, unit: Unit, names: list[str]
    ) -> list[tuple[str, str, str, str]]:
        """(quote, source, label, target) with the names as written on the slide."""
        originals: dict[str, str] = {}
        seen: set[str] = set()
        for name in names:
            safe = grammar_safe(name)
            if safe.strip() and (key := name_key(safe)) not in seen:
                seen.add(key)
                originals[safe] = name
        if len(originals) < 2:
            return []
        schema = schemas.relations_schema(unit.tag, tuple(originals))
        listed = "Entities:\n" + "\n".join(f"- {safe}" for safe in originals)

        def ask(label: str, text: str) -> list[tuple] | None:
            user = self._segment_prompt(unit, text, prompts.GRAPH_RELATION_TASK, listed)
            reply = self._ask(window, label, schema, prompts.GRAPH_SYSTEM, user, _RELATIONS_CAP)
            if reply.get("truncated"):
                return None
            return [
                (r["evidence"], originals[r["source"]], r["relation"], originals[r["target"]])
                for r in reply["relations"]
            ]

        return self._split_call(window, f"{unit.tag} relations", unit.text, ask)

    # --- filters and judge ------------------------------------------------------

    def _candidate_edges(
        self,
        unit: Unit,
        replies: list[tuple[str, str, str, str]],
        nodes: _Nodes,
        roles: dict[str, str],
        drops: list[dict],
    ) -> list[dict]:
        """Edges that pass the pure filters: direction, self-loop, anchor, endpoint support."""
        segment = Segment(unit.tag, unit.page, unit.section_path, unit.text)
        edges = []
        for quote, source, label, target in replies:
            source, relation, target = rules.orient(source, label, target)
            canonical = [nodes.name(n) for n in (source, target)]
            row = {
                "source": canonical[0], "relation": relation, "target": canonical[1],
                "surface_source": source, "surface_target": target, "quote": quote,
                "tag": unit.tag, "page": unit.page, "section_path": unit.section_path,
            }
            problem = rules.edge_problem(
                canonical[0], relation, canonical[1], roles.get(name_key(canonical[1]))
            )
            anchor = None if problem else anchor_evidence(quote, unit.tag, [segment])
            if problem is None and anchor is None:
                problem = "quote not anchored"
            if problem is None:
                support = [
                    rules.endpoint_support(
                        {surface, *nodes.forms.get(nodes.key(surface), ())},
                        unit.text, anchor.span, anchor.line, unit.section_path,
                    )
                    for surface in (source, target)
                ]
                if None in support:
                    problem = "endpoint not named near the quote"
            if problem:
                drops.append({**row, "why": problem})
                self.stats[f"dropped.{problem}"] += 1
                continue
            edges.append({
                **row, "evidence": anchor.line, "span": anchor.span, "match": anchor.match,
                "support": support,
            })
        return edges

    def _judge_one(
        self, window: _Window, edge: dict, source: str, target: str, label: str
    ) -> str | None:
        """Verdict on "source relation target", or None when the judge call failed."""
        claim = prompts.GRAPH_CLAIMS[edge["relation"]].format(s=source, t=target)
        tail = (
            f"Claim: {claim}\nSlide section: {display_name(edge['section_path'] or '')}\n"
            f"Quoted evidence: {edge['span']}\nFull source line: {edge['evidence']}"
        )
        text_units = [u for u in window.units if not u.diagram]
        user = f"Slides:\n{_render(text_units)}\n\n{tail}"
        try:
            reply = self._ask(
                window, label, schemas.JudgeOutput, prompts.GRAPH_JUDGE_SYSTEM, user,
                _VERDICT_CAP, schema_in_system=True,
            )
        except RuntimeError as exc:  # not cached: a resume asks again
            logger.warning("window %d %s failed: %s", window.index, label, exc)
            window.record["errors"].append(f"{label}: {exc}")
            reply = {}
        if "verdict" not in reply:
            self.stats["judge.failed"] += 1
            return None
        self.stats[f"verdict.{reply['verdict']}"] += 1
        return reply["verdict"]

    def _judge(
        self, window: _Window, edges: list[dict], roles: dict[str, str]
    ) -> list[dict]:
        accepted = []
        for number, edge in enumerate(edges, start=1):
            verdict = flipped_verdict = None
            flip_asked = False
            if self.options.judge:
                verdict = self._judge_one(
                    window, edge, edge["surface_source"], edge["surface_target"], f"E{number}"
                )
                reverse_problem = rules.edge_problem(
                    edge["target"], edge["relation"], edge["source"],
                    roles.get(name_key(edge["source"])),
                )
                if rules.should_flip(edge["relation"], verdict) and reverse_problem is None:
                    self.stats["flips.tried"] += 1
                    flip_asked = True
                    flipped_verdict = self._judge_one(
                        window, edge, edge["surface_target"], edge["surface_source"],
                        f"E{number} flip",
                    )
            outcome = rules.settle(
                edge["relation"], edge["match"], self.options.judge, verdict, flipped_verdict
            )
            edge.update(verdict=verdict, flipped_verdict=flipped_verdict, verification=None)
            if outcome is None:
                # A failed call leaves the edge undecided, which is not a rejection
                failed = self.options.judge and (
                    verdict is None or (flip_asked and flipped_verdict is None)
                )
                self.stats[f"dropped.judge {'call failed' if failed else 'rejected'}"] += 1
                continue
            flipped, verification = outcome
            if flipped:
                self.stats["flips.accepted"] += 1
                for a, b in (("source", "target"), ("surface_source", "surface_target")):
                    edge[a], edge[b] = edge[b], edge[a]
            edge["verification"] = verification
            edge["confidence"] = rules.CONFIDENCE[verification]
            accepted.append(edge)
        return accepted

    # --- one document -------------------------------------------------------------

    def _extract(self, plan: DocumentPlan) -> tuple[
        list[_Window], dict[str, _Entity], list[dict], _Nodes, dict[str, str],
        dict[str, int], list[tuple[str, str, str, set[int]]],
    ]:
        """Names, then which of them are one node, then relations between the nodes."""
        windows = [
            _Window(plan, index, self.options, self.model) for index in range(len(plan.windows))
        ]
        # Known from the text alone, so every window sees the same aliases
        acronyms = [
            pair for units in plan.windows for u in units for pair in rules.find_acronyms(u.text)
        ]
        tagged: dict[tuple[int, str], rules.TaggedTerms] = {}
        # The names prompt asks to skip authors, and Qwen3 still lists them from cover slides
        people = rules.person_keys(u.text for units in plan.windows for u in units)
        for window in windows:
            draft = self._draft(window)
            for unit in window.units:
                window.record["segments"][unit.tag] = record = {
                    "chunk_id": unit.chunk_id, "page": unit.page
                }
                terms = self._names(window, unit, draft)
                self.stats["names.MATCH"] += len(terms.accepted)
                self.stats["names.NON_MATCH"] += len(terms.ungrounded)
                self.stats["names.STRUCTURAL"] += len(terms.structural)
                self.stats["names.CODE"] += len(terms.code)
                self.stats["names.NOISE"] += len(terms.noise)
                self._refine(window, unit, terms)
                authors = [t for t in terms.accepted if rules.is_person(t["name"], people)]
                for term in authors:
                    terms.accepted.remove(term)
                    terms.noise.append(term["name"])
                self.stats["names.PERSON"] += len(authors)
                record.update(asdict(terms))  # raw extraction roles stay in the checkpoint
                tagged[window.index, unit.tag] = terms
                acronyms += terms.acronyms
            window.save("names")

        aliases = rules.alias_map(acronyms)
        entities: dict[str, _Entity] = {}

        def entity(name: str) -> _Entity:
            long = aliases.get(name_key(name), name)
            return entities.setdefault(name_key(long), _Entity(long))

        def mention(unit: Unit, name: str, role: str) -> None:
            line = next(
                (ln for ln in unit.text.split("\n") if rules.contains(ln, name)), None
            )
            record = {
                "page": unit.page, "surface": name, "role": role, "path": unit.section_path,
                "line": None if unit.diagram else line,
            }
            found = entity(name)
            found.roles[role] += 1
            if not any(
                (m["page"], m["surface"]) == (record["page"], name) for m in found.mentions
            ):
                found.mentions.append(record)

        for window in windows:
            for unit in window.units:
                for term in tagged[window.index, unit.tag].accepted:
                    mention(unit, term["name"], term["role"])
        # A heading can be an endpoint, so it has to be matched like any other name
        for window in windows:
            for unit in window.units:
                if unit.diagram:
                    continue
                for name in rules.endpoint_names(unit.section_path, unit.text):
                    if rules.is_person(name, people):
                        continue
                    found = entity(name)
                    found.heading = found.heading or {
                        "page": unit.page, "path": unit.section_path,
                        "line": next(
                            (ln for ln in unit.text.split("\n") if rules.contains(ln, name)), None
                        ),
                    }
        for long in aliases.values():
            if (key := name_key(long)) in entities:
                entities[key].name = long

        final, node_ids, decisions = self._resolve(plan, windows, entities)
        forms: dict[str, set[str]] = {}
        for key, found in entities.items():
            spellings_of = forms.setdefault(name_key(final[key]), {final[key]})
            spellings_of.update([found.name, *(m["surface"] for m in found.mentions)])
        for short, long in aliases.items():
            if (key := name_key(long)) in final:
                forms[name_key(final[key])].add(short)
        nodes = _Nodes(aliases, final, forms)
        for window in windows:
            window.save("merged")

        roles: dict[str, str] = {}
        for window in windows:
            for unit in window.units:
                for term in tagged[window.index, unit.tag].accepted:
                    key = nodes.key(term["name"])
                    roles.setdefault(key, term["role"])
                    if term["role"] == "property":
                        roles[key] = "property"

        edges: list[dict] = []
        for window in windows:
            candidates: dict[tuple, tuple[Unit, dict]] = {}
            drops: list[dict] = []
            for unit in window.units:
                if unit.diagram:
                    continue
                terms = tagged[window.index, unit.tag]
                names = [t["name"] for t in terms.accepted]
                names += [
                    n for n in rules.endpoint_names(unit.section_path, unit.text)
                    if not rules.is_person(n, people)
                ]
                replies = self._relations(window, unit, nodes.offered(names))
                local: dict[str, str] = {}
                for t in terms.accepted:
                    if local.get(key := nodes.key(t["name"])) != "property":
                        local[key] = t["role"]
                for edge in self._candidate_edges(
                    unit, replies, nodes, {**roles, **local}, drops
                ):
                    ends = [name_key(edge["source"]), name_key(edge["target"])]
                    if edge["relation"] in SYMMETRIC_RELATIONS:
                        ends.sort()
                    # One judge call per distinct edge on a page
                    candidates.setdefault((ends[0], edge["relation"], ends[1], unit.page), (unit, edge))
            window.save("relations")
            accepted = self._judge(window, [edge for _, edge in candidates.values()], roles)
            by_tag = {u.tag: u for u in window.units}
            for edge in accepted:
                # An endpoint that came from a heading needs a mention to exist as a node
                for name in (edge["surface_source"], edge["surface_target"]):
                    if not any(
                        m["page"] == edge["page"] for m in entity(name).mentions
                    ):
                        mention(by_tag[edge["tag"]], name, "concept")
            edges += accepted
            window.record["edges"] = [edge for _, edge in candidates.values()]
            window.record["dropped"] = drops
            window.save("judged")

        spellings = {name_key(short): short for _, short in acronyms}
        return windows, entities, edges, nodes, spellings, node_ids, decisions

    # --- entity resolution ----------------------------------------------------------

    def _merge_call(self, window: _Window, label: str, first: tuple, second: tuple) -> str | None:
        context = "\n".join(f"- [{where}] {line}" for _, where, line in (first, second))
        user = f"Slides:\n{context}\n\nName 1: {first[0]}\nName 2: {second[0]}"
        try:
            reply = self._ask(
                window, label, schemas.MergeOutput, prompts.GRAPH_MERGE_SYSTEM, user,
                _VERDICT_CAP, schema_in_system=True,
            )
        except RuntimeError as exc:
            logger.warning("%s failed: %s", label, exc)
            window.record["errors"].append(f"{label}: {exc}")
            return None
        return reply.get("verdict")

    def _resolve(
        self, plan: DocumentPlan, windows: list[_Window], entities: dict[str, _Entity]
    ) -> tuple[dict[str, str], dict[str, int], list[tuple[str, str, str, set[int]]]]:
        """(name key -> node name, existing node ids, judge decisions) for the entities."""
        window = windows[0]  # holds the merge replies of the whole document
        with get_db_session() as session:
            repo = GraphRepository(session)
            found = repo.get_entities_outside_document(plan.course_id, plan.document_id)
            existing = [
                (name, aliases, m.source_document_id, m.source_page, m.section_path, m.evidence)
                for _, name, aliases, m in found
            ]
            node_ids = {name_key(name): node_id for node_id, name, _, _ in found}

        # Exact names and unambiguous aliases need no judge
        owners: dict[str, set[str]] = {}
        for name, aliases, *_ in existing:
            for form in (name, *aliases):
                owners.setdefault(name_key(form), set()).add(name)
        final: dict[str, str] = {}
        for key in entities:
            if len(owners.get(key, ())) == 1:
                final[key] = next(iter(owners[key]))

        new = [key for key in entities if key not in final]
        names = [entities[k].name for k in new] + [name for name, *_ in existing]
        if not new or len(names) < 2:
            final.update({key: entities[key].name for key in new})
            return final, node_ids, []

        def evidence(index: int) -> tuple[str, str, str]:
            if index < len(new):
                found = entities[new[index]]
                m = found.mentions[0] if found.mentions else found.heading
                page, path, line = m["page"], m["path"], m["line"]
            else:
                _, _, _, page, path, line = existing[index - len(new)]
            return names[index], f"slide {page} | {display_name(path or '')}", line or names[index]

        # Every spelling of a name can be one side of an "A (B)" in the text
        forms = [
            [entities[k].name, *(m["surface"] for m in entities[k].mentions)] for k in new
        ] + [[name, *aliases] for name, aliases, *_ in existing]
        texts = [u.text for units in plan.windows for u in units if not u.diagram]
        pairs = [p for p in rules.linked_pairs(texts, forms) if p[0] < len(new)]
        similarity = None
        if self.options.merge_strategy == "e5":
            vectors = self.clients.embed(names)
            similarity = [[sum(x * y for x, y in zip(a, b)) for b in vectors] for a in vectors]
            nearest = rules.merge_candidates(names, similarity, range(len(new)), self.merge_top_k)
            # A heading-only name is paired only when the text links it
            unused = {i for i, key in enumerate(new) if not entities[key].mentions}
            nearest = [p for p in nearest if not unused.intersection(p)]
            pairs = list(dict.fromkeys([*pairs, *nearest]))
        self.stats["merge.candidates"] += len(pairs)

        same: list[tuple[int, int]] = []
        # Two existing nodes are never joined by building another document
        apart = {(i, j) for i in range(len(new), len(names)) for j in range(i + 1, len(names))}
        decisions = []
        for i, j in pairs:
            with get_db_session() as session:
                known = GraphRepository(session).get_er_decision(
                    plan.course_id, names[i], names[j]
                )
                verdict = known.verdict if known and known.llm_model == self.model else None
            if verdict is None:
                first, second = evidence(i), evidence(j)
                answers = [self._merge_call(window, f"merge {i}-{j} a", first, second)]
                # A merge needs SAME both ways, so anything else is already decided
                if answers[0] == "SAME":
                    answers.append(self._merge_call(window, f"merge {i}-{j} b", second, first))
                elif answers[0] is not None:
                    self.stats["merge.short_circuit"] += 1
                verdict = None if None in answers else answers[-1]
                if answers[0] == "SAME" and verdict not in (None, "SAME"):
                    verdict = "UNSURE"
                window.record.setdefault("merges", []).append({
                    "pair": f"{i}-{j}", "first": names[i], "second": names[j],
                    "similarity": round(similarity[i][j], 3) if similarity else None,
                    "answers": answers, "verdict": verdict,
                })
                if verdict is None:
                    self.stats["merge.failed"] += 1
                    apart.add((i, j))
                    continue
            self.stats[f"merge.{verdict}"] += 1
            if verdict == "SAME":
                same.append((i, j))
            else:
                apart.add((i, j))
            documents = {plan.document_id}
            documents |= {existing[k - len(new)][2] for k in (i, j) if k >= len(new)}
            decisions.append((names[i], names[j], verdict, documents))

        labels = rules.cluster(len(names), same, apart)
        for label in set(labels):
            members = [i for i, other in enumerate(labels) if other == label]
            old = [i for i in members if i >= len(new)]
            chosen = names[old[0]] if old else min(
                (names[i] for i in members),
                key=lambda n: (-len(entities[name_key(n)].mentions), -len(n), n),
            )
            final.update({new[i]: chosen for i in members if i < len(new)})
        return final, node_ids, decisions

    # --- publish ----------------------------------------------------------------------

    def _publish(
        self,
        plan: DocumentPlan,
        entities: dict[str, _Entity],
        edges: list[dict],
        aliases: dict[str, str],
        spellings: dict[str, str],
        final: dict[str, str],
        node_ids: dict[str, int],
        decisions: list[tuple[str, str, str, set[int]]],
    ) -> None:
        """Replace the document's graph in one transaction."""
        abbreviations = set(aliases)
        with get_db_session() as session:
            repo = GraphRepository(session)
            repo.remove_document_graph(plan.document_id, keep_windows=True)
            clusters: dict[str, list[str]] = {}
            for key in entities:
                clusters.setdefault(name_key(final[key]), []).append(key)
            # A heading no edge used is not a node, unless it names one that is mentioned
            clusters = {
                target: members for target, members in clusters.items()
                if any(entities[key].mentions for key in members)
            }

            nodes = {}
            for target, members in clusters.items():
                canonical = final[members[0]]
                # By id: removing this document may just have renamed the existing node
                node = (
                    repo.get_node_by_id(plan.course_id, node_ids[target])
                    if target in node_ids
                    else repo.get_node(plan.course_id, canonical)
                )
                if node is None and len(found := repo.find_nodes(plan.course_id, canonical)) == 1:
                    node = found[0]
                if node is None:
                    types = Counter(
                        ROLE_NODE_TYPES.get(role, "concept")
                        for key in members
                        for role, count in entities[key].roles.items()
                        for _ in range(count)
                    )
                    kind = min(types, key=lambda t: (-types[t], t)) if types else "concept"
                    node = repo.get_or_create_node(plan.course_id, kind, canonical)
                else:
                    repo.mark_stale(node)
                for key in members:
                    nodes[key] = node
                    for m in entities[key].mentions:
                        repo.add_mention(
                            node, plan.document_id, m["page"], m["surface"],
                            ROLE_NODE_TYPES.get(m["role"], "concept"),
                            section_path=m["path"], evidence=m["line"],
                        )
                    forms = [entities[key].name, *(m["surface"] for m in entities[key].mentions)]
                    for form in dict.fromkeys(forms):
                        if name_key(form) != node.name_key:
                            kind = "abbreviation" if name_key(form) in abbreviations else "synonym"
                            if rules.squash(form) == rules.squash(node.canonical_name):
                                kind = "surface"
                            repo.add_alias(node, form, kind, plan.document_id)
            for short, long in aliases.items():
                if (key := name_key(long)) in nodes and short != nodes[key].name_key:
                    repo.add_alias(
                        nodes[key], spellings.get(short, short), "abbreviation", plan.document_id
                    )

            stored: set[int] = set()
            for edge in edges:
                ends = [
                    nodes[_entity_key(edge[side], aliases)]
                    for side in ("surface_source", "surface_target")
                ]
                if ends[0].id == ends[1].id:
                    self.stats["dropped.self-loop after merge"] += 1
                    continue
                stored.add(
                    repo.add_edge(
                        plan.course_id, ends[0].id, ends[1].id, edge["relation"],
                        edge["evidence"], edge["confidence"], edge["verification"],
                        plan.document_id, edge["page"], edge["section_path"],
                    ).id
                )
            for first, second, verdict, documents in decisions:
                if name_key(first) != name_key(second):
                    repo.save_er_decision(
                        plan.course_id, first, second, verdict, self.model, documents
                    )
            repo.prune_course_graph(plan.course_id)
            self.stats["nodes.published"] += len({n.id for n in nodes.values()})
            self.stats["edges.published"] += len(stored)

    def build_document(self, plan: DocumentPlan) -> bool:
        """Extract, resolve and publish one document. False if nothing was published."""
        if not plan.windows:
            logger.warning("Document %d has no text segments: nothing to build", plan.document_id)
            return False
        windows, entities, edges, nodes, spellings, node_ids, decisions = self._extract(plan)
        self._publish(
            plan, entities, edges, nodes.aliases, spellings, nodes.final, node_ids, decisions
        )
        for window in windows:
            window.save("published")
        return True

    def describe_course(self, course_id: int) -> None:
        """Description and embedding of every node that has none, one transaction each."""
        with get_db_session() as session:
            repo = GraphRepository(session)
            pending = [
                (node.id, node.canonical_name, repo.get_node_lines(node.id))
                for node in repo.get_undescribed_nodes(course_id)
            ]
        for number, (node_id, name, lines) in enumerate(pending, start=1):
            description = None
            if lines:
                source = "\n".join(lines)
                system = (
                    f"{prompts.GRAPH_DESCRIPTION_SYSTEM} {prompts.ocr_language_directive(source)}"
                )
                user = f"Term: {name}\n\nSlide lines:\n" + "\n".join(f"- {ln}" for ln in lines)
                self.stats["descriptions.calls"] += 1
                started = time.perf_counter()
                try:
                    reply = self.clients.structured(
                        schemas.DescriptionOutput,
                        [SystemMessage(content=system), HumanMessage(content=user)],
                        max_tokens=_DESCRIPTION_CAP,
                    )
                    description = unicodedata.normalize("NFC", reply.description).strip()
                except RuntimeError as exc:
                    logger.warning("No description for %r: %s", name, exc)
                    self.stats["descriptions.failed"] += 1
                self.stats["descriptions.seconds"] += time.perf_counter() - started
                if description and prompts.drifted_to_chinese(description, source):
                    logger.warning("Dropped a description of %r that drifted into Chinese", name)
                    description = None
                    self.stats["descriptions.failed"] += 1
            vector = self.clients.embed([f"{name}: {description}" if description else name])[0]
            with get_db_session() as session:
                GraphRepository(session).set_description(node_id, description, vector)
            self.stats["descriptions.written"] += description is not None
            logger.info("description %d/%d", number, len(pending))


def format_outcomes(stats: Counter) -> str:
    """What was stored and lost, with refusals apart from failed calls."""
    filtered = sum(
        count for key, count in stats.items()
        if key.startswith("dropped.") and not key.startswith("dropped.judge")
        and key != "dropped.self-loop after merge"
    )
    return (
        f"Edges: {stats['edges.published']} published, {filtered} dropped by filters, "
        f"{stats['dropped.self-loop after merge']} self-loop(s) after merging\n"
        f"Judge: {stats['dropped.judge rejected']} edge(s) rejected, "
        f"{stats['dropped.judge call failed']} dropped because a call failed\n"
        f"Merge: {stats['merge.SAME']} SAME, {stats['merge.DISTINCT']} DISTINCT, "
        f"{stats['merge.UNSURE']} UNSURE, {stats['merge.failed']} undecided because a call failed\n"
        f"Descriptions: {stats['descriptions.written']} written, "
        f"{stats['descriptions.failed']} failed, {stats['descriptions.calls']} LLM call(s), "
        f"{stats['descriptions.seconds']:.0f}s"
    )


def build_course_graph(
    course_code: str,
    document_id: int | None = None,
    options: BuildOptions = BuildOptions(),
    clients: Clients | None = None,
) -> Counter:
    """Build or rebuild the graph of a course (or one of its documents)."""
    builder = GraphBuilder(options, clients)
    plans = load_plans(course_code, document_id, options, builder.clients.count)
    for plan in plans:
        logger.info("Building the graph of document %d (%s)", plan.document_id, plan.file_name)
        if builder.build_document(plan):
            builder.stats["documents.published"] += 1
    if plans:
        builder.describe_course(plans[0].course_id)
    for key, value in sorted(builder.stats.items()):
        logger.info("%-45s %d", key, value)
    return builder.stats
