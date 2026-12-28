"""Load a Colab Entity-Chunk export into the local graph tables. Dry run unless --apply.

    python -X utf8 -m scripts.import_entity_graph inspect DIR
    python -X utf8 -m scripts.import_entity_graph load DIR [--apply] [--replace]
        [--overrides FILE] [--course-map slug=CODE ...] [--min-match 0.8]

Input (the `entity_chunk_dedup_v3_multicourse` export): DIR/manifest.json lists the courses;
DIR/<course_slug>/entity_chunk_dedup.json holds
    {"chunks": [{"chunk_id", "doc_filename", "page", "noise_dropped"}],
     "nodes":  [{"name", "aliases", "roles": {role: count}, "chunk_ids"}]}
Other keys are ignored, including the Colab paths in the manifest.

Each course must already be ingested locally (code = slug, or --course-map). Links are
stored per (document, page), so an entity's chunks are the local chunks of those pages.
Co-occurrence is not stored: it follows from the mentions. Names of people found on the
cover pages are never loaded. --overrides takes, per course slug:
    {"drop_entities": [...], "drop_spellings": [...], "restore_terms": [...]}
"""

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ValidationError
from sqlalchemy import func, select

from app.core.graph_schema import MAX_NAME_CHARS, ROLE_NODE_TYPES, display_name, name_key
from app.database.models.graph import GraphNode
from app.database.repositories.chunk_repo import ChunkRepository
from app.database.repositories.course_repo import CourseRepository
from app.database.repositories.document_repo import DocumentRepository
from app.database.repositories.graph_repo import GraphRepository
from app.database.session import get_db_session
from app.ingestion import graph_rules as rules

EXPORT_NAME = "entity_chunk_dedup.json"
SOURCE_TAG = {"source": "colab_entity_chunk"}


class ChunkRef(BaseModel):
    chunk_id: str
    doc_filename: str
    page: int
    noise_dropped: list[str] = []  # where restore_terms looks


class Entity(BaseModel):
    name: str
    aliases: list[str] = []
    chunk_ids: list[str]
    roles: dict[str, int] = {}


class Export(BaseModel):
    chunks: list[ChunkRef]
    nodes: list[Entity]


@dataclass(slots=True)
class Node:
    name: str
    node_type: str = "concept"
    # (document id, page, spelling) -> line of the page that holds it, if any
    mentions: dict[tuple[int, int, str], str | None] = field(default_factory=dict)
    forms: dict[str, None] = field(default_factory=dict)  # ordered set of spellings


@dataclass(slots=True)
class Plan:
    slug: str
    course_id: int | None = None
    documents: set[int] = field(default_factory=set)
    nodes: dict[str, Node] = field(default_factory=dict)
    stats: Counter = field(default_factory=Counter)
    missing_documents: list[str] = field(default_factory=list)
    unused_overrides: int = 0

    @property
    def match_rate(self) -> float:
        checked = self.stats["pages.verified"] + self.stats["pages.unverified"]
        return self.stats["pages.verified"] / checked if checked else 0.0


def _file_key(name: str) -> str:
    base = PurePosixPath(name.replace("\\", "/")).name
    return unicodedata.normalize("NFC", base).lower()


def _key_or_none(name: str) -> str | None:
    shown = display_name(name)
    return name_key(shown) if shown and len(shown.lower()) <= MAX_NAME_CHARS else None


def discover(directory: Path) -> list[tuple[str, Path]]:
    """(slug, export file) per course, as listed by the manifest when there is one."""
    manifest = directory / "manifest.json"
    if not manifest.exists():
        return [(p.parent.name, p) for p in sorted(directory.glob(f"*/{EXPORT_NAME}"))]
    slugs = [row["course_slug"] for row in json.loads(manifest.read_text(encoding="utf-8"))]
    # A slug is a folder name, never a path
    return [(s, directory / s / EXPORT_NAME) for s in slugs if Path(s).name == s]


def plan_course(slug: str, export: Export, code: str, overrides: dict) -> Plan:
    """What loading this course would store. Reads only."""
    with get_db_session() as session:
        course = CourseRepository(session).get_by_code(code)
        if course is None:
            return Plan(slug)
        documents = {_file_key(d.file_name): d.id for d in course.documents}
        pages: dict[tuple[int, int], str] = {}
        chunk_pages: set[tuple[int, int]] = set()
        for document_id in documents.values():
            for page in DocumentRepository(session).get_pages_for_document(document_id):
                pages[document_id, page.page_number] = page.content_markdown
            for chunk in ChunkRepository(session).get_chunks_for_document(document_id):
                chunk_pages.add((document_id, chunk.page_number))
        course_id = course.id
    plan = build_plan(slug, export, documents, pages, chunk_pages, overrides)
    plan.course_id = course_id
    return plan


def build_plan(
    slug: str,
    export: Export,
    documents: dict[str, int],
    pages: dict[tuple[int, int], str],
    chunk_pages: set[tuple[int, int]],
    overrides: dict,
) -> Plan:
    """Match an export to the local documents and pages (no DB)."""
    plan = Plan(slug)
    drop_entities = {_key_or_none(n) for n in overrides.get("drop_entities", [])}
    drop_spellings = {_key_or_none(n) for n in overrides.get("drop_spellings", [])}
    used: set[str] = set()

    where: dict[str, tuple[int, int]] = {}
    missing: set[str] = set()
    for chunk in export.chunks:
        document_id = documents.get(_file_key(chunk.doc_filename))
        if document_id is None:
            missing.add(PurePosixPath(chunk.doc_filename).name)
            continue
        plan.documents.add(document_id)
        where[chunk.chunk_id] = (document_id, chunk.page)
    plan.missing_documents = sorted(missing)

    entities = list(export.nodes)
    for term in overrides.get("restore_terms", []):
        found_in = [c.chunk_id for c in export.chunks if term in c.noise_dropped]
        if found_in:
            entities.append(Entity(name=term, chunk_ids=found_in))
            plan.stats["entities.restored_from_noise"] += 1
        else:
            plan.unused_overrides += 1

    known = {c.chunk_id for c in export.chunks}
    people = rules.person_keys(pages.values())
    for entity in entities:
        plan.stats["entities.read"] += 1
        forms = list(dict.fromkeys(display_name(f) for f in [entity.name, *entity.aliases]))
        keys = {_key_or_none(f) for f in forms}
        if hit := keys & drop_entities:
            used |= hit
            plan.stats["entities.dropped_by_override"] += 1
            continue
        if any(rules.is_person(f, people) for f in forms):
            plan.stats["entities.dropped_person_name"] += 1
            continue
        used |= keys & drop_spellings
        removed = [f for f in forms if _key_or_none(f) in drop_spellings]
        kept = [
            f for f in forms
            if _key_or_none(f) and f not in removed and not rules.is_structural_label(f)
        ]
        if not kept:
            plan.stats["entities.no_usable_name"] += 1
            continue
        plan.stats["chunk_ids.unknown"] += sum(c not in known for c in entity.chunk_ids)
        places = sorted({where[c] for c in entity.chunk_ids if c in where})
        if not places:
            plan.stats["entities.no_local_page"] += 1
            continue

        role = max(entity.roles, key=entity.roles.get, default=None)
        key = name_key(kept[0])
        node = plan.nodes.get(key)
        if node is None:
            node = Node(kept[0], ROLE_NODE_TYPES.get(role, "concept"))
        for document_id, number in places:
            text = pages.get((document_id, number), "")
            found = [f for f in kept if rules.contains(text, f)]
            # The page only had a spelling that was judged to be something else
            if not found and any(rules.contains(text, f) for f in removed):
                plan.stats["pages.only_a_dropped_spelling"] += 1
                continue
            plan.stats["pages.verified" if found else "pages.unverified"] += 1
            if (document_id, number) not in chunk_pages:
                plan.stats["pages.without_local_chunk"] += 1
            # A page-number error shows up as a better match one page away
            for offset in (-1, 1):
                nearby = pages.get((document_id, number + offset), "")
                if any(rules.contains(nearby, f) for f in kept):
                    plan.stats[f"pages.match_at_offset_{offset:+d}"] += 1
            for spelling in found or [kept[0]]:
                line = next((ln for ln in text.split("\n") if rules.contains(ln, spelling)), None)
                node.mentions[document_id, number, spelling] = line
        if not node.mentions:
            continue
        if key in plan.nodes:
            plan.stats["entities.merged_by_local_name_key"] += 1
        plan.nodes[key] = node
        node.forms.update(dict.fromkeys(kept))

    plan.unused_overrides += len((drop_entities | drop_spellings) - used - {None})
    return plan


def cooccurrence_pairs(plan: Plan, min_pages: int = 2) -> int:
    on_page: dict[tuple[int, int], set[str]] = {}
    for key, node in plan.nodes.items():
        for document_id, page, _ in node.mentions:
            on_page.setdefault((document_id, page), set()).add(key)
    pairs = Counter(p for keys in on_page.values() for p in combinations(sorted(keys), 2))
    return sum(n >= min_pages for n in pairs.values())


def refusal(plan: Plan, min_match: float, replace: bool) -> str | None:
    """Why this course must not be written, or None."""
    if plan.course_id is None:
        return "course not found: ingest its documents first"
    if plan.missing_documents:
        return f"not ingested: {', '.join(plan.missing_documents)}"
    if not plan.nodes:
        return "nothing to load"
    if plan.match_rate < min_match:
        return (f"only {plan.match_rate:.0%} of entity pages contain the entity "
                f"(minimum {min_match:.0%}): check page numbering and file names")
    with get_db_session() as session:
        existing = session.scalar(
            select(func.count()).select_from(GraphNode)
            .where(GraphNode.course_id == plan.course_id)
        )
    if existing and not replace:
        return f"the course already has {existing} graph node(s): pass --replace"
    return None


def apply_course(plan: Plan, embed: Callable[[list[str]], list[list[float]]]) -> Counter:
    """Write one course in one transaction, replacing the graph of its documents."""
    nodes = list(plan.nodes.values())
    vectors = embed([n.name for n in nodes])
    written: Counter = Counter()
    with get_db_session() as session:
        repo = GraphRepository(session)
        for document_id in plan.documents:
            repo.remove_document_graph(document_id, keep_windows=True)
        for item, vector in zip(nodes, vectors):
            node = repo.get_or_create_node(
                plan.course_id, item.node_type, item.name, metadata_json=dict(SOURCE_TAG)
            )
            if node.embedding is None:
                repo.set_description(node.id, node.description, vector)
            written["nodes"] += 1
            for (document_id, page, spelling), line in item.mentions.items():
                repo.add_mention(
                    node, document_id, page, spelling, item.node_type, evidence=line
                )
                written["mentions"] += 1
            for form in item.forms:
                if name_key(form) == node.name_key:
                    continue
                seen = {d for d, _, s in item.mentions if s == form}
                kind = "surface" if rules.squash(form) == rules.squash(node.canonical_name) else "synonym"
                for document_id in seen or {min(d for d, _, _ in item.mentions)}:
                    repo.add_alias(node, form, kind, document_id)
                    written["aliases"] += 1
        repo.prune_course_graph(plan.course_id)
    return written


def inspect(directory: Path) -> None:
    """Keys and types of the JSON files, never their values."""

    def shape(value, depth: int = 0) -> str:
        if isinstance(value, dict):
            if depth >= 2:
                return f"object({len(value)} keys)"
            return "{" + ", ".join(f"{k}: {shape(v, depth + 1)}" for k, v in value.items()) + "}"
        if isinstance(value, list):
            return f"list[{len(value)}] of {shape(value[0], depth) if value else '?'}"
        return type(value).__name__

    for path in sorted(directory.glob("*.json")) + [p for _, p in discover(directory)]:
        data = json.loads(path.read_text(encoding="utf-8"))
        print(f"{path.relative_to(directory)}: {shape(data)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=["inspect", "load"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--apply", action="store_true", help="write (default: dry run)")
    parser.add_argument("--replace", action="store_true",
                        help="replace the existing graph of the imported documents")
    parser.add_argument("--overrides", type=Path)
    parser.add_argument("--course-map", action="append", default=[], metavar="slug=CODE")
    parser.add_argument("--min-match", type=float, default=0.8)
    args = parser.parse_args()

    if args.action == "inspect":
        inspect(args.directory)
        return 0
    found = discover(args.directory)
    if not found:
        print(f"No */{EXPORT_NAME} under {args.directory}")
        return 1
    codes = dict(item.split("=", 1) for item in args.course_map)
    overrides = (json.loads(args.overrides.read_text(encoding="utf-8"))
                 if args.overrides else {})

    embed, failed = None, 0
    for slug, path in found:
        if not path.exists():
            print(f"{slug}: REFUSED, {path} is missing")
            failed += 1
            continue
        try:
            export = Export.model_validate_json(path.read_text(encoding="utf-8"))
        except ValidationError as exc:
            first = exc.errors()[0]
            print(f"{slug}: REFUSED, unexpected format at {first['loc']}: {first['msg']} "
                  "(run `inspect` and adjust the models)")
            failed += 1
            continue
        plan = plan_course(slug, export, codes.get(slug, slug), overrides.get(slug, {}))
        print(f"\n== {slug}: {len(plan.nodes)} node(s), page match {plan.match_rate:.0%}, "
              f"co-occurring pairs (>=2 pages) {cooccurrence_pairs(plan)}")
        for name, count in sorted(plan.stats.items()):
            print(f"   {name}: {count}")
        if plan.unused_overrides:
            print(f"   WARNING: {plan.unused_overrides} override(s) matched nothing")
        if reason := refusal(plan, args.min_match, args.replace):
            print(f"   REFUSED: {reason}")
            failed += 1
        elif not args.apply:
            print("   dry run: nothing written")
        else:
            if embed is None:
                from app.ingestion.vector_builder import get_embedder

                embed = get_embedder().embed_passages
            print(f"   written: {dict(apply_course(plan, embed))}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
