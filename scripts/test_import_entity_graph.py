"""The Entity-Chunk loader on a made-up export: DB, fake embedder, throwaway course."""

import json
import tempfile
import uuid
from pathlib import Path

from sqlalchemy import select

from app.database.models.document import Course
from app.database.models.graph import GraphNode, GraphNodeAlias, GraphNodeMention
from app.database.repositories.chunk_repo import ChunkRepository
from app.database.repositories.course_repo import CourseRepository
from app.database.repositories.document_repo import DocumentRepository
from app.database.session import get_db_session
from scripts import import_entity_graph as loader

PREFIX = "ZZ_IMPORT_"
# Glued words, as PDF extraction leaves them
PAGES = {
    1: "## Stack\n\nTS. Trần Văn Mẫu\nNgăn xếp (stack) lưu dữliệu theo LIFO, khác A*",
    2: "## Queue\n\nHàng đợi (queue) theo FIFO, khác ngăn xếp",
    3: "## Ví dụ\n\nStack và Queue là cấu trúc tuyến tính",
}
FAILED: list[str] = []


def check(label: str, ok: bool) -> None:
    print(f"{'PASS' if ok else 'FAIL'} {label}")
    if not ok:
        FAILED.append(label)


def embed(texts: list[str]) -> list[list[float]]:
    return [[1.0] + [0.0] * 383 for _ in texts]


def new_course() -> tuple[str, int]:
    code = f"{PREFIX}{uuid.uuid4().hex[:8]}"
    with get_db_session() as session:
        course = CourseRepository(session).get_or_create(code=code, name=code)
        doc = DocumentRepository(session).create_document(
            course.id, "Bài 1.pdf", "x", "pdf", uuid.uuid4().hex
        )
        for number, text in PAGES.items():
            DocumentRepository(session).add_page(doc.id, number, text)
            ChunkRepository(session).create_chunk(doc.id, course.id, number, number, text)
        return code, doc.id


def export(shift: int = 0, filename: str = "slides/Bài 1.pdf") -> loader.Export:
    ids = {n: f"c::d::p{n:03d}" for n in PAGES}
    return loader.Export.model_validate({
        "chunks": [{"chunk_id": ids[n], "doc_filename": filename, "page": n + shift,
                    "noise_dropped": ["A*"] if n == 1 else []} for n in PAGES],
        "nodes": [
            {"name": "stack", "aliases": ["ngăn xếp", "Stack"], "chunk_ids": list(ids.values()),
             "roles": {"method": 2, "concept": 1}},
            {"name": "queue", "aliases": ["hàng đợi", "cấu trúc tuyến tính"],
             "chunk_ids": [ids[2], ids[3]]},
            {"name": "dữ liệu", "chunk_ids": [ids[1]]},
            {"name": "Ví dụ", "chunk_ids": [ids[3]]},
            {"name": "Khoa ABC", "chunk_ids": [ids[1]]},
            {"name": "Trần Văn Mẫu", "chunk_ids": [ids[1]]},
        ],
    })


def rows(code: str, model: type) -> list:
    with get_db_session() as session:
        course = CourseRepository(session).get_by_code(code)
        return list(session.scalars(select(model).where(model.course_id == course.id)))


def test_load() -> None:
    code, document_id = new_course()
    overrides = {"drop_entities": ["khoa abc"], "drop_spellings": ["không có"],
                 "restore_terms": ["A*"]}
    plan = loader.plan_course("c", export(), code, overrides)
    check("planning writes nothing", not rows(code, GraphNode))
    check("an override drops an entity and a stale override is reported",
          "khoa abc" not in plan.nodes and plan.unused_overrides == 1
          and plan.stats["entities.dropped_by_override"] == 1)
    check("a structural label is not loaded",
          "ví dụ" not in plan.nodes and plan.stats["entities.no_usable_name"] == 1)
    check("glued words in the page still match the clean term",
          "dữ liệu" in plan.nodes and plan.match_rate == 1.0)
    check("co-occurrence is derived from shared pages", loader.cooccurrence_pairs(plan) == 1)
    check("a person named on a page is never loaded",
          "trần văn mẫu" not in plan.nodes and plan.stats["entities.dropped_person_name"] == 1)
    check("a term wrongly dropped as noise can be restored from its chunks",
          [p for _, p, _ in plan.nodes["a*"].mentions] == [1])
    check("the most frequent role decides the node type", plan.nodes["stack"].node_type == "method")
    check("a good plan is not refused", loader.refusal(plan, 0.8, False) is None)

    loader.apply_course(plan, embed)
    nodes = {n.name_key: n for n in rows(code, GraphNode)}
    mentions = rows(code, GraphNodeMention)
    check("nodes are written with an embedding and their source",
          set(nodes) == {"stack", "queue", "dữ liệu", "a*"}
          and all(n.embedding is not None and n.metadata_json == loader.SOURCE_TAG
                  for n in nodes.values()))
    check("mentions link to (document, page) with the line as evidence",
          {m.source_page for m in mentions if m.node_id == nodes["stack"].id} == {1, 2, 3}
          and all(m.source_document_id == document_id and m.evidence for m in mentions))
    check("other spellings become aliases",
          {"ngăn xếp", "hàng đợi"} <= {a.alias_key for a in rows(code, GraphNodeAlias)})

    check("a second load without --replace is refused",
          "--replace" in (loader.refusal(plan, 0.8, False) or ""))
    before = (len(rows(code, GraphNode)), len(mentions))
    loader.apply_course(loader.plan_course("c", export(), code, overrides), embed)
    check("replacing gives the same graph, not a doubled one",
          (len(rows(code, GraphNode)), len(rows(code, GraphNodeMention))) == before)


def test_refusals() -> None:
    code, _ = new_course()
    shifted = loader.plan_course("c", export(shift=1), code, {})
    reason = loader.refusal(shifted, 0.8, False) or ""
    check("shifted page numbers are refused, and the offset is visible",
          "page numbering" in reason
          and shifted.stats["pages.match_at_offset_-1"] > shifted.stats["pages.verified"])
    other = loader.plan_course("c", export(filename="Khác.pdf"), code, {})
    check("a document that is not ingested is refused by name",
          "Khác.pdf" in (loader.refusal(other, 0.8, False) or ""))
    absent = loader.plan_course("c", export(), "ZZ_IMPORT_absent", {})
    check("an unknown course is refused",
          "course not found" in (loader.refusal(absent, 0.8, False) or ""))


def test_dropped_spelling() -> None:
    code, _ = new_course()
    data = export()
    data.nodes[1] = data.nodes[1].model_copy(
        update={"aliases": ["Stack và Queue là"], "chunk_ids": ["c::d::p003"], "name": "vắng mặt"}
    )
    plan = loader.plan_course("c", data, code, {"drop_spellings": ["Stack và Queue là"]})
    check("a page that only had a dropped spelling is not linked",
          "vắng mặt" not in plan.nodes and plan.stats["pages.only_a_dropped_spelling"] == 1)


def test_files() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "mon_a"
        folder.mkdir()
        (folder / loader.EXPORT_NAME).write_text(json.dumps({"nodes": []}), encoding="utf-8")
        check("exports are discovered one folder per course",
              [slug for slug, _ in loader.discover(Path(tmp))] == ["mon_a"])
        (Path(tmp) / "manifest.json").write_text(
            json.dumps([{"course_slug": "mon_b", "output_json": "/content/x.json"},
                        {"course_slug": "../outside"}]), encoding="utf-8")
        check("the manifest names the courses; its paths are never followed",
              loader.discover(Path(tmp)) == [("mon_b", Path(tmp) / "mon_b" / loader.EXPORT_NAME)])


def main() -> None:
    try:
        for test in (test_load, test_refusals, test_dropped_spelling,
                     test_files):
            print(f"--- {test.__name__}")
            test()
    finally:
        with get_db_session() as session:
            for course in session.scalars(select(Course).where(Course.code.startswith(PREFIX))):
                session.delete(course)
    if FAILED:
        raise SystemExit(f"{len(FAILED)} check(s) failed: {FAILED}")
    print("Entity-Chunk loader checks PASSED.")


if __name__ == "__main__":
    main()
