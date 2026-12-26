"""Verify atomic re-ingest, graph cleanup, rebuild_vectors headers, and opt-in image description.

Uses a throwaway course in PostgreSQL and removes it afterwards. No LLM and no OCR model needed.
"""

import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from sqlalchemy import select

from app.core.config import get_settings
from app.database.models.document import Chunk, Course, Document
from app.database.models.graph import (
    GraphBuildWindow,
    GraphEdge,
    GraphErDecision,
    GraphNode,
    GraphNodeAlias,
    GraphNodeMention,
)
from app.database.repositories.course_repo import CourseRepository
from app.database.repositories.document_repo import DocumentRepository
from app.database.repositories.graph_repo import GraphRepository
from app.database.session import get_db_session
from app.ingestion import ocr_processor, pipeline
from app.ingestion.hash_store import ImageCacheStore
from app.ingestion.vector_builder import get_embedder
from app.ingestion.vision_processor import SavedImage

COURSE = "ZZ_ATOMIC_TEST"
V1 = "# Stack\n\nA stack is a last-in first-out structure.\n"
V2 = "# Queue\n\nA queue is a first-in first-out structure.\n"


def _snapshot(document_id: int) -> tuple:
    with get_db_session() as session:
        repo = DocumentRepository(session)
        doc = repo.get_by_id(document_id)
        meta = repo.get_ingestion_metadata(document_id)
        chunks = session.scalars(
            select(Chunk).where(Chunk.document_id == document_id).order_by(Chunk.chunk_index)
        ).all()
        pages = [p.content_markdown for p in repo.get_pages_for_document(document_id)]
        return (
            doc.file_hash,
            [(c.id, c.content) for c in chunks],
            pages,
            (meta.status, meta.file_hash, meta.chunks_count),
        )


def _seed_graph(document_id: int) -> None:
    """A small graph, a merge decision and a checkpoint learned from this document."""
    with get_db_session() as session:
        doc = DocumentRepository(session).get_by_id(document_id)
        repo = GraphRepository(session)
        nodes = []
        for name in ("Stack", "LIFO"):
            node = repo.get_or_create_node(doc.course_id, "concept", name)
            repo.add_mention(node, document_id, 1, name, "concept")
            nodes.append(node)
        repo.add_alias(nodes[0], "ngăn xếp", "translation", document_id)
        repo.add_edge(
            doc.course_id, nodes[0].id, nodes[1].id, "has_property",
            "A stack is a last-in first-out structure.", 0.9, "supported", document_id, 1,
        )
        repo.save_er_decision(doc.course_id, "Stack", "LIFO", "DISTINCT", "fake", [document_id])
        repo.save_window(doc.course_id, document_id, 0, "v0", "0" * 64, "fake", "done", {})


def _graph_rows(document_id: int) -> tuple:
    """Every graph row of the document's course, by id."""
    with get_db_session() as session:
        course_id = DocumentRepository(session).get_by_id(document_id).course_id
        return tuple(
            sorted(session.scalars(select(model.id).where(model.course_id == course_id)))
            for model in (
                GraphNode, GraphEdge, GraphNodeMention,
                GraphNodeAlias, GraphErDecision, GraphBuildWindow,
            )
        )


def _expect_failure(path: Path, target: str, replacement) -> None:
    with patch.object(pipeline, target, replacement):
        try:
            pipeline.ingest_file(path, COURSE, "Name A")
        except RuntimeError as exc:
            assert "injected" in str(exc), exc
        else:
            raise AssertionError(f"Failure injected at {target} did not propagate")


def _fail(*args, **kwargs):
    raise RuntimeError("injected failure")


def _persist_then_fail(**kwargs):
    _real_persist(**kwargs)  # old rows are deleted and new rows flushed at this point
    raise RuntimeError("injected failure after inserts")


_real_persist = pipeline._persist_chunks


def _check_pipeline(tmp: Path) -> None:
    path = tmp / "atomic.md"
    path.write_text(V1, encoding="utf-8")

    # A new document that fails leaves a 'failed' record and no chunks
    _expect_failure(path, "get_embedder", _fail)
    with get_db_session() as session:
        doc_id = session.scalar(
            select(Document.id).join(Course).where(Course.code == COURSE)
        )
    _, chunks, _, meta = _snapshot(doc_id)
    assert chunks == [] and meta[0] == "failed"
    print("[1/5] Failed first ingest: recorded as failed, no chunks")

    res = pipeline.ingest_file(path, COURSE, "Name A")
    assert res.status == "completed" and res.document_id == doc_id and res.chunks_count > 0
    before = _snapshot(doc_id)
    _seed_graph(doc_id)
    graph = _graph_rows(doc_id)
    assert [len(rows) for rows in graph] == [2, 1, 2, 1, 1, 1], graph

    path.write_text(V2, encoding="utf-8")
    for label, target, replacement in [
        ("before the write transaction", "get_embedder", _fail),
        ("inside the write transaction", "_persist_chunks", _persist_then_fail),
    ]:
        _expect_failure(path, target, replacement)
        after = _snapshot(doc_id)
        assert after[:3] == before[:3], "old hash, chunks or pages changed"
        assert after[3] == ("failed", before[0], before[3][2])
        assert _graph_rows(doc_id) == graph, "a failed re-ingest changed the graph"
        print(f"[2/5] Failure {label}: old hash, chunks, pages and graph preserved")

    res = pipeline.ingest_file(path, COURSE, "Name A")
    after = _snapshot(doc_id)
    assert res.status == "completed" and after[0] != before[0]
    assert any("Queue" in text for _, text in after[1])
    assert not any(_graph_rows(doc_id)), f"stale graph rows: {_graph_rows(doc_id)}"
    assert pipeline.ingest_file(path, COURSE, "Name A").status == "skipped"
    print("[3/5] Retry replaced the old chunks and removed the stale graph, then skipped")

    _seed_graph(doc_id)
    graph, chunk_ids = _graph_rows(doc_id), [i for i, _ in _snapshot(doc_id)[1]]
    assert pipeline.ingest_file(path, COURSE, "Name A", force=True).status == "completed"
    assert [i for i, _ in _snapshot(doc_id)[1]] != chunk_ids, "--force did not re-chunk"
    assert _graph_rows(doc_id) == graph, "--force on identical pages changed the graph"
    after = _snapshot(doc_id)
    print("[3b/5] --force with identical page text re-chunked and kept the graph")

    with get_db_session() as session:
        DocumentRepository(session).get_ingestion_metadata(doc_id).embedding_model = "old-model"

    embedder = get_embedder()
    real_embed = embedder.embed_passages
    captured: list[str] = []

    def _capture(texts, *args, **kwargs):
        captured.extend(texts)
        return real_embed(texts, *args, **kwargs)

    with patch.object(embedder, "embed_passages", _capture):
        res = pipeline.ingest_file(path, COURSE, "Name B")
    assert res.status == "rebuilt_vectors"
    assert captured and all(t.startswith("passage: [Môn: Name B") for t in captured), captured
    assert _snapshot(doc_id)[1] == after[1]
    assert _graph_rows(doc_id) == graph, "rebuild_vectors changed the graph"
    print("[4/5] rebuild_vectors used the display course name and kept the chunks and graph")


def _check_image_description(tmp: Path) -> None:
    calls: list[str] = []

    def _fake_reply(prompt_value):
        calls.append(prompt_value)
        return AIMessage(content="A tree diagram.")

    store = ImageCacheStore(tmp / "ocr_cache")
    images = [SavedImage(page_number=1, image_hash="h1", saved_path="x.png", width=200, height=200)]

    with (
        patch.object(ocr_processor, "_run_ocr", lambda _path: "Binary search tree insert"),
        patch.object(ocr_processor, "get_llm", lambda **_: RunnableLambda(_fake_reply)),
    ):
        ocr_processor.process_images_with_ocr(images, cache_store=store)
        assert calls == [] and store.get("h1")["description"] == ""

        for _ in range(2):  # opt-in fills the OCR-only cache entry, then reuses it
            blocks = ocr_processor.process_images_with_ocr(
                images, cache_store=store, describe_images=True
            )
        assert len(calls) == 1 and "A tree diagram." in blocks[1][0]
    print("[5/5] Default is OCR-only; opt-in describes once and caches the result")


def main() -> None:
    assert get_settings().enable_ocr_llm_description is False, "unset ENABLE_OCR_LLM_DESCRIPTION"
    with get_db_session() as session:
        if CourseRepository(session).get_by_code(COURSE) is not None:
            raise RuntimeError(f"Course {COURSE} already exists; refusing to overwrite it.")

    settings = get_settings()
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        try:
            _check_pipeline(tmp)
            _check_image_description(tmp)
        finally:
            with get_db_session() as session:
                course = CourseRepository(session).get_by_code(COURSE)
                if course is not None:
                    session.delete(course)
            for root in (settings.data_parsed_dir, settings.data_images_dir):
                shutil.rmtree(Path(root) / COURSE, ignore_errors=True)

    print("Atomic ingestion verification PASSED.")


if __name__ == "__main__":
    main()
