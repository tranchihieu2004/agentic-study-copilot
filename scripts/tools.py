"""CLI & interactive tool to test Phase 1 (DB + LLM) and Phase 2 (File Ingestion + Vector RAG)."""

import argparse
import sys
import time
from pathlib import Path

# Allow running both `python -m scripts.tools` and `python scripts/tools.py`
_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from pydantic import BaseModel, Field
from typing import Literal

from app.core.config import get_settings
from app.database.connection import verify_postgres_and_pgvector
from app.database.repositories.chunk_repo import ChunkRepository
from app.database.repositories.course_repo import CourseRepository
from app.database.repositories.document_repo import DocumentRepository
from app.database.session import get_db_session
from app.ingestion.pipeline import ingest_file
from app.llm.model import get_llm
from app.llm.prompts import ROUTER_PROMPT
from app.llm.structured_output import invoke_structured
from app.retrieval.citations import source_label
from app.retrieval.rag_qa import answer_with_vector_rag
from app.retrieval.vector_retriever import VectorRetriever


class _QuickRouteCheck(BaseModel):
    route: Literal["vector", "graph", "hybrid"] = Field(description="Selected route")
    reason: str = Field(description="Short reason")


def cmd_check() -> None:
    """Test Phase 1: PostgreSQL + pgvector + Qwen2.5-7B structured output."""
    settings = get_settings()
    print(f"[1/2] Checking PostgreSQL + pgvector ({settings.postgres_db})...")
    db_info = verify_postgres_and_pgvector()
    print(f"      PostgreSQL: {db_info['postgres_version']}")
    print(f"      pgvector:   {db_info['pgvector_version']}")

    print(f"[2/2] Checking local LLM ({settings.llm_model_path})...")
    t0 = time.perf_counter()
    llm = get_llm(temperature=0.0)
    res = invoke_structured(
        llm,
        _QuickRouteCheck,
        ROUTER_PROMPT.format_messages(query="What is a B+ Tree index in databases?"),
    )
    print(f"      Route={res.route} | Reason={res.reason} ({time.perf_counter() - t0:.2f}s)")
    print("Phase 1 check PASSED.")


def cmd_ingest(
    file_path: str,
    course_code: str,
    course_name: str | None = None,
    force: bool = False,
    describe_images: bool = False,
) -> None:
    """Ingest a specific PDF/DOCX/PPTX/MD file into PostgreSQL + pgvector."""
    path = Path(file_path.strip().strip('"').strip("'"))
    print(f"Ingesting: {path} -> course={course_code} (force={force}, describe_images={describe_images})")
    t0 = time.perf_counter()
    result = ingest_file(
        file_path=path,
        course_code=course_code,
        course_name=course_name,
        force=force,
        describe_images=describe_images or None,
    )
    elapsed = time.perf_counter() - t0

    print("\n=== Ingestion Result ===")
    print(f"Status:       {result.status}")
    print(f"Document ID:  {result.document_id}")
    print(f"Chunks count: {result.chunks_count}")
    print(f"Reason:       {result.reason}")
    if result.parsed_md_path:
        print(f"Parsed MD:    {result.parsed_md_path}")
    print(f"Elapsed:      {elapsed:.2f}s")

    if result.document_id is not None:
        with get_db_session() as session:
            chunks = ChunkRepository(session).get_chunks_for_document(result.document_id)
            print("\n=== Preview first 3 chunks ===")
            for c in chunks[:3]:
                preview = c.content.replace("\n", " ")[:110]
                print(
                    f"- #{c.chunk_index} [p.{c.page_number} | {c.content_type} | "
                    f"{c.token_count} tok | parent={c.parent_chunk_id}] "
                    f"sec={c.section_path!r} -> {preview}..."
                )


def cmd_ask(
    query: str,
    course_code: str | None = None,
    document_id: int | None = None,
    top_k: int = 4,
    retrieve_only: bool = False,
) -> None:
    """Query pgvector and optionally generate a cited answer with Qwen2.5-7B."""
    course_id: int | None = None
    if course_code:
        with get_db_session() as session:
            course = CourseRepository(session).get_by_code(course_code)
            if course is None:
                raise RuntimeError(f"Course '{course_code}' not found in database.")
            course_id = course.id

    t0 = time.perf_counter()
    if retrieve_only:
        chunks = VectorRetriever().retrieve(
            query=query,
            top_k=top_k,
            course_id=course_id,
            document_id=document_id,
        )
        print(f"\n=== Retrieved {len(chunks)} chunk(s) in {time.perf_counter() - t0:.2f}s ===")
        for idx, c in enumerate(chunks, start=1):
            print(
                f"\n[{idx}] {source_label(c.file_name, c.page_number, c.section_path)} "
                f"score={c.score:.3f} type={c.content_type} section={c.section_path}"
            )
            if c.image_paths:
                print(f"    images: {c.image_paths}")
            print(c.content[:500] + ("..." if len(c.content) > 500 else ""))
        return

    res = answer_with_vector_rag(
        query=query, course_id=course_id, top_k=top_k, document_id=document_id
    )
    print(f"\n=== Sources ({len(res.sources)}) ===")
    for c in res.sources:
        print(
            f"- {source_label(c.file_name, c.page_number, c.section_path)} "
            f"score={c.score:.3f} type={c.content_type} section={c.section_path}"
        )
    print(f"\n=== Qwen2.5-7B Answer ({time.perf_counter() - t0:.2f}s) ===")
    print(res.answer)


def cmd_inspect(course_code: str | None = None) -> None:
    """Inspect ingested courses, documents, and chunk counts in PostgreSQL."""
    with get_db_session() as session:
        doc_repo = DocumentRepository(session)
        chunk_repo = ChunkRepository(session)

        if course_code:
            course = CourseRepository(session).get_by_code(course_code)
            if course is None:
                print(f"Course '{course_code}' not found.")
                return
            courses = [course]
        else:
            from sqlalchemy import select
            from app.database.models.document import Course

            courses = list(session.scalars(select(Course).order_by(Course.id)).all())

        if not courses:
            print("No courses found in database.")
            return

        for course in courses:
            print(f"\nCourse [{course.id}] {course.code} — {course.name}")
            for doc in course.documents:
                meta = doc_repo.get_ingestion_metadata(doc.id)
                pages = doc_repo.get_pages_for_document(doc.id)
                chunks = chunk_repo.get_chunks_for_document(doc.id)
                status = meta.status if meta else "unknown"
                print(
                    f"  - Doc #{doc.id}: {doc.file_name} ({doc.file_type}) | "
                    f"status={status} | pages={len(pages)} | chunks={len(chunks)} | "
                    f"hash={doc.file_hash[:10]}..."
                )
                if meta and meta.error_message:
                    print(f"    error: {meta.error_message}")


def run_interactive() -> None:
    """Interactive menu when running `python -m scripts.tools` without subcommands."""
    print("=== CS Study Copilot — Phase 1 & 2 Test Tool ===")
    while True:
        print(
            "\nChọn chức năng:\n"
            "  1. Kiểm tra Phase 1 (PostgreSQL + pgvector + Qwen2.5-7B)\n"
            "  2. Nạp 1 file cụ thể (.pdf / .docx / .pptx / .md)\n"
            "  3. Hỏi đáp Vector RAG (pgvector + Qwen2.5-7B)\n"
            "  4. Chỉ tìm kiếm vector (nhanh, không gọi LLM)\n"
            "  5. Xem danh sách tài liệu đã nạp trong DB\n"
            "  0. Thoát"
        )
        choice = input("Nhập số: ").strip()
        try:
            if choice == "0":
                break
            elif choice == "1":
                cmd_check()
            elif choice == "2":
                fpath = input("Đường dẫn file: ").strip()
                course = input("Mã môn học [CS101]: ").strip() or "CS101"
                cname = input("Tên môn học (Enter nếu trùng mã): ").strip() or None
                force = input("Ép nạp lại nếu trùng hash? (y/N): ").strip().lower() == "y"
                describe = input("Dùng Qwen mô tả ảnh (chậm, mặc định chỉ OCR)? (y/N): ").strip().lower() == "y"
                cmd_ingest(fpath, course, cname, force=force, describe_images=describe)
            elif choice in {"3", "4"}:
                course = input("Mã môn học (Enter để tìm tất cả): ").strip() or None
                query = input("Câu hỏi: ").strip()
                if query:
                    cmd_ask(query, course_code=course, retrieve_only=(choice == "4"))
            elif choice == "5":
                course = input("Mã môn học (Enter để xem tất cả): ").strip() or None
                cmd_inspect(course_code=course)
            else:
                print("Lựa chọn không hợp lệ.")
        except Exception as exc:
            print(f"[ERROR] {exc}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Test tool for Phase 1 (DB/LLM) and Phase 2 (File Ingestion & Vector RAG)."
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("check", help="Verify PostgreSQL + pgvector and Qwen2.5-7B.")

    p_ingest = sub.add_parser("ingest", help="Ingest a specific PDF/DOCX/PPTX/MD file.")
    p_ingest.add_argument("--file", "-f", required=True, help="Path to input file")
    p_ingest.add_argument("--course", "-c", default="CS101", help="Course code (default: CS101)")
    p_ingest.add_argument("--course-name", default=None, help="Display course name")
    p_ingest.add_argument("--force", action="store_true", help="Force re-ingest even if hash matches")
    p_ingest.add_argument(
        "--describe-images",
        action="store_true",
        help="Also describe images with Qwen (slow on CPU; add --force for an unchanged file)",
    )

    p_ask = sub.add_parser("ask", help="Ask a question using Vector RAG.")
    p_ask.add_argument("--query", "-q", required=True, help="Question text")
    p_ask.add_argument("--course", "-c", default=None, help="Filter by course code")
    p_ask.add_argument("--doc-id", type=int, default=None, help="Filter by document ID")
    p_ask.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve")
    p_ask.add_argument(
        "--retrieve-only",
        action="store_true",
        help="Only retrieve chunks from pgvector without calling Qwen",
    )

    p_inspect = sub.add_parser("inspect", help="Inspect ingested courses and documents in DB.")
    p_inspect.add_argument("--course", "-c", default=None, help="Filter by course code")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        run_interactive()
    elif args.command == "check":
        cmd_check()
    elif args.command == "ingest":
        cmd_ingest(
            file_path=args.file,
            course_code=args.course,
            course_name=args.course_name,
            force=args.force,
            describe_images=args.describe_images,
        )
    elif args.command == "ask":
        cmd_ask(
            query=args.query,
            course_code=args.course,
            document_id=args.doc_id,
            top_k=args.top_k,
            retrieve_only=args.retrieve_only,
        )
    elif args.command == "inspect":
        cmd_inspect(course_code=args.course)


if __name__ == "__main__":
    main()
