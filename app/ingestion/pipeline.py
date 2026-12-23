from dataclasses import dataclass
from pathlib import Path

from app.core.config import get_settings
from app.database.models.document import Chunk
from app.database.repositories.chunk_repo import ChunkRepository
from app.database.repositories.course_repo import CourseRepository
from app.database.repositories.document_repo import DocumentRepository
from app.database.session import get_db_session
from app.ingestion.chunker import ChunkDraft, chunk_document
from app.ingestion.hash_store import compute_file_sha256
from app.ingestion.manifest import evaluate_ingestion_action
from app.ingestion.ocr_processor import process_images_with_ocr
from app.ingestion.parser import ParsedDocument, parse_document, save_parsed_markdown
from app.ingestion.vector_builder import get_embedder
from app.ingestion.vision_processor import filter_and_save_images


@dataclass(slots=True)
class IngestionResult:
    status: str
    document_id: int | None
    chunks_count: int
    reason: str
    parsed_md_path: str | None = None


def _persist_chunks(
    chunk_repo: ChunkRepository,
    document_id: int,
    course_id: int,
    drafts: list[ChunkDraft],
    embeddings_by_idx: dict[int, list[float]],
) -> int:
    """Persist parent chunks first so child chunks can link parent_chunk_id cleanly."""
    saved_ids_by_local_idx: dict[int, int] = {}

    for d in drafts:
        if d.is_parent:
            row = chunk_repo.create_chunk(
                document_id=document_id,
                course_id=course_id,
                parent_chunk_id=None,
                page_number=d.page_number,
                chunk_index=d.chunk_index,
                section_path=d.section_path,
                content_type=d.content_type,
                token_count=d.token_count,
                content=d.raw_content,
                embedding=embeddings_by_idx.get(d.chunk_index),
                metadata_json=d.metadata_json,
            )
            saved_ids_by_local_idx[d.chunk_index] = row.id

    child_rows: list[Chunk] = []
    for d in drafts:
        if not d.is_parent:
            parent_db_id = (
                saved_ids_by_local_idx.get(d.parent_local_idx)
                if d.parent_local_idx is not None
                else None
            )
            child_rows.append(
                Chunk(
                    document_id=document_id,
                    course_id=course_id,
                    parent_chunk_id=parent_db_id,
                    page_number=d.page_number,
                    chunk_index=d.chunk_index,
                    section_path=d.section_path,
                    content_type=d.content_type,
                    token_count=d.token_count,
                    content=d.raw_content,
                    embedding=embeddings_by_idx.get(d.chunk_index),
                    metadata_json=d.metadata_json,
                )
            )
    if child_rows:
        chunk_repo.add_chunks(child_rows)

    return len(drafts)


def _format_embedding_for_existing_chunk(chunk: Chunk, course_name: str) -> str:
    if chunk.section_path:
        header = f"[Môn: {course_name} | Mục: {chunk.section_path}]"
    else:
        header = f"[Môn: {course_name}]"
    return f"passage: {header}\n{chunk.content}"


def ingest_file(
    file_path: str | Path,
    course_code: str,
    course_name: str | None = None,
    force: bool = False,
) -> IngestionResult:
    """Run incremental local ingestion pipeline inside a PostgreSQL transaction."""
    settings = get_settings()
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    resolved_str = str(path.resolve())
    file_hash = compute_file_sha256(path)
    display_course_name = course_name or course_code

    with get_db_session() as session:
        course_repo = CourseRepository(session)
        doc_repo = DocumentRepository(session)
        chunk_repo = ChunkRepository(session)

        course = course_repo.get_or_create(code=course_code, name=display_course_name)
        decision = evaluate_ingestion_action(
            session=session,
            course_id=course.id,
            file_path=resolved_str,
            file_hash=file_hash,
            settings=settings,
        )

        if not force and decision.action == "skip" and decision.existing_document is not None:
            meta = doc_repo.get_ingestion_metadata(decision.existing_document.id)
            return IngestionResult(
                status="skipped",
                document_id=decision.existing_document.id,
                chunks_count=meta.chunks_count if meta else 0,
                reason=decision.reason,
            )

        if not force and decision.action == "rebuild_vectors" and decision.existing_document is not None:
            doc = decision.existing_document
            existing_chunks = chunk_repo.get_chunks_for_document(doc.id)
            to_embed = [
                (c, _format_embedding_for_existing_chunk(c, course.name))
                for c in existing_chunks
                if not c.metadata_json.get("is_parent") or c.token_count <= 480
            ]
            embedder = get_embedder()
            vectors = embedder.embed_passages([txt for _, txt in to_embed])
            for (c, _), vec in zip(to_embed, vectors):
                c.embedding = vec
            doc_repo.upsert_ingestion_metadata(
                document_id=doc.id,
                file_name=doc.file_name,
                file_hash=file_hash,
                parser_version=settings.parser_version,
                chunking_version=settings.chunking_version,
                embedding_model=settings.embedding_model,
                llm_model=settings.llm_model,
                status="completed",
                chunks_count=len(existing_chunks),
                error_message=None,
            )
            return IngestionResult(
                status="rebuilt_vectors",
                document_id=doc.id,
                chunks_count=len(existing_chunks),
                reason=decision.reason,
            )

        doc = decision.existing_document
        if doc is None:
            doc = doc_repo.create_document(
                course_id=course.id,
                file_name=path.name,
                file_path=resolved_str,
                file_type=path.suffix.lstrip(".").lower(),
                file_hash=file_hash,
            )
        else:
            doc.file_name = path.name
            doc.file_path = resolved_str
            doc.file_hash = file_hash
            doc_repo.delete_document_contents(doc.id)

        doc_id = doc.id

    # Heavy parsing, OCR, chunking & embedding outside DB lock; then persist atomically
    try:
        parsed_doc: ParsedDocument = parse_document(path)
        all_raw_images = [img for page in parsed_doc.pages for img in page.images]
        saved_images = filter_and_save_images(
            raw_images=all_raw_images,
            output_dir=settings.data_images_dir,
            course_code=course_code,
            file_hash=file_hash,
        )

        ocr_blocks_by_page = process_images_with_ocr(saved_images) if saved_images else {}
        image_paths_by_page: dict[int, list[str]] = {}
        for img in saved_images:
            image_paths_by_page.setdefault(img.page_number, []).append(img.saved_path)

        for page in parsed_doc.pages:
            extra_blocks = ocr_blocks_by_page.get(page.page_number, [])
            if extra_blocks:
                joined = "\n\n".join(extra_blocks)
                page.markdown = f"{page.markdown}\n\n{joined}".strip() if page.markdown else joined

        md_out_path = save_parsed_markdown(
            parsed_doc=parsed_doc,
            output_dir=settings.data_parsed_dir,
            course_code=course_code,
        )

        drafts = chunk_document(
            parsed_doc=parsed_doc,
            course_name=display_course_name,
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
        )

        embed_targets = [(d.chunk_index, d.embedding_text) for d in drafts if d.embedding_text]
        embeddings_by_idx: dict[int, list[float]] = {}
        if embed_targets:
            embedder = get_embedder()
            vectors = embedder.embed_passages([txt for _, txt in embed_targets])
            for (idx, _), vec in zip(embed_targets, vectors):
                embeddings_by_idx[idx] = vec

        with get_db_session() as session:
            doc_repo = DocumentRepository(session)
            chunk_repo = ChunkRepository(session)
            persisted_doc = doc_repo.get_by_id(doc_id)
            if persisted_doc is None:
                raise RuntimeError(f"Document {doc_id} disappeared during ingestion")

            for page in parsed_doc.pages:
                doc_repo.add_page(
                    document_id=doc_id,
                    page_number=page.page_number,
                    content_markdown=page.markdown,
                    image_paths=image_paths_by_page.get(page.page_number, []),
                )

            total_chunks = _persist_chunks(
                chunk_repo=chunk_repo,
                document_id=doc_id,
                course_id=persisted_doc.course_id,
                drafts=drafts,
                embeddings_by_idx=embeddings_by_idx,
            )

            doc_repo.upsert_ingestion_metadata(
                document_id=doc_id,
                file_name=path.name,
                file_hash=file_hash,
                parser_version=settings.parser_version,
                chunking_version=settings.chunking_version,
                embedding_model=settings.embedding_model,
                llm_model=settings.llm_model,
                status="completed",
                chunks_count=total_chunks,
                error_message=None,
            )

        return IngestionResult(
            status="completed",
            document_id=doc_id,
            chunks_count=total_chunks,
            reason=decision.reason,
            parsed_md_path=str(md_out_path),
        )
    except Exception as exc:
        with get_db_session() as session:
            doc_repo = DocumentRepository(session)
            doc_repo.upsert_ingestion_metadata(
                document_id=doc_id,
                file_name=path.name,
                file_hash=file_hash,
                parser_version=settings.parser_version,
                chunking_version=settings.chunking_version,
                embedding_model=settings.embedding_model,
                llm_model=settings.llm_model,
                status="failed",
                chunks_count=0,
                error_message=str(exc),
            )
        raise
