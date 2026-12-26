from dataclasses import dataclass
from pathlib import Path

from app.core.config import Settings, get_settings
from app.database.models.document import Chunk
from app.database.repositories.chunk_repo import ChunkRepository
from app.database.repositories.course_repo import CourseRepository
from app.database.repositories.document_repo import DocumentRepository
from app.database.repositories.graph_repo import GraphRepository
from app.database.session import get_db_session
from app.ingestion.chunker import ChunkDraft, chunk_document
from app.ingestion.hash_store import compute_file_sha256
from app.ingestion.manifest import ManifestDecision, evaluate_ingestion_action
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


def _version_fields(settings: Settings) -> dict[str, str]:
    return {
        "parser_version": settings.parser_version,
        "chunking_version": settings.chunking_version,
        "embedding_model": settings.embedding_model,
        "llm_model": settings.llm_model,
    }


def _record_failure(
    settings: Settings,
    course_code: str,
    course_name: str,
    path: Path,
    file_hash: str,
    document_id: int | None,
    error: str,
) -> None:
    """Record a failed run without touching the data of a previously ingested document."""
    with get_db_session() as session:
        doc_repo = DocumentRepository(session)

        meta = doc_repo.get_ingestion_metadata(document_id) if document_id is not None else None
        if meta is not None:
            # Keep the old hash, versions and chunk count: they still describe the stored chunks
            meta.status = "failed"
            meta.error_message = error
            return

        if document_id is None:
            course = CourseRepository(session).get_or_create(code=course_code, name=course_name)
            document_id = doc_repo.create_document(
                course_id=course.id,
                file_name=path.name,
                file_path=str(path.resolve()),
                file_type=path.suffix.lstrip(".").lower(),
                file_hash=file_hash,
            ).id

        doc_repo.upsert_ingestion_metadata(
            document_id=document_id,
            file_name=path.name,
            file_hash=file_hash,
            status="failed",
            chunks_count=0,
            error_message=error,
            **_version_fields(settings),
        )


def _rebuild_vectors(
    settings: Settings,
    document_id: int,
    file_hash: str,
    course_name: str,
    reason: str,
) -> IngestionResult:
    """Re-embed existing chunks; vectors are computed before the write transaction."""
    with get_db_session() as session:
        chunks = ChunkRepository(session).get_chunks_for_document(document_id)
        to_embed = [
            (c.id, _format_embedding_for_existing_chunk(c, course_name))
            for c in chunks
            if not c.metadata_json.get("is_parent") or c.token_count <= 480
        ]

    vectors = get_embedder().embed_passages([txt for _, txt in to_embed])
    vectors_by_id = {chunk_id: vec for (chunk_id, _), vec in zip(to_embed, vectors)}

    with get_db_session() as session:
        doc_repo = DocumentRepository(session)
        doc = doc_repo.get_by_id(document_id)
        if doc is None:
            raise RuntimeError(f"Document {document_id} disappeared during ingestion")
        chunks = ChunkRepository(session).get_chunks_for_document(document_id)
        for chunk in chunks:
            if chunk.id in vectors_by_id:
                chunk.embedding = vectors_by_id[chunk.id]
        doc_repo.upsert_ingestion_metadata(
            document_id=document_id,
            file_name=doc.file_name,
            file_hash=file_hash,
            status="completed",
            chunks_count=len(chunks),
            error_message=None,
            **_version_fields(settings),
        )

    return IngestionResult(
        status="rebuilt_vectors",
        document_id=document_id,
        chunks_count=len(chunks),
        reason=reason,
    )


def ingest_file(
    file_path: str | Path,
    course_code: str,
    course_name: str | None = None,
    force: bool = False,
    describe_images: bool | None = None,
) -> IngestionResult:
    """Run the incremental local ingestion pipeline.

    Parsing, OCR, chunking and embedding all happen before the write transaction.
    Deleting old contents, updating the document and inserting new rows then commit
    or roll back together. `describe_images=None` follows the settings default.
    """
    settings = get_settings()
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    resolved_str = str(path.resolve())
    file_hash = compute_file_sha256(path)
    display_course_name = course_name or course_code

    # Read-only decision: nothing is written until all slow work has succeeded
    with get_db_session() as session:
        course = CourseRepository(session).get_by_code(course_code)
        if course is None:
            decision = ManifestDecision(action="ingest_new", reason="New document")
        else:
            decision = evaluate_ingestion_action(
                session=session,
                course_id=course.id,
                file_path=resolved_str,
                file_hash=file_hash,
                settings=settings,
            )
        existing = decision.existing_document
        existing_id = existing.id if existing is not None else None

        if not force and decision.action == "skip" and existing_id is not None:
            meta = DocumentRepository(session).get_ingestion_metadata(existing_id)
            return IngestionResult(
                status="skipped",
                document_id=existing_id,
                chunks_count=meta.chunks_count if meta else 0,
                reason=decision.reason,
            )

    if not force and decision.action == "rebuild_vectors" and existing_id is not None:
        return _rebuild_vectors(
            settings, existing_id, file_hash, display_course_name, decision.reason
        )

    try:
        parsed_doc: ParsedDocument = parse_document(path)
        all_raw_images = [img for page in parsed_doc.pages for img in page.images]
        saved_images = filter_and_save_images(
            raw_images=all_raw_images,
            output_dir=settings.data_images_dir,
            course_code=course_code,
            file_hash=file_hash,
        )

        ocr_blocks_by_page = (
            process_images_with_ocr(saved_images, describe_images=describe_images)
            if saved_images
            else {}
        )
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

        # Single write transaction: any failure keeps the old chunks and file hash
        with get_db_session() as session:
            doc_repo = DocumentRepository(session)
            chunk_repo = ChunkRepository(session)
            course = CourseRepository(session).get_or_create(
                code=course_code, name=display_course_name
            )

            if existing_id is None:
                doc = doc_repo.create_document(
                    course_id=course.id,
                    file_name=path.name,
                    file_path=resolved_str,
                    file_type=path.suffix.lstrip(".").lower(),
                    file_hash=file_hash,
                )
            else:
                doc = doc_repo.get_by_id(existing_id)
                if doc is None:
                    raise RuntimeError(f"Document {existing_id} disappeared during ingestion")
                # The graph cites page text: keep it only if every page is unchanged
                # (--force on the same file), since building it takes hours
                old_pages = [
                    (p.page_number, p.content_markdown)
                    for p in doc_repo.get_pages_for_document(doc.id)
                ]
                new_pages = [(p.page_number, p.markdown) for p in parsed_doc.pages]
                if sorted(old_pages) != sorted(new_pages):
                    GraphRepository(session).remove_document_graph(doc.id)
                doc_repo.delete_document_contents(doc.id)
                doc.file_name = path.name
                doc.file_path = resolved_str
                doc.file_hash = file_hash

            for page in parsed_doc.pages:
                doc_repo.add_page(
                    document_id=doc.id,
                    page_number=page.page_number,
                    content_markdown=page.markdown,
                    image_paths=image_paths_by_page.get(page.page_number, []),
                )

            total_chunks = _persist_chunks(
                chunk_repo=chunk_repo,
                document_id=doc.id,
                course_id=doc.course_id,
                drafts=drafts,
                embeddings_by_idx=embeddings_by_idx,
            )

            doc_repo.upsert_ingestion_metadata(
                document_id=doc.id,
                file_name=path.name,
                file_hash=file_hash,
                status="completed",
                chunks_count=total_chunks,
                error_message=None,
                **_version_fields(settings),
            )
            doc_id = doc.id
    except Exception as exc:
        try:
            _record_failure(
                settings, course_code, display_course_name, path, file_hash, existing_id, str(exc)
            )
        except Exception as record_exc:
            exc.add_note(f"Could not record the ingestion failure: {record_exc}")
        raise

    return IngestionResult(
        status="completed",
        document_id=doc_id,
        chunks_count=total_chunks,
        reason=decision.reason,
        parsed_md_path=str(md_out_path),
    )
