from dataclasses import dataclass
from typing import Literal

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.database.models.document import Document
from app.database.repositories.document_repo import DocumentRepository

IngestionAction = Literal["skip", "ingest_new", "reprocess_all", "rebuild_vectors"]


@dataclass(slots=True)
class ManifestDecision:
    action: IngestionAction
    reason: str
    existing_document: Document | None = None


def evaluate_ingestion_action(
    session: Session,
    course_id: int,
    file_path: str,
    file_hash: str,
    settings: Settings,
) -> ManifestDecision:
    """Decide whether to skip, re-ingest, rebuild vectors, or ingest a new document."""
    doc_repo = DocumentRepository(session)
    doc = doc_repo.get_by_file_path(course_id, file_path)
    if doc is None:
        doc_by_hash = doc_repo.get_by_hash(course_id, file_hash)
        if doc_by_hash is not None:
            doc = doc_by_hash
        else:
            return ManifestDecision(action="ingest_new", reason="New document")

    meta = doc_repo.get_ingestion_metadata(doc.id)
    if meta is None:
        return ManifestDecision(
            action="reprocess_all",
            reason="Missing ingestion metadata",
            existing_document=doc,
        )

    if doc.file_hash != file_hash or meta.file_hash != file_hash:
        return ManifestDecision(
            action="reprocess_all",
            reason="File hash changed",
            existing_document=doc,
        )

    if meta.status != "completed":
        return ManifestDecision(
            action="reprocess_all",
            reason=f"Previous status was {meta.status}",
            existing_document=doc,
        )

    if (
        meta.parser_version != settings.parser_version
        or meta.chunking_version != settings.chunking_version
    ):
        return ManifestDecision(
            action="reprocess_all",
            reason="Parser or chunking version changed",
            existing_document=doc,
        )

    if meta.embedding_model != settings.embedding_model:
        return ManifestDecision(
            action="rebuild_vectors",
            reason="Embedding model changed",
            existing_document=doc,
        )

    return ManifestDecision(
        action="skip",
        reason="File hash and pipeline versions unchanged",
        existing_document=doc,
    )
