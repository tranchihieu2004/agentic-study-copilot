from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.database.models.document import Chunk, Document, DocumentPage, IngestionMetadata


class DocumentRepository:
    """Data access layer for Document, DocumentPage, and IngestionMetadata."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_by_id(self, document_id: int) -> Document | None:
        return self.session.get(Document, document_id)

    def get_by_hash(self, course_id: int, file_hash: str) -> Document | None:
        stmt = select(Document).where(
            Document.course_id == course_id,
            Document.file_hash == file_hash,
        )
        return self.session.scalar(stmt)

    def get_by_file_path(self, course_id: int, file_path: str) -> Document | None:
        stmt = select(Document).where(
            Document.course_id == course_id,
            Document.file_path == file_path,
        )
        return self.session.scalar(stmt)

    def get_ingestion_metadata(self, document_id: int) -> IngestionMetadata | None:
        return self.session.scalar(
            select(IngestionMetadata).where(IngestionMetadata.document_id == document_id)
        )

    def create_document(
        self,
        course_id: int,
        file_name: str,
        file_path: str,
        file_type: str,
        file_hash: str,
    ) -> Document:
        doc = Document(
            course_id=course_id,
            file_name=file_name,
            file_path=file_path,
            file_type=file_type,
            file_hash=file_hash,
        )
        self.session.add(doc)
        self.session.flush()
        return doc

    def delete_document_contents(self, document_id: int) -> None:
        """Delete existing pages and chunks before re-ingesting a document."""
        self.session.execute(delete(Chunk).where(Chunk.document_id == document_id))
        self.session.execute(delete(DocumentPage).where(DocumentPage.document_id == document_id))
        self.session.flush()

    def add_page(
        self,
        document_id: int,
        page_number: int,
        content_markdown: str,
        image_paths: list[str] | None = None,
    ) -> DocumentPage:
        page = DocumentPage(
            document_id=document_id,
            page_number=page_number,
            content_markdown=content_markdown,
            image_paths=image_paths or [],
        )
        self.session.add(page)
        self.session.flush()
        return page

    def get_pages_for_document(self, document_id: int) -> list[DocumentPage]:
        stmt = (
            select(DocumentPage)
            .where(DocumentPage.document_id == document_id)
            .order_by(DocumentPage.page_number)
        )
        return list(self.session.scalars(stmt).all())

    def upsert_ingestion_metadata(
        self,
        document_id: int,
        file_name: str,
        file_hash: str,
        parser_version: str,
        chunking_version: str,
        embedding_model: str,
        llm_model: str,
        status: str,
        chunks_count: int,
        error_message: str | None = None,
    ) -> IngestionMetadata:
        meta = self.get_ingestion_metadata(document_id)
        if meta is None:
            meta = IngestionMetadata(
                document_id=document_id,
                file_name=file_name,
                file_hash=file_hash,
                parser_version=parser_version,
                chunking_version=chunking_version,
                embedding_model=embedding_model,
                llm_model=llm_model,
                status=status,
                chunks_count=chunks_count,
                error_message=error_message,
            )
            self.session.add(meta)
        else:
            meta.file_name = file_name
            meta.file_hash = file_hash
            meta.parser_version = parser_version
            meta.chunking_version = chunking_version
            meta.embedding_model = embedding_model
            meta.llm_model = llm_model
            meta.status = status
            meta.chunks_count = chunks_count
            meta.error_message = error_message
        self.session.flush()
        return meta
