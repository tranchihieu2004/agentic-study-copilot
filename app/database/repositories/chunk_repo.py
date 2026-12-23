from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models.document import Chunk, Document, DocumentPage


class ChunkRepository:
    """Data access layer for Chunk and pgvector similarity search."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def create_chunk(
        self,
        document_id: int,
        course_id: int,
        page_number: int,
        chunk_index: int,
        content: str,
        embedding: list[float] | None = None,
        section_path: str | None = None,
        content_type: str = "text",
        token_count: int = 0,
        parent_chunk_id: int | None = None,
        metadata_json: dict[str, Any] | None = None,
    ) -> Chunk:
        chunk = Chunk(
            document_id=document_id,
            course_id=course_id,
            parent_chunk_id=parent_chunk_id,
            page_number=page_number,
            chunk_index=chunk_index,
            section_path=section_path,
            content_type=content_type,
            token_count=token_count,
            content=content,
            embedding=embedding,
            metadata_json=metadata_json or {},
        )
        self.session.add(chunk)
        self.session.flush()
        return chunk

    def add_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        self.session.add_all(chunks)
        self.session.flush()
        return chunks

    def get_by_id(self, chunk_id: int) -> Chunk | None:
        return self.session.get(Chunk, chunk_id)

    def get_parent_chunk(self, chunk: Chunk) -> Chunk | None:
        if chunk.parent_chunk_id is None:
            return None
        return self.session.get(Chunk, chunk.parent_chunk_id)

    def get_sibling_chunks(self, chunk: Chunk, window: int = 1) -> list[Chunk]:
        """Chunks next to `chunk` under the same parent section, closest first."""
        if chunk.parent_chunk_id is None:
            return []
        stmt = select(Chunk).where(
            Chunk.parent_chunk_id == chunk.parent_chunk_id,
            Chunk.id != chunk.id,
            Chunk.chunk_index.between(chunk.chunk_index - window, chunk.chunk_index + window),
        )
        siblings = self.session.scalars(stmt).all()
        return sorted(siblings, key=lambda c: (abs(c.chunk_index - chunk.chunk_index), c.chunk_index))

    def get_chunks_for_document(self, document_id: int) -> list[Chunk]:
        stmt = (
            select(Chunk)
            .where(Chunk.document_id == document_id)
            .order_by(Chunk.chunk_index)
        )
        return list(self.session.scalars(stmt).all())

    def search_similar(
        self,
        query_embedding: list[float],
        limit: int = 5,
        course_id: int | None = None,
        document_id: int | None = None,
        content_types: list[str] | None = None,
        page_number: int | None = None,
    ) -> list[Chunk]:
        stmt = select(Chunk).where(Chunk.embedding.is_not(None))
        if course_id is not None:
            stmt = stmt.where(Chunk.course_id == course_id)
        if document_id is not None:
            stmt = stmt.where(Chunk.document_id == document_id)
        if content_types:
            stmt = stmt.where(Chunk.content_type.in_(content_types))
        if page_number is not None:
            stmt = stmt.where(Chunk.page_number == page_number)
        stmt = stmt.order_by(Chunk.embedding.cosine_distance(query_embedding)).limit(limit)
        return list(self.session.scalars(stmt).all())

    def search_similar_with_scores(
        self,
        query_embedding: list[float],
        limit: int = 5,
        course_id: int | None = None,
        document_id: int | None = None,
        content_types: list[str] | None = None,
        page_number: int | None = None,
    ) -> list[tuple[Chunk, float, str, list[str]]]:
        """Search similar chunks and return (Chunk, cosine_distance, file_name, image_paths)."""
        distance_expr = Chunk.embedding.cosine_distance(query_embedding)
        stmt = (
            select(
                Chunk,
                distance_expr.label("distance"),
                Document.file_name,
                DocumentPage.image_paths,
            )
            .join(Document, Chunk.document_id == Document.id)
            .outerjoin(
                DocumentPage,
                (DocumentPage.document_id == Chunk.document_id)
                & (DocumentPage.page_number == Chunk.page_number),
            )
            .where(Chunk.embedding.is_not(None))
        )
        if course_id is not None:
            stmt = stmt.where(Chunk.course_id == course_id)
        if document_id is not None:
            stmt = stmt.where(Chunk.document_id == document_id)
        if content_types:
            stmt = stmt.where(Chunk.content_type.in_(content_types))
        if page_number is not None:
            stmt = stmt.where(Chunk.page_number == page_number)

        stmt = stmt.order_by(distance_expr).limit(limit)
        rows = self.session.execute(stmt).all()
        return [
            (row[0], float(row[1]), str(row[2]), list(row[3] or []))
            for row in rows
        ]
