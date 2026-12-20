from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models.document import Chunk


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

    def get_parent_chunk(self, chunk: Chunk) -> Chunk | None:
        if chunk.parent_chunk_id is None:
            return None
        return self.session.get(Chunk, chunk.parent_chunk_id)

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
