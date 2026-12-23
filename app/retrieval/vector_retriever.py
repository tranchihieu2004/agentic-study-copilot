from dataclasses import dataclass, field, replace

from app.core.config import get_settings
from app.database.models.document import Chunk
from app.database.repositories.chunk_repo import ChunkRepository
from app.database.session import get_db_session
from app.ingestion.vector_builder import get_embedder


@dataclass(slots=True)
class RetrievedChunk:
    chunk_id: int
    document_id: int
    file_name: str
    page_number: int
    section_path: str | None
    content_type: str
    content: str
    score: float
    image_paths: list[str] = field(default_factory=list)
    parent_chunk_id: int | None = None
    chunk_index: int = 0


class VectorRetriever:
    """Pure-logic pgvector HNSW retriever (no LLM calls)."""

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        course_id: int | None = None,
        document_id: int | None = None,
        content_types: list[str] | None = None,
        expand_parent: bool = True,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        if min_score is None:
            min_score = get_settings().rag_min_score
        embedder = get_embedder()
        query_vec = embedder.embed_query(query)

        with get_db_session() as session:
            chunk_repo = ChunkRepository(session)
            hits = chunk_repo.search_similar_with_scores(
                query_embedding=query_vec,
                limit=top_k,
                course_id=course_id,
                document_id=document_id,
                content_types=content_types,
            )

            results: list[RetrievedChunk] = []
            seen_ids: set[int] = set()

            for chunk, distance, file_name, image_paths in hits:
                similarity = max(0.0, 1.0 - distance)
                if min_score is not None and similarity < min_score:
                    continue

                target_chunk = chunk
                if expand_parent and chunk.parent_chunk_id is not None:
                    parent = chunk_repo.get_parent_chunk(chunk)
                    if parent is not None:
                        target_chunk = parent

                if target_chunk.id in seen_ids:
                    continue
                seen_ids.add(target_chunk.id)

                results.append(
                    RetrievedChunk(
                        chunk_id=target_chunk.id,
                        document_id=target_chunk.document_id,
                        file_name=file_name,
                        page_number=target_chunk.page_number,
                        section_path=target_chunk.section_path,
                        content_type=target_chunk.content_type,
                        content=target_chunk.content,
                        score=similarity,
                        image_paths=image_paths,
                        parent_chunk_id=target_chunk.parent_chunk_id,
                        chunk_index=target_chunk.chunk_index,
                    )
                )

            return results

    def load_parent(self, hit: RetrievedChunk) -> RetrievedChunk | None:
        """The parent section of a child hit, labelled like the hit."""
        if hit.parent_chunk_id is None:
            return None
        with get_db_session() as session:
            parent = ChunkRepository(session).get_by_id(hit.parent_chunk_id)
            return None if parent is None else self._related(hit, parent)

    def load_neighbors(self, hit: RetrievedChunk) -> list[RetrievedChunk]:
        """Sibling chunks around a child hit, closest first."""
        with get_db_session() as session:
            repo = ChunkRepository(session)
            chunk = repo.get_by_id(hit.chunk_id)
            if chunk is None:
                return []
            return [self._related(hit, sibling) for sibling in repo.get_sibling_chunks(chunk)]

    @staticmethod
    def _related(hit: RetrievedChunk, chunk: Chunk) -> RetrievedChunk:
        return replace(
            hit,
            chunk_id=chunk.id,
            parent_chunk_id=chunk.parent_chunk_id,
            chunk_index=chunk.chunk_index,
            page_number=chunk.page_number,
            section_path=chunk.section_path,
            content_type=chunk.content_type,
            content=chunk.content,
        )
