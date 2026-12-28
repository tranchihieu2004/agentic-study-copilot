"""Entity–chunk retrieval: the pages that mention what the question is about (no LLM).

Only node mentions are used. Typed relations are left out until extraction can be
trusted: the last retest found no correct edge among four.
"""

import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from app.core.graph_schema import fold_text
from app.database.repositories.chunk_repo import ChunkRepository
from app.database.repositories.graph_repo import GraphRepository
from app.database.session import get_db_session
from app.ingestion.vector_builder import get_embedder
from app.retrieval.vector_retriever import RetrievedChunk

# First guesses, not tuned on the evaluation questions
SEMANTIC_TOP = 5  # nearest entity names, which is how "supervised learning" reaches Vietnamese
LEXICAL_WEIGHT = 1.0  # the question spells the name
SEMANTIC_WEIGHT = 0.5  # the embedding only suggests it

PageRef = tuple[int, int]  # (document_id, page_number)


@dataclass(slots=True)
class Entity:
    node_id: int
    name: str
    forms: list[str]  # the name and its aliases
    pages: set[PageRef] = field(default_factory=set)
    embedding: Sequence[float] | None = None


def spelled_in(query: str, form: str) -> bool:
    """Whole-word match: "C" is not found inside "C++", "C#" or "cây"."""
    key = fold_text(form)
    edge = r"[\w+#*]"
    return bool(key) and re.search(
        rf"(?<!{edge}){re.escape(key)}(?!{edge})", fold_text(query)
    ) is not None


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


def link_entities(
    query: str,
    query_vector: Sequence[float] | None,
    entities: Iterable[Entity],
    semantic_top: int = SEMANTIC_TOP,
) -> list[tuple[Entity, float]]:
    """(entity, weight) for names spelled in the question, then its nearest neighbours."""
    spelled, others = [], []
    for entity in entities:
        if any(spelled_in(query, form) for form in entity.forms):
            spelled.append((entity, LEXICAL_WEIGHT))
        elif query_vector is not None and entity.embedding is not None:
            others.append((_cosine(query_vector, entity.embedding), entity.node_id, entity))
    others.sort(key=lambda item: (-item[0], item[1]))
    return spelled + [(entity, SEMANTIC_WEIGHT) for _, _, entity in others[:semantic_top]]


def score_pages(
    linked: Iterable[tuple[Entity, float]], page_count: int
) -> dict[PageRef, float]:
    """Sum of weight x rarity: a name on every page says little about any of them."""
    scores: dict[PageRef, float] = {}
    for entity, weight in linked:
        if not entity.pages:
            continue
        value = weight * math.log(1 + page_count / len(entity.pages))
        for page in entity.pages:
            scores[page] = scores.get(page, 0.0) + value
    return scores


def load_entities(course_id: int) -> list[Entity]:
    with get_db_session() as session:
        return [
            Entity(
                node_id=node.id,
                name=node.canonical_name,
                forms=[node.canonical_name, *aliases],
                pages=pages,
                embedding=None if node.embedding is None else [float(x) for x in node.embedding],
            )
            for node, aliases, pages in GraphRepository(session).list_entity_pages(course_id)
        ]


def load_child_chunks(course_id: int, document_id: int | None = None) -> list[tuple]:
    """(RetrievedChunk, embedding) for every chunk that is not a parent section."""
    with get_db_session() as session:
        rows = ChunkRepository(session).get_searchable_chunks(course_id, document_id)
        parents = {chunk.parent_chunk_id for chunk, _, _ in rows}
        return [
            (
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    file_name=file_name,
                    page_number=chunk.page_number,
                    section_path=chunk.section_path,
                    content_type=chunk.content_type,
                    content=chunk.content,
                    score=0.0,
                    image_paths=image_paths,
                    parent_chunk_id=chunk.parent_chunk_id,
                    chunk_index=chunk.chunk_index,
                ),
                [float(x) for x in chunk.embedding],
            )
            for chunk, file_name, image_paths in rows
            if chunk.id not in parents
        ]


def rank_chunks(
    page_scores: dict[PageRef, float],
    chunks: Iterable[tuple[RetrievedChunk, Sequence[float]]],
    query_vector: Sequence[float],
    limit: int,
) -> list[RetrievedChunk]:
    """One chunk per scored page, the one closest to the question; best pages first."""
    best: dict[PageRef, tuple[float, RetrievedChunk]] = {}
    for chunk, embedding in chunks:
        page = (chunk.document_id, chunk.page_number)
        if page not in page_scores:
            continue
        similarity = _cosine(query_vector, embedding)
        if page not in best or similarity > best[page][0]:
            best[page] = (similarity, chunk)
    order = sorted(best, key=lambda page: (-page_scores[page], -best[page][0], page))
    return [best[page][1] for page in order[:limit]]


class EntityRetriever:
    """Ranks chunks through the entity–chunk links of one course."""

    def __init__(
        self,
        embed_query: Callable[[str], list[float]] | None = None,
        entities: Callable[[int], list[Entity]] = load_entities,
        chunks: Callable[[int, int | None], list[tuple]] = load_child_chunks,
    ) -> None:
        self._embed_query = embed_query
        self._entities = entities
        self._chunks = chunks

    def retrieve(
        self, query: str, course_id: int, document_id: int | None = None, top_k: int = 5
    ) -> list[RetrievedChunk]:
        """Empty when the course has no entities, so a hybrid falls back to vectors."""
        entities = self._entities(course_id)
        if not entities:
            return []
        query_vector = (self._embed_query or get_embedder().embed_query)(query)
        page_count = len({page for entity in entities for page in entity.pages})
        scores = score_pages(link_entities(query, query_vector, entities), page_count)
        return rank_chunks(scores, self._chunks(course_id, document_id), query_vector, top_k)
