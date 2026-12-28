"""Vector and entity–chunk rankings fused by reciprocal rank (no LLM).

`HybridRetriever.retrieve` takes the arguments of the LangGraph search function, so
it can be passed as `build_graph(search=...)`. It is not the default there yet.
"""

from collections.abc import Callable, Hashable, Sequence
from dataclasses import replace

from app.retrieval.graph_retriever import EntityRetriever
from app.retrieval.rag_qa import retrieve_hits
from app.retrieval.vector_retriever import RetrievedChunk

RRF_K = 60  # the usual constant; not tuned
CANDIDATES = 20  # how far down each ranking a chunk can still count
# Vector leads: its first ranks stay put, so the entity channel only fills in behind them.
# A small entity weight instead lost the gain (scripts/ab_retrieval.py --sweep). Chosen on
# 15 questions of one course; with fewer than VECTOR_HEAD + 1 results this is vector search
ENTITY_WEIGHT = 1.0
VECTOR_HEAD = 3


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Hashable]],
    weights: Sequence[float] | None = None,
    k: int = RRF_K,
) -> list[tuple[Hashable, float]]:
    """(item, score) best first; ties keep the order of the first ranking that had them."""
    scores: dict[Hashable, float] = {}
    for ranking, weight in zip(rankings, weights or [1.0] * len(rankings), strict=True):
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])


def fuse_chunks(
    rankings: Sequence[Sequence[RetrievedChunk]],
    top_k: int,
    weights: Sequence[float] | None = None,
    head: int = 0,
) -> list[RetrievedChunk]:
    """Weighted RRF. The first `head` chunks of the first ranking keep their places."""
    by_id: dict[int, RetrievedChunk] = {}
    for ranking in rankings:
        for chunk in ranking:
            by_id.setdefault(chunk.chunk_id, chunk)
    scores = dict(reciprocal_rank_fusion([[c.chunk_id for c in r] for r in rankings], weights))
    lead = [c.chunk_id for c in rankings[0][:head]] if rankings else []
    order = lead + [chunk_id for chunk_id in scores if chunk_id not in set(lead)]
    return [replace(by_id[chunk_id], score=scores[chunk_id]) for chunk_id in order[:top_k]]


class HybridRetriever:
    def __init__(
        self,
        vector: Callable[..., list[RetrievedChunk]] = retrieve_hits,
        entity: EntityRetriever | None = None,
        entity_weight: float = ENTITY_WEIGHT,
        vector_head: int = VECTOR_HEAD,
    ) -> None:
        self._vector = vector
        self._entity = entity or EntityRetriever()
        self._weights = (1.0, entity_weight)
        self._head = vector_head

    def candidates(
        self, query: str, course_id: int, document_id: int | None = None, depth: int = CANDIDATES
    ) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
        """The vector and entity rankings that `retrieve` fuses."""
        vector = self._vector(
            query=query, course_id=course_id, document_id=document_id, top_k=depth
        )
        entity = self._entity.retrieve(query, course_id, document_id, top_k=depth)
        # A parent section and its child would be the same text twice
        parents = {c.parent_chunk_id for c in [*vector, *entity]}
        vector, entity = ([c for c in r if c.chunk_id not in parents] for r in (vector, entity))
        return vector, entity

    def retrieve(
        self,
        query: str,
        course_id: int | None = None,
        document_id: int | None = None,
        top_k: int = 4,
    ) -> list[RetrievedChunk]:
        """Without a course there is no graph to search, and this is plain vector search."""
        if course_id is None:
            return self._vector(query=query, document_id=document_id, top_k=top_k)
        vector, entity = self.candidates(query, course_id, document_id, max(CANDIDATES, top_k))
        return fuse_chunks([vector, entity], top_k, self._weights, self._head)
