"""Retrieval node: pure pgvector search, no LLM."""

from collections.abc import Callable
from dataclasses import asdict

from app.nodes.state import AgentState, question_of
from app.retrieval.vector_retriever import RetrievedChunk

Search = Callable[..., list[RetrievedChunk]]


def prefer_children(hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Drop a parent section when one of its own children also matched."""
    parents = {h.parent_chunk_id for h in hits}
    return [h for h in hits if h.chunk_id not in parents]


def make_retriever_node(
    search: Search, top_k: int, routes: dict[str, Search] | None = None
) -> Callable[[AgentState], AgentState]:
    """`routes` holds the other searches the router may pick; `search` is the default."""

    def retrieve(state: AgentState) -> AgentState:
        chosen = (routes or {}).get(state.get("route") or "", search)
        hits = chosen(
            query=state.get("rewritten_query") or question_of(state),
            course_id=state.get("course_id"),
            document_id=state.get("document_id"),
            top_k=top_k,
        )
        return {"documents": [asdict(h) for h in prefer_children(hits)]}

    return retrieve
