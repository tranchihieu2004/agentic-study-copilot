"""LangGraph state and per-run context for the vector RAG workflow.

State holds plain values and LangChain messages, both of which checkpoints load without
a msgpack allowlist. Clients and sessions are injected through node factories, never
stored here.
"""

from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph.message import add_messages

# CLAUDE.md caps agent retry loops at 2
MAX_REWRITES_LIMIT = 2


class AgentState(TypedDict, total=False):
    # Turn input: build it with new_turn() so a previous turn's filters never carry over
    query: str
    course_id: int | None
    document_id: int | None
    # The conversation of this thread; kept across turns and only appended to
    messages: Annotated[list[AnyMessage], add_messages]
    # Per-turn values, reset by the prepare node
    standalone_query: str | None  # a follow-up rewritten to make sense on its own
    route: str | None  # set by the router: "vector", "graph" or "hybrid"
    rewritten_query: str | None  # used for retrieval only
    documents: list[dict[str, Any]]  # asdict(RetrievedChunk) child hits of the last search
    graded_documents: list[dict[str, Any]]  # relevant hits
    graded_ids: list[int]  # chunk ids already graded this turn
    is_relevant: bool
    rewrite_count: int
    context_documents: list[dict[str, Any]]  # blocks the generator actually received
    answer: str
    citations: list[str]
    error: str | None


@dataclass(frozen=True, slots=True)
class GraphContext:
    """Run options; passed per call and never checkpointed."""

    thinking: bool = False
    max_rewrites: int = 0


def new_turn(
    query: str, course_id: int | None = None, document_id: int | None = None
) -> AgentState:
    return {"query": query, "course_id": course_id, "document_id": document_id}


def turn_defaults() -> AgentState:
    return {
        "standalone_query": None,
        "route": None,
        "rewritten_query": None,
        "documents": [],
        "graded_documents": [],
        "graded_ids": [],
        "is_relevant": False,
        "rewrite_count": 0,
        "context_documents": [],
        "answer": "",
        "citations": [],
        "error": None,
    }


def ungraded(state: AgentState) -> list[dict[str, Any]]:
    """Hits of the last search that no grader call has seen yet."""
    seen = set(state.get("graded_ids", []))
    return [d for d in state.get("documents", []) if d["chunk_id"] not in seen]


def question_of(state: AgentState) -> str:
    """The question to search, grade, answer and cite against."""
    return state.get("standalone_query") or state["query"]


def exchange(state: AgentState, answer: str) -> list[AnyMessage]:
    """This turn as messages: what the user typed, not its rewrite, and the reply."""
    return [HumanMessage(state["query"]), AIMessage(answer)]
