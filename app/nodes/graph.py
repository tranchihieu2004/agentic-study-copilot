"""The LangGraph question-answering workflow.

prepare -> [contextualize] -> [route] -> retrieve -> grade -> generate
                                             ^        |
                                             +- rewrite (when allowed) ; otherwise fallback

contextualize runs only when the thread has earlier messages, and route only with the
router retriever. fallback makes no LLM call.
"""

from typing import Any

from langchain_core.messages import BaseMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from app.core.config import get_settings
from app.llm.model import get_llm, invoke_text, reset_prompt_cache, truncate_to_tokens
from app.llm.schemas import BatchGradeOutput, PassageScore, RouterOutput
from app.llm.structured_output import invoke_structured
from app.nodes.generator import Generate, fallback, make_generator_node
from app.nodes.grader import (
    MAX_PASSAGES,
    Grade,
    Score,
    Truncate,
    make_gate_grader_node,
    make_grader_node,
    make_pointwise_grader_node,
)
from app.nodes.memory import (
    CONTEXTUALIZE_MAX_TOKENS,
    Contextualize,
    make_contextualize_node,
)
from app.nodes.retriever import Search, make_retriever_node
from app.nodes.rewrite import REWRITE_MAX_TOKENS, Rewrite, make_rewrite_node
from app.nodes.router import Route, make_router_node
from app.nodes.state import (
    MAX_REWRITES_LIMIT,
    AgentState,
    GraphContext,
    new_turn,
    turn_defaults,
    ungraded,
)
from app.retrieval.graph_retriever import EntityRetriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.rag_qa import RagAnswer, generate_answer, retrieve_hits
from app.retrieval.vector_retriever import RetrievedChunk


def _can_rewrite(state: AgentState, runtime: Runtime[GraphContext]) -> bool:
    context = runtime.context or GraphContext()
    return state.get("rewrite_count", 0) < min(context.max_rewrites, MAX_REWRITES_LIMIT)


def _after_retrieve(state: AgentState, runtime: Runtime[GraphContext]) -> str:
    if ungraded(state):
        return "grade"
    # Zero hits may improve with a rewrite; only already-rejected hits will not
    if not state.get("documents") and _can_rewrite(state, runtime):
        return "rewrite"
    return "fallback"


def _after_grade(state: AgentState, runtime: Runtime[GraphContext]) -> str:
    if state["is_relevant"]:
        return "generate"
    return "rewrite" if _can_rewrite(state, runtime) else "fallback"


def _prepare(state: AgentState) -> AgentState:
    return turn_defaults()


def _grading_llm() -> Any:
    return get_llm(temperature=get_settings().rag_grade_temperature)


def _default_grade(messages: list[BaseMessage]) -> BatchGradeOutput:
    return invoke_structured(
        _grading_llm(), BatchGradeOutput, messages, max_retries=1, max_tokens=256
    )


def _default_score(messages: list[BaseMessage]) -> int:
    return invoke_structured(
        _grading_llm(), PassageScore, messages, max_retries=1, max_tokens=16
    ).score


def _default_rewrite(messages: list[BaseMessage]) -> str:
    return invoke_text(messages, thinking=False, max_tokens=REWRITE_MAX_TOKENS)[0]


def _default_route(messages: list[BaseMessage]) -> str:
    return invoke_structured(
        _grading_llm(), RouterOutput, messages, max_retries=1, max_tokens=32
    ).route


def _default_contextualize(messages: list[BaseMessage]) -> str:
    reset_prompt_cache()  # after an answer, the cache made it keep "nó" as it was
    return invoke_text(
        messages, thinking=False, max_tokens=CONTEXTUALIZE_MAX_TOKENS, temperature=0.0
    )[0]


def _graph_search(vector: Search, entity: EntityRetriever) -> Search:
    """Entity-chunk links only. Without a course or a linked page it is vector search."""

    def search(*, query, course_id, document_id, top_k):
        hits = []
        if course_id is not None:
            hits = entity.retrieve(query, course_id, document_id, top_k=top_k)
        return hits or vector(
            query=query, course_id=course_id, document_id=document_id, top_k=top_k
        )

    return search


def build_graph(
    *,
    search: Search = retrieve_hits,
    grade: Grade = _default_grade,
    score: Score = _default_score,
    grader: str | None = None,
    rewrite: Rewrite = _default_rewrite,
    generate: Generate = generate_answer,
    truncate: Truncate = truncate_to_tokens,
    retriever: str | None = None,
    route: Route = _default_route,
    contextualize: Contextualize = _default_contextualize,
    entity: EntityRetriever | None = None,
    top_k: int = 5,
    checkpointer: BaseCheckpointSaver | None = None,
) -> Any:
    """Compile the workflow. The model loads on the first LLM node, not here.

    `grader` is "batch", "pointwise" or "gate"; None takes the `rag_grader` setting.
    `retriever` is "vector", "hybrid" or "router"; None takes `rag_retriever`. `search`
    is the vector search that the other two build on.
    """
    settings = get_settings()
    mode = grader or settings.rag_grader
    if mode == "pointwise":
        grade_node = make_pointwise_grader_node(score, truncate, settings.rag_min_passage_score)
    elif mode == "gate":
        grade_node = make_gate_grader_node(score, truncate, settings.rag_min_passage_score)
    else:
        grade_node = make_grader_node(grade, truncate)
    retrieval = retriever or settings.rag_retriever
    routes: dict[str, Search] = {}
    if retrieval != "vector":
        entity = entity or EntityRetriever()
        hybrid = HybridRetriever(vector=search, entity=entity).retrieve
        if retrieval == "hybrid":
            search = hybrid
        else:
            routes = {"graph": _graph_search(search, entity), "hybrid": hybrid}
    graph = StateGraph(AgentState, context_schema=GraphContext)
    graph.add_node("prepare", _prepare)
    graph.add_node("contextualize", make_contextualize_node(contextualize, truncate))
    graph.add_node(
        "retrieve", make_retriever_node(search, min(max(top_k, 1), MAX_PASSAGES), routes)
    )
    graph.add_node("grade", grade_node)
    graph.add_node("rewrite", make_rewrite_node(rewrite))
    graph.add_node("generate", make_generator_node(generate))
    graph.add_node("fallback", fallback)

    graph.add_edge(START, "prepare")
    first = "retrieve"
    if retrieval == "router":
        graph.add_node("route", make_router_node(route))
        graph.add_edge("route", "retrieve")
        first = "route"
    graph.add_conditional_edges(
        "prepare",
        lambda state: "contextualize" if state.get("messages") else first,
        ["contextualize", first],
    )
    graph.add_edge("contextualize", first)
    graph.add_conditional_edges("retrieve", _after_retrieve, ["grade", "rewrite", "fallback"])
    graph.add_conditional_edges("grade", _after_grade, ["generate", "rewrite", "fallback"])
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", END)
    graph.add_edge("fallback", END)
    return graph.compile(checkpointer=checkpointer)


def answer_with_vector_rag(
    query: str,
    course_id: int | None = None,
    top_k: int = 4,
    document_id: int | None = None,
    **dependencies: Any,
) -> RagAnswer:
    """One question through the graph without a checkpoint, so passages are graded first.

    Qwen3 answers off-topic questions from its own knowledge despite the generator
    prompt, so there is deliberately no ungraded path. `top_k` is capped at 8.
    """
    app = build_graph(top_k=top_k, **dependencies)
    state = app.invoke(new_turn(query, course_id, document_id), context=GraphContext())
    return RagAnswer(
        answer=state["answer"],
        sources=[RetrievedChunk(**d) for d in state["context_documents"]],
        citations=state["citations"],
        empty=state["error"] == "empty_answer",
    )
