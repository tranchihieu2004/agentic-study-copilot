"""Phase 4A: vector-only LangGraph workflow.

prepare -> retrieve -> grade -> generate
                 ^        |
                 +- rewrite (when allowed) ; otherwise fallback (no LLM)
"""

from typing import Any

from langchain_core.messages import BaseMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from app.core.config import get_settings
from app.llm.model import get_llm, invoke_text, truncate_to_tokens
from app.llm.schemas import BatchGradeOutput, PassageScore
from app.llm.structured_output import invoke_structured
from app.nodes.generator import Generate, fallback, make_generator_node
from app.nodes.grader import (
    MAX_PASSAGES,
    Grade,
    Score,
    Truncate,
    make_grader_node,
    make_pointwise_grader_node,
)
from app.nodes.retriever import Search, make_retriever_node
from app.nodes.rewrite import REWRITE_MAX_TOKENS, Rewrite, make_rewrite_node
from app.nodes.state import (
    MAX_REWRITES_LIMIT,
    AgentState,
    GraphContext,
    new_turn,
    turn_defaults,
    ungraded,
)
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


def build_graph(
    *,
    search: Search = retrieve_hits,
    grade: Grade = _default_grade,
    score: Score = _default_score,
    grader: str | None = None,
    rewrite: Rewrite = _default_rewrite,
    generate: Generate = generate_answer,
    truncate: Truncate = truncate_to_tokens,
    top_k: int = 5,
    checkpointer: BaseCheckpointSaver | None = None,
) -> Any:
    """Compile the workflow. The model loads on the first LLM node, not here.

    `grader` is "batch" or "pointwise"; None takes the `rag_grader` setting.
    """
    settings = get_settings()
    if (grader or settings.rag_grader) == "pointwise":
        grade_node = make_pointwise_grader_node(score, truncate, settings.rag_min_passage_score)
    else:
        grade_node = make_grader_node(grade, truncate)
    graph = StateGraph(AgentState, context_schema=GraphContext)
    graph.add_node("prepare", _prepare)
    graph.add_node("retrieve", make_retriever_node(search, min(max(top_k, 1), MAX_PASSAGES)))
    graph.add_node("grade", grade_node)
    graph.add_node("rewrite", make_rewrite_node(rewrite))
    graph.add_node("generate", make_generator_node(generate))
    graph.add_node("fallback", fallback)

    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "retrieve")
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
