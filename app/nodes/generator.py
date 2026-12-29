"""Answer generation and the zero-LLM fallback."""

from collections.abc import Callable
from dataclasses import asdict

from langgraph.runtime import Runtime

from app.llm.prompts import insufficient_context_reply
from app.nodes.state import AgentState, GraphContext, exchange, question_of
from app.retrieval.rag_qa import RagAnswer
from app.retrieval.vector_retriever import RetrievedChunk

Generate = Callable[..., RagAnswer]


def make_generator_node(generate: Generate):
    def generate_node(state: AgentState, runtime: Runtime[GraphContext]) -> AgentState:
        context = runtime.context or GraphContext()
        result = generate(
            question_of(state),
            [RetrievedChunk(**d) for d in state["graded_documents"]],
            thinking=context.thinking,
        )
        update: AgentState = {
            "context_documents": [asdict(c) for c in result.sources],
            "answer": result.answer,
            "citations": result.citations,
            "messages": exchange(state, result.answer),
        }
        if result.empty:
            update["error"] = "empty_answer"
        return update

    return generate_node


def fallback(state: AgentState) -> AgentState:
    answer = insufficient_context_reply(question_of(state))
    return {
        "answer": answer,
        "messages": exchange(state, answer),
        "citations": [],
        "context_documents": [],
        "graded_documents": [],
    }
