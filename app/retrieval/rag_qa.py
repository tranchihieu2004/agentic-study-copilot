from dataclasses import dataclass

from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser

from app.core.config import get_settings
from app.llm.model import count_chat_prompt_tokens, count_tokens, get_llm, truncate_to_tokens
from app.llm.prompts import (
    GENERATOR_PROMPT,
    answer_reminder,
    insufficient_context_reply,
    language_directive,
    sources_heading,
)
from app.retrieval.citations import ensure_citation, source_label
from app.retrieval.context_builder import build_context
from app.retrieval.vector_retriever import RetrievedChunk, VectorRetriever

# Spare room in n_ctx on top of the prompt and the answer
_CTX_MARGIN = 64


@dataclass(slots=True)
class RagAnswer:
    answer: str
    sources: list[RetrievedChunk]


def format_context_with_citations(chunks: list[RetrievedChunk]) -> str:
    """Head each context block with the exact label the model should cite."""
    blocks: list[str] = []
    for c in chunks:
        sec = f"Section: {c.section_path}\n" if c.section_path else ""
        blocks.append(f"{source_label(c.file_name, c.page_number, c.section_path)}\n{sec}{c.content}")
    return "\n\n---\n\n".join(blocks)


def build_messages(query: str, chunks: list[RetrievedChunk]) -> list[BaseMessage]:
    return GENERATOR_PROMPT.format_messages(
        context=format_context_with_citations(chunks),
        query=query,
        language_directive=language_directive(query),
        insufficient_reply=insufficient_context_reply(query),
        answer_reminder=answer_reminder(query),
    )


def prompt_budget() -> int:
    """Configured prompt budget, never larger than what n_ctx leaves beside the answer."""
    settings = get_settings()
    return min(
        settings.rag_prompt_token_budget,
        settings.llm_num_ctx - settings.llm_max_tokens - _CTX_MARGIN,
    )


def answer_with_vector_rag(
    query: str,
    course_id: int | None = None,
    top_k: int = 4,
    document_id: int | None = None,
) -> RagAnswer:
    """Retrieve relevant chunks via pgvector and answer with local Qwen2.5-7B-Instruct."""
    retriever = VectorRetriever()
    # Child hits only: parents are expanded below, where the token budget is known
    hits = retriever.retrieve(
        query=query,
        top_k=top_k,
        course_id=course_id,
        document_id=document_id,
        expand_parent=False,
    )
    if not hits:
        return RagAnswer(answer=insufficient_context_reply(query), sources=[])

    def prompt_tokens(chunks: list[RetrievedChunk]) -> int:
        return count_chat_prompt_tokens(build_messages(query, chunks))

    chunks = build_context(
        hits,
        load_parent=retriever.load_parent,
        load_neighbors=retriever.load_neighbors,
        count_tokens=count_tokens,
        truncate=truncate_to_tokens,
        prompt_tokens=prompt_tokens,
        budget=prompt_budget(),
        chunk_cap=get_settings().rag_chunk_token_cap,
    )
    if not chunks:
        raise ValueError("The question is too long to fit any context in the prompt budget.")

    chain = get_llm(temperature=0.1) | StrOutputParser()
    text = chain.invoke(build_messages(query, chunks)).strip()
    # A refusal cites nothing; every other answer must name its sources
    if text.strip("\"'") != insufficient_context_reply(query):
        labels = [source_label(c.file_name, c.page_number, c.section_path) for c in chunks]
        text = ensure_citation(text, labels, sources_heading(query))
    return RagAnswer(answer=text, sources=chunks)
