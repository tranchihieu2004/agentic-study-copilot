from dataclasses import dataclass

from app.llm.model import get_llm
from app.llm.prompts import GENERATOR_PROMPT
from app.retrieval.vector_retriever import RetrievedChunk, VectorRetriever


@dataclass(slots=True)
class RagAnswer:
    answer: str
    sources: list[RetrievedChunk]


def format_context_with_citations(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with mandatory [file_name, page/slide] headers."""
    blocks: list[str] = []
    for idx, c in enumerate(chunks, start=1):
        sec = f" | {c.section_path}" if c.section_path else ""
        blocks.append(
            f"[{idx}] Source: [{c.file_name}, page {c.page_number}]{sec}\n{c.content}"
        )
    return "\n\n---\n\n".join(blocks)


def answer_with_vector_rag(
    query: str,
    course_id: int | None = None,
    top_k: int = 4,
) -> RagAnswer:
    """Retrieve relevant chunks via pgvector and answer with local Qwen2.5-7B-Instruct."""
    retriever = VectorRetriever()
    chunks = retriever.retrieve(query=query, top_k=top_k, course_id=course_id)
    if not chunks:
        return RagAnswer(
            answer="Không tìm thấy tài liệu liên quan trong cơ sở dữ liệu.",
            sources=[],
        )

    context = format_context_with_citations(chunks)
    llm = get_llm(temperature=0.1)
    prompt = GENERATOR_PROMPT.format(context=context, query=query)
    resp = llm.invoke(prompt)
    text = resp.content if isinstance(resp.content, str) else str(resp.content)
    return RagAnswer(answer=text.strip(), sources=chunks)
