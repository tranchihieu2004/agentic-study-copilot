"""Thin LangChain view of the SQLAlchemy/pgvector retriever."""

from typing import Any

from langchain_core.documents import Document

from app.retrieval.vector_retriever import RetrievedChunk, VectorRetriever

_METADATA_FIELDS = (
    "chunk_id",
    "parent_chunk_id",
    "document_id",
    "file_name",
    "page_number",
    "section_path",
    "score",
    "content_type",
)


def to_documents(chunks: list[RetrievedChunk]) -> list[Document]:
    return [
        Document(
            page_content=chunk.content,
            metadata={name: getattr(chunk, name) for name in _METADATA_FIELDS},
        )
        for chunk in chunks
    ]


def retrieve_documents(query: str, **retrieve_kwargs: Any) -> list[Document]:
    """Same arguments as VectorRetriever.retrieve."""
    return to_documents(VectorRetriever().retrieve(query, **retrieve_kwargs))
