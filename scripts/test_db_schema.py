"""Verify ORM models, constraints, HNSW index, repositories, and pgvector search."""

import uuid

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.database.models.conversation import Conversation, Message
from app.database.repositories.chunk_repo import ChunkRepository
from app.database.repositories.course_repo import CourseRepository
from app.database.repositories.document_repo import DocumentRepository
from app.database.repositories.graph_repo import GraphRepository
from app.database.session import get_db_session


def _assert_integrity_error(session, label: str, fn) -> None:
    """Run fn inside a SAVEPOINT and verify it raises IntegrityError."""
    try:
        with session.begin_nested():
            fn()
            session.flush()
    except IntegrityError:
        print(f"[OK] Constraint enforced: {label}")
        return
    raise AssertionError(f"Expected IntegrityError for: {label}")


def main() -> None:
    dummy_vec = [0.01] * 384
    test_hash = f"test_hash_{uuid.uuid4().hex[:12]}"

    with get_db_session() as session:
        course_repo = CourseRepository(session)
        doc_repo = DocumentRepository(session)
        chunk_repo = ChunkRepository(session)
        graph_repo = GraphRepository(session)

        course = course_repo.get_or_create(code="CS101", name="Algorithms & Data Structures")
        doc = doc_repo.create_document(
            course_id=course.id,
            file_name="test_algo.pdf",
            file_path="data/test_algo.pdf",
            file_type="pdf",
            file_hash=test_hash,
        )
        doc_repo.add_page(doc.id, page_number=1, content_markdown="# Binary Search\nO(log n)")
        doc_repo.upsert_ingestion_metadata(
            document_id=doc.id,
            file_name="test_algo.pdf",
            file_hash=test_hash,
            parser_version="1.0",
            chunking_version="1.0",
            embedding_model="intfloat/multilingual-e5-small",
            llm_model="qwen2.5:7b",
            status="completed",
            chunks_count=2,
            error_message=None,
        )

        parent = chunk_repo.create_chunk(
            document_id=doc.id,
            course_id=course.id,
            page_number=1,
            chunk_index=0,
            section_path="Chapter 1 > Binary Search",
            content_type="heading",
            token_count=12,
            content="# Binary Search\nBinary search runs in O(log n) time.",
            embedding=dummy_vec,
            metadata_json={"file_name": "test_algo.pdf"},
        )
        child = chunk_repo.create_chunk(
            document_id=doc.id,
            course_id=course.id,
            parent_chunk_id=parent.id,
            page_number=1,
            chunk_index=1,
            section_path="Chapter 1 > Binary Search",
            content_type="text",
            token_count=8,
            content="Binary search runs in O(log n) time.",
            embedding=dummy_vec,
            metadata_json={"file_name": "test_algo.pdf"},
        )
        assert chunk_repo.get_parent_chunk(child).id == parent.id

        n1 = graph_repo.get_or_create_node(course.id, "method", "Binary Search")
        n2 = graph_repo.get_or_create_node(course.id, "measure", "O(log n) Time Complexity")
        for node in (n1, n2):
            graph_repo.add_mention(node, doc.id, 1, node.canonical_name, node.node_type)
        graph_repo.add_edge(
            course_id=course.id,
            source_node_id=n1.id,
            target_node_id=n2.id,
            relationship_type="has_property",
            evidence="Binary search runs in O(log n) time.",
            confidence=0.95,
            verification="supported",
            source_document_id=doc.id,
            source_page=1,
        )
        edges = graph_repo.get_edges_for_document(doc.id)
        assert len(edges) == 1 and edges[0].source_node.canonical_name == "Binary Search"

        conv = Conversation(
            thread_id=f"thread_{uuid.uuid4().hex[:12]}",
            course_id=course.id,
            title="Test Session",
        )
        session.add(conv)
        session.flush()
        session.add(Message(conversation_id=conv.id, role="user", content="What is binary search?"))
        session.flush()

        # 1. Duplicate (course_id, file_hash) in documents
        _assert_integrity_error(
            session,
            "duplicate (course_id, file_hash) in documents",
            lambda: doc_repo.create_document(
                course_id=course.id,
                file_name="dup.pdf",
                file_path="data/dup.pdf",
                file_type="pdf",
                file_hash=test_hash,
            ),
        )

        # 2. Duplicate (document_id, page_number) in document_pages
        _assert_integrity_error(
            session,
            "duplicate (document_id, page_number) in document_pages",
            lambda: doc_repo.add_page(doc.id, page_number=1, content_markdown="dup page"),
        )

        # 3. Invalid confidence in graph_edges (1.5 and -0.1)
        _assert_integrity_error(
            session,
            "confidence=1.5 in graph_edges",
            lambda: graph_repo.add_edge(
                course_id=course.id,
                source_node_id=n1.id,
                target_node_id=n2.id,
                relationship_type="uses",
                evidence="bad high confidence",
                confidence=1.5,
                verification="supported",
                source_document_id=doc.id,
                source_page=1,
            ),
        )
        _assert_integrity_error(
            session,
            "confidence=-0.1 in graph_edges",
            lambda: graph_repo.add_edge(
                course_id=course.id,
                source_node_id=n1.id,
                target_node_id=n2.id,
                relationship_type="addresses",
                evidence="bad low confidence",
                confidence=-0.1,
                verification="supported",
                source_document_id=doc.id,
                source_page=1,
            ),
        )

        # 4. Invalid role in messages
        _assert_integrity_error(
            session,
            "role='invalid' in messages",
            lambda: session.add(
                Message(conversation_id=conv.id, role="invalid", content="bad role")
            ),
        )

        # 5. Verify HNSW index exists in pg_indexes
        idx_row = session.execute(
            text(
                "SELECT indexname, indexdef FROM pg_indexes "
                "WHERE tablename = 'chunks' AND indexname = 'ix_chunks_embedding_hnsw';"
            )
        ).fetchone()
        assert idx_row is not None, "Missing ix_chunks_embedding_hnsw index on chunks"
        print(f"[OK] HNSW index found: {idx_row[0]}")

        # 6. Verify pgvector search with content_types filter
        results = chunk_repo.search_similar(
            dummy_vec, limit=3, course_id=course.id, content_types=["text"]
        )
        assert len(results) >= 1
        print(f"[OK] pgvector search returned {len(results)} chunk(s).")

        # Roll back test records so database stays clean
        session.rollback()

    print("All DB schema, constraint, HNSW, and pgvector checks PASSED.")


if __name__ == "__main__":
    main()
