"""End-to-end verification of pgvector retrieval and Qwen2.5-7B cited answer."""

from app.database.repositories.course_repo import CourseRepository
from app.database.session import get_db_session
from app.retrieval.rag_qa import answer_with_vector_rag


def main() -> None:
    with get_db_session() as session:
        course = CourseRepository(session).get_by_code("CS101")
        if course is None:
            raise RuntimeError("Course CS101 not found. Run `python -m scripts.test_ingestion` first.")
        course_id = course.id

    query = "What is the time complexity of Binary Search and can Dijkstra handle negative weights?"
    print(f"[1/2] Querying Vector RAG for course CS101: {query}")
    result = answer_with_vector_rag(query=query, course_id=course_id, top_k=4)

    print(f"[2/2] Retrieved {len(result.sources)} chunk(s):")
    for src in result.sources:
        print(
            f"      - [{src.file_name}, page {src.page_number}] "
            f"type={src.content_type} score={src.score:.3f} section={src.section_path}"
        )

    print("\n=== Qwen2.5-7B Answer ===")
    print(result.answer)
    assert len(result.sources) > 0 and len(result.answer) > 0
    print("\nPhase 2 Vector RAG verification PASSED.")


if __name__ == "__main__":
    main()
