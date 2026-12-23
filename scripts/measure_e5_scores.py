"""Print E5 cosine similarities for on-topic vs off-topic queries to choose rag_min_score."""

import argparse

from app.database.repositories.chunk_repo import ChunkRepository
from app.database.repositories.course_repo import CourseRepository
from app.database.session import get_db_session
from app.ingestion.vector_builder import get_embedder

QUERIES = {
    "positive": [
        "What is imbalanced data?",
        "How does Geometric SMOTE generate synthetic samples?",
        "What is undersampling?",
        "Dữ liệu mất cân bằng là gì?",
        "Geometric SMOTE hoạt động như thế nào?",
        "Phương pháp undersampling làm gì?",
    ],
    "negative": [
        "What is a deadlock?",
        "What are the four conditions for deadlock?",
        "Deadlock là gì?",
        "Giải thích thuật toán Banker.",
        "How does virtual memory paging work?",
        "Cách nấu phở bò?",
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", "-c", default="OS101")
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()

    embedder = get_embedder()
    scores: dict[str, list[list[float]]] = {}
    with get_db_session() as session:
        course = CourseRepository(session).get_by_code(args.course)
        if course is None:
            raise SystemExit(f"Course '{args.course}' not found.")
        repo = ChunkRepository(session)
        for group, queries in QUERIES.items():
            print(f"\n=== {group} (top-{args.top_k}, course {args.course}) ===")
            for query in queries:
                hits = repo.search_similar_with_scores(
                    embedder.embed_query(query), limit=args.top_k, course_id=course.id
                )
                if not hits:
                    raise SystemExit("No embedded chunks in this course.")
                values = [1.0 - distance for _, distance, _, _ in hits]
                scores.setdefault(group, []).append(values)
                print(f"{' '.join(f'{v:.3f}' for v in values)}  {query}")

    print("\n=== Summary ===")
    for group, rows in scores.items():
        for label, values in (("top-1", [r[0] for r in rows]), ("all hits", sum(rows, []))):
            values = sorted(values)
            print(
                f"{group:8} {label:8} min={values[0]:.3f} "
                f"median={values[len(values) // 2]:.3f} max={values[-1]:.3f}"
            )


if __name__ == "__main__":
    main()
