"""Refusal check through the real graph: which questions get answered, and which refused.

    python -m scripts.eval_refusal --grader gate --top-k 4
    python -m scripts.eval_refusal --grader gate --top-k 8 --ids hoc_sau-16 hoc_sau-17
    RAG_RETRIEVER=hybrid python -m scripts.eval_refusal --top-k 8

Takes minutes per question on CPU. A gold page counts as found when a context block
starts on it, so a parent block can make that number too low. The llama.cpp prompt cache
is reset before every question, so a result does not depend on the question before it.
"""

import argparse
import json
import logging
import time
from pathlib import Path

from app.core.config import get_settings
from app.database.repositories.course_repo import CourseRepository
from app.database.session import get_db_session
from app.llm.model import reset_prompt_cache
from app.llm.prompts import insufficient_context_reply
from app.nodes.graph import _default_score, build_graph
from app.nodes.state import GraphContext, new_turn

QUESTION_FILES = [
    Path("data/eval/ab_questions.jsonl"),
    Path("data/eval/refusal_questions.jsonl"),
    Path("data/eval/refusal_cross_course.jsonl"),
]


def load(paths: list[Path], ids: list[str] | None) -> list[dict]:
    rows = [
        json.loads(line)
        for path in paths
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [r for r in rows if r["status"] == "verified" and (ids is None or r["id"] in ids)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--grader", choices=("batch", "pointwise", "gate"), default="gate")
    parser.add_argument("--top-k", type=int, default=4, help="passages retrieved, at most 8")
    parser.add_argument("--questions", type=Path, nargs="+", default=QUESTION_FILES)
    parser.add_argument("--ids", nargs="+", default=None)
    parser.add_argument("--output", type=Path, default=Path("data/eval/runs"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    rows = load(args.questions, args.ids)
    if not rows:
        raise SystemExit("No verified question matches")
    with get_db_session() as session:
        repo = CourseRepository(session)
        courses = {}
        for code in {r["course"] for r in rows}:
            course = repo.get_by_code(code)
            if course is None:
                raise SystemExit(f"Course {code!r} is not in the database: ingest it first")
            courses[code] = course.id

    scored: list[int] = []

    def score(messages):
        value = _default_score(messages)
        scored.append(value)
        return value

    retriever = get_settings().rag_retriever
    app = build_graph(top_k=args.top_k, grader=args.grader, score=score, retriever=retriever)
    args.output.mkdir(parents=True, exist_ok=True)
    name = f"refusal-{args.grader}-{retriever}-k{args.top_k}-{time.strftime('%Y%m%d-%H%M%S')}"
    path = args.output / f"{name}.jsonl"
    records = []
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            scored.clear()
            reset_prompt_cache()
            started = time.perf_counter()
            state = app.invoke(new_turn(row["question"], courses[row["course"]]),
                               context=GraphContext())
            gold = {(g["file"], g["page"]) for g in row["gold"]}
            in_context = gold & {(d["file_name"], d["page_number"])
                                 for d in state["context_documents"]}
            record = {
                "id": row["id"], "course": row["course"], "expected": row["expected"],
                "refused": state["answer"].strip("\"'") == insufficient_context_reply(row["question"]),
                "scores": list(scored), "passages": len(state["documents"]),
                "kept": len(state["graded_documents"]),
                "gold_total": len(gold), "gold_in_context": len(in_context),
                "seconds": round(time.perf_counter() - started, 1), "error": state["error"],
                "citations": state["citations"], "question": row["question"],
                "answer": state["answer"],
            }
            records.append(record)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()  # a long run keeps what it has
            print(f"{record['id']:<28} {record['expected']:<6} refused={record['refused']!s:<5} "
                  f"scores={record['scores']} kept {record['kept']}/{record['passages']} "
                  f"gold {record['gold_in_context']}/{record['gold_total']} "
                  f"{record['seconds']:.0f}s", flush=True)

    wanted = [r for r in records if r["expected"] == "answer"]
    unwanted = [r for r in records if r["expected"] != "answer"]
    print(f"\n{args.grader} {retriever} top_k={args.top_k}: "
          f"refused unanswerable {sum(r['refused'] for r in unwanted)}/{len(unwanted)}, "
          f"answered {sum(not r['refused'] for r in wanted)}/{len(wanted)}, "
          f"gold pages in context {sum(r['gold_in_context'] for r in wanted)}/"
          f"{sum(r['gold_total'] for r in wanted)}, "
          f"mean {sum(r['seconds'] for r in records) / len(records):.0f}s")
    print(f"details: {path}")


if __name__ == "__main__":
    main()
