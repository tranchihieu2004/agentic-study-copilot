"""A/B: vector retrieval against vector + entity–chunk, on the verified questions.

    python -X utf8 -m scripts.ab_retrieval -c hoc_sau                 # pages only, no LLM
    python -X utf8 -m scripts.ab_retrieval -c hoc_sau --sweep         # fusion settings
    python -X utf8 -m scripts.ab_retrieval -c hoc_sau --answers       # also answers, with Qwen
    python -X utf8 -m scripts.ab_retrieval -c hoc_sau --answers --ids hoc_sau-05

A gold page counts as found when a retrieved chunk starts on it. Questions without a
gold page (the unanswerable ones) only count with --answers. BM25 arms are there to
tell what the graph adds beyond plain keyword search; no product code uses BM25.
"""

import argparse
import json
import logging
import math
import re
import time
from collections import Counter
from pathlib import Path

from app.core.graph_schema import fold_text
from app.database.repositories.course_repo import CourseRepository
from app.database.session import get_db_session
from app.llm.prompts import insufficient_context_reply
from app.retrieval.graph_retriever import EntityRetriever, load_child_chunks, load_entities
from app.retrieval.hybrid_retriever import (
    CANDIDATES,
    ENTITY_WEIGHT,
    VECTOR_HEAD,
    HybridRetriever,
    fuse_chunks,
)
from app.retrieval.rag_qa import retrieve_hits
from app.retrieval.vector_retriever import RetrievedChunk

ARMS = ("vector", "entity", "vector+entity", "vector+bm25", "vector+bm25+entity")
PRODUCT_ARMS = ("vector", "vector+entity")  # the ones --answers runs


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", fold_text(text))


def bm25_ranking(
    query: str, chunks: list[RetrievedChunk], limit: int, k1: float = 1.5, b: float = 0.75
) -> list[RetrievedChunk]:
    documents = [Counter(tokens(f"{c.section_path or ''} {c.content}")) for c in chunks]
    lengths = [sum(d.values()) for d in documents]
    average = sum(lengths) / len(lengths) if lengths else 0.0
    scores = [0.0] * len(chunks)
    for term in set(tokens(query)):
        holding = sum(term in d for d in documents)
        if not holding:
            continue
        idf = math.log(1 + (len(chunks) - holding + 0.5) / (holding + 0.5))
        for i, document in enumerate(documents):
            seen = document[term]
            scores[i] += idf * seen * (k1 + 1) / (seen + k1 * (1 - b + b * lengths[i] / average))
    order = sorted((i for i in range(len(chunks)) if scores[i] > 0), key=lambda i: -scores[i])
    return [chunks[i] for i in order[:limit]]


def rankings(query: str, course_id: int, hybrid: HybridRetriever,
             chunks: list[RetrievedChunk], depth: int) -> dict[str, list[RetrievedChunk]]:
    vector, linked = hybrid.candidates(query, course_id, depth=depth)
    keyword = bm25_ranking(query, chunks, depth)
    return {
        "vector": vector,
        "entity": linked,
        "vector+entity": fuse_chunks([vector, linked], depth, (1.0, ENTITY_WEIGHT), VECTOR_HEAD),
        "vector+bm25": fuse_chunks([vector, keyword], depth),
        "vector+bm25+entity": fuse_chunks([vector, keyword, linked], depth),
    }


def page_metrics(ranked: list[tuple[str, int]], gold: set[tuple[str, int]], k: int) -> dict:
    found = gold & set(ranked[:k])
    first = next((i for i, page in enumerate(ranked[:k], start=1) if page in gold), None)
    return {
        "recall": len(found) / len(gold),
        "hit": bool(found),
        "full": found == gold,
        "rr": 1 / first if first else 0.0,
    }


def mean(rows: list[dict], key: str) -> float:
    return sum(r[key] for r in rows) / len(rows)


def report_retrieval(results: list[dict], ks: list[int]) -> None:
    scored = [r for r in results if r["gold"]]
    if not scored:
        return
    for k in ks:
        print(f"\n== top {k}, {len(scored)} questions with gold pages")
        print(f"{'arm':<20}{'recall':>8}{'hit':>7}{'full':>7}{'MRR':>7}{'ms':>7}")
        for arm in ARMS:
            rows = [r["metrics"][arm][str(k)] for r in scored]
            print(f"{arm:<20}{mean(rows, 'recall'):>8.3f}{mean(rows, 'hit'):>7.2f}"
                  f"{mean(rows, 'full'):>7.2f}{mean(rows, 'rr'):>7.3f}"
                  f"{sum(r['ms'] for r in scored) / len(scored):>7.0f}")
        categories = sorted({r["category"] for r in scored})
        print(f"\nrecall@{k} by category")
        print(f"{'arm':<20}" + "".join(f"{c:>12}" for c in categories))
        for arm in ARMS:
            print(f"{arm:<20}" + "".join(
                f"{mean([r['metrics'][arm][str(k)] for r in scored if r['category'] == c], 'recall'):>12.3f}"
                for c in categories))
        for other in ARMS[1:]:
            change = [r["metrics"][other][str(k)]["recall"] - r["metrics"]["vector"][str(k)]["recall"]
                      for r in scored]
            better = [r["id"] for r, d in zip(scored, change) if d > 0]
            worse = [r["id"] for r, d in zip(scored, change) if d < 0]
            print(f"{other} vs vector: better {len(better)} {better}, worse {len(worse)} {worse}")


# Settings tried by --sweep: entity weight in RRF, and vector ranks left untouched
WEIGHTS = (0.1, 0.25, 0.5, 1.0, 2.0)
HEADS = (0, 1, 2, 3, 4, 5, 6)


def pick(table: dict, ids: list[str], floor: float, ks: list[int]) -> tuple[float, int]:
    """Best (weight, head): MRR@deep not below vector, then recall deep, then recall shallow."""
    def key(setting):
        rows = [table[setting][i] for i in ids]
        mrr = mean([r[max(ks)] for r in rows], "rr")
        return (mrr >= floor - 1e-9, mean([r[max(ks)] for r in rows], "recall"),
                mean([r[min(ks)] for r in rows], "recall"), mrr,
                -abs(setting[0] - 1.0), -setting[1])  # ties: the plainest setting
    return max(table, key=key)


def report_sweep(candidates: list[tuple], ks: list[int]) -> None:
    """Sweep the fusion on the scored questions, then check the choice on held-out ones."""
    table: dict[tuple[float, int], dict] = {}
    for weight in WEIGHTS:
        for head in HEADS:
            table[weight, head] = {
                row_id: {
                    k: page_metrics(
                        [(c.file_name, c.page_number) for c in
                         fuse_chunks([vector, linked], k, (1.0, weight), head)], gold, k)
                    for k in ks
                }
                for row_id, gold, vector, linked in candidates
            }
    baseline = {
        row_id: {k: page_metrics([(c.file_name, c.page_number) for c in vector], gold, k)
                 for k in ks}
        for row_id, gold, vector, _ in candidates
    }
    ids = list(baseline)
    floor = mean([baseline[i][max(ks)] for i in ids], "rr")

    def line(label: str, rows: list[dict]) -> str:
        return f"{label:<34}" + "".join(
            f"{mean([r[k] for r in rows], 'recall'):>10.3f}{mean([r[k] for r in rows], 'rr'):>8.3f}"
            for k in ks)

    header = f"{'setting':<34}" + "".join(f"{f'recall@{k}':>10}{f'MRR@{k}':>8}" for k in ks)
    print(f"\n== sweep on {len(ids)} questions\n{header}")
    print(line("vector", [baseline[i] for i in ids]))
    for (weight, head), rows in table.items():
        print(line(f"entity weight {weight:<5} head {head}", [rows[i] for i in ids]))
    best = pick(table, ids, floor, ks)
    print(f"\nchosen on all questions: entity weight {best[0]}, vector head {best[1]}")
    print(line("chosen (fitted on these)", [table[best][i] for i in ids]))
    held_out, choices = [], Counter()
    for row_id in ids:
        rest = [i for i in ids if i != row_id]
        choice = pick(table, rest, mean([baseline[i][max(ks)] for i in rest], "rr"), ks)
        choices[choice] += 1
        held_out.append(table[choice][row_id])
    print(line("leave-one-out (held-out)", held_out))
    print(f"settings chosen across folds (weight, head): {dict(choices)}")


def answer(row: dict, arm: str, course_id: int, search, top_k: int) -> dict:
    """One graded answer, recording how far the gold pages got: retrieved, graded, in prompt."""
    from app.nodes.graph import build_graph
    from app.nodes.state import GraphContext, new_turn

    app = build_graph(top_k=top_k, **({} if search is None else {"search": search}))
    started = time.perf_counter()
    state = app.invoke(new_turn(row["question"], course_id), context=GraphContext())
    seconds = time.perf_counter() - started
    gold = {(g["file"], g["page"]) for g in row["gold"]}

    def found(documents: list[dict]) -> int:
        return len(gold & {(d["file_name"], d["page_number"]) for d in documents})

    text = state["answer"]
    return {
        "id": row["id"], "arm": arm, "expected": row["expected"],
        "refused": text.strip("\"'") == insufficient_context_reply(row["question"]),
        "gold_total": len(gold), "gold_retrieved": found(state["documents"]),
        "gold_graded": found(state["graded_documents"]),
        # a parent block carries its first page, so this can undercount
        "gold_in_context": found(state["context_documents"]),
        "passages": len(state["documents"]), "kept": len(state["graded_documents"]),
        "error": state["error"], "seconds": round(seconds, 1),
        "citations": state["citations"], "answer": text,
        "question": row["question"], "key_points": row["key_points"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-c", "--course", required=True, help="course code, e.g. hoc_sau")
    parser.add_argument("--questions", type=Path, default=Path("data/eval/ab_questions.jsonl"))
    parser.add_argument("--k", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--ids", nargs="+", default=None)
    parser.add_argument("--sweep", action="store_true", help="try fusion weights and heads")
    parser.add_argument("--answers", action="store_true", help="also run Qwen: minutes per question")
    parser.add_argument("--answer-top-k", type=int, default=4, help="passages graded, at most 8")
    parser.add_argument("--output", type=Path, default=Path("data/eval/runs"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    lines = args.questions.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    rows = [r for r in rows if r["course"] == args.course and r["status"] == "verified"
            and (args.ids is None or r["id"] in args.ids)]
    if not rows:
        raise SystemExit(f"No verified question for course {args.course!r}")

    with get_db_session() as session:
        course = CourseRepository(session).get_by_code(args.course)
        if course is None:
            raise SystemExit(f"Course {args.course!r} is not in the database: ingest it first")
        course_id = course.id
        files = {d.file_name for d in course.documents}
    missing = sorted({g["file"] for r in rows for g in r["gold"]} - files)
    if missing:
        raise SystemExit(f"Gold files not ingested: {missing}")
    entities = load_entities(course_id)
    if not entities:
        raise SystemExit("The course has no entities: run import_entity_graph --apply first")

    chunks = [chunk for chunk, _ in load_child_chunks(course_id)]
    entity = EntityRetriever()
    hybrid = HybridRetriever(entity=entity)
    depth = max(CANDIDATES, *args.k)
    print(f"course {args.course}: {len(files)} files, {len(chunks)} child chunks, "
          f"{len(entities)} entities, {len(rows)} verified questions")
    retrieve_hits("khởi động", course_id=course_id, top_k=1)  # load E5 before timing

    results, fused_inputs = [], []
    for row in rows:
        started = time.perf_counter()
        ranked = rankings(row["question"], course_id, hybrid, chunks, depth)
        gold = {(g["file"], g["page"]) for g in row["gold"]}
        pages = {arm: [(c.file_name, c.page_number) for c in ranked[arm]] for arm in ARMS}
        if gold:
            fused_inputs.append((row["id"], gold, ranked["vector"], ranked["entity"]))
        results.append({
            "id": row["id"], "category": row["category"], "gold": sorted(gold),
            # one pass computes every arm, so this is the cost of all of them together
            "ms": (time.perf_counter() - started) * 1000,
            "metrics": {arm: {str(k): page_metrics(pages[arm], gold, k) for k in args.k}
                        for arm in ARMS} if gold else {},
            "pages": {arm: pages[arm][: max(args.k)] for arm in ARMS},
        })
    report_retrieval(results, args.k)
    if args.sweep:
        report_sweep(fused_inputs, args.k)
    skipped = [r["id"] for r in results if not r["gold"]]
    print(f"\nwithout gold pages, not scored above: {skipped}")

    args.output.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = args.output / f"retrieval-{args.course}-{stamp}.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"details: {path}")
    if not args.answers:
        return

    searches = {"vector": None, "vector+entity": hybrid.retrieve}
    path = args.output / f"answers-{args.course}-{stamp}.jsonl"
    answers = []
    with path.open("w", encoding="utf-8") as out:
        for number, row in enumerate(rows):
            # The two prompts share their first passages: whoever runs second reuses the
            # model's cache, so the order alternates
            for arm in PRODUCT_ARMS if number % 2 == 0 else PRODUCT_ARMS[::-1]:
                record = answer(row, arm, course_id, searches[arm], args.answer_top_k)
                answers.append(record)
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()  # a long run keeps what it has
                total = record["gold_total"]
                print(f"{record['id']} {arm:<14} {record['seconds']:>6.0f}s "
                      f"refused={record['refused']} kept {record['kept']}/{record['passages']} "
                      f"gold retrieved {record['gold_retrieved']}/{total} "
                      f"graded {record['gold_graded']}/{total} "
                      f"in prompt {record['gold_in_context']}/{total} error={record['error']}",
                      flush=True)
    for arm in PRODUCT_ARMS:
        mine = [a for a in answers if a["arm"] == arm]
        wanted = [a for a in mine if a["expected"] == "answer"]
        unwanted = [a for a in mine if a["expected"] != "answer"]
        print(f"{arm:<14} answered {sum(not a['refused'] for a in wanted)}/{len(wanted)}, "
              f"refused unanswerable {sum(a['refused'] for a in unwanted)}/{len(unwanted)}, "
              f"mean {sum(a['seconds'] for a in mine) / len(mine):.0f}s")
    print(f"answers to read and grade against key_points: {path}")


if __name__ == "__main__":
    main()
