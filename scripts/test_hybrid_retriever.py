"""Entity and hybrid retrieval rules: no LLM, no DB, no model files.

    python -X utf8 -m scripts.test_hybrid_retriever
"""

from app.retrieval.graph_retriever import (
    Entity,
    EntityRetriever,
    link_entities,
    rank_chunks,
    score_pages,
    spelled_in,
)
from app.retrieval.hybrid_retriever import (
    HybridRetriever,
    fuse_chunks,
    reciprocal_rank_fusion,
)
from app.retrieval.vector_retriever import RetrievedChunk

FAILED: list[str] = []


def check(label: str, ok: bool) -> None:
    print(f"{'PASS' if ok else 'FAIL'} {label}")
    if not ok:
        FAILED.append(label)


def chunk(chunk_id: int, page: int, parent: int | None = None) -> RetrievedChunk:
    return RetrievedChunk(chunk_id, 1, "a.pdf", page, None, "text", f"c{chunk_id}", 0.0,
                          parent_chunk_id=parent)


def test_matching() -> None:
    check("a name matches as a whole word", spelled_in("Con trỏ trong C là gì?", "C"))
    check("C is not found inside C++, C# or another word",
          not any(spelled_in(q, "C") for q in ("C++ là gì", "C# là gì", "cây khung")))
    check("punctuation in a name is matched as written",
          spelled_in("giải thuật A* hoạt động ra sao", "A*")
          and spelled_in("khai báo int[][] thế nào", "int[][]"))
    check("tone placement does not matter", spelled_in("Hàm khoá là gì", "khóa"))


def entities() -> list[Entity]:
    return [
        Entity(1, "softmax", ["softmax"], {(1, 1)}, [1.0, 0.0]),
        Entity(2, "mạng", ["mạng"], {(1, 1), (1, 2), (1, 3), (1, 4)}, [0.0, 1.0]),
        Entity(3, "học có giám sát", ["học có giám sát"], {(1, 3)}, [0.9, 0.1]),
    ]


def test_scoring() -> None:
    linked = link_entities("mạng softmax", [1.0, 0.0], entities(), semantic_top=1)
    check("spelled names weigh more than the nearest neighbour",
          [(e.node_id, w) for e, w in linked] == [(1, 1.0), (2, 1.0), (3, 0.5)])
    scores = score_pages(linked[:2], page_count=4)
    check("a rare name outranks a common one", scores[(1, 1)] > scores[(1, 2)] > 0)

    pool = [(chunk(10, 1), [0.0, 1.0]), (chunk(11, 1), [1.0, 0.0]), (chunk(12, 2), [1.0, 0.0]),
            (chunk(13, 9), [1.0, 0.0])]
    ranked = rank_chunks(scores, pool, [1.0, 0.0], limit=5)
    check("one chunk per scored page, the closest to the question, best page first",
          [c.chunk_id for c in ranked] == [11, 12])


def test_fusion() -> None:
    fused = [item for item, _ in reciprocal_rank_fusion([[1, 2, 3], [3, 4]])]
    check("an item both rankings hold comes first", fused[0] == 3 and set(fused) == {1, 2, 3, 4})

    entity = EntityRetriever(
        embed_query=lambda q: [1.0, 0.0],
        entities=lambda course_id: entities(),
        chunks=lambda course_id, document_id: [(chunk(5, 3), [1.0, 0.0])],
    )
    vector = [chunk(7, 4), chunk(5, 3)]
    hybrid = HybridRetriever(vector=lambda **kwargs: list(vector), entity=entity, vector_head=0)
    check("without a protected head, the entity ranking lifts a page both found",
          [c.chunk_id for c in hybrid.retrieve("softmax", course_id=1, top_k=2)] == [5, 7])
    default = HybridRetriever(vector=lambda **kwargs: list(vector), entity=entity)
    check("by default the vector ranking leads",
          [c.chunk_id for c in default.retrieve("softmax", course_id=1, top_k=2)] == [7, 5])

    ranked = [chunk(n, n) for n in (1, 2, 3)]
    other = [chunk(n, n) for n in (9, 3)]
    order = lambda **kw: [c.chunk_id for c in fuse_chunks([ranked, other], 4, **kw)]
    check("a small entity weight cannot lift an entity-only chunk past the vector ones",
          order(weights=(1.0, 0.1)) == [3, 1, 2, 9])
    check("a protected head keeps the vector order and the rest is fused after it",
          order(head=2) == [1, 2, 3, 9] and order(head=2, weights=(1.0, 2.0)) == [1, 2, 3, 9]
          and order(head=0, weights=(1.0, 2.0))[:2] == [3, 9])

    empty = EntityRetriever(embed_query=lambda q: [1.0], entities=lambda c: [],
                            chunks=lambda c, d: [])
    check("a course without a graph falls back to the vector order",
          [c.chunk_id for c in HybridRetriever(lambda **kw: list(vector), empty)
           .retrieve("softmax", course_id=1)] == [7, 5])
    parents = HybridRetriever(lambda **kw: [chunk(1, 1), chunk(2, 1, parent=1)], empty)
    check("a parent section is dropped beside its child",
          [c.chunk_id for c in parents.retrieve("x", course_id=1)] == [2])


def main() -> None:
    for test in (test_matching, test_scoring, test_fusion):
        test()
    if FAILED:
        raise SystemExit(f"{len(FAILED)} check(s) failed: {FAILED}")
    print("Hybrid retriever checks PASSED.")


if __name__ == "__main__":
    main()
