"""Verify budgeted context selection (pure CPU: fake loaders, one token per word)."""

from app.retrieval.citations import ensure_citation, source_label
from app.retrieval.context_builder import build_context
from app.retrieval.vector_retriever import RetrievedChunk

_OVERHEAD = 50  # stands in for system prompt, question and chat template


def _chunk(chunk_id: int, words: int, parent: int | None = None, index: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=1,
        file_name="a.pdf",
        page_number=1,
        section_path=None,
        content_type="text",
        content=" ".join([f"w{chunk_id}"] * words),
        score=1.0,
        parent_chunk_id=parent,
        chunk_index=index,
    )


def _build(hits, parents=(), neighbors=None, budget=2500, cap=700):
    by_id = {p.chunk_id: p for p in parents}
    neighbors = neighbors or {}

    def prompt_tokens(blocks):
        return _OVERHEAD + sum(len(b.content.split()) for b in blocks)

    blocks = build_context(
        hits,
        load_parent=lambda h: by_id.get(h.parent_chunk_id),
        load_neighbors=lambda h: neighbors.get(h.chunk_id, []),
        count_tokens=lambda text: len(text.split()),
        truncate=lambda text, n: " ".join(text.split()[:n]),
        prompt_tokens=prompt_tokens,
        budget=budget,
        chunk_cap=cap,
    )
    assert prompt_tokens(blocks) <= budget, "budget exceeded"
    return blocks


def _ids(blocks):
    return [b.chunk_id for b in blocks]


def main() -> None:
    shared = _chunk(10, 600)
    blocks = _build([_chunk(1, 200, parent=10), _chunk(2, 200, parent=10, index=1)], [shared])
    assert _ids(blocks) == [10]
    print("[1/6] Shared parent expanded once")

    big = _chunk(10, 3000)
    prev, hit, nxt = (_chunk(i, 300, parent=10, index=i) for i in (1, 2, 3))
    blocks = _build([hit, prev], [big], {2: [prev, nxt]})
    assert _ids(blocks) == [2], "the second hit is already inside the first block"
    assert blocks[0].content.split()[0] == "w1" and len(blocks[0].content.split()) == 600
    print("[2/6] Parent over the cap: child plus neighbours, in order, under the cap, no repeats")

    blocks = _build([_chunk(1, 5000)])
    assert len(blocks) == 1 and len(blocks[0].content.split()) == 2450
    print("[3/6] Oversized top chunk truncated to the budget")

    blocks = _build([_chunk(1, 1500), _chunk(2, 1500), _chunk(3, 500)])
    assert _ids(blocks) == [1, 3]
    print("[4/6] A block that does not fit is skipped; a smaller one is still used")

    parent = _chunk(10, 650)
    neighbors = {1: [_chunk(2, 100, parent=10, index=1)]}
    blocks = _build([_chunk(1, 100, parent=10)], [parent], neighbors, budget=300)
    assert _ids(blocks) == [1] and len(blocks[0].content.split()) == 200
    print("[5/6] Parent under the cap but over the remaining budget falls back to neighbours")

    assert _build([_chunk(1, 10)], budget=_OVERHEAD) == []
    print("[6/6] No room at all yields no blocks")
    label = source_label("a.pdf", 1)
    assert label == "[a.pdf, page 1]" and source_label("d.pptx", 3) == "[d.pptx, slide 3]"
    cited = f"Stacks are LIFO. {label}"
    assert ensure_citation(cited, [label], "Sources") == cited
    for uncited in ["Stacks are LIFO.", "Stacks are LIFO (Page 1).", "Stacks are LIFO. [a.pdf]"]:
        assert ensure_citation(uncited, [label, label], "Sources") == f"{uncited}\n\nSources: {label}"
    print("Citation labels and the missing-citation fallback are correct")
    print("Context budget verification PASSED.")


if __name__ == "__main__":
    main()
