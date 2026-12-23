"""Pure-logic selection of context blocks under a token budget (no LLM, no DB)."""

from collections.abc import Callable
from dataclasses import replace

from app.retrieval.vector_retriever import RetrievedChunk

# A truncated block smaller than this carries too little evidence to be worth sending
_MIN_TRUNCATED_TOKENS = 100


def build_context(
    hits: list[RetrievedChunk],
    *,
    load_parent: Callable[[RetrievedChunk], RetrievedChunk | None],
    load_neighbors: Callable[[RetrievedChunk], list[RetrievedChunk]],
    count_tokens: Callable[[str], int],
    truncate: Callable[[str, int], str],
    prompt_tokens: Callable[[list[RetrievedChunk]], int],
    budget: int,
    chunk_cap: int,
) -> list[RetrievedChunk]:
    """Turn ranked child hits into blocks whose rendered prompt fits within `budget`.

    A hit is replaced by its parent section when the parent is at most `chunk_cap`
    tokens; otherwise it is joined with adjacent sibling chunks up to that cap.
    `prompt_tokens` must measure the full rendered prompt for a list of blocks.
    """
    selected: list[RetrievedChunk] = []
    covered: set[int] = set()  # chunk ids whose text is already in the context

    def fits(block: RetrievedChunk) -> bool:
        return prompt_tokens([*selected, block]) <= budget

    for hit in hits:
        # A parent already in the context also covers all of its children
        if hit.chunk_id in covered or hit.parent_chunk_id in covered:
            continue

        parent = load_parent(hit) if hit.parent_chunk_id is not None else None
        if parent is not None and count_tokens(parent.content) <= chunk_cap:
            # Drop earlier blocks cut from this same section so nothing is sent twice
            others = [b for b in selected if b.parent_chunk_id != parent.chunk_id]
            block = replace(parent, score=hit.score)
            if prompt_tokens([*others, block]) <= budget:
                selected = [*others, block]
                covered.add(parent.chunk_id)
                continue

        block, used_ids = hit, {hit.chunk_id}
        if parent is not None:
            parts = [hit]
            # Closest chunks first, so the cap trims the far side rather than the hit
            for neighbor in load_neighbors(hit):
                if neighbor.chunk_id in covered:
                    continue
                candidate = sorted([*parts, neighbor], key=lambda c: c.chunk_index)
                joined = replace(hit, content="\n\n".join(c.content for c in candidate))
                if count_tokens(joined.content) <= chunk_cap and fits(joined):
                    parts, block = candidate, joined
                    used_ids = {c.chunk_id for c in parts}

        if not fits(block):
            if selected:
                continue  # a lower-ranked, smaller block may still fit
            # The best hit alone is too large: keep its beginning
            room = budget - prompt_tokens([replace(block, content="")])
            while room >= _MIN_TRUNCATED_TOKENS:
                trimmed = replace(block, content=truncate(block.content, room))
                if fits(trimmed):
                    block = trimmed
                    break
                room -= 32
            else:
                continue

        selected.append(block)
        covered |= used_ids

    return selected
