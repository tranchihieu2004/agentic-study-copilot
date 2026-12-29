"""Relevance grading of the new hits.

batch: one call picks the relevant hits. pointwise: one call per hit, keeps the high
scores. gate: one call per hit until one scores high, and drops nothing; it only
decides whether the question gets answered at all.
"""

import logging
from collections.abc import Callable
from typing import Any

from langchain_core.messages import BaseMessage

from app.llm.prompts import BATCH_GRADER_PROMPT, PASSAGE_SCORER_PROMPT
from app.llm.schemas import BatchGradeOutput
from app.nodes.state import AgentState, question_of, ungraded

logger = logging.getLogger(__name__)

MAX_PASSAGES = 8  # BatchGradeOutput.relevant_ids holds at most 8
PASSAGE_TOKEN_CAP = 200  # bounds the prompt for files with large chunks
POINTWISE_TOKEN_CAP = 512  # one passage per prompt leaves room to read it whole

Grade = Callable[[list[BaseMessage]], BatchGradeOutput]
Score = Callable[[list[BaseMessage]], int]
Truncate = Callable[[str, int], str]


def format_passages(documents: list[dict[str, Any]], truncate: Truncate) -> str:
    blocks: list[str] = []
    for number, doc in enumerate(documents, start=1):
        section = f"Section: {doc['section_path']}\n" if doc.get("section_path") else ""
        blocks.append(f"[{number}] {truncate(section + doc['content'], PASSAGE_TOKEN_CAP)}")
    return "\n\n".join(blocks)


def make_grader_node(grade: Grade, truncate: Truncate) -> Callable[[AgentState], AgentState]:
    def grade_documents(state: AgentState) -> AgentState:
        pending = ungraded(state)[:MAX_PASSAGES]
        messages = BATCH_GRADER_PROMPT.format_messages(
            query=question_of(state),  # never the search rewrite
            passages=format_passages(pending, truncate),
        )
        error = None
        try:
            ids = grade(messages).relevant_ids
            keep = sorted({i for i in ids if 1 <= i <= len(pending)})
            if ids and not keep:
                raise ValueError(f"no passage is numbered {ids}")
            relevant = [pending[i - 1] for i in keep]
        except Exception as exc:  # fail open: the generator can still refuse
            logger.warning("Grader failed, keeping all passages: %s", exc)
            relevant, error = pending, f"grader_failed: {type(exc).__name__}"
        return {
            "graded_documents": relevant,
            "graded_ids": [*state.get("graded_ids", []), *(d["chunk_id"] for d in pending)],
            "is_relevant": bool(relevant),
            "error": error,
        }

    return grade_documents


def _score_passage(
    score: Score, truncate: Truncate, query: str, doc: dict[str, Any], rank: int, on_failure: int
) -> tuple[int, str | None]:
    """0-3 for one hit. A failed call returns `on_failure`, so the caller fails open."""
    section = f"Section: {doc['section_path']}\n" if doc.get("section_path") else ""
    messages = PASSAGE_SCORER_PROMPT.format_messages(
        query=query, passage=truncate(section + doc["content"], POINTWISE_TOKEN_CAP)
    )
    error = None
    try:
        value = score(messages)
    except Exception as exc:  # fail open, like the batch grader
        logger.warning("Scorer failed, keeping passage %d: %s", rank + 1, exc)
        value, error = on_failure, f"grader_failed: {type(exc).__name__}"
    logger.info("Passage %d (chunk %s) scored %d", rank + 1, doc["chunk_id"], value)
    return value, error


def make_pointwise_grader_node(
    score: Score, truncate: Truncate, min_score: int
) -> Callable[[AgentState], AgentState]:
    """Score each hit on its own and keep those from `min_score` up, best first."""

    def grade_documents(state: AgentState) -> AgentState:
        pending = ungraded(state)[:MAX_PASSAGES]
        scored: list[tuple[int, int, dict[str, Any]]] = []
        error = None
        for rank, doc in enumerate(pending):
            value, failure = _score_passage(score, truncate, question_of(state), doc, rank, min_score)
            error = failure or error
            scored.append((value, rank, doc))
        # The context budget is filled in this order, so the best passages go in first
        relevant = [
            doc for value, _, doc in sorted(scored, key=lambda s: (-s[0], s[1])) if value >= min_score
        ]
        return {
            "graded_documents": relevant,
            "graded_ids": [*state.get("graded_ids", []), *(d["chunk_id"] for d in pending)],
            "is_relevant": bool(relevant),
            "error": error,
        }

    return grade_documents


def make_gate_grader_node(
    score: Score, truncate: Truncate, min_score: int
) -> Callable[[AgentState], AgentState]:
    """Answer only if some hit reaches `min_score`, and then keep every hit.

    Stops at the first such hit, so an answerable question usually costs one or two
    calls. A refusal has scored every hit.
    """

    def grade_documents(state: AgentState) -> AgentState:
        pending = ungraded(state)[:MAX_PASSAGES]
        passed, error = None, None
        for rank, doc in enumerate(pending):
            value, failure = _score_passage(score, truncate, question_of(state), doc, rank, min_score)
            error = failure or error
            if value >= min_score:
                passed = doc
                break
        # The context budget is filled in this order: the hit that passed must not drop out
        relevant = [] if passed is None else [passed, *(d for d in pending if d is not passed)]
        return {
            "graded_documents": relevant,
            "graded_ids": [*state.get("graded_ids", []), *(d["chunk_id"] for d in pending)],
            "is_relevant": passed is not None,
            "error": error,
        }

    return grade_documents
