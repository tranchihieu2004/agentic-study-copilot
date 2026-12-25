"""Batch relevance grading: one structured LLM call for all new hits."""

import logging
from collections.abc import Callable
from typing import Any

from langchain_core.messages import BaseMessage

from app.llm.prompts import BATCH_GRADER_PROMPT
from app.llm.schemas import BatchGradeOutput
from app.nodes.state import AgentState, ungraded

logger = logging.getLogger(__name__)

MAX_PASSAGES = 8  # BatchGradeOutput.relevant_ids holds at most 8
PASSAGE_TOKEN_CAP = 200  # bounds the prompt for files with large chunks

Grade = Callable[[list[BaseMessage]], BatchGradeOutput]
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
            query=state["query"],  # always the original question, never the rewrite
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
