"""Query rewrite for a second retrieval attempt."""

import logging
from collections.abc import Callable

from langchain_core.messages import BaseMessage

from app.llm.prompts import REWRITE_PROMPT
from app.nodes.state import AgentState, question_of

logger = logging.getLogger(__name__)

REWRITE_MAX_TOKENS = 64

Rewrite = Callable[[list[BaseMessage]], str]


def make_rewrite_node(rewrite: Rewrite) -> Callable[[AgentState], AgentState]:
    def rewrite_query(state: AgentState) -> AgentState:
        count = state.get("rewrite_count", 0) + 1
        try:
            text = rewrite(REWRITE_PROMPT.format_messages(query=question_of(state)))
        except Exception as exc:  # searching the original again ends in the fallback
            logger.warning("Rewrite failed: %s", exc)
            return {
                "rewritten_query": None,
                "rewrite_count": count,
                "error": f"rewrite_failed: {type(exc).__name__}",
            }
        lines = (line.strip().strip("\"'") for line in text.splitlines())
        return {"rewritten_query": next(filter(None, lines), None), "rewrite_count": count}

    return rewrite_query
