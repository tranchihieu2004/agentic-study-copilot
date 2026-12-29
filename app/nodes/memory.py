"""Conversation memory: rewrite a follow-up so that it stands on its own."""

import logging
from collections.abc import Callable

from langchain_core.messages import AnyMessage, BaseMessage, get_buffer_string, trim_messages

from app.llm.prompts import CONTEXTUALIZE_PROMPT
from app.nodes.state import AgentState

logger = logging.getLogger(__name__)

HISTORY_MESSAGES = 4  # the last two exchanges
HISTORY_TOKEN_CAP = 80  # per message: enough to name the topic, cheap to read on CPU
CONTEXTUALIZE_MAX_TOKENS = 96

Contextualize = Callable[[list[BaseMessage]], str]


def recent_history(messages: list[AnyMessage], truncate: Callable[[str, int], str]) -> str:
    window = trim_messages(
        messages,
        max_tokens=HISTORY_MESSAGES,
        token_counter=len,  # counts messages, not tokens
        strategy="last",
        start_on="human",
    )
    short = [m.model_copy(update={"content": truncate(m.text, HISTORY_TOKEN_CAP)}) for m in window]
    return get_buffer_string(short, human_prefix="User", ai_prefix="Assistant")


def make_contextualize_node(
    contextualize: Contextualize, truncate: Callable[[str, int], str]
) -> Callable[[AgentState], AgentState]:
    def contextualize_query(state: AgentState) -> AgentState:
        try:
            text = contextualize(
                CONTEXTUALIZE_PROMPT.format_messages(
                    history=recent_history(state["messages"], truncate), query=state["query"]
                )
            )
        except Exception as exc:  # the question as typed still works when it is complete
            logger.warning("Contextualize failed, keeping the question: %s", exc)
            return {"standalone_query": None}
        lines = (line.strip().strip("\"'") for line in text.splitlines())
        return {"standalone_query": next(filter(None, lines), None)}

    return contextualize_query
