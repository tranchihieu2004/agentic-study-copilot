"""Router: one LLM call that picks which retrieval the question needs."""

import logging
from collections.abc import Callable

from langchain_core.messages import BaseMessage

from app.llm.prompts import ROUTER_PROMPT
from app.nodes.state import AgentState, question_of

logger = logging.getLogger(__name__)

ROUTES = ("vector", "graph", "hybrid")

Route = Callable[[list[BaseMessage]], str]


def make_router_node(route: Route) -> Callable[[AgentState], AgentState]:
    def router(state: AgentState) -> AgentState:
        try:
            name = route(ROUTER_PROMPT.format_messages(query=question_of(state)))
            if name not in ROUTES:
                raise ValueError(f"unknown route {name!r}")
        except Exception as exc:  # vector search needs neither a course graph nor a router
            logger.warning("Router failed, using vector search: %s", exc)
            name = "vector"
        return {"route": name}

    return router
