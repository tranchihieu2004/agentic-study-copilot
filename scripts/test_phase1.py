"""Phase 1 verification script: PostgreSQL + pgvector and Qwen2.5-7B structured output."""

from typing import Literal
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.database.connection import verify_postgres_and_pgvector
from app.llm.model import get_llm
from app.llm.prompts import ROUTER_PROMPT
from app.llm.structured_output import invoke_structured


class RouteDecision(BaseModel):
    route: Literal["vector", "graph", "hybrid"] = Field(
        description="Selected retrieval route"
    )
    reason: str = Field(description="Short reason under 15 words")


def main() -> None:
    settings = get_settings()
    print(f"[1/3] Config loaded: model={settings.llm_model}, db={settings.postgres_db}")

    print("[2/3] Testing PostgreSQL + pgvector connection...")
    db_info = verify_postgres_and_pgvector()
    print(f"      PostgreSQL: {db_info['postgres_version']}")
    print(f"      pgvector:   {db_info['pgvector_version']}")

    print("[3/3] Testing Qwen2.5-7B structured output (Router)...")
    llm = get_llm(temperature=0.0)
    prompt = ROUTER_PROMPT.format_messages(
        query="Compare Dijkstra and Bellman-Ford algorithms for shortest path."
    )
    decision = invoke_structured(llm, RouteDecision, prompt)
    print(f"      Route:  {decision.route}")
    print(f"      Reason: {decision.reason}")
    print("Phase 1 verification PASSED.")


if __name__ == "__main__":
    main()
