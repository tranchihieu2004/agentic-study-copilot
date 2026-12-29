"""Run the Phase 4A vector RAG graph with real models and print per-node latency.

Needs PostgreSQL. Run once with --setup to create the LangGraph checkpoint tables.
"""

import argparse
import time
import uuid

from psycopg.errors import UndefinedTable

from app.core.config import get_settings
from app.database.checkpointer import postgres_checkpointer, setup_checkpointer
from app.database.repositories.conversation_repo import ConversationRepository
from app.database.repositories.course_repo import CourseRepository
from app.database.session import get_db_session
from app.ingestion.vector_builder import get_embedder
from app.llm.model import get_llm
from app.nodes.graph import build_graph
from app.nodes.state import GraphContext, new_turn


def _meter_llm() -> list[dict]:
    """Load the local model up front and record token usage per llama.cpp call."""
    calls: list[dict] = []
    if get_settings().llm_backend != "llamacpp":
        return calls
    llm = get_llm()
    llm.streaming = False  # llama.cpp only reports usage for non-streamed calls
    real_call = llm.client.create_chat_completion

    def counted(*args, **kwargs):
        response = real_call(*args, **kwargs)
        calls.append(response.get("usage", {}))
        return response

    llm.client.create_chat_completion = counted
    return calls


def _describe(node: str, values: dict) -> str:
    if node == "contextualize":
        return f"question -> {values['standalone_query']!r}"
    if node == "route":
        return f"route {values['route']}"
    if node == "retrieve":
        docs = values["documents"]
        top = f", top score {docs[0]['score']:.3f}" if docs else ""
        return f"{len(docs)} hit(s){top}"
    if node == "grade":
        return f"kept {len(values['graded_documents'])}"
    if node == "rewrite":
        return f"query -> {values['rewritten_query']!r}"
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", action="store_true", help="Create checkpoint tables and exit")
    parser.add_argument("--query", "-q", help="Question text")
    parser.add_argument("--course", "-c", default="OS101")
    parser.add_argument("--doc-id", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=5, help="Chunks to retrieve (max 8)")
    parser.add_argument("--max-rewrites", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--think", action="store_true", help="Thinking mode for the answer only")
    parser.add_argument("--thread-id", default=None, help="Reuse a LangGraph thread")
    parser.add_argument(
        "--resume", action="store_true", help="Continue an interrupted run of --thread-id"
    )
    args = parser.parse_args()

    if args.setup:
        setup_checkpointer()
        print("Checkpoint tables are ready.")
        return
    if args.resume and not args.thread_id:
        parser.error("--resume needs --thread-id")
    if not args.resume and not args.query:
        parser.error("--query is required")

    thread_id = args.thread_id or f"cli-{uuid.uuid4().hex[:12]}"
    config = {"configurable": {"thread_id": thread_id}}
    try:  # fail before loading any model when --setup has not been run
        with postgres_checkpointer() as saver:
            pending = build_graph(checkpointer=saver).get_state(config).next
    except UndefinedTable:
        raise SystemExit("Checkpoint tables are missing: run with --setup first.")
    if args.resume and not pending:
        raise SystemExit(f"Thread {thread_id} has no interrupted run to resume.")

    with get_db_session() as session:
        course = CourseRepository(session).get_by_code(args.course)
        if course is None:
            raise SystemExit(f"Course '{args.course}' not found.")
        course_id = course.id
        ConversationRepository(session).get_or_create(thread_id, course_id)

    start = time.perf_counter()
    get_embedder()
    calls = _meter_llm()
    print(f"thread_id={thread_id} | models loaded in {time.perf_counter() - start:.1f}s")

    context = GraphContext(thinking=args.think, max_rewrites=args.max_rewrites)
    turn = None if args.resume else new_turn(args.query, course_id, args.doc_id)
    with postgres_checkpointer() as saver:
        app = build_graph(top_k=args.top_k, checkpointer=saver)
        total = last = time.perf_counter()
        seen = 0
        for update in app.stream(turn, config, context=context, stream_mode="updates"):
            now = time.perf_counter()
            for node, values in update.items():
                usage = calls[seen:]
                seen = len(calls)
                print(
                    f"{node:9} {now - last:7.1f}s  llm_calls={len(usage)} "
                    f"prompt_tok={sum(u.get('prompt_tokens', 0) for u in usage)} "
                    f"output_tok={sum(u.get('completion_tokens', 0) for u in usage)}  "
                    f"{_describe(node, values or {})}"
                )
            last = now
        state = app.get_state(config).values

    print(f"total     {time.perf_counter() - total:7.1f}s")
    if state.get("error"):
        print(f"error: {state['error']}")
    print(f"\n{state.get('answer', '')}")
    if state.get("citations"):
        print("Sources consulted:")
    for label in state.get("citations", []):
        print(f"- {label}")


if __name__ == "__main__":
    main()
