"""Offline checks for the Phase 4A graph: fake LLM and search, in-memory checkpointer."""

import os

os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"  # must be set before langgraph is imported

import logging
import re
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.conninfo import conninfo_to_dict
from sqlalchemy import MetaData, create_engine, text

from app.core.config import Settings, get_settings
from app.database.checkpointer import CHECKPOINT_TABLES, include_name
from app.llm import model as llm_model
from app.llm.prompts import empty_answer_reply, insufficient_context_reply
from app.llm.schemas import BatchGradeOutput
from app.nodes import graph as graph_module
from app.nodes.graph import answer_with_vector_rag, build_graph
from app.nodes.grader import PASSAGE_TOKEN_CAP
from app.nodes.retriever import prefer_children
from app.nodes.state import GraphContext, new_turn
from app.retrieval import rag_qa
from app.retrieval.vector_retriever import RetrievedChunk

FAILED: list[str] = []


def check(label: str, ok: bool) -> None:
    print(f"{'PASS' if ok else 'FAIL'} {label}")
    if not ok:
        FAILED.append(label)


def chunk(chunk_id: int, content: str = "text", parent: int | None = None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=1,
        file_name="a.pdf",
        page_number=chunk_id,
        section_path=f"S{chunk_id}",
        content_type="text",
        content=content,
        score=0.8,
        image_paths=["img.png"],
        parent_chunk_id=parent,
        chunk_index=chunk_id,
    )


class Fakes:
    def __init__(self, hits: dict[str, list[int]], grades: list, rewrite: str = "rewritten"):
        self.hits, self.grades_left, self.rewrite_text = hits, list(grades), rewrite
        self.searches, self.prompts, self.generated, self.caps = [], [], [], []
        self.rewrites = 0
        self.fail_generation = False
        self.standalone = ""  # reply of the contextualize call; empty keeps the question
        self.contexts = []

    def contextualize(self, messages):
        self.contexts.append(messages[-1].content)
        return self.standalone

    def search(self, *, query, course_id, document_id, top_k):
        self.searches.append((query, document_id))
        return [chunk(i) for i in self.hits.get(query, [])]

    def grade(self, messages):
        self.prompts.append(messages[-1].content)
        reply = self.grades_left.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return BatchGradeOutput(relevant_ids=reply)

    def rewrite(self, messages):
        self.rewrites += 1
        return f'"{self.rewrite_text}"\n'

    def generate(self, query, hits, *, thinking=False):
        if self.fail_generation:
            self.fail_generation = False
            raise KeyboardInterrupt
        self.generated.append((query, [h.chunk_id for h in hits], thinking))
        return rag_qa.RagAnswer(f"answer to {query}", hits, [f"[{query}]"])

    def truncate(self, value, cap):
        self.caps.append(cap)
        return value

    def graph(self, **kwargs):
        kwargs.setdefault("contextualize", self.contextualize)
        kwargs.setdefault("retriever", "vector")  # whatever .env says
        kwargs.setdefault("grader", "batch")
        return build_graph(
            search=self.search,
            grade=self.grade,
            rewrite=self.rewrite,
            generate=self.generate,
            truncate=self.truncate,
            **kwargs,
        )


def run(fakes: Fakes, query: str = "q", **context) -> tuple[list[str], dict]:
    app = fakes.graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t"}}
    nodes = [
        node
        for update in app.stream(
            new_turn(query), config, context=GraphContext(**context), stream_mode="updates"
        )
        for node in update
    ]
    return nodes, app.get_state(config).values


def test_flow() -> None:
    fakes = Fakes({"q": [1, 2, 3]}, [[2]])
    nodes, state = run(fakes)
    check("relevant path: prepare, retrieve, grade, generate",
          nodes == ["prepare", "retrieve", "grade", "generate"] and fakes.generated == [("q", [2], False)])
    check(f"passages capped at {PASSAGE_TOKEN_CAP} tokens with section_path",
          fakes.caps == [PASSAGE_TOKEN_CAP] * 3 and "Section: S1" in fakes.prompts[0])

    question = "Giải thích thuật toán Banker."
    fakes = Fakes({question: [1, 2]}, [[]])
    nodes, state = run(fakes, question)
    check("default max_rewrites=0: straight to fallback in the question's language",
          fakes.rewrites == 0 and nodes[-1] == "fallback" and fakes.generated == []
          and state["answer"] == insufficient_context_reply(question) and state["citations"] == [])

    fakes = Fakes({"q": [1, 2], "rewritten": [2, 1]}, [[]])
    nodes, _ = run(fakes, max_rewrites=1)
    check("rewrite with the same chunk IDs skips the second grade",
          fakes.rewrites == 1 and len(fakes.prompts) == 1 and nodes[-1] == "fallback")

    fakes = Fakes({"q": [1, 2], "rewritten": [2, 3]}, [[], [1]])
    run(fakes, max_rewrites=1)
    second = fakes.prompts[1]
    check("rewrite with new IDs grades only those, against the original question",
          "Section: S3" in second and "Section: S2" not in second and second.startswith("Question: q\n")
          and fakes.searches[1][0] == "rewritten" and fakes.generated == [("q", [3], False)])

    fakes = Fakes({}, [])
    nodes, _ = run(fakes)
    check("zero hits skip the grader", fakes.prompts == [] and nodes[-1] == "fallback")
    fakes = Fakes({"rewritten": [1]}, [[1]])
    run(fakes, max_rewrites=1)
    check("zero hits may be rescued by an allowed rewrite", fakes.generated == [("q", [1], False)])
    fakes = Fakes({}, [])
    run(fakes, max_rewrites=9)
    check("max_rewrites is clamped to 2", fakes.rewrites == 2)

    for label, reply in (("error", RuntimeError("bad")), ("unknown IDs", [7])):
        fakes = Fakes({"q": [1, 2]}, [reply])
        _, state = run(fakes)
        check(f"grader {label}: all passages pass through",
              fakes.generated == [("q", [1, 2], False)] and state["error"].startswith("grader_failed"))

    family = [chunk(10), chunk(1, parent=10), chunk(2)]
    check("a parent is dropped when its child also matched",
          [h.chunk_id for h in prefer_children(family)] == [1, 2])

    temperatures: list = []
    with patch.object(
        graph_module, "get_llm", lambda temperature=None: temperatures.append(temperature) or "llm"
    ), patch.object(
        graph_module, "invoke_structured", lambda *a, **k: (a, k)
    ):
        args, kwargs = graph_module._default_grade([])
    check("the grader asks for the grading temperature",
          temperatures == [get_settings().rag_grade_temperature])
    check("real grader call: BatchGradeOutput, max_retries=1, max_tokens=256",
          args[1] is BatchGradeOutput and kwargs == {"max_retries": 1, "max_tokens": 256})


def test_one_shot() -> None:
    def ask(fakes: Fakes) -> rag_qa.RagAnswer:
        return answer_with_vector_rag(
            "q", document_id=9, search=fakes.search, grade=fakes.grade, rewrite=fakes.rewrite,
            generate=fakes.generate, truncate=fakes.truncate, retriever="vector", grader="batch",
        )

    fakes = Fakes({"q": [1, 2]}, [[]])
    result = ask(fakes)
    check("one-shot QA never reaches the generator for rejected passages",
          fakes.generated == [] and result.sources == [] and result.citations == []
          and result.answer == insufficient_context_reply("q")
          and fakes.searches == [("q", 9)])
    fakes = Fakes({"q": [1, 2]}, [[2]])
    result = ask(fakes)
    check("one-shot QA returns the generator's sources and citations",
          [c.chunk_id for c in result.sources] == [2] and result.citations == ["[q]"]
          and result.answer == "answer to q")
    check("rag_qa has no ungraded QA entry point", not hasattr(rag_qa, "answer_with_vector_rag"))


def test_checkpoints() -> None:
    warnings: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: warnings.append(record.getMessage())
    logging.getLogger("langgraph.checkpoint.serde.jsonplus").addHandler(handler)

    fakes = Fakes({"first": [1, 2], "second": [3]}, [[], [1], []])
    fakes.hits["rewritten"] = [1, 2]
    app = fakes.graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "same"}}
    app.invoke(new_turn("first", 5, 9), config, context=GraphContext(thinking=True, max_rewrites=1))
    state = app.invoke(new_turn("second"), config)
    check("turn 2 on the same thread starts clean",
          state["rewrite_count"] == 0 and state["rewritten_query"] is None
          and state["graded_ids"] == [3] and state["answer"] == "answer to second"
          and state["error"] is None)
    check("filters, thinking and max_rewrites do not leak into turn 2",
          fakes.searches[-1] == ("second", None) and fakes.generated == [("second", [3], False)]
          and state["course_id"] is None)
    state = app.invoke(new_turn("second"), config)
    check("a refused turn keeps no earlier answer or citations",
          state["answer"] == insufficient_context_reply("second") and state["citations"] == [])

    stored = app.get_state(config).values
    fakes2 = Fakes({"q": [1]}, [[1]])
    _, state = run(fakes2)
    restored = state["documents"][0]
    check("strict msgpack: plain dicts round-trip with chunk_index and image_paths",
          restored == asdict(chunk(1)) and stored["documents"] == [asdict(chunk(3))] and not warnings)
    serializer = JsonPlusSerializer()
    loaded = serializer.loads_typed(serializer.dumps_typed(chunk(1)))
    check("strict mode is active (a raw RetrievedChunk is blocked)",
          not isinstance(loaded, RetrievedChunk))

    fakes = Fakes({"q": [1]}, [[1]])
    fakes.fail_generation = True
    app = fakes.graph(checkpointer=InMemorySaver())
    try:
        app.invoke(new_turn("q"), config)
    except KeyboardInterrupt:
        pass
    state = app.invoke(None, config)
    check("an interrupted run resumes without grading again",
          state["answer"] == "answer to q" and len(fakes.prompts) == 1 and len(fakes.searches) == 1)


def test_generation() -> None:
    settings = get_settings()
    seen: dict = {}

    class FakeLLM:
        reply = ""

        def invoke(self, prompt, **kwargs):
            seen.clear()
            seen.update(kwargs)
            return AIMessage(content=self.reply)

    fake = FakeLLM()
    with (
        patch.object(llm_model, "get_llm", lambda *a, **k: fake),
        patch.object(rag_qa, "count_tokens", lambda t: len(t.split())),
        patch.object(rag_qa, "truncate_to_tokens", lambda t, n: t),
        patch.object(rag_qa, "count_chat_prompt_tokens", lambda m: 100),
    ):
        fake.reply = "<think>still reasoning when the cap hit"
        result = rag_qa.generate_answer("What is a stack?", [chunk(1)], thinking=True)
        check("empty thinking answer is explained, with no bare source list",
              result.empty and result.citations == []
              and result.answer == empty_answer_reply("What is a stack?"))
        check("thinking uses the configured temperature and cap",
              seen.get("temperature") == settings.llm_thinking_temperature
              and seen.get("max_tokens") == settings.llm_thinking_max_tokens)
        fake.reply = "A stack is LIFO."
        result = rag_qa.generate_answer("What is a stack?", [chunk(1)])
        check("a non-thinking answer uses the RAG answer temperature",
              seen.get("temperature") == settings.rag_answer_temperature)
        check("an uncited answer gets the source labels",
              result.citations == ["[a.pdf, page 1]"] and result.answer.endswith("[a.pdf, page 1]"))
        fake.reply = insufficient_context_reply("What is a stack?")
        result = rag_qa.generate_answer("What is a stack?", [chunk(1)])
        check("a refusal cites nothing", result.citations == [] and result.answer == fake.reply)

    with patch.object(settings, "llm_thinking_max_tokens", 3000), patch.object(
        settings, "llm_num_ctx", 4096
    ):
        check("prompt budget leaves room for the thinking cap",
              rag_qa.prompt_budget(thinking=True) == 4096 - 3000 - 64
              and rag_qa.prompt_budget() == min(settings.rag_prompt_token_budget,
                                               4096 - settings.llm_max_tokens - 64))


def test_pointwise() -> None:
    fakes = Fakes({"q": [1, 2, 3]}, [])
    scores = [2, 0, 3]
    state = fakes.graph(grader="pointwise", score=lambda m: scores.pop(0)).invoke(
        new_turn("q"), context=GraphContext())
    check("passages below the threshold are dropped and the best comes first",
          [d["chunk_id"] for d in state["graded_documents"]] == [3, 1])

    fakes = Fakes({"q": [1, 2]}, [])
    state = fakes.graph(grader="pointwise", score=lambda m: 1).invoke(
        new_turn("q"), context=GraphContext())
    check("when nothing scores high enough the reply is the fixed refusal, with no generation",
          state["answer"] == insufficient_context_reply("q") and fakes.generated == [])

    def broken(messages):
        raise ValueError("no score")

    state = Fakes({"q": [1]}, []).graph(grader="pointwise", score=broken).invoke(
        new_turn("q"), context=GraphContext())
    check("a failed score keeps the passage and records the failure",
          [d["chunk_id"] for d in state["graded_documents"]] == [1]
          and state["error"].startswith("grader_failed"))


def test_gate() -> None:
    check("the gate is the default grader", Settings.model_fields["rag_grader"].default == "gate")
    fakes = Fakes({"q": [1, 2, 3]}, [])
    scores = [1, 2]  # a third call would raise IndexError and be recorded as a failure
    state = fakes.graph(grader="gate", score=lambda m: scores.pop(0)).invoke(
        new_turn("q"), context=GraphContext())
    check("the gate stops at the first passing hit, keeps every hit and puts that one first",
          state["error"] is None and not scores
          and [d["chunk_id"] for d in state["graded_documents"]] == [2, 1, 3]
          and fakes.generated == [("q", [2, 1, 3], False)])

    fakes = Fakes({"q": [1, 2]}, [])
    calls: list[int] = []
    state = fakes.graph(grader="gate", score=lambda m: calls.append(1) or 1).invoke(
        new_turn("q"), context=GraphContext())
    check("the gate refuses after scoring every hit, with no generation",
          len(calls) == 2 and fakes.generated == []
          and state["answer"] == insufficient_context_reply("q"))

    def broken(messages):
        raise ValueError("no score")

    state = Fakes({"q": [1, 2]}, []).graph(grader="gate", score=broken).invoke(
        new_turn("q"), context=GraphContext())
    check("a failed gate score lets the question through and records the failure",
          [d["chunk_id"] for d in state["graded_documents"]] == [1, 2]
          and state["error"].startswith("grader_failed"))

    fakes = Fakes({"q": [1, 2], "rewritten": [2, 3]}, [])
    scores = [0, 0, 3]
    state = fakes.graph(grader="gate", score=lambda m: scores.pop(0)).invoke(
        new_turn("q"), context=GraphContext(max_rewrites=1))
    check("after a rewrite the gate scores only the new hit",
          not scores and [d["chunk_id"] for d in state["graded_documents"]] == [3])


def test_memory() -> None:
    fakes = Fakes({"q": [1], "Tree traversal in graphs?": [2]}, [[1], [1], [1]])
    app = fakes.graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "talk"}}
    state = app.invoke(new_turn("q"), config)
    check("the first turn makes no contextualize call and records both messages",
          fakes.contexts == []
          and [(m.type, m.text) for m in state["messages"]] == [("human", "q"), ("ai", "answer to q")])

    fakes.standalone = '"Tree traversal in graphs?"\n'
    state = app.invoke(new_turn("and it?"), config)
    check("a follow-up is searched, graded and answered as the standalone question",
          fakes.searches[-1][0] == "Tree traversal in graphs?"
          and fakes.prompts[-1].startswith("Question: Tree traversal in graphs?\n")
          and fakes.generated[-1][0] == "Tree traversal in graphs?")
    check("contextualize reads the earlier turns, and history keeps what the user typed",
          "User: q\nAssistant: answer to q" in fakes.contexts[0]
          and state["messages"][-2].text == "and it?" and len(state["messages"]) == 4)

    fakes.standalone, fakes.hits = "", {}
    state = app.invoke(new_turn("unknown"), config)
    check("an empty rewrite keeps the question, and a refusal is remembered too",
          fakes.searches[-1][0] == "unknown" and state["standalone_query"] is None
          and state["messages"][-1].text == insufficient_context_reply("unknown"))

    for number in range(5):
        app.invoke(new_turn(f"later {number}"), config)
    check("only the last two exchanges are sent to the model",
          fakes.contexts[-1].count("User: ") == 2 and "later 3" in fakes.contexts[-1]
          and "later 1" not in fakes.contexts[-1])


def test_router() -> None:
    class Entity:
        def __init__(self, hits):
            self.hits = hits

        def retrieve(self, query, course_id, document_id=None, top_k=5):
            return [chunk(i) for i in self.hits]

    def ask(route, entity, course_id=1):
        fakes = Fakes({"q": [1]}, [[1]])
        app = fakes.graph(retriever="router", route=route, entity=entity,
                          checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "r"}}
        nodes, state = [], None
        for update in app.stream(new_turn("q", course_id), config, stream_mode="updates"):
            nodes += list(update)
        state = app.get_state(config).values
        return nodes, state, [d["chunk_id"] for d in state["documents"]]

    nodes, state, ids = ask(lambda m: "graph", Entity([7, 8]))
    check("route graph: the router runs before retrieval and only the entity links are used",
          nodes[:3] == ["prepare", "route", "retrieve"] and state["route"] == "graph" and ids == [7, 8])
    check("route graph with no linked page falls back to vector search",
          ask(lambda m: "graph", Entity([]))[2] == [1])
    check("route graph without a course is vector search",
          ask(lambda m: "graph", Entity([7]), course_id=None)[2] == [1])
    check("route vector ignores the entity links", ask(lambda m: "vector", Entity([7]))[2] == [1])
    check("route hybrid fuses both rankings", ask(lambda m: "hybrid", Entity([7]))[2] == [1, 7])

    def broken(messages):
        raise ValueError("no route")

    check("a failed router uses vector search", ask(broken, Entity([7]))[1]["route"] == "vector")


def test_database_helpers() -> None:
    password = "two words 'quoted' \\ slash"
    info = conninfo_to_dict(Settings(postgres_password=password).psycopg_conninfo)
    check("make_conninfo keeps a password with spaces and quotes", info["password"] == password)

    created = set(re.findall(r"CREATE TABLE IF NOT EXISTS (\w+)", " ".join(PostgresSaver.MIGRATIONS)))
    check("filtered names match the installed checkpointer's tables", created == CHECKPOINT_TABLES)
    # Throwaway in-memory database, only to run Alembic's real comparison
    with create_engine("sqlite://").connect() as connection:
        for table in (*CHECKPOINT_TABLES, "other_table"):
            connection.execute(text(f"CREATE TABLE {table} (id INTEGER)"))
        context = MigrationContext.configure(connection, opts={"include_name": include_name})
        removed = {d[1].name for d in compare_metadata(context, MetaData()) if d[0] == "remove_table"}
    check("Alembic would drop other_table but no checkpoint table", removed == {"other_table"})
    env = Path("app/database/migrations/env.py").read_text(encoding="utf-8")
    check("env.py applies the filter online and offline", env.count("include_name=include_name") == 2)


def main() -> None:
    logging.getLogger("app.nodes").setLevel(logging.CRITICAL)  # expected grader failures
    test_flow()
    test_one_shot()
    test_checkpoints()
    test_generation()
    test_pointwise()
    test_gate()
    test_memory()
    test_router()
    test_database_helpers()
    if FAILED:
        raise SystemExit(f"{len(FAILED)} check(s) FAILED")
    print("LangGraph offline verification PASSED.")


if __name__ == "__main__":
    main()
