"""Grammar, truncation and prompt-layout checks for structured output.

Loads only the GGUF vocabulary (no weights); replies come from a fake client.
"""

import json
import logging
import math
from typing import Literal
from unittest.mock import patch

import llama_cpp
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, create_model

from app.core.config import Settings, get_settings
from app.llm import model as llm_model
from app.llm import schemas
from app.llm.schemas import BatchGradeOutput, RouterOutput
from app.llm.structured_output import (
    TruncatedOutputError,
    _compile_grammar,
    _flatten_repetition,
    grammar_safe,
    invoke_structured,
)

# Above llama.cpp's nesting limit of 256, which is what the rewrite works around
LONG_CAP = 400

FAILED: list[str] = []


def check(label: str, ok: bool) -> None:
    print(f"{'PASS' if ok else 'FAIL'} {label}")
    if not ok:
        FAILED.append(label)


class _LongName(BaseModel):
    name: str = Field(max_length=LONG_CAP)


class _Verdict(BaseModel):
    verdict: Literal["CÓ", "KHÔNG"]


def _accepts(client: llama_cpp.Llama, gbnf: str, text: str) -> bool:
    """Whether the grammar lets the model generate `text` and then stop."""
    vocab = client._model.vocab
    sampler = llama_cpp.llama_sampler_init_grammar(vocab, gbnf.encode("utf-8"), b"root")
    if not sampler:
        return False
    try:
        eos = llama_cpp.llama_vocab_eos(vocab)
        for token in [*client.tokenize(text.encode("utf-8"), add_bos=False, special=False), eos]:
            data = (llama_cpp.llama_token_data * 1)(llama_cpp.llama_token_data(token, 0.0, 0.0))
            candidates = llama_cpp.llama_token_data_array(data, 1, -1, False)
            llama_cpp.llama_sampler_apply(sampler, llama_cpp.ctypes.byref(candidates))
            if math.isinf(candidates.data[0].logit):
                return False
            if token != eos:
                llama_cpp.llama_sampler_accept(sampler, token)
        return True
    finally:
        llama_cpp.llama_sampler_free(sampler)


def test_grammars(client: llama_cpp.Llama) -> None:
    raw = ("Dữ liệu không cân bằng", "Dữliệu", "A*", "C++", "F1-score", "α-β pruning",
           "O(n log n)", "SMOTE (Synthetic Minority Over-sampling Technique)", "<1% | mức độ",
           'the "curse" of dimensionality', "\\Theta(n)", "𝒪(n)")
    names = tuple(grammar_safe(n) for n in raw)
    check("grammar_safe rewrites only quotes, backslashes and non-BMP characters",
          names[:9] == raw[:9]
          and names[9:] == ("the 'curse' of dimensionality", "/Theta(n)", "O(n)"))

    pick = create_model("Pick", name=(Literal[names], ...))
    gbnf = _compile_grammar(pick, client)._grammar

    def picked(name: str) -> str:
        return json.dumps({"name": name}, ensure_ascii=False)

    bad = [n for n in names if not _accepts(client, gbnf, picked(n))]
    check(f"all {len(names)} enum names are generatable as written (failed: {bad})", not bad)
    check("a name outside the enum cannot be generated",
          not _accepts(client, gbnf, picked("Tomek links")))

    check("balanced nested groups become a repetition count",
          _flatten_repetition('"x" (char (char (char)?)?)? "y"') == '"x" char{0,3} "y"')
    check("unbalanced groups are left alone",
          _flatten_repetition("(char (char)?") == "(char (char)?")

    grammar = _compile_grammar(_LongName, client)
    check(f"a schema with maxLength {LONG_CAP} compiles", grammar is not None)

    def named(length: int) -> str:
        return json.dumps({"name": "ữ" * length}, ensure_ascii=False)

    check(f"{LONG_CAP} characters are generatable, one more is not",
          grammar is not None and _accepts(client, grammar._grammar, named(LONG_CAP))
          and not _accepts(client, grammar._grammar, named(LONG_CAP + 1)))
    check("a schema is compiled once", _compile_grammar(_LongName, client) is grammar)


def test_graph_schemas(client: llama_cpp.Llama) -> None:
    """A build schema without a grammar would stop a build hours in."""
    names = tuple(grammar_safe(n) for n in ("Dữ liệu", 'the "curse"', "O(n log n)", "A*"))
    built = {
        "names": schemas.names_schema(),
        "relations": schemas.relations_schema("S1", names),
        "refinements": schemas.refinements_schema(names),
        "judge": schemas.JudgeOutput,
        "merge": schemas.MergeOutput,
        "description": schemas.DescriptionOutput,
    }
    grammars = {key: _compile_grammar(schema, client) for key, schema in built.items()}
    failed = [key for key, grammar in grammars.items() if grammar is None]
    check(f"all graph build schemas compile (failed: {failed})", not failed)
    if failed:
        return
    reply = {"relations": [{"segment_tag": "S1", "evidence": "a b", "source": names[0],
                            "relation": "has_subtype", "target": names[1]}]}
    check("a relation reply between listed names is generatable",
          _accepts(client, grammars["relations"]._grammar, json.dumps(reply, ensure_ascii=False)))
    refined = {"refinements": [{"from": names[0], "term": "x"}]}
    check("a refinement reply uses the field name 'from'",
          _accepts(client, grammars["refinements"]._grammar,
                   json.dumps(refined, ensure_ascii=False)))


def test_invocation(client: llama_cpp.Llama) -> None:
    sent: list[list[dict]] = []
    finish = "length"

    def fake(*_, messages, **__):
        sent.append(messages)
        return iter([{"choices": [{"delta": {"role": "assistant", "content": '{"verdict":'},
                                   "finish_reason": finish}]}])

    client.create_chat_completion = fake
    llm = llm_model._LocalChat.model_construct(model_path="x", client=client, temperature=0.0)
    prompt = [SystemMessage(content="sys"), HumanMessage(content="user")]

    def attempt(request=prompt, **kwargs) -> RuntimeError | None:
        sent.clear()
        try:
            invoke_structured(llm, _Verdict, request, max_tokens=4, **kwargs)
        except RuntimeError as exc:
            return exc
        return None

    error = attempt(raise_on_truncation=True)
    check("raise_on_truncation: one call, then TruncatedOutputError",
          isinstance(error, TruncatedOutputError) and error.finish_reason == "length"
          and len(sent) == 1)
    error = attempt()
    check("by default a truncated reply gets three attempts with the shorter-values note",
          error is not None and not isinstance(error, TruncatedOutputError) and len(sent) == 3
          and "far shorter values" in sent[1][-1]["content"])
    check("by default the schema follows the user message, with Vietnamese unescaped",
          [m["role"] for m in sent[0]] == ["system", "user", "user"]
          and "KHÔNG" in sent[0][-1]["content"])

    finish = "stop"
    error = attempt(raise_on_truncation=True)
    check("an invalid reply that was not truncated is still retried",
          error is not None and not isinstance(error, TruncatedOutputError) and len(sent) == 3)

    attempt(schema_in_system=True)
    check("schema_in_system: the schema joins the system message, the user message stays last",
          [m["role"] for m in sent[0]] == ["system", "user"]
          and sent[0][0]["content"].startswith("sys\n\n") and '"verdict"' in sent[0][0]["content"]
          and sent[0][1]["content"] == "user")
    attempt("user", schema_in_system=True)
    check("schema_in_system without a system message adds one",
          [m["role"] for m in sent[0]] == ["system", "user"] and sent[0][1]["content"] == "user")
    check("the caller's messages are not modified", prompt[0].content == "sys")


def test_without_grammar() -> None:
    try:
        invoke_structured(
            FakeListChatModel(responses=["{}"]), _Verdict, "q", raise_on_truncation=True
        )
    except ValueError:
        check("raise_on_truncation is refused without a grammar", True)
    else:
        check("raise_on_truncation is refused without a grammar", False)


def test_existing_hints_unchanged() -> None:
    check("the router and grader schema hints read the same as before",
          all(json.dumps(s.model_json_schema(), ensure_ascii=False)
              == json.dumps(s.model_json_schema()) for s in (RouterOutput, BatchGradeOutput)))


def test_n_batch_setting() -> None:
    """The loader forwards llm_n_batch; no weights are loaded."""
    built: list[dict] = []

    class Recorder:
        def __init__(self, **kwargs) -> None:
            built.append(kwargs)
            self.client = None

    check("llm_n_batch defaults to LangChain's 8", Settings.model_fields["llm_n_batch"].default == 8)
    for size in (8, 256):
        settings = get_settings().model_copy(
            update={"llm_n_batch": size, "llm_model_path": __file__}
        )
        with (
            patch.object(llm_model, "get_settings", return_value=settings),
            patch.object(llm_model, "_LocalChat", Recorder),
            patch.object(llm_model, "_install_thinking_switch"),
        ):
            llm_model._load_llm.__wrapped__()
    check("the loader passes n_batch through", [k["n_batch"] for k in built] == [8, 256])


def main() -> None:
    logging.basicConfig(level=logging.ERROR)
    client = llama_cpp.Llama(
        model_path=get_settings().llm_model_path, vocab_only=True, verbose=False
    )
    test_grammars(client)
    test_graph_schemas(client)
    test_invocation(client)
    test_without_grammar()
    test_existing_hints_unchanged()
    test_n_batch_setting()
    if FAILED:
        raise SystemExit(f"{len(FAILED)} check(s) failed: {FAILED}")
    print("Structured output checks PASSED.")


if __name__ == "__main__":
    main()
