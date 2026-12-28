# Phase 3B design: `app/ingestion/graph_builder.py`

Status (2026-12-29): **implemented; smoke-tested with the real model on made-up segments only, no full course built** (approval decisions and departures in section 15; sections 1-14 are the proposal as written). Relation extraction got 0 of 4 edges right in a local retest, so typed relations are postponed; the graph in use is Entity-Chunk only, extracted on Colab. Evidence for the proposal comes from 4 spikes on one window of one slide deck.
Nothing here is shown to generalise; Milestone 3-0 (mixed prose + slides) is the real test.

## 1. Modules

| File | Contents |
|---|---|
| `app/ingestion/graph_builder.py` | windows, stage order, checkpoints, publish, stats |
| `app/ingestion/graph_rules.py` (new) | pure logic: grounding, refinement guards, alias rule, drop filters, flip rule, confidence |
| `app/llm/prompts.py`, `app/llm/schemas.py` | prompts and Pydantic schemas (project rule) |
| `scripts/tools.py` | `build-graph`, `ingest --build-graph` |

All LLM calls go through `invoke_structured` / `invoke_text`. `LlamaGrammar` stays inside `app/llm/`.

## 2. Units

- **Segment** = one non-parent, non-heading child chunk (one page or slide). Extraction runs per segment.
- **Window** = consecutive segments, about 600-900 Qwen tokens. It is the judge's fixed prefix and the checkpoint row.
- Diagram-OCR segments are **skipped by default** (`--include-diagrams` for names only, never edge evidence).

## 3. Pipeline per document

| # | Stage | LLM | Notes |
|---|---|---|---|
| 0 | plan windows | no | `--plan` stops here and prints segment and call counts |
| 1 | thinking draft (off) | 1/window | `--thinking-draft`; feeds the names pass only, never relations or judge |
| 2 | names | 1/segment | `{name (<=140), role}` x <=24 |
| 3 | tag and alias | no | `MATCH`/`NON_MATCH`, negation flag, clause flag, `A (B)` split, acronym rule |
| 4 | term refinement | <=1/segment with flags | **new call type** |
| 5 | gleaning (0) | +1/segment/round | `--glean-rounds N`, cap 2 |
| 6 | entity merge | 2/linked pair | before relations; merge only on two `SAME`; never across differing negation flags |
| 7 | relations | 1/segment | one spelling per node; top-down labels, list may be empty |
| 8 | filters and anchoring | no | see 5 |
| 9 | edge judge | 1/edge, +1 if flipped | `--no-judge` stores `unjudged` |
| 10 | publish | no | one transaction |
| 11 | node descriptions | 1/node | after publish, short transactions |

### Truncation
`TruncatedOutputError` exists; **splitting is not built yet**. The builder splits the segment at a line
boundary and retries. A list that reaches its 24-item cap is also a silent cut (`finish_reason=stop`): split too.
A single unsplittable line is recorded in the checkpoint and skipped.

## 4. Runtime settings and prompt layout

| Item | Choice | Evidence |
|---|---|---|
| `n_batch` | 256, `n_ctx` 8192 | prompt eval 2x faster than 8; peak 9.14-9.19 GB. Outputs differ from 8 |
| Scope | new `graph_llm_n_batch`, `graph_llm_num_ctx`, applied before model load | global default stays 8, so Phase 4A is untouched |
| Extraction schema | end of prompt | reused within a window; system placement changed output quality |
| Judge and merge schema | system prompt, fixed window prefix | first call 21-28 s, then 4-6 s |
| Grammar | `char{0,n}` rewrite | needed above 256 characters |
| Not yet measured | put static task text **before** the segment | relations calls spend 35-42 s reading ~900 mostly static tokens |

## 5. Extraction rules

### Entities
- Prompt: the final-spike names prompt (neutral examples, no course vocabulary).
- `role`: **`NODE_TYPES` + `property`** (untested). The spike roles `outcome`, `property`, `acronym` are not
  valid DB node types. `property` is stored as `concept`, with the flag kept in the checkpoint.
- Grounding: NFC, lowercase, whitespace removed, substring of the segment. `NON_MATCH` is excluded.
  It proves the text is there, not that the name is meaningful.
- Negation flag in Python (`không`, `chưa`, `not`, `no`, `without`, `never`); part of merge eligibility.
- Enum values pass through `grammar_safe`; keep a safe-to-original map.

### Clause bloat
| Option | LLM cost | Language lists | On the final-spike names |
|---|---|---|---|
| lead-in list, drop | 0 | yes | flags 4, loses `underfitting` |
| word count only (>7), drop | 0 | no | flags only 2 of those 4 |
| **flag, then refine (proposed)** | <=1/segment | no | `>7 words` or `outcome` with >=3 words flags those 4 plus 1 other |

Refinement input: the flagged phrases and the segment. Output: flat `{from, term}` list.
Guards (pure): the term is a substring of its phrase; a negator in the phrase must survive in the term;
otherwise the phrase stays excluded and is counted. The LLM step itself is **untested**. `--no-refine` to ablate.
A clause the model labels with another role and under 8 words slips through.

### Aliases (the `E7` fix)
- Schwartz-Hearst check on parentheticals, **both orders** (`SMOTE(Synthetic ...)` and `... (TCP)`).
  Tested on 8 strings: 3 acronyms found, 5 non-acronyms rejected.
- Long form is canonical; short form becomes an `abbreviation` alias. Edges are mapped to canonical names,
  so `full name - example_of - ACRONYM` becomes a self-loop and is dropped.
- Other `A (B)` with a space before `(`: split into two names and send the pair to the merge judge.

### Relations
- Final-spike relation prompt; labels `has_subtype`/`has_part` **replace** `is_a`/`part_of`; Python swaps them back.
- Endpoints: the segment's accepted names plus the heading names from `section_path`
  (and a leading list-item head, if the chunk starts with one).
- Drops, each counted and kept in the checkpoint: self-loop, unanchored quote, endpoint not in context,
  `has_property` whose target role is not `property`.

### Endpoint support (the `E4`/`E5` case)
`anchor_evidence` stays unchanged and strict. A second pure check requires each endpoint to appear in the
quote, its full line, its paragraph, an ancestor list line, or the heading path. `Nhân mẫu` is the ancestor
line of `Đơn giản`, so it passes and is recorded as `support=ancestor`. No match: drop.
Risk: pronoun references in prose get dropped. Count these and inspect them on 3-0. Untested.

## 6. Edge judge (verdict only)

- Prompt: the tested verdict-only judge. Claim, `Slide section` (the heading breadcrumb), quote, `full_source_line`.
- The extra bullet-level breadcrumb only ever ran in the discarded judge, so it is an ablation, not a default.
- "lecture slides" should become "course material" for prose. That is a wording change to retest.
- **It is a weak filter.** 17/19 on controls, but on extracted edges it accepted many wrong ones
  (by the rubric, 9 of 11 accepted in arm A and 8 of 10 in arm B2). Precision rests mainly on section 5.

### Flip policy (proposed Decision #6)
| First verdict | Flip once? | Evidence (verdict-only judge) |
|---|---|---|
| `REVERSED` | yes, any directional relation | 1 correct recovery |
| `UNSUPPORTED` | yes, any directional relation | 4/4 flipped negatives stayed rejected; 1 correct recovery |
| `WRONG_RELATION` | yes, **only `is_a` / `part_of`** | 2/2 flipped negatives rejected (both `is_a`); 4 correct recoveries (2 distinct claims) |
| any, symmetric relation | never | order has no meaning |

Store the flipped edge only on `SUPPORTED`, as `supported_flip`. No second flip. The samples are tiny and
prompt-specific: the discarded judge accepted most flips. Any judge prompt change means rerunning controls.

### Confidence (ranking heuristic, not a probability)
`supported`+exact 0.9, `supported_fuzzy` 0.7, `supported_flip` 0.6, `unjudged` 0.4.

## 7. Checkpoints and resume

- One `graph_build_windows` row per window; existing columns suffice (**no migration**).
- `payload`: per-segment names, refinements, relations, verdicts, merge verdicts, drops, timings.
- Save after every LLM call. `stage`: `names` > `merged` > `relations` > `judged` > `published`.
- `--resume` reuses results only if `input_hash`, `extractor_version` and `llm_model` match.
  `input_hash` covers segment text and the draft/glean/refine/judge flags. New setting `graph_extractor_version`.

## 8. Publish (atomic per document)

**Required repo change:** `remove_document_graph` also deletes `graph_build_windows`. Add `keep_windows=True`
for publishing. (Ingest keeps the current behaviour: changed text must drop checkpoints.)

One transaction: remove the document's old graph (keeping windows) > nodes, mentions, aliases > accepted edges
> merge decisions > `prune_course_graph`. No LLM call inside it. A failure keeps the previous graph.
Edge `evidence` stores `anchor.line` (verbatim, keeps a leading negation); the exact span stays in the payload.

### Transitive `is_a`: reduce at read time, not at publish
Publishing is per document. A shortcut `A is_a C` pruned because another document supplies `B is_a C` would be
lost for good when that document is removed. Keep all edges; Phase 3C hides shortcuts in the NetworkX view.

## 9. CLI

```
tools build-graph -c CODE [--doc-id N] [--resume] [--plan]
      [--thinking-draft] [--glean-rounds 0|1|2] [--no-refine] [--no-judge] [--include-diagrams]
tools ingest -f FILE -c CODE --build-graph
```
`--plan`, `--no-refine`, `--no-judge`, `--include-diagrams` are additions to your list.
Log at the end: names by tag, refinements, edges by drop reason and verdict, flips, splits, calls, seconds.

## 10. Runtime

Slide-sized segment, measured: names 26-52 s, relations 44-80 s, judge 4-6 s/edge (cached). About 1.5-2.5 min.
100 such segments is roughly 3-4 h (extrapolation). Prose chunks are **unmeasured** and likely slower.

## 11. Uncommitted spike changes

| File | Action |
|---|---|
| `app/core/config.py`, `app/llm/model.py`, `app/llm/structured_output.py` | commit first, with a new `scripts/test_structured_output.py` ported from the spike's offline checks |
| before that commit | run `test_vector_rag` (real model, not run since these edits). Phase 4A grammars and schema hints are byte-identical |
| `scripts/spike_graph.py` | do not commit (imports a private function); delete once the builder has tests |
| `data/graph_spike/` | gitignored, keep locally |

Build order: (1) commit above, (2) `graph_rules.py` + offline tests, (3) builder, checkpoints, publish, CLI +
DB test with a fake LLM, (4) merge and descriptions, (5) 3-0 run.

## 12. `evidence.py` short formulas (separate approval, no change yet)

Today `E = mc^2`, `O(n log n)`, `F1=2PR/(P+R)` are rejected. Proposal: also accept a quote with an operator
(`= ≤ ≥ ≈ ∝ → ⇒ ↔`) or a short `f(...)` call and >=3 letters/digits, **exact match only**; ambiguity and
digit rules unchanged. Classification tested on 9 strings; not wired into anchoring.

## 13. Conflicts with approved decisions and docs

`CLAUDE.md` ("Phase 3 LLM calls") and `skills/SKILL.md` (section 2.E) need:

| Item | Approved | Proposed |
|---|---|---|
| Decision 4: thinking draft | on | off, `--thinking-draft` |
| Decision 5: gleaning | 1 round | 0, `--glean-rounds` (cap 2) |
| Decision 6: flip | `REVERSED` only | table in section 6 |
| Decision 8: `n_batch` | after benchmark | 256 for graph builds |
| Extraction | per window | per segment |
| Call list | no refinement call | add term refinement |
| Diagram labels | give entities | skipped by default |

## 14. To validate on Milestone 3-0

- Hand-label a sample of stored edges; report precision. You set the bar before Phase 3C.
- Ablate: judge on/off, draft, gleaning, refinement, bullet breadcrumb, static-text-first.
- Main risk: per-segment extraction cannot link entities that only meet across segments, apart from heading names.

## 15. As implemented

- Roles: the 6 tested extraction roles are kept (replaces `NODE_TYPES` + `property` in section 5);
  `outcome`, `property`, `acronym` publish as `concept`. No migration.
- A leading list item is a head only as a bare label (`Hậu quả:`) or when it owns sub-items
  (indented, or `◆`). `Term: definition` siblings have no head, in the breadcrumb too.
- Merge candidates (changed after the smoke test): only pairs the text links as `A (B)`. Sharing a
  sentence is no link, so `deadlock` / `bế tắc` stay two nodes (accepted). E5 top-8, acronym
  expansions, shared words and equal spelling without spaces are opt-in (`--merge-strategy e5`,
  no cosine floor). The swapped order is asked only after a first `SAME`, so a saved `DISTINCT`
  may rest on one answer. `DISTINCT` and `UNSURE` both block transitive merges.
- Negation is one flag across languages. A refined term may not drop a negator that directly
  governs it (section 5 asked for any negator in the phrase to survive).
- Order: names, then merge judging, then relations. Relation extraction is offered one spelling per
  node, so two names of one thing cannot be related. Endpoint support accepts any spelling of the node.
- Section labels (`graph_rules.STRUCTURAL_LABELS`, whole label only: `hậu quả`, `ví dụ`, `summary`, ...)
  are never entities or endpoints, from the names pass, refinement, a heading or a list head. Concept
  headings such as `Resampling` or `Deadlock` stay. Compound headings (`Cách xử lý`) are not listed.
- Extractor `3b.3`: `graph_rules.classify_term` keeps code and noise out of the entities (both stay
  in the checkpoint) and never filters by length. Names the slides give as authors are dropped.
  `name_key` unifies `hoá`/`hóa` and keeps punctuation. The longer Colab V2.1 names prompt was tried
  and reverted: on three real slides Qwen3 listed more variables and was slower with it.
- A heading-only name is merge-checked only when the text links it, and becomes a node only if an
  edge uses it or it is the same node as a mentioned name.
- Edges dropped by a failed judge call are counted apart from rejected ones.
- Node descriptions are not checkpointed: republishing writes them again.
- Untested on the model: refinement, gleaning, draft and description prompts.
- `scripts/spike_graph.py` was deleted once the builder had tests; results stay in `data/graph_spike/`.
