"""Pure rules of the graph builder: what is kept, dropped, renamed or flipped (no LLM, no DB)."""

import re
import unicodedata
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field

from app.core.graph_schema import INVERSE_RELATIONS, SYMMETRIC_RELATIONS, display_name, name_key

# Longer "terms" are sentences; an outcome is already a clause from three words up
MAX_TERM_WORDS = 7
MAX_OUTCOME_WORDS = 2
# Names whose negation differs are opposites: never merged, and a refined term must keep it
_NEGATION_RE = re.compile(r"(?<!\w)(không|chưa|not|no|without|never)(?!\w)", re.IGNORECASE)
# URLs, bare page numbers, OCR block headers and comments carry no statement
_NOISE_RE = re.compile(r"^\s*(https?://.*|\d+|\[Mô tả sơ đồ từ ảnh .*\]:|<!--.*-->|-{3,})\s*$")
_PAREN_RE = re.compile(r"\(([^()\n]{1,200})\)")
_WHOLE_PAREN_RE = re.compile(r"^[^()]*[^()\s]\s*\([^()]+\)$")
# A space before "(" separates two names; "f(x)" and "O(n)" stay whole
_TWO_NAMES_RE = re.compile(r"^([^()]*[^()\s])\s+\(([^()]+)\)$")
_LIST_ITEM_RE = re.compile(r"^([ \t]*)((?:[-–•*+◆▪‣]|\d+[.)])+)[ \t]*(.*)$")
_CRUMB_BULLET_RE = re.compile(r"^[–-][ \t]*([^◆:\n]+)", re.MULTILINE)

CONFIDENCE = {"supported": 0.9, "supported_fuzzy": 0.7, "supported_flip": 0.6, "unjudged": 0.4}
_FLIP_ALWAYS = ("REVERSED", "UNSUPPORTED")
_FLIP_ON_WRONG_RELATION = ("is_a", "part_of")


# --- text ---------------------------------------------------------------------


def clean_text(content: str) -> str:
    """Chunk text without lines that state nothing; kept lines are unchanged."""
    lines = [ln.rstrip() for ln in content.splitlines() if not _NOISE_RE.match(ln)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def squash(text: str) -> str:
    """NFC, lowercase, no formatting or whitespace: for grounding, never proof of meaning."""
    return "".join(display_name(text).lower().split())


def contains(text: str, name: str) -> bool:
    needle = squash(name)
    return bool(needle) and needle in squash(text)


def negators(text: str) -> set[str]:
    return {m.lower() for m in _NEGATION_RE.findall(unicodedata.normalize("NFC", text))}


def split_lines(text: str) -> tuple[str, str] | None:
    """Two halves cut at a line boundary, or None when there is only one line."""
    lines = text.split("\n")
    filled = [i for i, line in enumerate(lines) if line.strip()]
    if len(filled) < 2:
        return None
    cut = filled[len(filled) // 2]
    return "\n".join(lines[:cut]).strip(), "\n".join(lines[cut:]).strip()


def heading_names(section_path: str | None) -> list[str]:
    parts = (display_name(p) for p in (section_path or "").split(" > "))
    return [p for p in parts if p]


def breadcrumb(section_path: str | None, text: str) -> str:
    """Orientation line of a segment prompt: nearest heading and first dash bullet."""
    headings = heading_names(section_path)
    heading = headings[-1] if headings else ""
    bullet = _CRUMB_BULLET_RE.search(text)
    return f"[## {heading} > – {bullet[1].strip()}]" if bullet else f"[## {heading}]"


def list_head(text: str) -> str | None:
    """The list item a segment opens with, when it introduces what follows.

    The first of several sibling items is not a head: it needs a colon or sub-items.
    """
    lines = [ln for ln in text.split("\n") if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines or not (first := _LIST_ITEM_RE.match(lines[0])):
        return None
    indent, marker, rest = first.groups()
    head = display_name(re.split(r"[◆:]", rest, maxsplit=1)[0]).strip()
    if not head or len(head.split()) > MAX_TERM_WORDS:
        return None
    if re.search(r"[◆:]", rest):
        return head
    following = _LIST_ITEM_RE.match(lines[1]) if len(lines) > 1 else None
    if following and (len(following[1]) > len(indent) or following[2] != marker):
        return head
    return None


# --- names --------------------------------------------------------------------


def _is_short_form(text: str) -> bool:
    return (
        2 <= len(text) <= 10
        and len(text.split()) <= 2
        and text[0].isalnum()
        and any(c.isalpha() for c in text)
        and sum(c.isupper() or c.isdigit() for c in text) >= 2
    )


def _long_form(short: str, candidate: str) -> str | None:
    """Schwartz-Hearst: the shortest tail of `candidate` that spells out `short`."""
    at = len(candidate) - 1
    for position in range(len(short) - 1, -1, -1):
        char = short[position].lower()
        if not char.isalnum():
            continue
        # The first letter of the short form has to start a word
        while at >= 0 and (
            candidate[at].lower() != char
            or (position == 0 and at > 0 and candidate[at - 1].isalnum())
        ):
            at -= 1
        if at < 0:
            return None
        at -= 1
    long = candidate[candidate.rfind(" ", 0, at + 2) + 1 :].strip()
    words = len(long.split())
    if not 2 <= words <= min(len(short) + 5, 2 * len(short)) or short in long.split():
        return None
    return long


def find_acronyms(text: str) -> list[tuple[str, str]]:
    """(long, short) pairs written as "long form (SHORT)" or "SHORT(long form)"."""
    found: list[tuple[str, str]] = []
    for match in _PAREN_RE.finditer(text):
        inner = display_name(match[1])
        before = display_name(text[text.rfind("\n", 0, match.start()) + 1 : match.start()])
        words = before.split()
        if not inner or not words:
            continue
        if _is_short_form(inner):
            tail = " ".join(words[-min(len(inner) + 5, 2 * len(inner)) :])
            if long := _long_form(inner, tail):
                found.append((long, inner))
            continue
        short = re.sub(r"^\W+|\W+$", "", words[-1])
        if short and _is_short_form(short) and _long_form(short, inner) == inner:
            found.append((inner, short))
    return list(dict.fromkeys(found))


def alias_map(acronyms: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Short-form key -> long form; a short form with two expansions maps to neither."""
    longs: dict[str, dict[str, str]] = {}
    for long, short in acronyms:
        longs.setdefault(name_key(short), {}).setdefault(name_key(long), long)
    return {short: next(iter(v.values())) for short, v in longs.items() if len(v) == 1}


def is_clause(name: str, role: str) -> bool:
    words = len(name.split())
    return words > MAX_TERM_WORDS or (role == "outcome" and words > MAX_OUTCOME_WORDS)


@dataclass(slots=True)
class TaggedTerms:
    """What happened to the names one segment returned."""

    accepted: list[dict] = field(default_factory=list)  # {"name", "role"}
    flagged: list[dict] = field(default_factory=list)  # clause-like, awaiting refinement
    ungrounded: list[str] = field(default_factory=list)  # not on the slide: excluded
    acronyms: list[tuple[str, str]] = field(default_factory=list)  # (long, short)
    pairs: list[tuple[str, str]] = field(default_factory=list)  # "A (B)": ask the merge judge


def tag_terms(raw: Iterable[tuple[str, str]], segment_text: str) -> TaggedTerms:
    """Ground each (name, role) in the segment, split parentheticals, flag clauses."""
    result = TaggedTerms(acronyms=find_acronyms(segment_text))
    seen: set[str] = set()
    for name, role in raw:
        name = display_name(name)
        if not name:
            continue
        if not contains(segment_text, name):
            result.ungrounded.append(name)
            continue
        names = [name]
        if _WHOLE_PAREN_RE.match(name) and (found := find_acronyms(name)):
            result.acronyms.extend(p for p in found if p not in result.acronyms)
            names = [found[0][0]]
        elif two := _TWO_NAMES_RE.match(name):
            names = [two[1].strip(), two[2].strip()]
            result.pairs.append((names[0], names[1]))
        for part in names:
            if not part or (key := name_key(part)) in seen:
                continue
            seen.add(key)
            target = result.flagged if is_clause(part, role) else result.accepted
            target.append({"name": part, "role": role})
    return result


def check_refinements(
    flagged: Sequence[dict], items: Iterable[tuple[str, str]]
) -> tuple[list[dict], list[dict], list[str]]:
    """Keep a refined (phrase, term) only if the term is grounded in its own phrase.

    Returns the accepted terms, the rejected proposals with the reason, and the
    phrases left without any term (they stay excluded).
    """
    phrases = {squash(f["name"]): f for f in flagged}
    accepted: list[dict] = []
    rejected: list[dict] = []
    refined: set[str] = set()
    for phrase, term in items:
        term = display_name(term)
        origin = phrases.get(squash(phrase))
        if origin is None:
            why = "unknown phrase"
        elif not contains(origin["name"], term):
            why = "not inside the phrase"
        elif squash(term) == squash(origin["name"]) or len(term.split()) > MAX_TERM_WORDS:
            why = "still a clause"
        elif not negators(origin["name"]) <= negators(term):
            why = "negating word lost"
        else:
            refined.add(squash(origin["name"]))
            accepted.append({"name": term, "role": origin["role"], "from": origin["name"]})
            continue
        rejected.append({"from": phrase, "term": term, "why": why})
    return accepted, rejected, [f["name"] for key, f in phrases.items() if key not in refined]


# --- edges --------------------------------------------------------------------


def orient(source: str, relation: str, target: str) -> tuple[str, str, str]:
    """Turn a top-down label (has_subtype, has_part) back into a stored relation."""
    if relation in INVERSE_RELATIONS:
        return target, INVERSE_RELATIONS[relation], source
    return source, relation, target


def edge_problem(source: str, relation: str, target: str, target_role: str | None) -> str | None:
    """Why this direction of an edge cannot be stored; `source`/`target` are canonical."""
    if name_key(source) == name_key(target):
        return "self-loop"
    if relation == "has_property" and target_role != "property":
        return "has_property target is not a property"
    return None


def _ancestors(lines: list[str], index: int) -> list[str]:
    """Less indented lines above `lines[index]`, nearest first."""

    def indent(line: str) -> int:
        return len(line) - len(line.lstrip(" \t"))

    found: list[str] = []
    level = indent(lines[index])
    for line in reversed(lines[:index]):
        if line.strip() and not line.lstrip().startswith("#") and indent(line) < level:
            found.append(line)
            level = indent(line)
    return found


def endpoint_support(
    forms: Collection[str], segment_text: str, span: str, line: str, section_path: str | None
) -> str | None:
    """Where one endpoint (under any of its `forms`) stands relative to the quote.

    "quote", "line", "paragraph", "ancestor" or "heading"; None means the text near
    the quote never names it.
    """
    at = segment_text.find(line)
    lines = segment_text.split("\n")
    first = segment_text.count("\n", 0, max(at, 0))
    last = first + line.count("\n")
    top, bottom = first, last
    while top > 0 and lines[top - 1].strip():
        top -= 1
    while bottom + 1 < len(lines) and lines[bottom + 1].strip():
        bottom += 1
    head = list_head(segment_text)
    scopes = (
        ("quote", span),
        ("line", line),
        ("paragraph", "\n".join(lines[top : bottom + 1])),
        ("ancestor", "\n".join(_ancestors(lines, first))),
        ("heading", "\n".join([*heading_names(section_path), head or ""])),
    )
    for level, scope in scopes:
        if any(contains(scope, form) for form in forms):
            return level
    return None


def should_flip(relation: str, verdict: str | None) -> bool:
    """Whether a rejected edge is judged once more with its ends swapped."""
    if relation in SYMMETRIC_RELATIONS:
        return False
    if verdict in _FLIP_ALWAYS:
        return True
    return verdict == "WRONG_RELATION" and relation in _FLIP_ON_WRONG_RELATION


def settle(
    relation: str, match: str, judged: bool, verdict: str | None, flipped_verdict: str | None
) -> tuple[bool, str] | None:
    """(flipped, verification) of an accepted edge, or None to reject it.

    `match` is how the quote was anchored; `judged` is False with --no-judge. A judge
    call that failed leaves verdict None and rejects: it is not the same as unjudged.
    """
    if not judged:
        return False, "unjudged"
    if verdict == "SUPPORTED":
        return False, "supported" if match == "exact" else "supported_fuzzy"
    if should_flip(relation, verdict) and flipped_verdict == "SUPPORTED":
        return True, "supported_flip"
    return None


# --- windows and entity resolution --------------------------------------------


def plan_windows(sizes: Sequence[int], max_tokens: int) -> list[list[int]]:
    """Indexes of consecutive segments per window; an oversized segment stands alone."""
    windows: list[list[int]] = []
    used = 0
    for index, size in enumerate(sizes):
        if not windows or used + size > max_tokens:
            windows.append([])
            used = 0
        windows[-1].append(index)
        used += size
    return windows


def _spells(short: str, long: str) -> bool:
    """Whether `long` as a whole is an expansion of the acronym `short`."""
    return _is_short_form(short) and _long_form(short, long) == long


def merge_candidates(
    names: Sequence[str],
    similarity: Sequence[Sequence[float]],
    new: Collection[int],
    top_k: int,
) -> list[tuple[int, int]]:
    """Pairs worth asking the merge judge about, most likely first. Nothing here merges.

    Union of equal keys without spaces, acronym expansions, shared words and the E5
    nearest neighbours. Every pair has a `new` name; opposite negations never pair.
    """
    ranked: dict[tuple[int, int], tuple[int, float]] = {}
    words = [set(name_key(n).split()) for n in names]

    def add(a: int, b: int, rank: int) -> None:
        if a == b or negators(names[a]) != negators(names[b]):
            return
        pair = (min(a, b), max(a, b))
        order = (rank, -similarity[a][b])
        ranked[pair] = min(order, ranked.get(pair, order))

    for a in sorted(new):
        for b in range(len(names)):
            if a == b:
                continue
            if "".join(words[a]) and squash(names[a]) == squash(names[b]):
                add(a, b, 0)
            if _spells(names[a], names[b]) or _spells(names[b], names[a]):
                add(a, b, 1)
            shared = words[a] & words[b]
            if shared and len(shared) * 2 >= len(words[a] | words[b]):
                add(a, b, 2)
        nearest = sorted(
            (i for i in range(len(names)) if i != a), key=lambda i: -similarity[a][i]
        )
        for b in nearest[:top_k]:
            add(a, b, 3)
    return sorted(ranked, key=lambda pair: (ranked[pair], pair))


def cluster(
    count: int, same: Iterable[tuple[int, int]], apart: Collection[tuple[int, int]]
) -> list[int]:
    """Cluster label of each item after the `same` merges, applied in order.

    A merge that would put an `apart` pair into one cluster is skipped, so A=B and
    B=C never join A and C when the judge called them distinct.
    """
    members = {i: {i} for i in range(count)}
    label = list(range(count))
    blocked = {frozenset(pair) for pair in apart}
    for a, b in same:
        left, right = label[a], label[b]
        if left == right or any(
            frozenset((x, y)) in blocked for x in members[left] for y in members[right]
        ):
            continue
        for item in members.pop(right):
            members[left].add(item)
            label[item] = left
    return label
