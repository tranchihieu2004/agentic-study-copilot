"""Pure rules of the graph builder: what is kept, dropped, renamed or flipped (no LLM, no DB)."""

import re
import unicodedata
from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field

from app.core.graph_schema import (
    INVERSE_RELATIONS,
    MAX_TERM_CHARS,
    SYMMETRIC_RELATIONS,
    display_name,
    name_key,
)

# Longer "terms" are sentences; an outcome is already a clause from three words up
MAX_TERM_WORDS = 7
MAX_OUTCOME_WORDS = 2
# Names whose negation differs are opposites: never merged, and a refined term must keep it
_NEGATION_RE = re.compile(r"(?<!\w)(không|chưa|not|no|without|never)(?!\w)", re.IGNORECASE)
# Section labels that organise a slide and name no concept: never an entity or an
# endpoint. Only a whole label matches, so "Resampling", "Deadlock" or "hàm mục tiêu" stay.
STRUCTURAL_LABELS = frozenset({
    "overview", "summary", "introduction", "conclusion", "objectives", "example", "examples",
    "causes", "consequences", "definition",
    "tổng quan", "tóm tắt", "giới thiệu", "kết luận", "mục tiêu", "ví dụ", "nguyên nhân",
    "hậu quả", "khái niệm", "định nghĩa",
    "comparison", "compare", "references", "so sánh", "tổng kết", "mục lục",
})
# "3. Tổng quan", "II) Summary", "Ví dụ (tt)" are the same labels
_LABEL_NUMBER_RE = re.compile(r"^(?:\d+(?:\.\d+)*[.)]?|[IVX]+[.)])\s+")
_LABEL_CONTINUED_RE = re.compile(r"\s*\((?:tt|tiếp|tiếp theo|cont\.?|continued)\)$", re.IGNORECASE)
# URLs, bare page numbers, OCR block headers and comments carry no statement
_NOISE_RE = re.compile(r"^\s*(https?://.*|\d+|\[Mô tả sơ đồ từ ảnh .*\]:|<!--.*-->|-{3,})\s*$")
# Filler that names nothing on its own. Never filtered by length: "A*", "C", "lá" are terms
GENERIC_NOISE = frozenset({
    "model", "layer", "parameter", "mô hình", "tầng", "tham số", "hạn chế",
    "vd", "v.v.", "eg", "e.g.", "ie", "i.e.",
})
_URL_OR_MAIL_RE = re.compile(r"^(?:https?://|www\.)|[\w.+-]+@[\w-]+\.\w")
_DATE_RE = re.compile(r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}")
_OPERATOR_RE = re.compile(r"[+\-*/%=<>!&|^~?:]{2,3}")  # "++", "&&", "!="
_NUMERIC_RE = re.compile(r"[\d.,\s+\-*/=<>()×%]+|x")
_ASSIGNMENT_RE = re.compile(r"[A-Za-z_]\w*\s*(?:\[[^\]]*\])?\s*[+\-*/]?=")
_COUNT_RE = re.compile(
    r"\d+(?:[.,]\d+)?\s*(?:lớp|tầng|nơ\s*ron|layers?|classes?|neurons?)(?:\s+duy\s+nhất)?"
)
# "x1", "wj": a subscripted variable, not a two-letter word such as "in"
_SUBSCRIPT_RE = re.compile(r"[a-zŷα-ω]\d|[wxyzŷ][ijkmnt]")
_VARIABLE_LIST_RE = re.compile(
    r"[a-zA-Z0-9ŷα-ω_]{1,3}(?:\s*,\s*(?:…|\.\.\.|[a-zA-Z0-9ŷα-ω_]{1,3}))+"
)
_MARKUP_LEFTOVER_RE = re.compile(r"<br\s*/?>|<!--|-->")  # text pulled out of a picture
_DOTTED_PRODUCT_RE = re.compile(r"\.(?:js|net)$", re.IGNORECASE)  # "Node.js", "ASP.NET"
_PAREN_RE = re.compile(r"\(([^()\n]{1,200})\)")
_WHOLE_PAREN_RE = re.compile(r"^[^()]*[^()\s]\s*\([^()]+\)$")
# A space before "(" separates two names; "f(x)" and "O(n)" stay whole
_TWO_NAMES_RE = re.compile(r"^([^()]*[^()\s])\s+\(([^()]+)\)$")
_LIST_ITEM_RE = re.compile(r"^([ \t]*)((?:[-–•*+◆▪‣]|\d+[.)])+)[ \t]*(.*)$")
# Glyphs slide decks use only for a level below the dash
_SUB_BULLETS = "◆▪‣"
# Words that may stand between a negator and what it negates: "không thể", "not be a"
_NEGATION_FILLERS = frozenset(
    "a an the any be been being bị được làm gây phải có thể còn hề bao giờ".split()
)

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


# --- people named as authors ---------------------------------------------------

# "TS. Nguyễn Văn A" style titles; the dot or a space is required, or "GSM" would be "GS"
_TITLE = r"(?<!\w)(?:PGS|GS|TS|ThS)(?:\.[ \t]*|[ \t]+)(?:TS\.?[ \t]*)?"
_TITLED_RE = re.compile(_TITLE + r"((?:[A-ZĐ][\wÀ-ỹ]*[ \t]+){1,4}[A-ZĐ][\wÀ-ỹ]*)")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.\w+")
_MARKUP_RE = re.compile(r"[*_#`>|]+")
_FAMILY_NAMES = frozenset(
    "Nguyễn Trần Lê Phạm Huỳnh Hoàng Phan Vũ Võ Đặng Bùi Đỗ Hồ Ngô Dương Lý Trương Đinh Lâm".split()
)
_BYLINE_PAGES = 3  # a "title - Name" header repeated this often names the author


def _looks_like_name(text: str) -> bool:
    words = text.split()
    return 2 <= len(words) <= 5 and all(w[0].isupper() for w in words)


def person_keys(texts: Iterable[str]) -> set[str]:
    """Squashed names of the people the course pages name as authors.

    A name follows a title, stands before an e-mail on its line or the line above, or
    ends a header repeated across pages.
    """
    found: set[str] = set()
    bylines: Counter[str] = Counter()
    for text in texts:
        lines = [ln.strip() for ln in _MARKUP_RE.sub(" ", text).split("\n") if ln.strip()]
        tails = {re.split(r" [-–] ", ln)[-1].strip() for ln in lines if re.search(r" [-–] ", ln)}
        bylines.update(t for t in tails if _looks_like_name(t) and t.split()[0] in _FAMILY_NAMES)
        for index, line in enumerate(lines):
            found.update(squash(name) for name in _TITLED_RE.findall(line))
            if mail := _EMAIL_RE.search(line):
                before = line[: mail.start()].strip(" -–•,:()")
                name = before or (lines[index - 1] if index else "")
                if _looks_like_name(name):
                    found.add(squash(name))
    found.update(squash(name) for name, count in bylines.items() if count >= _BYLINE_PAGES)
    return found


def is_person(name: str, people: set[str]) -> bool:
    return bool(_TITLED_RE.fullmatch(name)) or squash(name) in people


def is_negated(text: str) -> bool:
    """One flag for every language: "không trưng dụng" and "no preemption" agree."""
    return bool(_NEGATION_RE.search(unicodedata.normalize("NFC", text)))


def negation_lost(phrase: str, term: str) -> bool:
    """Whether `term`, cut out of `phrase`, leaves behind the negator that governs it.

    "không mất thông tin" -> "mất thông tin" loses it; "Starvation is not a
    deadlock" -> "Starvation" does not. A term that cannot be located by words in a
    negated phrase counts as lost.
    """
    if not is_negated(phrase) or is_negated(term):
        return False
    words, wanted = (
        re.findall(r"\w+", unicodedata.normalize("NFC", text).lower()) for text in (phrase, term)
    )
    starts = [
        i for i in range(len(words) - len(wanted) + 1) if words[i : i + len(wanted)] == wanted
    ]

    def governed(start: int) -> bool:
        before = start - 1
        while before >= 0 and words[before] in _NEGATION_FILLERS:
            before -= 1
        return before >= 0 and is_negated(words[before])

    return not starts or any(governed(start) for start in starts)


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


def is_structural_label(name: str) -> bool:
    label = _LABEL_NUMBER_RE.sub("", display_name(name).rstrip(" :."))
    label = " ".join(_LABEL_CONTINUED_RE.sub("", label).rstrip(" :.").split())
    return label.lower() in STRUCTURAL_LABELS


def classify_term(name: str) -> str:
    """"term", "code" (kept in the checkpoint, never a node) or "noise"."""
    text = display_name(name).rstrip(" :,")
    low = text.lower()
    if not text or low in GENERIC_NOISE or _URL_OR_MAIL_RE.search(low):
        return "noise"
    if _MARKUP_LEFTOVER_RE.search(low):
        return "noise"
    if _OPERATOR_RE.fullmatch(text):
        return "code"
    if _DATE_RE.fullmatch(text) or _NUMERIC_RE.fullmatch(text) or _COUNT_RE.fullmatch(low):
        return "noise"
    if _SUBSCRIPT_RE.fullmatch(text) or _VARIABLE_LIST_RE.fullmatch(text):
        return "noise"
    if _ASSIGNMENT_RE.search(text):
        return "code"
    # A single token with "_" or "." is an identifier or a path: "train_data", "tf.matmul"
    if " " not in text and ("_" in text or "." in text.rstrip(".")):
        return "term" if _DOTTED_PRODUCT_RE.search(text) else "code"
    return "term"


def endpoint_names(section_path: str | None, text: str) -> list[str]:
    """Headings and list head a segment's relations may use besides its terms."""
    names = heading_names(section_path)
    if head := list_head(text):
        names.append(head)
    return [
        n for n in names
        if len(n) <= MAX_TERM_CHARS and not is_structural_label(n) and classify_term(n) == "term"
    ]


def breadcrumb(section_path: str | None, text: str) -> str:
    """Orientation line of a segment prompt: nearest heading and the list head, if any."""
    headings = heading_names(section_path)
    heading = headings[-1] if headings else ""
    head = list_head(text)
    return f"[## {heading} > – {head}]" if head else f"[## {heading}]"


def list_head(text: str) -> str | None:
    """The list item a segment opens with, only when it is structurally a parent.

    It is one when it is a bare label ("Hậu quả:") or owns sub-items: deeper
    indented, or marked with a sub-bullet glyph. "Stack: LIFO" followed by
    "Queue: FIFO" are siblings.
    """
    lines = [ln for ln in text.split("\n") if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines or not (first := _LIST_ITEM_RE.match(lines[0])):
        return None
    indent, marker, rest = first.groups()
    head = display_name(re.split(rf"[{_SUB_BULLETS}:]", rest, maxsplit=1)[0]).strip()
    if not head or len(head.split()) > MAX_TERM_WORDS:
        return None
    if re.search(rf"[{_SUB_BULLETS}]", rest) or display_name(rest).endswith(":"):
        return head
    following = _LIST_ITEM_RE.match(lines[1]) if len(lines) > 1 else None
    if following and (
        len(following[1]) > len(indent)
        or (following[2][0] in _SUB_BULLETS and marker[0] not in _SUB_BULLETS)
    ):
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
    structural: list[str] = field(default_factory=list)  # section labels: excluded
    code: list[str] = field(default_factory=list)  # identifiers and statements: excluded
    noise: list[str] = field(default_factory=list)  # variables, counts, filler: excluded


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
            if is_structural_label(part):
                result.structural.append(part)
                continue
            # A long phrase goes to refinement first: the terms inside it are judged there
            if is_clause(part, role):
                result.flagged.append({"name": part, "role": role})
                continue
            kind = classify_term(part)
            if kind == "term":
                result.accepted.append({"name": part.rstrip(" :,"), "role": role})
            else:
                (result.code if kind == "code" else result.noise).append(part)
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
        elif negation_lost(origin["name"], term):
            why = "negating word lost"
        elif is_structural_label(term):
            why = "section label"
        elif (kind := classify_term(term)) != "term":
            why = kind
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


def linked_pairs(
    texts: Iterable[str], forms: Sequence[Collection[str]]
) -> list[tuple[int, int]]:
    """Pairs of names the text itself links as "A (B)", in reading order.

    `forms[i]` are the spellings of item i. A is the longest known name ending right
    before the bracket and B is all of its content. Sharing a sentence is no link.
    Opposite negations never pair.
    """

    def plain(text: str) -> str:
        return " ".join(display_name(text).lower().split())

    spellings = [{plain(f) for f in group} - {""} for group in forms]
    negated = [is_negated(next(iter(group), "")) for group in forms]
    found: list[tuple[int, int]] = []
    for text in texts:
        for match in _PAREN_RE.finditer(text):
            inner = plain(match[1])
            before = plain(text[text.rfind("\n", 0, match.start()) + 1 : match.start()])
            left: list[tuple[int, int]] = []  # (length, item) of names ending at the bracket
            for item, group in enumerate(spellings):
                for spelling in group:
                    at = len(before) - len(spelling)
                    if before.endswith(spelling) and (at == 0 or not before[at - 1].isalnum()):
                        left.append((len(spelling), item))
            if not left:
                continue
            a = max(left)[1]
            for b, group in enumerate(spellings):
                if b != a and inner in group and negated[a] == negated[b]:
                    found.append((min(a, b), max(a, b)))
    return list(dict.fromkeys(found))


def merge_candidates(
    names: Sequence[str],
    similarity: Sequence[Sequence[float]],
    new: Collection[int],
    top_k: int,
) -> list[tuple[int, int]]:
    """Extra pairs for the opt-in "e5" strategy, most likely first. Nothing here merges.

    Union of equal keys without spaces, acronym expansions, shared words and the E5
    nearest neighbours. Every pair has a `new` name; opposite negations never pair.
    """
    ranked: dict[tuple[int, int], tuple[int, float]] = {}
    words = [set(name_key(n).split()) for n in names]

    def add(a: int, b: int, rank: int) -> None:
        if a == b or is_negated(names[a]) != is_negated(names[b]):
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
