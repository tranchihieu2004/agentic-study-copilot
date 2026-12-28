"""Knowledge-graph vocabulary and identity rules (pure logic: no DB, no LLM)."""

import re
import unicodedata

NODE_TYPES = (
    "concept",
    "method",
    "principle",
    "formula",
    "measure",
    "problem",
    "structure",
    "actor",
    "example",
)
RELATION_TYPES = (
    "is_a",
    "part_of",
    "has_property",
    "defined_by",
    "prerequisite_of",
    "uses",
    "causes",
    "prevents",
    "addresses",
    "contrasts_with",
    "trade_off_with",
    "measured_by",
    "example_of",
    "precedes",
    "applies_to",
    "related_to",
)
# Stored with source_node_id < target_node_id, so (A, B) and (B, A) are one edge
SYMMETRIC_RELATIONS = ("contrasts_with", "trade_off_with", "related_to")
# Only accepted edges are stored; rejected ones stay in the build checkpoints
VERIFICATION_VALUES = ("supported", "supported_fuzzy", "supported_flip", "unjudged")
ALIAS_KINDS = ("surface", "abbreviation", "translation", "synonym")
ER_VERDICTS = ("SAME", "DISTINCT", "UNSURE")
MAX_NAME_CHARS = 255

# What extraction asks for. Not node types: publishing maps each one through ROLE_NODE_TYPES,
# and the raw role stays in the build checkpoint
EXTRACTION_ROLES = ("concept", "method", "problem", "outcome", "property", "acronym")
ROLE_NODE_TYPES = {
    "concept": "concept",
    "method": "method",
    "problem": "problem",
    "outcome": "concept",
    "property": "concept",
    "acronym": "concept",
}
# Top-down labels follow reading order (heading first); code swaps them back
INVERSE_RELATIONS = {"has_subtype": "is_a", "has_part": "part_of"}
EXTRACTION_RELATIONS = (
    *(r for r in RELATION_TYPES if r not in INVERSE_RELATIONS.values()),
    *INVERSE_RELATIONS,
)
JUDGE_VERDICTS = ("SUPPORTED", "REVERSED", "WRONG_RELATION", "UNSUPPORTED")
# Grammar limits. A list that reaches its cap was probably cut, with finish_reason "stop"
LIST_CAP = 24
MAX_TERM_CHARS = 140
MAX_QUOTE_CHARS = 200

# Invisible characters PDF extraction leaves inside words
_INVISIBLE_RE = re.compile("[\u00ad\u200b-\u200d\u2060\ufeff]")
# Paired emphasis only: "A*", "2**n" and "__init__" are names, not formatting
_BOLD_RE = re.compile(r"(?<![\w*])\*\*(?=\S)(.+?)(?<=\S)\*\*(?![\w*])")
_CODE_RE = re.compile(r"`([^`]+)`")


def display_name(text: str) -> str:
    """NFC text without markdown emphasis or extra whitespace, keeping its case."""
    text = unicodedata.normalize("NFC", _INVISIBLE_RE.sub("", text))
    text = _CODE_RE.sub(r"\1", _BOLD_RE.sub(r"\1", text))
    return " ".join(text.split())


# "hoá" and "hóa" are one syllable typed two ways. Only an open "oa", "oe" or "uy" differs:
# "toán" is written one way, and the "u" of "qu" never takes the tone
_TONE_MARKS = ("\u0300", "\u0301", "\u0309", "\u0303", "\u0323")
_TONE_PLACEMENT = {
    first + unicodedata.normalize("NFC", second + tone):
        unicodedata.normalize("NFC", first + tone) + second
    for first, second in (("o", "a"), ("o", "e"), ("u", "y"))
    for tone in _TONE_MARKS
}
_LATE_TONE_RE = re.compile(rf"(?<!q)(?:{'|'.join(_TONE_PLACEMENT)})(?!\w)")


def fold_text(text: str) -> str:
    """Lowercase NFC display text with one tone placement. Punctuation is kept."""
    key = unicodedata.normalize("NFC", display_name(text).lower())
    return _LATE_TONE_RE.sub(lambda m: _TONE_PLACEMENT[m[0]], key)


def name_key(text: str) -> str:
    """Identity of a node or alias within a course. Vietnamese diacritics are kept.

    Punctuation is part of a name: "C", "C++", "C#" and "int[][]" stay apart.
    """
    key = fold_text(text)
    if not key:
        raise ValueError("A graph name cannot be empty")
    if len(key) > MAX_NAME_CHARS:
        raise ValueError(f"Graph name longer than {MAX_NAME_CHARS} characters")
    return key


def squashed_key(text: str) -> str:
    """`name_key` without any whitespace, for PDF text such as "Dữliệu".

    Equal squashed keys only propose a pair to the merge judge. They never merge.
    """
    return "".join(name_key(text).split())


def ordered_name_pair(first: str, second: str) -> tuple[str, str]:
    """Name keys of a merge decision, in the order the database requires.

    Python compares code points, which for UTF-8 is PostgreSQL's COLLATE "C".
    The database default (en_US.utf8) orders "đ" differently.
    """
    a, b = name_key(first), name_key(second)
    if a == b:
        raise ValueError("A merge decision needs two different names")
    return (a, b) if a < b else (b, a)


def order_edge(relation: str, source_id: int, target_id: int) -> tuple[int, int]:
    """Canonical node order for symmetric relations; directed ones are left alone."""
    if relation in SYMMETRIC_RELATIONS and source_id > target_id:
        return target_id, source_id
    return source_id, target_id


def sql_in(values: tuple[str, ...]) -> str:
    """Value list for a CHECK constraint."""
    return ", ".join(f"'{value}'" for value in values)
