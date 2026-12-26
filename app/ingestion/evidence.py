"""Locate a model's evidence quote in the source segments (pure logic, no LLM, no DB).

The returned span is always copied from the source, never from the model's quote.
"""

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Literal

# Shorter quotes ("of the", a lone term) match by chance and support no relation
MIN_QUOTE_WORDS = 2
MIN_QUOTE_CHARS = 7  # letters and digits, so "Đơn giản" still counts
FUZZY_MIN_RATIO = 0.9

# Formatting a model may drop or add while copying
_IGNORED = frozenset("|`◆◇•▪●■‣\u00ad\u200b\u200c\u200d\u2060\ufeff")
_BOLD_OR_BREAK_RE = re.compile(r"\*{2,}|<br\s*/?>", re.IGNORECASE)
_FOLDED = str.maketrans({c: "-" for c in "‐‑‒–—−"} | {"’": "'", "‘": "'", "“": '"', "”": '"'})
_DIGITS_RE = re.compile(r"\d+")


@dataclass(frozen=True, slots=True)
class Segment:
    """One chunk of an extraction window. A chunk never spans two pages."""

    tag: str
    page_number: int
    section_path: str | None
    text: str
    context_only: bool = False  # overlap from the previous window: never a source


@dataclass(frozen=True, slots=True)
class Anchor:
    tag: str
    page_number: int
    section_path: str | None
    span: str  # verbatim source text
    line: str  # full source line(s) around the span: a span can drop a leading "Không"
    match: Literal["exact", "fuzzy"]  # exact ignores only case, spacing and formatting


def _normalize(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Comparable form of `text`, with the source range of every character in it."""
    skipped = {i for m in _BOLD_OR_BREAK_RE.finditer(text) for i in range(*m.span())}
    chars: list[str] = []
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = start + 1
        # A base letter and its combining marks compose together (NFD input)
        while end < len(text) and unicodedata.combining(text[end]):
            end += 1
        if start not in skipped:
            cluster = unicodedata.normalize("NFC", text[start:end]).casefold()
            for char in cluster.translate(_FOLDED):
                if not char.isspace() and char not in _IGNORED:
                    chars.append(char)
                    ranges.append((start, end))
        start = end
    return "".join(chars), ranges


def _usable(quote: str) -> bool:
    words = [w for w in quote.split() if any(c.isalnum() for c in w)]
    return len(words) >= MIN_QUOTE_WORDS and sum(c.isalnum() for c in quote) >= MIN_QUOTE_CHARS


def _whole_words(text: str, start: int, end: int) -> tuple[int, int]:
    """The source range, widened so it never starts or ends inside a word."""

    def in_word(i: int) -> bool:
        return text[i].isalnum() or bool(unicodedata.combining(text[i]))

    while start > 0 and in_word(start) and in_word(start - 1):
        start -= 1
    while end < len(text) and in_word(end - 1) and in_word(end):
        end += 1
    return start, end


def _find_exact(needle: str, segment: Segment) -> tuple[int, int] | None:
    haystack, ranges = _normalize(segment.text)
    at = haystack.find(needle)
    if at < 0:
        return None
    return _whole_words(segment.text, ranges[at][0], ranges[at + len(needle) - 1][1])


def _find_fuzzy(needle: str, segment: Segment) -> tuple[int, int] | None:
    haystack, ranges = _normalize(segment.text)
    matcher = SequenceMatcher(None, haystack, needle, autojunk=False)
    longest = matcher.find_longest_match()
    if longest.size == 0:
        return None
    # Compare only around the longest common run
    slack = max(3, len(needle) // 10)
    low = max(0, longest.a - longest.b - slack)
    window = haystack[low : longest.a - longest.b + len(needle) + slack]
    local = SequenceMatcher(None, window, needle, autojunk=False)
    blocks = [b for b in local.get_matching_blocks() if b.size >= min(3, len(needle))]
    if not blocks:
        return None
    first, last = blocks[0].a, blocks[-1].a + blocks[-1].size
    if SequenceMatcher(None, window[first:last], needle, autojunk=False).ratio() < FUZZY_MIN_RATIO:
        return None
    start, end = _whole_words(segment.text, ranges[low + first][0], ranges[low + last - 1][1])
    # A different number is a different fact (another table row, another bound)
    found = _normalize(segment.text[start:end])[0]
    if Counter(_DIGITS_RE.findall(needle)) - Counter(_DIGITS_RE.findall(found)):
        return None
    return start, end


def anchor_evidence(
    quote: str, claimed_tag: str, segments: Sequence[Segment]
) -> Anchor | None:
    """Where `quote` comes from, or None when it is too short, absent or ambiguous.

    The claimed segment wins. Another segment is accepted only when it is the
    single one that contains the quote, so repeated lines are never guessed.
    """
    if not _usable(quote):
        return None
    needle = _normalize(quote)[0]
    sources = [s for s in segments if not s.context_only]
    claimed = [s for s in sources if s.tag == claimed_tag]
    others = [s for s in sources if s.tag != claimed_tag]

    def anchor(
        segment: Segment, at: tuple[int, int], match: Literal["exact", "fuzzy"]
    ) -> Anchor:
        text, (start, end) = segment.text, at
        line_end = text.find("\n", end)
        line = text[text.rfind("\n", 0, start) + 1 : len(text) if line_end < 0 else line_end]
        return Anchor(
            segment.tag, segment.page_number, segment.section_path, text[start:end], line, match
        )

    for match, find in (("exact", _find_exact), ("fuzzy", _find_fuzzy)):
        for segment in claimed:
            if (at := find(needle, segment)) is not None:
                return anchor(segment, at, match)
        found = [(s, at) for s in others if (at := find(needle, s)) is not None]
        if len(found) == 1:
            return anchor(*found[0], match)
        if found:
            return None  # ambiguous: a weaker match must not break the tie
    return None
