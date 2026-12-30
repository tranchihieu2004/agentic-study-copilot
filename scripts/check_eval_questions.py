"""Check the A/B questions against the course PDFs: gold quotes and absent terms.

    python -I scripts/check_eval_questions.py --pdf-dir DIR

Self-contained (no `app` import) so it can run isolated on downloaded files.
"""

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

import pymupdf


def squash(text: str) -> str:
    """Lowercase without whitespace: slide exports glue words together."""
    return "".join(unicodedata.normalize("NFC", text).casefold().split())


def present(term: str, pages: list[str]) -> bool:
    # An all-caps acronym is matched with its case, or "GAN" would hit ordinary words
    if term.isupper():
        return any(term in page for page in pages)
    return any(squash(term) in squash(page) for page in pages)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--questions", type=Path, default=Path("data/eval/ab_questions.jsonl"))
    args = parser.parse_args()

    documents = {p.name: [page.get_text() for page in pymupdf.open(p)]
                 for p in sorted(args.pdf_dir.glob("*.pdf"))}
    every_page = [text for pages in documents.values() for text in pages]
    rows = [json.loads(ln) for ln in args.questions.read_text(encoding="utf-8").splitlines() if ln]

    problems, quotes, terms, scanned = [], 0, 0, 0
    for row in rows:
        if row["status"] != "verified":
            continue
        if row["expected"] == "answer" and not row["gold"]:
            problems.append(f"{row['id']}: no gold page")
        for gold in row["gold"]:
            if gold.get("ocr"):  # a scanned page has no text layer to compare with
                scanned += 1
                continue
            quotes += 1
            pages = documents.get(gold["file"], [])
            if not 0 < gold["page"] <= len(pages):
                problems.append(f"{row['id']}: no page {gold['page']} in {gold['file']}")
            elif squash(gold["quote"]) not in squash(pages[gold["page"] - 1]):
                problems.append(f"{row['id']}: quote not on p{gold['page']}: {gold['quote']!r}")
        for term in row["absent"]:
            terms += 1
            if present(term, every_page):
                problems.append(f"{row['id']}: supposedly absent term found: {term!r}")

    print(f"{len(rows)} questions; status: {dict(Counter(r['status'] for r in rows))}")
    print(f"per course: {dict(Counter(r['course'] for r in rows))}")
    print(f"verified by category: "
          f"{dict(Counter(r['category'] for r in rows if r['status'] == 'verified'))}")
    print(f"checked {quotes} gold quotes and {terms} absent terms against "
          f"{len(documents)} PDFs ({len(every_page)} pages)")
    if scanned:
        print(f"not checked: {scanned} gold quote(s) marked \"ocr\"")
    for problem in problems:
        print("  FAIL", problem)
    if problems:
        raise SystemExit(f"{len(problems)} problem(s)")
    print("All verified questions match the PDFs.")


if __name__ == "__main__":
    main()
