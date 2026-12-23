"""Unit tests for hierarchical Markdown chunker (Phase 2)."""

from app.ingestion.chunker import chunk_document
from app.ingestion.parser import ParsedDocument, ParsedPage


def main() -> None:
    long_para = " ".join(
        [f"Deadlock happens when processes wait forever in cycle step {i}." for i in range(45)]
    )
    table_rows = "\n".join(
        [f"| P{i} | R{i} | Wait |" for i in range(1, 45)]
    )
    sample_md = f"""# Chapter 3: Deadlock

Short intro under chunk limit.

## 3.1 Conditions

{long_para}

### 3.1.1 Code Example

```python
def detect_cycle(graph):
    visited = set()
    return False
```

## 3.2 Resource Table

| Process | Resource | State |
| --- | --- | --- |
{table_rows}

<!-- DIAGRAM_OCR_START image="data/extracted_images/CS101/fig1.png" -->
[Mô tả sơ đồ từ ảnh fig1.png]:
Resource Allocation Graph shows cycle P1 -> R1 -> P2 -> R2 -> P1.
<!-- DIAGRAM_OCR_END -->
"""

    parsed = ParsedDocument(
        file_name="os_chapter3.md",
        file_type="md",
        pages=[ParsedPage(page_number=3, markdown=sample_md)],
    )

    drafts = chunk_document(
        parsed_doc=parsed,
        course_name="Operating Systems",
        chunk_size_tokens=180,
        chunk_overlap_tokens=30,
        enable_parent_child=True,
    )

    assert len(drafts) > 3, "Expected multiple chunks from hierarchical splitting"

    child_drafts = [d for d in drafts if not d.is_parent]
    code_chunks = [d for d in child_drafts if d.content_type == "code"]
    table_chunks = [d for d in child_drafts if d.content_type == "table"]
    ocr_chunks = [d for d in child_drafts if d.content_type == "diagram_ocr"]

    assert len(code_chunks) == 1 and "def detect_cycle" in code_chunks[0].raw_content
    assert code_chunks[0].section_path == "Chapter 3: Deadlock > 3.1 Conditions > 3.1.1 Code Example"

    assert len(table_chunks) >= 2, "Expected oversized table to split into multiple chunks"
    for tbl in table_chunks:
        assert tbl.raw_content.startswith("| Process | Resource | State |\n| --- | --- | --- |")

    assert len(ocr_chunks) == 1 and "Resource Allocation Graph" in ocr_chunks[0].raw_content

    for c in child_drafts:
        assert c.embedding_text is not None
        assert c.embedding_text.startswith("passage: [Môn: Operating Systems")
        assert c.token_count <= 512

    print(f"[OK] Generated {len(drafts)} drafts ({len(child_drafts)} child chunks).")
    print(f"[OK] Code chunks: {len(code_chunks)}, Table chunks: {len(table_chunks)}, OCR chunks: {len(ocr_chunks)}.")
    print("Chunker unit tests PASSED.")


if __name__ == "__main__":
    main()
