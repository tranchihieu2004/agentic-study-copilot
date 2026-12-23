"""End-to-end verification of Hybrid Local Ingestion + Incremental Skip."""

from pathlib import Path

from app.core.config import get_settings
from app.ingestion.pipeline import ingest_file


def main() -> None:
    settings = get_settings()
    sample_dir = Path(settings.data_raw_dir) / "CS101"
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_file = sample_dir / "sample_algorithms.md"

    sample_file.write_text(
        """<!-- PAGE 1 -->
# Binary Search

Binary search finds the position of a target value within a sorted array in O(log n) time.

```python
def binary_search(arr: list[int], target: int) -> int:
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
```

<!-- PAGE 2 -->
# Dijkstra's Algorithm

Dijkstra's algorithm finds the shortest paths from a source vertex to all vertices in a graph with non-negative edge weights.

| Algorithm | Time Complexity | Negative Weights |
| --- | --- | --- |
| Dijkstra | O((V + E) log V) | No |
| Bellman-Ford | O(V * E) | Yes |
""",
        encoding="utf-8",
    )

    print("[1/2] Running first ingestion (expected: completed)...")
    res1 = ingest_file(
        file_path=sample_file,
        course_code="CS101",
        course_name="Algorithms & Data Structures",
        force=True,  # keeps the script rerunnable once the sample is already ingested
    )
    print(f"      Result 1: status={res1.status}, doc_id={res1.document_id}, chunks={res1.chunks_count}")
    assert res1.status == "completed" and res1.chunks_count > 0

    print("[2/2] Running second ingestion on unchanged file (expected: skipped)...")
    res2 = ingest_file(
        file_path=sample_file,
        course_code="CS101",
        course_name="Algorithms & Data Structures",
    )
    print(f"      Result 2: status={res2.status}, reason={res2.reason}")
    assert res2.status == "skipped"

    print("Phase 2 Ingestion & Incremental Skip PASSED.")


if __name__ == "__main__":
    main()
