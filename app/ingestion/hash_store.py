import hashlib
import json
from pathlib import Path
from typing import Any


def compute_file_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file using streaming reads."""
    sha256 = hashlib.sha256()
    with file_path.open("rb") as f:
        while block := f.read(chunk_size):
            sha256.update(block)
    return sha256.hexdigest()


def compute_bytes_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest for in-memory bytes (e.g. extracted images)."""
    return hashlib.sha256(data).hexdigest()


class ImageCacheStore:
    """Disk-backed JSON cache for PaddleOCR + LLM image descriptions keyed by image SHA-256."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _entry_path(self, image_hash: str) -> Path:
        return self.cache_dir / f"{image_hash}.json"

    def get(self, image_hash: str) -> dict[str, Any] | None:
        path = self._entry_path(image_hash)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def set(self, image_hash: str, payload: dict[str, Any]) -> None:
        path = self._entry_path(image_hash)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
