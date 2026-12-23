import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from app.ingestion.hash_store import compute_bytes_sha256
from app.ingestion.parser import RawExtractedImage


@dataclass(slots=True)
class SavedImage:
    page_number: int
    image_hash: str
    saved_path: str
    width: int
    height: int


def is_informative_image(
    image_bytes: bytes,
    min_width: int = 120,
    min_height: int = 120,
    min_area: int = 20_000,
    max_aspect_ratio: float = 10.0,
    min_std_dev: float = 5.0,
) -> tuple[bool, int, int]:
    """Filter out small icons, decorative lines, and blank/monochrome images."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            if width < min_width or height < min_height or (width * height) < min_area:
                return False, width, height

            ratio = width / max(height, 1)
            if ratio > max_aspect_ratio or ratio < (1.0 / max_aspect_ratio):
                return False, width, height

            gray = img.convert("L")
            arr = np.asarray(gray, dtype=np.float32)
            if float(arr.std()) < min_std_dev:
                return False, width, height
            return True, width, height
    except Exception:
        return False, 0, 0


def filter_and_save_images(
    raw_images: list[RawExtractedImage],
    output_dir: str | Path,
    course_code: str,
    file_hash: str,
) -> list[SavedImage]:
    """Filter non-informative or duplicate images and persist originals to disk."""
    target_dir = Path(output_dir) / course_code / file_hash[:12]
    target_dir.mkdir(parents=True, exist_ok=True)

    saved: list[SavedImage] = []
    seen_hashes: set[str] = set()

    for raw in raw_images:
        img_hash = compute_bytes_sha256(raw.image_bytes)
        if img_hash in seen_hashes:
            continue

        keep, width, height = is_informative_image(raw.image_bytes)
        if not keep:
            continue

        seen_hashes.add(img_hash)
        out_path = target_dir / f"p{raw.page_number}_{img_hash[:10]}.png"
        if not out_path.exists():
            try:
                with Image.open(io.BytesIO(raw.image_bytes)) as img:
                    img.convert("RGB").save(out_path, format="PNG")
            except Exception:
                continue

        saved.append(
            SavedImage(
                page_number=raw.page_number,
                image_hash=img_hash,
                saved_path=str(out_path).replace("\\", "/"),
                width=width,
                height=height,
            )
        )

    return saved
