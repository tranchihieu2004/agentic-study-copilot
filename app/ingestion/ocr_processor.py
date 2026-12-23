from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from langchain_core.output_parsers import StrOutputParser
from PIL import Image

from app.core.config import get_settings
from app.ingestion.hash_store import ImageCacheStore
from app.ingestion.vision_processor import SavedImage
from app.llm.model import get_llm
from app.llm.prompts import OCR_DESCRIPTION_PROMPT, ocr_language_directive


# Stored in each cache entry: text cached by another recognizer is OCR'd again
OCR_ENGINE = "ppocr_det+vietocr_vgg_seq2seq"
VIETOCR_CONFIG_FILES = ("base.yml", "vgg-seq2seq.yml")
VIETOCR_WEIGHTS_FILE = "vgg_seq2seq.pth"
DET_MODEL_NAME = "PP-OCRv6_medium_det"
DOWNLOAD_COMMAND = "python -m scripts.download_ocr_models"
MIN_CONFIDENCE = 0.5


def det_model_dir() -> Path:
    return Path.home() / ".paddlex" / "official_models" / DET_MODEL_NAME


def _require_files(paths: list[Path]) -> None:
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing local OCR model files: {', '.join(missing)}. "
            f"Run once while online: {DOWNLOAD_COMMAND}"
        )


@lru_cache
def _get_detector() -> Any:
    """Lazy singleton for PaddleOCR text detection only (CPU, oneDNN off)."""
    model_dir = det_model_dir()
    _require_files([model_dir / "inference.yml"])

    import torch  # noqa: F401  (must load before paddle to avoid Windows DLL clashes)
    from paddleocr import TextDetection

    return TextDetection(
        model_name=DET_MODEL_NAME,
        model_dir=str(model_dir),
        device="cpu",
        enable_mkldnn=False,
    )


@lru_cache
def _get_recognizer() -> Any:
    """Lazy singleton for VietOCR vgg_seq2seq, loaded strictly from local files."""
    model_dir = Path(get_settings().vietocr_dir)
    configs = [model_dir / name for name in VIETOCR_CONFIG_FILES]
    weights = model_dir / VIETOCR_WEIGHTS_FILE
    _require_files([*configs, weights])

    from vietocr.tool.predictor import Predictor

    config: dict[str, Any] = {}
    for path in configs:
        config.update(yaml.safe_load(path.read_text(encoding="utf-8")))
    config["device"] = "cpu"
    config["weights"] = str(weights)
    config["cnn"]["pretrained"] = False  # otherwise torchvision downloads ImageNet weights
    config["predictor"]["beamsearch"] = False
    return Predictor(config)


def _load_rgb(path: str) -> Image.Image:
    """Load as RGB, putting transparent diagrams on white instead of black."""
    with Image.open(path) as img:
        rgba = img.convert("RGBA")
    background = Image.new("RGBA", rgba.size, "white")
    return Image.alpha_composite(background, rgba).convert("RGB")


def _clamped_box(polygon: Any, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Padded axis-aligned box around a detection polygon, clamped to the image."""
    points = np.asarray(polygon, dtype=float)
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    pad = max(2, round((y1 - y0) * 0.08))
    left, top = max(0, int(x0) - pad), max(0, int(y0) - pad)
    right, bottom = min(width, int(np.ceil(x1)) + pad), min(height, int(np.ceil(y1)) + pad)
    if right - left < 2 or bottom - top < 2:
        return None
    return left, top, right, bottom


def _sort_reading_order(
    boxes: list[tuple[int, int, int, int]],
) -> list[list[tuple[int, int, int, int]]]:
    """Group boxes into rows (top-to-bottom), each row sorted left-to-right."""
    rows: list[list[tuple[int, int, int, int]]] = []
    for box in sorted(boxes, key=lambda b: b[1] + b[3]):
        center = (box[1] + box[3]) / 2
        if rows:
            anchor = rows[-1][0]
            # Same row if the centers differ by less than half the smaller height
            limit = min(box[3] - box[1], anchor[3] - anchor[1]) / 2
            if abs(center - (anchor[1] + anchor[3]) / 2) < limit:
                rows[-1].append(box)
                continue
        rows.append([box])
    return [sorted(row) for row in rows]


def _run_ocr(image_path: str) -> str:
    """Detect text boxes with PaddleOCR, then recognize each crop with VietOCR."""
    image = _load_rgb(image_path)
    bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
    boxes = [
        box
        for result in _get_detector().predict(bgr)
        for polygon in result["dt_polys"]
        if (box := _clamped_box(polygon, image.width, image.height))
    ]
    if not boxes:
        return ""

    recognizer = _get_recognizer()
    lines: list[str] = []
    for row in _sort_reading_order(boxes):
        words: list[str] = []
        for box in row:
            text, confidence = recognizer.predict(image.crop(box), return_prob=True)
            if text.strip() and confidence >= MIN_CONFIDENCE:
                words.append(text.strip())
        if words:
            lines.append(" ".join(words))
    return "\n".join(lines)


def process_images_with_ocr(
    images: list[SavedImage],
    cache_store: ImageCacheStore | None = None,
    describe_images: bool | None = None,
) -> dict[int, list[str]]:
    """Run cached PaddleOCR detection + VietOCR recognition + opt-in Qwen2.5-7B description, grouped by page_number."""
    settings = get_settings()
    describe = settings.enable_ocr_llm_description if describe_images is None else describe_images
    store = cache_store or ImageCacheStore(settings.ocr_cache_dir)
    blocks_by_page: dict[int, list[str]] = {}

    for img in images:
        cached = store.get(img.image_hash)
        if cached is not None and cached.get("ocr_engine") != OCR_ENGINE:
            cached = None
        if cached is not None:
            description = str(cached.get("description", "")).strip()
            ocr_text = str(cached.get("ocr_text", "")).strip()
        else:
            ocr_text = _run_ocr(img.saved_path)
            description = ""

        # Also fills in descriptions for images cached by an earlier OCR-only run
        needs_description = describe and not description and len(ocr_text) >= 15
        if needs_description:
            chain = OCR_DESCRIPTION_PROMPT | get_llm(temperature=0.1) | StrOutputParser()
            description = chain.invoke(
                {
                    "ocr_text": ocr_text[:2000],
                    "language_directive": ocr_language_directive(ocr_text),
                }
            ).strip()

        if cached is None or needs_description:
            store.set(
                img.image_hash,
                {
                    "image_path": img.saved_path,
                    "width": img.width,
                    "height": img.height,
                    "ocr_text": ocr_text,
                    "description": description,
                    "ocr_engine": OCR_ENGINE,
                },
            )

        body = description or ocr_text
        if not body:
            continue

        block = (
            f'<!-- DIAGRAM_OCR_START image="{img.saved_path}" -->\n'
            f"[Mô tả sơ đồ từ ảnh {img.saved_path}]:\n{body}\n"
            f"<!-- DIAGRAM_OCR_END -->"
        )
        blocks_by_page.setdefault(img.page_number, []).append(block)

    return blocks_by_page
