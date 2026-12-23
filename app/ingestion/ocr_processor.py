from functools import lru_cache
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from paddleocr import PaddleOCR

from app.core.config import get_settings
from app.ingestion.hash_store import ImageCacheStore
from app.ingestion.vision_processor import SavedImage
from app.llm.model import get_llm
from app.llm.prompts import OCR_DESCRIPTION_PROMPT, ocr_language_directive


@lru_cache
def _get_paddle_ocr(lang: str) -> PaddleOCR:
    """Lazy singleton for PaddleOCR 3.x (CPU-optimized, no extra doc unwarping)."""
    return PaddleOCR(
        lang=lang,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=True,
    )


def _extract_ocr_text(ocr_result: list[Any]) -> str:
    """Extract high-confidence lines from PaddleOCR 3.x predict() or 2.x ocr() output."""
    lines: list[str] = []
    if not ocr_result:
        return ""

    for page_block in ocr_result:
        if not page_block:
            continue

        # PaddleOCR 3.x OCRResult (dict-like with rec_texts & rec_scores)
        if isinstance(page_block, dict) or hasattr(page_block, "get"):
            data = page_block.get("res", page_block) if hasattr(page_block, "get") else page_block
            texts = data.get("rec_texts") or []
            scores = data.get("rec_scores") or []
            for idx, txt in enumerate(texts):
                clean = str(txt).strip()
                conf = float(scores[idx]) if idx < len(scores) else 1.0
                if clean and conf >= 0.5:
                    lines.append(clean)
            continue

        # Fallback for PaddleOCR 2.x list format
        if isinstance(page_block, (list, tuple)):
            for item in page_block:
                if not isinstance(item, (list, tuple)) or len(item) < 2:
                    continue
                text_conf = item[1]
                if isinstance(text_conf, (list, tuple)) and len(text_conf) >= 2:
                    text, conf = str(text_conf[0]).strip(), float(text_conf[1])
                    if text and conf >= 0.5:
                        lines.append(text)

    return "\n".join(lines).strip()


def process_images_with_ocr(
    images: list[SavedImage],
    cache_store: ImageCacheStore | None = None,
    describe_images: bool | None = None,
) -> dict[int, list[str]]:
    """Run cached PaddleOCR + opt-in Qwen2.5-7B description, grouped by page_number."""
    settings = get_settings()
    describe = settings.enable_ocr_llm_description if describe_images is None else describe_images
    store = cache_store or ImageCacheStore(settings.ocr_cache_dir)
    blocks_by_page: dict[int, list[str]] = {}

    for img in images:
        cached = store.get(img.image_hash)
        if cached is not None:
            description = str(cached.get("description", "")).strip()
            ocr_text = str(cached.get("ocr_text", "")).strip()
        else:
            ocr_engine = _get_paddle_ocr(settings.ocr_lang)
            raw_res = ocr_engine.predict(img.saved_path)
            ocr_text = _extract_ocr_text(raw_res)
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
