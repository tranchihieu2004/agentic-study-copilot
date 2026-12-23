"""One-time online download of the local OCR models (run from the repo root)."""

from pathlib import Path

import requests

from app.core.config import get_settings
from app.ingestion.ocr_processor import (
    DET_MODEL_NAME,
    VIETOCR_CONFIG_FILES,
    VIETOCR_WEIGHTS_FILE,
    det_model_dir,
)

BASE_URL = "https://vocr.vn/data/vietocr"


def main() -> None:
    target = Path(get_settings().vietocr_dir)
    target.mkdir(parents=True, exist_ok=True)
    urls = {name: f"{BASE_URL}/config/{name}" for name in VIETOCR_CONFIG_FILES}
    urls[VIETOCR_WEIGHTS_FILE] = f"{BASE_URL}/{VIETOCR_WEIGHTS_FILE}"

    for name, url in urls.items():
        path = target / name
        if path.is_file():
            print(f"exists      {path}")
            continue
        partial = path.with_name(name + ".part")
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    handle.write(chunk)
        partial.replace(path)
        print(f"downloaded  {path}")

    if not (det_model_dir() / "inference.yml").is_file():
        from paddleocr import TextDetection

        TextDetection(model_name=DET_MODEL_NAME, device="cpu", enable_mkldnn=False)
    print(f"detector    {det_model_dir()}")


if __name__ == "__main__":
    main()
