"""Local Tesseract OCR wrapper with word-confidence scoring."""

from __future__ import annotations

import io
from dataclasses import dataclass

import pytesseract
from PIL import Image, ImageOps

from Core.config import Settings, get_settings
from Core.logging import get_logger
from Core.memory import resolve_tesseract_cmd

logger = get_logger(__name__)


@dataclass(slots=True)
class OCRResult:
    text: str
    confidence: float
    word_count: int
    method: str = "tesseract_ocr"


class TesseractOCRService:
    """Performs local OCR on rendered PDF pages or cropped figure/image regions."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        resolved = resolve_tesseract_cmd(self.settings.tesseract_cmd)
        pytesseract.pytesseract.tesseract_cmd = resolved or self.settings.tesseract_cmd

    def recognize_image_bytes(self, image_bytes: bytes) -> OCRResult:
        """Run Tesseract OCR on PNG/JPEG bytes and compute mean word confidence [0, 1]."""
        with Image.open(io.BytesIO(image_bytes)) as img:
            gray = ImageOps.grayscale(img)
            gray = ImageOps.autocontrast(gray, cutoff=1)
            # Upscale small/medium crops cleanly to improve Tesseract accuracy on chart/table ticks
            max_dim = max(gray.width, gray.height)
            if max_dim < 1800:
                scale = 2 if max_dim >= 700 else 3
                new_w = min(2800, gray.width * scale)
                new_h = min(2800, gray.height * scale)
                gray = gray.resize((new_w, new_h), Image.Resampling.BICUBIC)

            data = pytesseract.image_to_data(
                gray,
                lang=self.settings.ocr_language,
                output_type=pytesseract.Output.DICT,
            )

        words: list[str] = []
        confidences: list[float] = []
        n = len(data.get("text", []))
        lines: dict[tuple[int, int, int], list[str]] = {}

        for i in range(n):
            raw_word = str(data["text"][i] or "").strip()
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError):
                conf = -1.0
            if not raw_word:
                continue
            words.append(raw_word)
            if conf >= 0.0:
                confidences.append(min(1.0, max(0.0, conf / 100.0)))
            block_num = int(data.get("block_num", [0] * n)[i] or 0)
            par_num = int(data.get("par_num", [0] * n)[i] or 0)
            line_num = int(data.get("line_num", [0] * n)[i] or 0)
            lines.setdefault((block_num, par_num, line_num), []).append(raw_word)

        ordered_lines = [
            " ".join(lines[key]) for key in sorted(lines.keys()) if lines[key]
        ]
        full_text = "\n".join(ordered_lines).strip()
        mean_conf = round(sum(confidences) / len(confidences), 4) if confidences else 0.0

        return OCRResult(
            text=full_text,
            confidence=mean_conf,
            word_count=len(words),
            method="tesseract_ocr",
        )
