"""Multilingual OCR text extraction signal using EasyOCR with small-text upscaling."""

from __future__ import annotations

import io
import logging
import re
import time
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from geolocator.schemas import Context, Evidence, ImageBundle, SignalResult

logger = logging.getLogger("geolocator.signals.ocr_text")


def is_plausible_token(text: str, conf: float, min_conf: float = 0.35) -> bool:
    """Filter out noise, low confidence tokens, and mixed alphanumeric junk like '84V'."""
    clean = text.strip()
    if len(clean) < 2 or conf < min_conf:
        return False

    # Keep all tokens with CJK / non-Latin characters (Kanji, Kana, Cyrillic, etc.)
    has_non_latin = bool(
        re.search(
            r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u0400-\u04ff\u0900-\u097f]",
            clean,
        )
    )
    if has_non_latin:
        return True

    # Check for mixed alphanumeric junk like '84V', '1A', 'N86B4V'
    digits = sum(c.isdigit() for c in clean)
    alphas = sum(c.isalpha() for c in clean)

    # Reject short mixed tokens like '84V' with <= 4 chars and both digits and letters
    if len(clean) <= 4 and digits > 0 and alphas > 0:
        return False

    # Reject predominantly digits with random 1 letter (e.g. '982B')
    if digits >= 2 and alphas == 1 and len(clean) <= 5:
        return False

    # Accept pure alphabetic words or recognizable patterns
    return alphas >= 2


_EASYOCR_READER: Optional[Any] = None
_EASYOCR_LANGUAGES: List[str] = ["en"]


def get_easyocr_reader(languages: Optional[List[str]] = None) -> Optional[Any]:
    """Lazy load singleton EasyOCR Reader."""
    global _EASYOCR_READER, _EASYOCR_LANGUAGES
    target_langs = languages or ["en", "ja"]

    if _EASYOCR_READER is not None and set(target_langs).issubset(set(_EASYOCR_LANGUAGES)):
        return _EASYOCR_READER

    try:
        import easyocr

        logger.info("Initializing EasyOCR reader for languages: %s", target_langs)
        _EASYOCR_READER = easyocr.Reader(target_langs, gpu=False, verbose=False)
        _EASYOCR_LANGUAGES = target_langs
        return _EASYOCR_READER
    except Exception as e:
        logger.warning("Could not initialize EasyOCR reader: %s", e)
        return None


def preprocess_image_for_ocr(
    image_bytes: bytes, max_dimension: int = 1600, upscale_factor: float = 1.5
) -> np.ndarray:
    """Prepare image array for OCR, upscaling small images to improve character resolution."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size

        # If image or text area is small, upscale to assist detector
        if max(w, h) < 1000:
            new_w, new_h = int(w * upscale_factor), int(h * upscale_factor)
            rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
        elif max(w, h) > max_dimension:
            scale = max_dimension / max(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            rgb = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)

        return np.array(rgb)


async def run(
    image: ImageBundle,
    ctx: Context,
    min_confidence: float = 0.30,
    languages: Optional[List[str]] = None,
) -> SignalResult:
    """Extract recognized text tokens, bounding boxes, and confidence scores from image."""
    t_load_start = time.perf_counter()
    reader = get_easyocr_reader(languages)
    model_load_ms = (time.perf_counter() - t_load_start) * 1000

    if reader is None:
        return SignalResult(name="ocr_text", evidence=None, cell_log_probs=None)

    t_infer_start = time.perf_counter()
    extracted_tokens: List[Dict[str, Any]] = []

    try:
        img_arr = preprocess_image_for_ocr(image.data)
        # EasyOCR readtext returns [(bbox, text, prob), ...]
        raw_results = reader.readtext(img_arr, detail=1, paragraph=False)

        for bbox, text, prob in raw_results:
            clean_text = str(text).strip()
            if is_plausible_token(clean_text, float(prob), min_conf=min_confidence):
                # Convert bbox points to serializable format
                bbox_serializable = [[int(pt[0]), int(pt[1])] for pt in bbox]
                extracted_tokens.append(
                    {
                        "text": clean_text,
                        "confidence": round(float(prob), 3),
                        "bbox": bbox_serializable,
                    }
                )
    except Exception as e:
        logger.warning("OCR inference encountered an error: %s", e)
        extracted_tokens = []

    inference_ms = (time.perf_counter() - t_infer_start) * 1000

    # Rule: If no text fired above threshold, evidence must be None
    if not extracted_tokens:
        return SignalResult(name="ocr_text", evidence=None, cell_log_probs=None)

    text_summary = ", ".join([f"'{t['text']}'" for t in extracted_tokens[:6]])
    evidence = Evidence(
        name="ocr_text",
        description=f"OCR extracted {len(extracted_tokens)} text tokens: {text_summary}",
        weight=0.6,
        raw_output={
            "tokens": extracted_tokens,
            "token_count": len(extracted_tokens),
            "model_load_ms": round(model_load_ms, 2),
            "inference_ms": round(inference_ms, 2),
        },
    )

    return SignalResult(
        name="ocr_text",
        evidence=evidence,
        cell_log_probs=None,
    )
