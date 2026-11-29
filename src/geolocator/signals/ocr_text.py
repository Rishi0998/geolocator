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

    # Check for CJK / non-Latin characters (Kanji, Kana, Cyrillic, etc.)
    has_non_latin = bool(
        re.search(
            r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u0400-\u04ff\u0900-\u097f]",
            clean,
        )
    )
    if has_non_latin:
        # Require higher confidence for CJK to prevent textured noise hallucinations
        return conf >= 0.80

    # Clean punctuation from edges
    clean_alpha = re.sub(r"^[^a-zA-Z0-9]+|[^a-zA-Z0-9]+$", "", clean)
    if len(clean_alpha) < 2:
        return False

    # Check for mixed alphanumeric junk like '84V', '1A'
    digits = sum(c.isdigit() for c in clean_alpha)
    alphas = sum(c.isalpha() for c in clean_alpha)

    # Reject short mixed tokens like '84V' with <= 4 chars and both digits and letters
    if len(clean_alpha) <= 4 and digits > 0 and alphas > 0:
        return False

    # Reject predominantly digits with random 1 letter (e.g. '982B')
    if digits >= 2 and alphas == 1 and len(clean_alpha) <= 5:
        return False

    # Accept pure alphabetic words or recognizable brand acronyms (e.g. 'NYSC', 'FNSC', 'TRAIN')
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


def verify_cjk_across_scales(
    img_arr: np.ndarray, bbox: List[List[int]], text: str, reader: Any
) -> bool:
    """Verify that a CJK token is stably recognized at a second scale/crop to reject textured noise hallucinations."""
    try:
        import cv2

        h, w = img_arr.shape[:2]
        pts = np.array(bbox)
        x1, y1 = max(0, int(np.min(pts[:, 0])) - 10), max(0, int(np.min(pts[:, 1])) - 10)
        x2, y2 = min(w, int(np.max(pts[:, 0])) + 10), min(h, int(np.max(pts[:, 1])) + 10)
        if x2 - x1 < 10 or y2 - y1 < 10:
            return False

        crop = img_arr[y1:y2, x1:x2]
        crop_2x = cv2.resize(
            crop, (crop.shape[1] * 2, crop.shape[0] * 2), interpolation=cv2.INTER_CUBIC
        )
        sub_results = reader.readtext(crop_2x, text_threshold=0.20)
        for _, sub_text, sub_conf in sub_results:
            sub_clean = str(sub_text).strip()
            if sub_conf >= 0.70 and (text in sub_clean or sub_clean in text):
                return True
        return False
    except Exception as e:
        logger.debug("CJK scale verification error: %s", e)
        return False


def extract_red_channel_tokens(img_arr: np.ndarray, reader: Any) -> List[Dict[str, Any]]:
    """Extract small storefront sign tokens via HSV red-channel color masking and CLAHE contrast enhancement."""
    tokens: List[Dict[str, Any]] = []
    try:
        import cv2

        hsv = cv2.cvtColor(img_arr, cv2.COLOR_RGB2HSV)
        mask1 = cv2.inRange(hsv, np.array([0, 50, 50]), np.array([15, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([165, 50, 50]), np.array([180, 255, 255]))
        red_mask = mask1 | mask2

        contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = img_arr.shape[:2]

        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw * ch >= 800:
                pad = 10
                crop = img_arr[
                    max(0, y - pad) : min(h, y + ch + pad), max(0, x - pad) : min(w, x + cw + pad)
                ]
                crop_3x = cv2.resize(
                    crop, (crop.shape[1] * 3, crop.shape[0] * 3), interpolation=cv2.INTER_CUBIC
                )
                gray = cv2.cvtColor(crop_3x, cv2.COLOR_RGB2GRAY)
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                enhanced = clahe.apply(gray)
                res = reader.readtext(enhanced, text_threshold=0.05, low_text=0.05)
                for item in res:
                    clean = str(item[1]).strip()
                    conf = float(item[2])
                    if is_plausible_token(clean, conf, min_conf=0.20):
                        bbox_box = [
                            [x, y],
                            [x + cw, y],
                            [x + cw, y + ch],
                            [x, y + ch],
                        ]
                        tokens.append(
                            {"text": clean, "confidence": round(conf, 3), "bbox": bbox_box}
                        )
    except Exception as e:
        logger.debug("Red channel token extraction error: %s", e)
    return tokens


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
        raw_results = reader.readtext(img_arr, detail=1, paragraph=False)

        for bbox, text, prob in raw_results:
            clean_text = str(text).strip()
            conf_val = float(prob)
            if is_plausible_token(clean_text, conf_val, min_conf=min_confidence):
                is_cjk = bool(
                    re.search(
                        r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]",
                        clean_text,
                    )
                )
                # For CJK characters: require 2-scale verification or high confidence (>= 0.85)
                if is_cjk and conf_val < 0.85:
                    if not verify_cjk_across_scales(img_arr, bbox, clean_text, reader):
                        continue  # Drop hallucinated texture noise

                bbox_serializable = [[int(pt[0]), int(pt[1])] for pt in bbox]
                extracted_tokens.append(
                    {
                        "text": clean_text,
                        "confidence": round(conf_val, 3),
                        "bbox": bbox_serializable,
                    }
                )

        # Red-channel storefront sign scan for partial brand text
        red_tokens = extract_red_channel_tokens(img_arr, reader)
        for rt in red_tokens:
            if not any(et["text"].lower() == rt["text"].lower() for et in extracted_tokens):
                extracted_tokens.append(rt)

        # Save actual crop images for every accepted token
        if extracted_tokens:
            from pathlib import Path
            crop_dir = Path("data/holdout/debug/token_crops")
            crop_dir.mkdir(parents=True, exist_ok=True)
            h, w = img_arr.shape[:2]
            for idx, token in enumerate(extracted_tokens):
                bbox = token.get("bbox", [])
                if len(bbox) >= 4:
                    pts = np.array(bbox)
                    x1, y1 = max(0, int(np.min(pts[:, 0])) - 4), max(0, int(np.min(pts[:, 1])) - 4)
                    x2, y2 = min(w, int(np.max(pts[:, 0])) + 4), min(h, int(np.max(pts[:, 1])) + 4)
                    if x2 > x1 and y2 > y1:
                        crop_img = img_arr[y1:y2, x1:x2]
                        safe_text = re.sub(
                            r"[^a-zA-Z0-9_\u4e00-\u9fff\u3040-\u30ff]", "_", str(token["text"])
                        )[:20]
                        crop_filename = f"token_{idx:02d}_{safe_text}.png"
                        crop_filepath = crop_dir / crop_filename
                        Image.fromarray(crop_img).save(crop_filepath)
                        token["crop_path"] = str(crop_filepath)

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
