#!/usr/bin/env python3
"""OCR Debugging script: generates annotated images and analyzes token plausibility."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import easyocr
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

# Add repo root to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

HOLDOUT_DIR = Path("./data/holdout")
DEBUG_DIR = HOLDOUT_DIR / "debug"
DEBUG_DIR.mkdir(parents=True, exist_ok=True)


def is_plausible_token(text: str, conf: float, min_conf: float = 0.35) -> bool:
    """Filter out noise, low confidence tokens, and mixed alphanumeric junk like '84V'."""
    clean = text.strip()
    if len(clean) < 2 or conf < min_conf:
        return False

    # Keep all tokens with CJK / non-Latin characters (Kanji, Kana, Cyrillic, etc.)
    has_cjk = bool(
        re.search(
            r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u0400-\u04ff\u0900-\u097f]",
            clean,
        )
    )
    if has_cjk:
        return True

    # Check for mixed alphanumeric junk like '84V', '1A', 'N86B4V'
    digits = sum(c.isdigit() for c in clean)
    alphas = sum(c.isalpha() for c in clean)

    # If it's a short token with both digits and letters (e.g. '84V') and <= 4 chars, reject as tail/serial junk
    if len(clean) <= 4 and digits > 0 and alphas > 0:
        return False

    # If predominantly digits with random 1 letter (e.g. '982B')
    if digits >= 2 and alphas == 1 and len(clean) <= 5:
        return False

    # Accept pure alphabetic words or recognizable patterns
    return alphas >= 2


def run_ocr_on_image(
    reader: easyocr.Reader, img_path: Path, try_enhancement: bool = True
) -> Tuple[Image.Image, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run OCR, return base image, all raw detections, and filtered plausible detections."""
    base_img = Image.open(img_path).convert("RGB")
    w, h = base_img.size

    raw_detections = []

    # Pass 1: Full image
    results = reader.readtext(np.array(base_img), detail=1)
    for bbox, text, conf in results:
        raw_detections.append(
            {
                "bbox": [[int(pt[0]), int(pt[1])] for pt in bbox],
                "text": text.strip(),
                "conf": float(conf),
                "source_pass": "full",
            }
        )

    # Pass 2: Enhanced storefront / lower crop (if try_enhancement is True)
    if try_enhancement:
        # Lower-third storefront crop for streetview / urban images
        crop_box = (0, int(h * 0.65), w, int(h * 0.88))
        crop_img = base_img.crop(crop_box)
        enh = ImageEnhance.Contrast(crop_img).enhance(2.0)
        enh_up = enh.resize((enh.width * 2, enh.height * 2), Image.Resampling.LANCZOS)
        crop_results = reader.readtext(np.array(enh_up), detail=1, low_text=0.25)
        for bbox, text, conf in crop_results:
            # Map coordinates back to full image scale
            orig_bbox = [
                [int(pt[0] / 2.0) + crop_box[0], int(pt[1] / 2.0) + crop_box[1]] for pt in bbox
            ]
            raw_detections.append(
                {
                    "bbox": orig_bbox,
                    "text": text.strip(),
                    "conf": float(conf),
                    "source_pass": "storefront_enhanced",
                }
            )

    # Plausibility filtering
    filtered = []
    for d in raw_detections:
        if is_plausible_token(d["text"], d["conf"]):
            filtered.append(d)

    return base_img, raw_detections, filtered


def annotate_image(img: Image.Image, detections: List[Dict[str, Any]], output_path: Path):
    """Draw bounding boxes and confidence annotations on image."""
    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)

    for d in detections:
        bbox = d["bbox"]
        pts = [(pt[0], pt[1]) for pt in bbox]
        # Polygon outline
        draw.polygon(pts, outline=(0, 255, 0), width=3)

        # Label box
        text_label = f"{d['text']} ({d['conf']:.2f})"
        x_min = min(pt[0] for pt in pts)
        y_min = min(pt[1] for pt in pts)
        draw.rectangle(
            [x_min, max(0, y_min - 18), x_min + len(text_label) * 8, y_min], fill=(0, 0, 0)
        )
        draw.text((x_min + 2, max(0, y_min - 16)), text_label, fill=(255, 255, 255))

    annotated.save(output_path, quality=95)
    print(f"Saved annotated image: {output_path}")


def main():
    print("=" * 70)
    print(" OCR DEBUGGING & TOKEN PLAUSIBILITY ANALYSIS")
    print("=" * 70)

    reader = easyocr.Reader(["en", "ja"], gpu=False)

    for fname in ["tokyo_plane.jpeg", "nysc_manhattan.jpeg"]:
        img_path = HOLDOUT_DIR / fname
        out_path = DEBUG_DIR / f"{Path(fname).stem}_annotated.jpeg"

        print(f"\nAnalyzing {fname}...")
        img, raw, filtered = run_ocr_on_image(reader, img_path)

        print(f"  Total raw detections: {len(raw)}")
        for r in raw:
            status = "ACCEPTED" if is_plausible_token(r["text"], r["conf"]) else "FILTERED_OUT"
            print(
                f"    - [{status}] Text: '{r['text']}' | Conf: {r['conf']:.3f} | Box: {r['bbox']} | Pass: {r['source_pass']}"
            )

        print(f"  Plausible filtered tokens: {[f['text'] for f in filtered]}")
        annotate_image(img, raw, out_path)


if __name__ == "__main__":
    main()
