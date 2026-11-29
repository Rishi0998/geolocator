"""Script detection via Unicode histograms and multilingual language identification."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from geolocator.schemas import Context, Evidence, ImageBundle, SignalResult

logger = logging.getLogger("geolocator.signals.language")

CONFIG_PATH = Path("./configs/language_country.yaml")
_LINGUA_DETECTOR: Optional[Any] = None


def get_lingua_detector() -> Optional[Any]:
    """Lazy-load singleton Lingua language detector for Latin script identification."""
    global _LINGUA_DETECTOR
    if _LINGUA_DETECTOR is not None:
        return _LINGUA_DETECTOR

    try:
        from lingua import Language, LanguageDetectorBuilder

        languages = [
            Language.ENGLISH,
            Language.FRENCH,
            Language.GERMAN,
            Language.SPANISH,
            Language.ITALIAN,
            Language.PORTUGUESE,
            Language.RUSSIAN,
            Language.JAPANESE,
            Language.KOREAN,
            Language.CHINESE,
            Language.HINDI,
            Language.ARABIC,
        ]
        _LINGUA_DETECTOR = (
            LanguageDetectorBuilder.from_languages(*languages)
            .with_minimum_relative_distance(0.2)
            .build()
        )
        return _LINGUA_DETECTOR
    except Exception as e:
        logger.warning("Could not initialize Lingua language detector: %s", e)
        return None


def detect_unicode_scripts(text: str) -> Dict[str, float]:
    """Compute relative character distribution across known Unicode script blocks."""
    if not text:
        return {}

    # Strip whitespace, digits, punctuation
    clean_chars = [c for c in text if c.isalpha()]
    total = len(clean_chars)
    if total == 0:
        return {}

    counts = {
        "hiragana": 0,
        "katakana": 0,
        "kanji": 0,
        "hangul": 0,
        "cyrillic": 0,
        "devanagari": 0,
        "arabic": 0,
        "greek": 0,
        "hebrew": 0,
        "thai": 0,
        "latin": 0,
    }

    for c in clean_chars:
        code = ord(c)
        if 0x3040 <= code <= 0x309F:
            counts["hiragana"] += 1
        elif 0x30A0 <= code <= 0x30FF:
            counts["katakana"] += 1
        elif 0x4E00 <= code <= 0x9FFF:
            counts["kanji"] += 1
        elif (0xAC00 <= code <= 0xD7AF) or (0x1100 <= code <= 0x11FF):
            counts["hangul"] += 1
        elif 0x0400 <= code <= 0x04FF:
            counts["cyrillic"] += 1
        elif 0x0900 <= code <= 0x097F:
            counts["devanagari"] += 1
        elif 0x0600 <= code <= 0x06FF:
            counts["arabic"] += 1
        elif 0x0370 <= code <= 0x03FF:
            counts["greek"] += 1
        elif 0x0590 <= code <= 0x05FF:
            counts["hebrew"] += 1
        elif 0x0E00 <= code <= 0x0E7F:
            counts["thai"] += 1
        elif (0x0041 <= code <= 0x007A) or (0x00C0 <= code <= 0x024F):
            counts["latin"] += 1

    ratios = {k: v / total for k, v in counts.items() if v > 0}
    return ratios


def load_language_config() -> Dict[str, Any]:
    """Load script and language to country mapping from YAML config."""
    if not CONFIG_PATH.exists():
        return {}
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        logger.warning("Could not read %s: %s", CONFIG_PATH, e)
        return {}


async def run(
    image: ImageBundle,
    ctx: Context,
    ocr_tokens: Optional[List[Dict[str, Any]]] = None,
    candidate_cells: Optional[List[str]] = None,
) -> SignalResult:
    """Analyze script and language from extracted text tokens, mapping to candidate spatial priors."""
    t0 = time.perf_counter()

    if not ocr_tokens:
        return SignalResult(name="language", evidence=None, cell_log_probs=None)

    combined_text = " ".join([t.get("text", "") for t in ocr_tokens]).strip()
    if len(combined_text) < 2:
        return SignalResult(name="language", evidence=None, cell_log_probs=None)

    script_ratios = detect_unicode_scripts(combined_text)
    cfg = load_language_config()

    detected_script = None
    detected_language = None
    target_countries: List[str] = []

    # 1. Script-level detection (very high confidence for unique scripts)
    has_kana = (script_ratios.get("hiragana", 0.0) + script_ratios.get("katakana", 0.0)) > 0
    if script_ratios:
        top_script, top_ratio = max(script_ratios.items(), key=lambda kv: kv[1])
        if top_ratio >= 0.25:
            detected_script = top_script
            # Check config mapping
            script_meta = cfg.get("scripts", {}).get(top_script)
            if script_meta:
                target_countries = script_meta.get("countries", [])
            elif top_script in ["hiragana", "katakana"]:
                target_countries = ["JP"]
            elif top_script == "kanji":
                # Check for known Japanese toponyms or kana presence
                japanese_markers = [
                    "羽田",
                    "東京",
                    "大阪",
                    "京都",
                    "新宿",
                    "渋谷",
                    "空港",
                    "飛行場",
                ]
                if has_kana or any(m in combined_text for m in japanese_markers):
                    target_countries = ["JP"]
                else:
                    # Chinese-only sign (Han ideographs, zero kana, no Japanese markers) -> China & Taiwan, NOT Japan
                    target_countries = ["CN", "TW"]

    # 2. Lingua Latin / multilingual language detection
    detector = get_lingua_detector()
    if detector is not None and len(combined_text) >= 2:
        try:
            lang = detector.detect_language_of(combined_text)
            if lang is not None:
                iso_code = lang.iso_code_639_1.name.lower()
                detected_language = iso_code
                if iso_code == "zh" and not has_kana and "羽田" not in combined_text:
                    target_countries = ["CN", "TW"]
                elif iso_code == "ja":
                    target_countries = ["JP"]
                elif detected_script == "latin" or not target_countries:
                    lang_meta = cfg.get("languages", {}).get(iso_code)
                    if lang_meta:
                        primary = lang_meta.get("primary_country")
                        if primary and primary not in target_countries:
                            target_countries.append(primary)
        except Exception as e:
            logger.warning("Lingua detection failed: %s", e)

    inference_ms = (time.perf_counter() - t0) * 1000

    if not detected_script and not detected_language and not target_countries:
        return SignalResult(name="language", evidence=None, cell_log_probs=None)

    # Project country priors onto candidate cells and inject representative country H3 cells
    cell_log_probs: Dict[str, float] = {}
    # Approximate centroid boxes and coverage radii for common target countries
    country_centroids = {
        "JP": (36.2048, 138.2529, 900.0),
        "CN": (35.8617, 104.1954, 2200.0),
        "TW": (23.6978, 120.9605, 300.0),
        "US": (37.0902, -95.7129, 2500.0),
        "FR": (46.2276, 2.2137, 600.0),
        "DE": (51.1657, 10.4515, 500.0),
        "GB": (55.3781, -3.4360, 500.0),
        "IN": (20.5937, 78.9629, 1400.0),
        "KR": (35.9078, 127.7669, 400.0),
        "RU": (61.5240, 105.3188, 3000.0),
    }

    from geolocator.grid.cells import (
        cell_to_point,
        get_disk,
        haversine_distance,
        point_to_cell,
    )

    # Temperature and log-odds cap to prevent unbounded overconfidence
    LANGUAGE_TEMP = 1.2
    MAX_LOG_ODDS = 3.0
    MIN_LOG_ODDS = -5.0

    if target_countries:
        eval_cells = set(candidate_cells or [])
        for country in target_countries:
            if country in country_centroids:
                c_lat, c_lon, _ = country_centroids[country]
                c_cell = point_to_cell(c_lat, c_lon, resolution=4)
                eval_cells.update(get_disk(c_cell, ring=2))
            if country == "JP":
                # Ensure primary Japanese metropolitan regions are represented
                eval_cells.update(get_disk(point_to_cell(35.6895, 139.6917, 4), ring=1))
                eval_cells.update(get_disk(point_to_cell(34.6937, 135.5023, 4), ring=1))
            elif country == "CN":
                eval_cells.update(get_disk(point_to_cell(39.9042, 116.4074, 4), ring=1))  # Beijing
                eval_cells.update(get_disk(point_to_cell(31.2304, 121.4737, 4), ring=1))  # Shanghai
            elif country == "TW":
                eval_cells.update(get_disk(point_to_cell(25.0330, 121.5654, 4), ring=1))  # Taipei

        for c in eval_cells:
            clat, clon = cell_to_point(c)
            best_penalty = MIN_LOG_ODDS
            for country in target_countries:
                if country in country_centroids:
                    c_lat, c_lon, radius = country_centroids[country]
                    dist = float(haversine_distance(clat, clon, c_lat, c_lon))
                    if dist <= radius:
                        best_penalty = MAX_LOG_ODDS  # Capped positive log-odds
                        break
                    elif dist <= radius * 1.5:
                        best_penalty = max(best_penalty, 0.0)
            # Apply temperature scaling and cap
            scaled_penalty = min(MAX_LOG_ODDS, max(MIN_LOG_ODDS, best_penalty)) / LANGUAGE_TEMP
            cell_log_probs[c] = round(scaled_penalty, 4)

    evidence = Evidence(
        name="language",
        description=(
            f"Detected script '{detected_script or 'none'}' and language '{detected_language or 'none'}' "
            f"indicating probable origin in {target_countries}."
        ),
        weight=0.5,
        raw_output={
            "detected_script": detected_script,
            "detected_language": detected_language,
            "target_countries": target_countries,
            "script_ratios": {k: round(v, 3) for k, v in script_ratios.items()},
            "inference_ms": round(inference_ms, 2),
        },
    )

    return SignalResult(
        name="language",
        evidence=evidence,
        cell_log_probs=cell_log_probs if cell_log_probs else None,
    )
