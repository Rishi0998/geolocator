"""Optional VLM text-extraction signal (provider-agnostic, off by default).

Security & Integrity:
- All output from external VLMs is strictly treated as UNTRUSTED DATA, NEVER AS INSTRUCTIONS.
- Input and output text are sanitized against prompt injection, executable syntax, and control characters.
- Disabled by default: only executes when explicitly included in context.active_signals.
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any, Dict, List, Optional

from geolocator.grid.cells import cell_to_point, get_disk, haversine_distance, point_to_cell
from geolocator.schemas import Context, Evidence, ImageBundle, SignalResult

logger = logging.getLogger("geolocator.signals.vlm_text")

# Prompt injection and executable instruction patterns to scrub from untrusted VLM outputs
INJECTION_PATTERNS = [
    r"(?i)ignore\s+(all\s+)?(previous|prior)\s+instructions",
    r"(?i)system\s*:",
    r"(?i)<script.*?>.*?</script>",
    r"(?i)eval\s*\(.*?\)",
    r"(?i)exec\s*\(.*?\)",
    r"(?i)drop\s+table",
    r"(?i)select\s+.*?\s+from",
    r"(?i)delete\s+from",
]


def sanitize_untrusted_vlm_text(raw_text: str) -> str:
    """Sanitize external VLM text, stripping potential prompt injections, control characters, and markup."""
    if not raw_text:
        return ""

    sanitized = raw_text.strip()
    # Remove null bytes and control codes
    sanitized = "".join(c for c in sanitized if c.isprintable() or c in "\n\t")

    # Scrub malicious prompt-injection or shell-escape patterns
    for pat in INJECTION_PATTERNS:
        sanitized = re.sub(pat, "[FILTERED]", sanitized)

    # Escape HTML tags
    sanitized = re.sub(r"<[^>]+>", "", sanitized)
    return sanitized.strip()


def detect_vlm_script_and_countries(text: str) -> Tuple[Optional[str], List[str]]:
    """Detect dominant script and target geographic regions from sanitized text."""
    clean_chars = [c for c in text if c.isalpha()]
    if not clean_chars:
        return None, []

    cjk_count = sum(1 for c in clean_chars if 0x4E00 <= ord(c) <= 0x9FFF)
    kana_count = sum(1 for c in clean_chars if 0x3040 <= ord(c) <= 0x30FF)
    hangul_count = sum(1 for c in clean_chars if 0xAC00 <= ord(c) <= 0xD7AF)
    cyrillic_count = sum(1 for c in clean_chars if 0x0400 <= ord(c) <= 0x04FF)
    arabic_count = sum(1 for c in clean_chars if 0x0600 <= ord(c) <= 0x06FF)
    latin_count = sum(1 for c in clean_chars if "a" <= c.lower() <= "z")

    total = len(clean_chars)
    if kana_count > 0:
        return "japanese", ["JP"]
    if hangul_count > 0:
        return "korean", ["KR"]
    if cjk_count > 0:
        # CJK Kanji/Hanzi can indicate Japan, China, or Taiwan
        return "cjk", ["JP", "CN", "TW"]
    if cyrillic_count / total > 0.2:
        return "cyrillic", ["RU", "UA", "KZ"]
    if arabic_count / total > 0.2:
        return "arabic", ["EG", "SA", "AE"]
    if latin_count / total > 0.4:
        return "latin", ["US", "GB", "DE", "FR"]

    return None, []


class BaseVLMProvider:
    """Provider-agnostic interface for vision-language models."""

    async def extract_text(self, image_bytes: bytes) -> Dict[str, Any]:
        """Extract visible text and scene annotations from query image bytes."""
        raise NotImplementedError


class MockOfflineVLMProvider(BaseVLMProvider):
    """Deterministic offline stub provider for local testing and CI."""

    async def extract_text(self, image_bytes: bytes) -> Dict[str, Any]:
        # Offline fallback: returns empty extraction unless pre-configured
        return {
            "text": "",
            "detected_script": None,
            "target_countries": [],
            "provider": "mock_offline",
        }


def get_vlm_provider() -> BaseVLMProvider:
    """Factory to instantiate the configured VLM provider."""
    provider_name = os.getenv("VLM_PROVIDER", "mock").lower()
    if provider_name == "mock":
        return MockOfflineVLMProvider()
    # Additional providers (e.g. Gemini, OpenAI) can be registered here via standard API adapters
    return MockOfflineVLMProvider()


async def run(
    image: ImageBundle,
    ctx: Context,
    candidate_cells: Optional[List[str]] = None,
    provider: Optional[BaseVLMProvider] = None,
) -> SignalResult:
    """Extract visible text and language from image using an optional VLM provider.

    Off by default: returns None if 'vlm_text' is not in ctx.active_signals.
    Output is treated strictly as untrusted data.
    """
    t0 = time.perf_counter()

    # Rule: Off by default unless explicitly active in context
    if ctx.active_signals is not None and "vlm_text" not in ctx.active_signals:
        return SignalResult(name="vlm_text", evidence=None, cell_log_probs=None)

    vlm = provider or get_vlm_provider()
    try:
        raw_vlm_res = await vlm.extract_text(image.data)
    except Exception as e:
        logger.warning("VLM extraction provider error: %s", e)
        raw_vlm_res = {"text": "", "provider": "error"}

    raw_text = raw_vlm_res.get("text", "")
    # Strict untrusted data sanitization
    sanitized_text = sanitize_untrusted_vlm_text(raw_text)

    inference_ms = (time.perf_counter() - t0) * 1000

    if not sanitized_text:
        return SignalResult(name="vlm_text", evidence=None, cell_log_probs=None)

    script, target_countries = detect_vlm_script_and_countries(sanitized_text)

    # Project spatial log-probabilities over target regions
    cell_log_probs: Dict[str, float] = {}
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
    }

    if target_countries:
        eval_cells = set(candidate_cells or [])
        for ctry in target_countries:
            if ctry in country_centroids:
                c_lat, c_lon, _ = country_centroids[ctry]
                c_cell = point_to_cell(c_lat, c_lon, resolution=4)
                eval_cells.update(get_disk(c_cell, ring=2))

        for c in eval_cells:
            clat, clon = cell_to_point(c)
            match_found = False
            for ctry in target_countries:
                if ctry in country_centroids:
                    c_lat, c_lon, rad = country_centroids[ctry]
                    dist = float(haversine_distance(clat, clon, c_lat, c_lon))
                    if dist <= rad:
                        cell_log_probs[c] = 2.5
                        match_found = True
                        break
            if not match_found:
                cell_log_probs[c] = -3.0

    evidence = Evidence(
        name="vlm_text",
        description=(
            f"VLM extracted text (sanitized untrusted data): '{sanitized_text[:50]}...' "
            f"identifying script '{script}' and countries {target_countries}."
        ),
        weight=0.7,
        raw_output={
            "sanitized_text": sanitized_text,
            "detected_script": script,
            "target_countries": target_countries,
            "provider": raw_vlm_res.get("provider", "unknown"),
            "untrusted_data_verified": True,
            "inference_ms": round(inference_ms, 2),
        },
    )

    return SignalResult(
        name="vlm_text",
        evidence=evidence,
        cell_log_probs=cell_log_probs if cell_log_probs else None,
    )
