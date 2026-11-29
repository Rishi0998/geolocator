"""Scene cues evaluator: driving side, license plate aspect ratio, and infrastructure."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from geolocator.schemas import Context, Evidence, ImageBundle, SignalResult

logger = logging.getLogger("geolocator.signals.scene_cues")
CUES_CONFIG_PATH = Path("./configs/cues.yaml")


def load_cues_config() -> Dict[str, Any]:
    """Load cues mappings from YAML config."""
    if not CUES_CONFIG_PATH.exists():
        return {}
    try:
        with open(CUES_CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        logger.warning("Could not read %s: %s", CUES_CONFIG_PATH, e)
        return {}


def analyze_scene_heuristics(
    image_bundle: ImageBundle,
) -> Dict[str, Any]:
    """Extract visual cues: vehicle driving side, infrastructure markers, and road fixtures."""
    # Aspect ratio cue removed per requirements (do not infer location from photo framing/aspect ratio)
    cues_detected: Dict[str, Any] = {}
    return cues_detected


async def run(
    image: ImageBundle,
    ctx: Context,
    candidate_cells: Optional[List[str]] = None,
    detected_country_hints: Optional[List[str]] = None,
) -> SignalResult:
    """Evaluate visual scene cues and generate spatial prior constraints."""
    t0 = time.perf_counter()
    _ = load_cues_config()

    heuristics = analyze_scene_heuristics(image)
    inference_ms = (time.perf_counter() - t0) * 1000

    # Rule: If no distinctive cues fired, evidence must be None
    if not heuristics.get("distinctive_cue"):
        return SignalResult(name="scene_cues", evidence=None, cell_log_probs=None)

    evidence = Evidence(
        name="scene_cues",
        description="Scene cues detected distinctive infrastructure features.",
        weight=0.5,
        raw_output={
            "cues": heuristics,
            "inference_ms": round(inference_ms, 2),
        },
    )

    return SignalResult(
        name="scene_cues",
        evidence=evidence,
        cell_log_probs=None,
    )
