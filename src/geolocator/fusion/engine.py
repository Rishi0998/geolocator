"""Probabilistic multi-signal fusion engine over spatial H3 cells."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from geolocator.grid.cells import cell_to_point, deduplicate_source_label, spatial_nms
from geolocator.schemas import Candidate, Evidence, HeatmapCell, SignalResult

logger = logging.getLogger("geolocator.fusion.engine")
WEIGHTS_CONFIG_PATH = Path("./configs/weights.yaml")


def load_weights_config() -> Tuple[Dict[str, float], Dict[str, float]]:
    """Load fusion weights and temperatures from config with safe defaults."""
    default_weights = {
        "exif": 1.0,
        "geoclip": 0.8,
        "ocr_text": 0.6,
        "language": 0.5,
        "scene_cues": 0.5,
        "toponym": 0.8,
        "landmark": 0.9,
    }
    default_temperatures = {k: 1.0 for k in default_weights}

    if not WEIGHTS_CONFIG_PATH.exists():
        return default_weights, default_temperatures

    try:
        with open(WEIGHTS_CONFIG_PATH, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
            weights = data.get("weights", default_weights)
            temps = data.get("temperatures", default_temperatures)
            return weights, temps
    except Exception as e:
        logger.warning("Error reading %s: %s", WEIGHTS_CONFIG_PATH, e)
        return default_weights, default_temperatures


class FusionEngine:
    """Combines multi-modal spatial log-probabilities across H3 cells."""

    def __init__(
        self,
        custom_weights: Optional[Dict[str, float]] = None,
        custom_temperatures: Optional[Dict[str, float]] = None,
    ):
        cfg_weights, cfg_temps = load_weights_config()
        self.weights = custom_weights or cfg_weights
        self.temperatures = custom_temperatures or cfg_temps

    def fuse(
        self,
        evaluated_cells: List[str],
        prior_probs: np.ndarray,
        signals: List[SignalResult],
        nms_radius_km: float = 200.0,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Perform log-prob fusion across all firing signals and spatial cells."""
        if not evaluated_cells:
            return {
                "candidates": [],
                "heatmap": [],
                "evidences": [],
                "top_prob": 0.0,
            }

        cell_index = {c: i for i, c in enumerate(evaluated_cells)}
        n_cells = len(evaluated_cells)

        # Baseline log-prior
        log_prior = np.log(np.maximum(prior_probs, 1e-12))
        combined_log_prob = np.copy(log_prior)

        active_evidences: List[Evidence] = []
        signal_contributions: Dict[str, np.ndarray] = {}
        TEXT_DERIVED_SIGNALS = {"ocr_text", "language", "toponym"}
        text_scaled_contributions: List[np.ndarray] = []

        for sig in signals:
            # Rule: Only include signals that actually fired
            if sig.evidence is None:
                continue

            active_evidences.append(sig.evidence)
            sig_name = sig.name
            w = self.weights.get(sig_name, sig.evidence.weight)
            temp = max(self.temperatures.get(sig_name, 1.0), 1e-3)

            # If signal provides spatial cell log-probs, add to combined log-prob
            if sig.cell_log_probs:
                sig_log_arr = np.zeros(n_cells, dtype=np.float64)
                for c_id, lprob in sig.cell_log_probs.items():
                    if c_id in cell_index:
                        idx = cell_index[c_id]
                        sig_log_arr[idx] = float(lprob)

                scaled = (w / temp) * sig_log_arr
                signal_contributions[sig_name] = scaled

                # Signals sharing the same input (OCR tokens) are max-pooled rather than multiplied
                if sig_name in TEXT_DERIVED_SIGNALS:
                    text_scaled_contributions.append(scaled)
                else:
                    combined_log_prob += scaled

        # Apply correlation discount / max-pooling across text-derived signals
        if text_scaled_contributions:
            text_matrix = np.stack(text_scaled_contributions, axis=0)
            max_text_scaled = np.max(text_matrix, axis=0)
            combined_log_prob += max_text_scaled

        # Numerically stable softmax
        max_logp = np.max(combined_log_prob)
        shifted = combined_log_prob - max_logp
        posterior_probs = np.exp(shifted)
        norm = np.sum(posterior_probs)
        if norm > 0:
            posterior_probs /= norm

        # Rank all cells
        ranked_indices = np.argsort(-posterior_probs)

        # Build raw candidates with contributing sources
        raw_candidates: List[Candidate] = []
        heatmap: List[HeatmapCell] = []

        for idx in ranked_indices:
            c_id = evaluated_cells[idx]
            p_val = float(posterior_probs[idx])
            c_lat, c_lon = cell_to_point(c_id)

            # Identify contributing signals that evaluated this cell
            cell_sources = []
            for sig in signals:
                if sig.evidence is not None and sig.cell_log_probs and c_id in sig.cell_log_probs:
                    if sig.name not in cell_sources:
                        cell_sources.append(sig.name)
            src_str = deduplicate_source_label("+".join(cell_sources)) if cell_sources else "fusion"

            # Preserve sub-cell coordinate accuracy from GeoCLIP or toponym signals
            sub_coords = None
            for sig in signals:
                if sig.evidence and sig.evidence.raw_output:
                    cbg = sig.evidence.raw_output.get("cell_best_gps", {})
                    if c_id in cbg:
                        sub_coords = (float(cbg[c_id][0]), float(cbg[c_id][1]))
                        break
                    if sig.name == "toponym" and sig.evidence.raw_output.get("target_coords"):
                        tc = sig.evidence.raw_output["target_coords"]
                        sub_coords = (float(tc[0]), float(tc[1]))
                        break

            final_lat = sub_coords[0] if sub_coords is not None else c_lat
            final_lon = sub_coords[1] if sub_coords is not None else c_lon

            raw_candidates.append(
                Candidate(
                    lat=round(final_lat, 4),
                    lon=round(final_lon, 4),
                    prob=p_val,
                    source=src_str,
                    cell_id=c_id,
                )
            )

        for idx in ranked_indices[:20]:
            c_id = evaluated_cells[idx]
            p_val = float(posterior_probs[idx])
            c_lat, c_lon = cell_to_point(c_id)
            heatmap.append(HeatmapCell(cell_id=c_id, prob=round(p_val, 4), lat=c_lat, lon=c_lon))

        # Apply Non-Maximum Suppression (NMS)
        candidates = spatial_nms(raw_candidates, min_distance_km=nms_radius_km, top_k=top_k)

        top_prob = candidates[0].prob if candidates else 0.0
        survivor_mass = sum(c.prob for c in candidates)
        other_prob = round(max(0.0, 1.0 - survivor_mass), 4)

        return {
            "candidates": candidates,
            "heatmap": heatmap,
            "evidences": active_evidences,
            "top_prob": top_prob,
            "other_prob": other_prob,
        }
