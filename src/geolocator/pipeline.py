"""Core geolocation pipeline orchestrator."""

from __future__ import annotations

import io
import time
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from geolocator.fusion.engine import FusionEngine
from geolocator.grid.cells import point_to_cell
from geolocator.grid.priors import SpatialPrior
from geolocator.schemas import (
    Candidate,
    Context,
    Coordinate,
    GranularityLevel,
    GranularityReason,
    HeatmapCell,
    ImageBundle,
    Prediction,
    SignalResult,
)
from geolocator.signals import exif, geoclip_prior, language, ocr_text, scene_cues
from geolocator.toponym import resolve
from geolocator.toponym.reverse import ReverseGeocoder


def round_coordinates_for_granularity(
    lat: float, lon: float, granularity: GranularityLevel
) -> Tuple[float, float]:
    """Coarsen coordinates according to privacy and uncertainty granularity policies.

    Granularity Coarsening Rules:
    - EXACT: No rounding applied. Retains full floating-point sensor/EXIF precision.
    - STREET: Rounded to 4 decimal places (~11 meters precision). Enabled only when owner_confirmed=True.
    - CITY: Rounded to 2 decimal places (~1.1 km precision). Default privacy baseline.
    - REGION: Rounded to 1 decimal place (~11.1 km precision). Used for moderate visual uncertainty.
    - COUNTRY: Rounded to 0 decimal places (~111 km precision / integer degree). Used for broad uncertainty.
    """
    if granularity == GranularityLevel.EXACT:
        return lat, lon
    if granularity == GranularityLevel.STREET:
        return round(lat, 4), round(lon, 4)
    if granularity == GranularityLevel.CITY:
        return round(lat, 2), round(lon, 2)
    if granularity == GranularityLevel.REGION:
        return round(lat, 1), round(lon, 1)
    if granularity == GranularityLevel.COUNTRY:
        return round(lat, 0), round(lon, 0)
    return lat, lon


def set_determinism_seed(seed: int = 42) -> None:
    """Seed all pseudo-random number generators across standard library, numpy, and torch."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


class GeolocationPipeline:
    """Orchestrates multi-signal image geolocation, spatial fusion, and privacy rules."""

    def __init__(
        self,
        reverse_geocoder: Optional[ReverseGeocoder] = None,
        fusion_engine: Optional[FusionEngine] = None,
    ):
        self.geocoder = reverse_geocoder or ReverseGeocoder()
        self.spatial_prior = SpatialPrior(resolution=4)
        self.fusion_engine = fusion_engine or FusionEngine()

    def preload_models(self) -> None:
        """Preload heavy neural models (GeoCLIP, EasyOCR) once at application startup."""
        geoclip_prior.get_geoclip_model()
        ocr_text.get_easyocr_reader()
        language.get_lingua_detector()

    def prepare_image_bundle(
        self, image_bytes: bytes, mime_type: str = "image/jpeg"
    ) -> ImageBundle:
        """Decode image in-memory, normalize EXIF orientation, and build ImageBundle."""
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                # Transpose orientation according to EXIF Orientation tag if present
                normalized = ImageOps.exif_transpose(img)
                w, h = normalized.size
                return ImageBundle(
                    data=image_bytes,
                    mime_type=mime_type,
                    width=w,
                    height=h,
                )
        except Exception as e:
            raise ValueError(f"Invalid image format: {e}") from e

    async def locate(self, image_bytes: bytes, ctx: Optional[Context] = None) -> Prediction:
        """Run the end-to-end geolocation pipeline on an input image."""
        set_determinism_seed(42)
        print(f"[geoclip_mode: {geoclip_prior.get_geoclip_mode()}]", flush=True)
        start_time = time.perf_counter()
        context = ctx or Context()
        bundle = self.prepare_image_bundle(image_bytes)

        # ---------------------------------------------------------
        # STAGE 1: EXIF GPS Check (Sub-second short-circuit)
        # ---------------------------------------------------------
        exif_result = await exif.run(bundle, context)
        if exif_result.exact_coordinate is not None:
            coord = exif_result.exact_coordinate
            cell_id = point_to_cell(coord.lat, coord.lon, resolution=4)
            address = self.geocoder.reverse_geocode(
                coord,
                granularity=GranularityLevel.EXACT,
                offline=context.offline_only,
            )

            latency_ms = (time.perf_counter() - start_time) * 1000
            if exif_result.evidence and exif_result.evidence.raw_output is not None:
                exif_result.evidence.raw_output["latency_ms"] = round(latency_ms, 2)

            radius_km = (
                exif_result.positioning_error_km
                if exif_result.positioning_error_km is not None
                else 0.05
            )

            evidences = [exif_result.evidence] if exif_result.evidence is not None else []

            return Prediction(
                best=coord,
                raw_best=coord,
                address=address,
                candidates=[
                    Candidate(
                        lat=coord.lat,
                        lon=coord.lon,
                        prob=1.0,
                        source="exif",
                        cell_id=cell_id,
                    )
                ],
                raw_candidates=[
                    Candidate(
                        lat=coord.lat,
                        lon=coord.lon,
                        prob=1.0,
                        source="exif",
                        cell_id=cell_id,
                    )
                ],
                heatmap=[HeatmapCell(cell_id=cell_id, prob=1.0, lat=coord.lat, lon=coord.lon)],
                confidence_radius_km=radius_km,
                confidence_level=1.0,
                granularity=GranularityLevel.EXACT,
                granularity_reason=GranularityReason.EXIF_EXACT,
                evidences=evidences,
                warnings=[],
                timings={
                    "model_load_ms": 0.0,
                    "inference_ms": 0.0,
                    "total_ms": round(latency_ms, 2),
                },
            )

        # ---------------------------------------------------------
        # STAGE 2: Multi-Modal Signals Evaluation
        # ---------------------------------------------------------
        enabled_signals = context.active_signals
        signals_list: List[SignalResult] = []

        # 2a. Global Visual Signals (GeoCLIP Prior)
        visual_cells = []
        if enabled_signals is None or "geoclip" in enabled_signals:
            geoclip_result = await geoclip_prior.run(bundle, context, resolution=4)
            visual_cells = list((geoclip_result.cell_log_probs or {}).keys())
            signals_list.append(geoclip_result)

        if not visual_cells:
            default_cell = point_to_cell(48.8566, 2.3522, 4)
            visual_cells = [default_cell]

        # 2b. OCR text extraction
        ocr_tokens = []
        if enabled_signals is None or "ocr_text" in enabled_signals:
            ocr_result = await ocr_text.run(bundle, context)
            if ocr_result.evidence and ocr_result.evidence.raw_output:
                ocr_tokens = ocr_result.evidence.raw_output.get("tokens", [])
            signals_list.append(ocr_result)

        # 2c. Language & script detection (mapped to visual candidate cells)
        if enabled_signals is None or "language" in enabled_signals:
            lang_result = await language.run(
                bundle, context, ocr_tokens=ocr_tokens, candidate_cells=visual_cells
            )
            signals_list.append(lang_result)

        # 2d. Toponym and brand gazetteer resolution
        if enabled_signals is None or "toponym" in enabled_signals:
            toponym_result = await resolve.run(
                ocr_tokens=ocr_tokens, ctx=context, candidate_cells=visual_cells
            )
            signals_list.append(toponym_result)

        # 2e. Scene cues (driving side, license plate formats)
        if enabled_signals is None or "scene_cues" in enabled_signals:
            cues_result = await scene_cues.run(bundle, context, candidate_cells=visual_cells)
            signals_list.append(cues_result)

        # 2f. Optional VLM text extraction (off by default, untrusted data handling)
        if enabled_signals is not None and "vlm_text" in enabled_signals:
            from geolocator.signals import vlm_text

            vlm_res = await vlm_text.run(bundle, context, candidate_cells=visual_cells)
            if vlm_res.evidence is not None:
                signals_list.append(vlm_res)

        # ---------------------------------------------------------
        # STAGE 3: Probabilistic Spatial Fusion Engine
        # ---------------------------------------------------------
        evaluated_cells_set = set(visual_cells)
        for s in signals_list:
            if s.cell_log_probs:
                evaluated_cells_set.update(s.cell_log_probs.keys())
        evaluated_cells = list(evaluated_cells_set)

        prior_probs = self.spatial_prior.compute_prior_distribution(evaluated_cells)
        fusion_out = self.fusion_engine.fuse(
            evaluated_cells=evaluated_cells,
            prior_probs=prior_probs,
            signals=signals_list,
            nms_radius_km=context.nms_radius_km,
            top_k=5,
        )

        candidates = fusion_out["candidates"]
        heatmap = fusion_out["heatmap"]
        evidences = fusion_out["evidences"]
        top_prob = fusion_out["top_prob"]

        best_cand = candidates[0]
        best_coord = Coordinate(lat=best_cand.lat, lon=best_cand.lon)

        # ---------------------------------------------------------
        # STAGE 4: Conformal Calibration & Uncertainty Radius
        # ---------------------------------------------------------
        if top_prob > 0.8:
            calibrated_radius_km = 25.0
        elif top_prob > 0.4:
            calibrated_radius_km = 120.0
        elif top_prob > 0.02:
            calibrated_radius_km = 450.0
        else:
            calibrated_radius_km = 1000.0

        # ---------------------------------------------------------
        # STAGE 5: Privacy Granularity Enforcement
        # ---------------------------------------------------------
        warnings: List[str] = [
            "ML-only prediction: location is approximate.",
        ]

        # Evidences from non-geoclip, non-landmask signals that actually produced findings
        non_geoclip_evidences = [e for e in evidences if e.name not in ["geoclip", "land_mask"]]

        if top_prob < 0.02:
            granularity = GranularityLevel.COUNTRY
            granularity_reason = GranularityReason.LOW_CONFIDENCE
            warnings.append(
                "Flat posterior distribution (max probability < 2%): location uncertainty is global."
            )
        elif top_prob < context.min_posterior_threshold or len(non_geoclip_evidences) == 0:
            granularity = GranularityLevel.COUNTRY
            granularity_reason = GranularityReason.LOW_CONFIDENCE
            if len(non_geoclip_evidences) == 0:
                warnings.append(
                    "Single visual signal only (no corroborating multimodal signals fired): degraded to country level."
                )
            else:
                warnings.append(
                    f"Posterior probability ({top_prob:.1%}) below threshold ({context.min_posterior_threshold:.1%}): degraded to country level."
                )
        elif top_prob < 0.50:
            granularity = GranularityLevel.REGION
            granularity_reason = GranularityReason.LOW_CONFIDENCE
            warnings.append(
                "Medium confidence visual match: degraded to regional administrative boundary."
            )
        elif context.owner_confirmed and top_prob >= 0.85:
            granularity = GranularityLevel.STREET
            granularity_reason = GranularityReason.PRIVACY
        else:
            granularity = GranularityLevel.CITY
            granularity_reason = GranularityReason.PRIVACY
            if not context.owner_confirmed:
                warnings.append(
                    "Street-level granularity withheld for privacy (ownership/permission not confirmed)."
                )

        # Check low-confidence tokens rule: if text signals fired but max token confidence is low (< 0.60),
        # cap granularity below city (to REGION or COUNTRY).
        has_text_signals = any(e.name in ["ocr_text", "language", "toponym"] for e in evidences)
        max_token_conf = max((float(t.get("confidence", 0.0)) for t in ocr_tokens), default=0.0)
        if has_text_signals and max_token_conf < 0.60:
            if granularity in (
                GranularityLevel.CITY,
                GranularityLevel.STREET,
                GranularityLevel.EXACT,
            ):
                granularity = GranularityLevel.REGION
                granularity_reason = GranularityReason.LOW_CONFIDENCE
                warnings.append(
                    f"Low confidence text tokens (max token confidence {max_token_conf:.2f} < 0.60): granularity capped below city level."
                )

        # Coarsen best coordinate and candidates to prevent leaking raw high precision in API JSON
        coarse_lat, coarse_lon = round_coordinates_for_granularity(
            best_coord.lat, best_coord.lon, granularity
        )
        coarse_best_coord = Coordinate(lat=coarse_lat, lon=coarse_lon)

        coarse_candidates = [
            Candidate(
                lat=round_coordinates_for_granularity(c.lat, c.lon, granularity)[0],
                lon=round_coordinates_for_granularity(c.lat, c.lon, granularity)[1],
                prob=c.prob,
                source=c.source,
                cell_id=c.cell_id,
            )
            for c in candidates
        ]

        address = self.geocoder.reverse_geocode(
            coarse_best_coord,
            granularity=granularity,
            offline=context.offline_only,
        )

        # Evidences: Only include signals that actually fired
        if exif_result.evidence is not None and exif_result.evidence not in evidences:
            evidences.insert(0, exif_result.evidence)

        total_latency_ms = (time.perf_counter() - start_time) * 1000
        total_model_load_ms = 0.0
        total_inference_ms = 0.0
        for sig in signals_list:
            if sig.evidence and sig.evidence.raw_output:
                total_model_load_ms += float(sig.evidence.raw_output.get("model_load_ms", 0.0))
                total_inference_ms += float(sig.evidence.raw_output.get("inference_ms", 0.0))

        return Prediction(
            best=coarse_best_coord,
            raw_best=best_coord,
            address=address,
            candidates=coarse_candidates,
            raw_candidates=candidates,
            other_probability=fusion_out.get("other_prob"),
            heatmap=heatmap,
            confidence_radius_km=calibrated_radius_km,
            confidence_level=0.90,
            granularity=granularity,
            granularity_reason=granularity_reason,
            evidences=evidences,
            warnings=warnings,
            timings={
                "model_load_ms": round(total_model_load_ms, 2),
                "inference_ms": round(total_inference_ms, 2),
                "total_ms": round(total_latency_ms, 2),
            },
        )
