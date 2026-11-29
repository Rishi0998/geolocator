from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field


class GranularityLevel(str, Enum):
    """Output privacy and precision granularity."""

    EXACT = "exact"
    STREET = "street"
    CITY = "city"
    REGION = "region"
    COUNTRY = "country"


class GranularityReason(str, Enum):
    """Justification for output granularity."""

    PRIVACY = "privacy"
    LOW_CONFIDENCE = "low_confidence"
    EXIF_EXACT = "exif_exact"


class PipelineMode(str, Enum):
    """Execution mode of the geolocation pipeline."""

    FAST = "fast"
    ACCURATE = "accurate"


class Coordinate(BaseModel):
    """Geographic coordinate representation."""

    model_config = ConfigDict(frozen=True)

    lat: float = Field(..., ge=-90.0, le=90.0, description="Latitude in decimal degrees")
    lon: float = Field(..., ge=-180.0, le=180.0, description="Longitude in decimal degrees")

    def to_tuple(self) -> Tuple[float, float]:
        return (self.lat, self.lon)


class Evidence(BaseModel):
    """Diagnostic piece of evidence contributing to the geolocation prediction."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = Field(..., description="Signal identifier (e.g. exif, geoclip, ocr, scene_cues)")
    description: str = Field(..., description="Human-readable explanation of the finding")
    weight: float = Field(1.0, ge=0.0, description="Assigned signal weight in fusion")
    log_prob_map: Optional[Dict[str, float]] = Field(
        default=None, description="Optional cell_id -> log_prob distribution over candidate grid"
    )
    raw_output: Optional[Dict[str, Any]] = Field(
        default=None, description="Arbitrary raw output payload for debugging and verification"
    )


class Candidate(BaseModel):
    """A ranked candidate location."""

    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    prob: float = Field(..., ge=0.0, le=1.0, description="Estimated posterior probability")
    source: str = Field(
        ..., description="Primary signal or fusion mechanism producing this candidate"
    )
    cell_id: Optional[str] = Field(default=None, description="Spatial H3/S2 cell index")


class HeatmapCell(BaseModel):
    """Spatial cell entry for probabilistic density visualization."""

    cell_id: str
    prob: float = Field(..., ge=0.0, le=1.0)
    lat: float
    lon: float


class Prediction(BaseModel):
    """Complete, calibrated geolocation prediction output."""

    best: Coordinate = Field(..., description="Best-guess coordinate")
    raw_best: Optional[Coordinate] = Field(
        default=None,
        description="Uncoarsened raw top-1 coordinate prior to privacy/granularity rounding",
    )
    address: Optional[str] = Field(default=None, description="Reverse-geocoded address summary")
    candidates: List[Candidate] = Field(
        default_factory=list,
        max_length=5,
        description="Top-5 candidate locations ranked by posterior probability",
    )
    raw_candidates: Optional[List[Candidate]] = Field(
        default=None,
        description="Uncoarsened candidate locations prior to privacy/granularity rounding",
    )
    other_probability: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="True remaining posterior probability mass not covered by top candidate clusters",
    )
    heatmap: List[HeatmapCell] = Field(
        default_factory=list, description="Sparse probability heatmap over spatial cells"
    )
    confidence_radius_km: float = Field(
        ..., ge=0.0, description="Conformal prediction uncertainty radius in kilometers"
    )
    confidence_level: float = Field(
        0.90, ge=0.0, le=1.0, description="Nominal conformal calibration coverage level"
    )
    granularity: GranularityLevel = Field(
        GranularityLevel.CITY, description="Enforced privacy and precision granularity"
    )
    granularity_reason: GranularityReason = Field(
        GranularityReason.PRIVACY,
        description="Justification for output granularity (privacy | low_confidence | exif_exact)",
    )
    evidences: List[Evidence] = Field(
        default_factory=list, description="Itemized evidence report across all evaluated signals"
    )
    warnings: List[str] = Field(
        default_factory=list,
        description="Honest uncertainty warnings, privacy alerts, or degraded mode notices",
    )
    timings: Dict[str, float] = Field(
        default_factory=dict,
        description="Latency breakdown in milliseconds (model_load_ms, inference_ms, total_ms)",
    )


class ImageBundle(BaseModel):
    """In-memory bundle holding raw bytes, crops, and metadata for a query image."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    data: bytes = Field(..., description="Raw encoded image bytes")
    mime_type: str = Field(default="image/jpeg", description="MIME content type")
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    crops: List[Any] = Field(default_factory=list, description="Precomputed multi-scale crops")
    exif_raw: Optional[Dict[str, Any]] = Field(default=None, description="Extracted raw EXIF tags")


class Context(BaseModel):
    """Execution context and constraints for a single geolocation request."""

    owner_confirmed: bool = Field(
        default=False,
        description="Whether the user confirmed ownership/permission for street-level resolution",
    )
    mode: PipelineMode = Field(default=PipelineMode.ACCURATE)
    multi_crop_count: Optional[int] = Field(
        default=None,
        description="Explicit number of multi-scale crops to evaluate (defaults to 1 for fast, 6 for accurate)",
    )
    nms_radius_km: float = Field(
        default=200.0,
        ge=0.0,
        description="Non-Maximum Suppression radius in km to prevent duplicate proximate candidates",
    )
    min_posterior_threshold: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Posterior probability threshold below which granularity degrades to country/low_confidence",
    )
    active_signals: Optional[List[str]] = Field(
        default=None,
        description="Optional whitelist of active signals to evaluate (e.g. ['geoclip'] for Phase 1 baseline)",
    )
    time_hint: Optional[str] = Field(default=None, description="Optional ISO timestamp hint")
    region_hint: Optional[str] = Field(
        default=None, description="Optional bounding box or country hint"
    )
    offline_only: bool = Field(default=True, description="Enforce zero external paid APIs")


class SignalResult(BaseModel):
    """Result returned by a single signal evaluator."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    evidence: Optional[Evidence] = Field(
        default=None,
        description="Diagnostic evidence payload if signal produced actionable findings",
    )
    cell_log_probs: Optional[Dict[str, float]] = Field(
        default=None, description="Log probability map for evaluated spatial cells"
    )
    exact_coordinate: Optional[Coordinate] = Field(
        default=None,
        description="Definitive GPS coordinate if signal provides deterministic ground truth",
    )
    positioning_error_km: Optional[float] = Field(
        default=None,
        description="Horizontal positioning error in kilometers (from EXIF or sensor model)",
    )
