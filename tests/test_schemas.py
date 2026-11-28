"""Tests for Pydantic domain models in schemas.py."""

import pytest
from pydantic import ValidationError

from geolocator.schemas import (
    Candidate,
    Context,
    Coordinate,
    Evidence,
    GranularityLevel,
    GranularityReason,
    HeatmapCell,
    ImageBundle,
    PipelineMode,
    Prediction,
    SignalResult,
)


def test_coordinate_valid():
    coord = Coordinate(lat=40.7128, lon=-74.0060)
    assert coord.lat == 40.7128
    assert coord.lon == -74.0060
    assert coord.to_tuple() == (40.7128, -74.0060)


def test_coordinate_invalid_bounds():
    with pytest.raises(ValidationError):
        Coordinate(lat=95.0, lon=0.0)

    with pytest.raises(ValidationError):
        Coordinate(lat=0.0, lon=185.0)


def test_evidence_model():
    ev = Evidence(
        name="exif",
        description="Authentic camera GPS tags found",
        weight=1.0,
        raw_output={"camera": "Sony A7"},
    )
    assert ev.name == "exif"
    assert ev.weight == 1.0
    assert ev.raw_output["camera"] == "Sony A7"


def test_prediction_model():
    pred = Prediction(
        best=Coordinate(lat=35.6895, lon=139.6917),
        address="Tokyo, Japan",
        candidates=[
            Candidate(
                lat=35.6895, lon=139.6917, prob=0.85, source="fusion", cell_id="8428309ffffffff"
            ),
            Candidate(
                lat=35.6800, lon=139.7000, prob=0.15, source="fusion", cell_id="842830bffffffff"
            ),
        ],
        heatmap=[
            HeatmapCell(cell_id="8428309ffffffff", prob=0.85, lat=35.6895, lon=139.6917),
        ],
        confidence_radius_km=15.0,
        confidence_level=0.90,
        granularity=GranularityLevel.CITY,
        granularity_reason=GranularityReason.PRIVACY,
        evidences=[Evidence(name="geoclip", description="Prior match in Kanto region", weight=0.8)],
        warnings=["ML-only prediction: approximate location."],
    )

    assert pred.best.lat == 35.6895
    assert len(pred.candidates) == 2
    assert pred.confidence_radius_km == 15.0
    assert pred.granularity == GranularityLevel.CITY
    assert pred.granularity_reason == GranularityReason.PRIVACY


def test_context_defaults():
    ctx = Context()
    assert ctx.owner_confirmed is False
    assert ctx.mode == PipelineMode.ACCURATE
    assert ctx.offline_only is True


def test_image_bundle():
    bundle = ImageBundle(
        data=b"\xff\xd8\xff\xe0" + b"\x00" * 32,
        mime_type="image/jpeg",
        width=800,
        height=600,
    )
    assert bundle.width == 800
    assert bundle.height == 600
    assert len(bundle.data) > 0


def test_signal_result():
    ev = Evidence(name="test_signal", description="Test signal description", weight=0.5)
    res = SignalResult(
        name="test_signal",
        evidence=ev,
        cell_log_probs={"8428309ffffffff": -1.2},
        exact_coordinate=Coordinate(lat=37.7749, lon=-122.4194),
        positioning_error_km=0.035,
    )
    assert res.name == "test_signal"
    assert res.exact_coordinate is not None
    assert res.exact_coordinate.lat == 37.7749
    assert res.positioning_error_km == 0.035


def test_signal_result_evidence_optional():
    res = SignalResult(
        name="exif",
        evidence=None,
        cell_log_probs=None,
        exact_coordinate=None,
    )
    assert res.evidence is None
