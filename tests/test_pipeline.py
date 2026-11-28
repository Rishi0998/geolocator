"""Integration tests for pipeline.py."""

import io
import time

import pytest
from PIL import Image

from geolocator.pipeline import GeolocationPipeline
from geolocator.schemas import Context, GranularityLevel, GranularityReason
from tests.helpers import create_synthetic_jpeg_with_gps


@pytest.mark.asyncio
async def test_pipeline_exif_short_circuit():
    pipeline = GeolocationPipeline()
    lat, lon = 40.7128, -74.0060  # New York
    jpeg_bytes = create_synthetic_jpeg_with_gps(lat, lon, positioning_error_meters=42.0)

    start = time.perf_counter()
    pred = await pipeline.locate(jpeg_bytes)
    duration = time.perf_counter() - start

    # Acceptance rule: EXIF returns under 2 seconds with exact granularity
    assert duration < 2.0
    assert pred.granularity == GranularityLevel.EXACT
    assert pred.granularity_reason == GranularityReason.EXIF_EXACT
    assert pred.confidence_level == 1.0
    assert pred.confidence_radius_km == pytest.approx(0.042, abs=1e-4)
    assert pred.best.lat == pytest.approx(lat, abs=1e-3)
    assert pred.best.lon == pytest.approx(lon, abs=1e-3)
    assert pred.candidates[0].source == "exif"
    assert any(e.name == "exif" for e in pred.evidences)


@pytest.mark.asyncio
async def test_pipeline_ml_only_privacy_policy():
    pipeline = GeolocationPipeline()

    # Synthetic non-EXIF image
    img = Image.new("RGB", (128, 128), color="green")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    # Case 1: Default context (owner_confirmed=False) -> Must degrade to city, region or country
    pred_default = await pipeline.locate(jpeg_bytes, Context(owner_confirmed=False))
    assert pred_default.granularity != GranularityLevel.EXACT
    assert pred_default.granularity_reason in [
        GranularityReason.PRIVACY,
        GranularityReason.LOW_CONFIDENCE,
    ]
    assert any("ML-only prediction: location is approximate" in w for w in pred_default.warnings)

    # Fix 2: EXIF omitted from evidences when GPS absent
    assert "exif" not in [e.name for e in pred_default.evidences]

    # Fix 3: Coordinates coarsened in output
    assert round(pred_default.best.lat, 2) == pytest.approx(pred_default.best.lat, abs=1e-5)
    assert round(pred_default.best.lon, 2) == pytest.approx(pred_default.best.lon, abs=1e-5)

    # Case 2: Owner confirmed
    pred_owner = await pipeline.locate(jpeg_bytes, Context(owner_confirmed=True))
    assert pred_owner.granularity != GranularityLevel.EXACT
    assert pred_owner.confidence_radius_km > 1.0
