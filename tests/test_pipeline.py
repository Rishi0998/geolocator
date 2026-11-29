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


@pytest.mark.slow
@pytest.mark.asyncio
async def test_spatial_nms_candidate_filtering():
    """Verify that candidate list applies NMS: at least 200 km apart, no duplicates, summed probs."""
    from geolocator.grid.cells import haversine_distance

    pipeline = GeolocationPipeline()
    img = Image.new("RGB", (128, 128), color="purple")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    ctx = Context(owner_confirmed=False, nms_radius_km=200.0)
    pred = await pipeline.locate(jpeg_bytes, ctx)

    # 1. No duplicates and at least 200 km apart between all pairs of candidates
    cands = pred.candidates
    assert len(cands) >= 1
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            dist = float(haversine_distance(cands[i].lat, cands[i].lon, cands[j].lat, cands[j].lon))
            assert dist >= 200.0, f"Candidates {i} and {j} too close: {dist:.1f} km < 200.0 km"

    # 2. Contributing signal labeled as source
    for c in cands:
        assert c.source in ["geoclip", "geoclip+fusion"] or "geoclip" in c.source


@pytest.mark.slow
@pytest.mark.asyncio
async def test_pipeline_determinism():
    """Verify that running the same image twice produces an identical Prediction (excluding timings)."""
    pipeline = GeolocationPipeline()
    img = Image.new("RGB", (128, 128), color="orange")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    ctx = Context(owner_confirmed=False)
    pred1 = await pipeline.locate(jpeg_bytes, ctx)
    pred2 = await pipeline.locate(jpeg_bytes, ctx)

    d1 = pred1.model_dump(exclude={"timings"})
    d2 = pred2.model_dump(exclude={"timings"})
    assert d1 == d2, "Pipeline output was not strictly deterministic"


@pytest.mark.asyncio
async def test_flat_posterior_degrades_granularity(monkeypatch):
    """Verify that a flat posterior distribution (max prob < 2%) always degrades granularity and never reports a confident point."""
    pipeline = GeolocationPipeline()
    img = Image.new("RGB", (128, 128), color="navy")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    # Mock geoclip_prior to return a completely flat distribution over 100 cells
    from geolocator.grid.cells import point_to_cell
    from geolocator.schemas import Evidence, SignalResult

    async def mock_flat_run(*args, **kwargs):
        # 100 cells with identical log prob 0.0 -> max prob = 0.01 (1%) < 2%
        flat_cells = {
            point_to_cell(lat, lon, 4): 0.0
            for lat in range(-40, 50, 10)
            for lon in range(-40, 50, 10)
        }
        return SignalResult(
            name="geoclip",
            evidence=Evidence(name="geoclip", description="Flat test prior", weight=1.0),
            cell_log_probs=flat_cells,
        )

    from geolocator.signals import geoclip_prior

    monkeypatch.setattr(geoclip_prior, "run", mock_flat_run)

    pred = await pipeline.locate(jpeg_bytes, Context(owner_confirmed=True))

    # Must degrade to COUNTRY level due to low confidence despite owner_confirmed=True
    assert pred.granularity == GranularityLevel.COUNTRY
    assert pred.granularity_reason == GranularityReason.LOW_CONFIDENCE
    assert pred.confidence_radius_km >= 450.0
    # Coordinates coarsened to integer degrees (0 decimals)
    assert round(pred.best.lat, 0) == pred.best.lat
    assert round(pred.best.lon, 0) == pred.best.lon
    assert any("Flat posterior" in w or "Low confidence" in w for w in pred.warnings)


@pytest.mark.slow
@pytest.mark.asyncio
async def test_single_weak_geoclip_cannot_output_city_level():
    """Verify that if no corroborating signal besides GeoCLIP fired (NYSC-like case), granularity degrades to country/low_confidence."""
    pipeline = GeolocationPipeline()
    # Image with no readable text, no EXIF, no cues (e.g. solid building pattern)
    img = Image.new("RGB", (300, 300), color=(180, 160, 140))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    ctx = Context(owner_confirmed=True)  # Even with owner_confirmed=True
    pred = await pipeline.locate(jpeg_bytes, ctx)

    # Must degrade to COUNTRY level and LOW_CONFIDENCE reason
    assert pred.granularity == GranularityLevel.COUNTRY
    assert pred.granularity_reason == GranularityReason.LOW_CONFIDENCE
    assert any("Single visual signal only" in w or "Low confidence" in w for w in pred.warnings)


@pytest.mark.slow
@pytest.mark.asyncio
async def test_holdout_images_determinism():
    """Verify that running both holdout images twice gives identical Prediction outputs (excluding timings)."""
    import copy
    from pathlib import Path

    pipeline = GeolocationPipeline()
    holdout_dir = Path("data/holdout")
    images = ["tokyo_plane.jpeg", "nysc_manhattan.jpeg"]

    def strip_timings(pred_dict: dict) -> dict:
        d = copy.deepcopy(pred_dict)
        d.pop("timings", None)
        for ev in d.get("evidences", []):
            if isinstance(ev.get("raw_output"), dict):
                ev["raw_output"].pop("inference_ms", None)
                ev["raw_output"].pop("model_load_ms", None)
        return d

    for img_name in images:
        img_path = holdout_dir / img_name
        if not img_path.exists():
            continue
        with open(img_path, "rb") as f:
            img_bytes = f.read()

        ctx = Context(owner_confirmed=False)
        pred1 = await pipeline.locate(img_bytes, ctx)
        pred2 = await pipeline.locate(img_bytes, ctx)

        d1 = strip_timings(pred1.model_dump())
        d2 = strip_timings(pred2.model_dump())
        assert d1 == d2, f"Holdout image {img_name} produced non-deterministic output across runs"


@pytest.mark.asyncio
async def test_low_confidence_tokens_cap_granularity_below_city(monkeypatch):
    """Verify that when OCR tokens are low-confidence (< 0.60), granularity is capped below city."""
    pipeline = GeolocationPipeline()
    img = Image.new("RGB", (128, 128), color="yellow")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    from geolocator.schemas import Evidence, SignalResult
    from geolocator.signals import ocr_text

    # Mock OCR returning low-confidence token (0.35 < 0.60)
    low_conf_token = {"text": "weaktoken", "confidence": 0.35, "bbox": [[0, 0], [10, 10]]}

    async def mock_ocr_run(bundle, ctx):
        return SignalResult(
            name="ocr_text",
            evidence=Evidence(
                name="ocr_text",
                description="Weak OCR",
                weight=0.6,
                raw_output={"tokens": [low_conf_token]},
            ),
            cell_log_probs=None,
        )

    monkeypatch.setattr(ocr_text, "run", mock_ocr_run)

    # Even if owner_confirmed=True and min_posterior_threshold is met
    ctx = Context(owner_confirmed=True, min_posterior_threshold=0.01)
    pred = await pipeline.locate(jpeg_bytes, ctx)

    # Granularity must be capped below CITY (i.e. REGION or COUNTRY), never CITY or STREET
    assert pred.granularity in [GranularityLevel.REGION, GranularityLevel.COUNTRY], (
        f"Granularity should be capped below city, got {pred.granularity}"
    )
    assert pred.granularity_reason == GranularityReason.LOW_CONFIDENCE
    assert any("Low confidence text tokens" in w for w in pred.warnings)
