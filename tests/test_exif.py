"""Unit tests for signals/exif.py."""

import io
import time

import pytest
from PIL import Image

from geolocator.schemas import Context, ImageBundle
from geolocator.signals import exif
from tests.helpers import create_synthetic_jpeg_with_gps


@pytest.mark.asyncio
async def test_exif_gps_extraction():
    target_lat, target_lon = 48.8566, 2.3522  # Paris
    jpeg_bytes = create_synthetic_jpeg_with_gps(
        target_lat, target_lon, positioning_error_meters=35.0
    )

    bundle = ImageBundle(data=jpeg_bytes, width=64, height=64)
    ctx = Context()

    start = time.perf_counter()
    result = await exif.run(bundle, ctx)
    elapsed = time.perf_counter() - start

    # Hard acceptance rule: sub-second execution
    assert elapsed < 1.0
    assert result.name == "exif"
    assert result.exact_coordinate is not None
    assert result.exact_coordinate.lat == pytest.approx(target_lat, abs=1e-3)
    assert result.exact_coordinate.lon == pytest.approx(target_lon, abs=1e-3)
    assert result.positioning_error_km == pytest.approx(0.035, abs=1e-4)
    assert result.evidence is not None
    assert result.evidence.weight == 1.0


@pytest.mark.asyncio
async def test_exif_no_gps_fallback():
    # Plain JPEG without EXIF
    img = Image.new("RGB", (64, 64), color="red")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")

    bundle = ImageBundle(data=buf.getvalue(), width=64, height=64)
    ctx = Context()

    result = await exif.run(bundle, ctx)
    assert result.name == "exif"
    assert result.exact_coordinate is None
    # Fix 2: Evidence omitted when GPS is absent
    assert result.evidence is None
