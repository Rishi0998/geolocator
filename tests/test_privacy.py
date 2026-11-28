"""Privacy and zero-persistence regression test suite."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from geolocator.api.main import app
from geolocator.pipeline import GeolocationPipeline
from geolocator.schemas import Context
from tests.helpers import create_synthetic_jpeg_no_gps, create_synthetic_jpeg_with_gps

client = TestClient(app)


@pytest.mark.asyncio
async def test_caplog_never_logs_coordinates_or_image_bytes(caplog):
    """Assert that processing an image with GPS EXIF logs zero GPS coordinates or raw image bytes."""
    pipeline = GeolocationPipeline()
    secret_lat = 48.8584321
    secret_lon = 2.2945123
    jpeg_bytes = create_synthetic_jpeg_with_gps(secret_lat, secret_lon)

    with caplog.at_level(logging.DEBUG):
        pred = await pipeline.locate(jpeg_bytes, Context(owner_confirmed=True))

    assert pred.granularity.value == "exact"

    # Search all log records for raw coordinates or binary chunks
    lat_str_full = f"{secret_lat:.7f}"
    lon_str_full = f"{secret_lon:.7f}"
    lat_str_partial = f"{secret_lat:.4f}"
    lon_str_partial = f"{secret_lon:.4f}"

    for record in caplog.records:
        msg = record.message
        assert lat_str_full not in msg, (
            f"Leak detected: raw latitude {lat_str_full} found in log: {msg}"
        )
        assert lon_str_full not in msg, (
            f"Leak detected: raw longitude {lon_str_full} found in log: {msg}"
        )
        assert lat_str_partial not in msg, (
            f"Leak detected: latitude {lat_str_partial} found in log: {msg}"
        )
        assert lon_str_partial not in msg, (
            f"Leak detected: longitude {lon_str_partial} found in log: {msg}"
        )
        assert "JFIF" not in msg
        assert "Exif" not in msg


def test_zero_disk_persistence_after_locate():
    """Verify that no uploaded files or temporary artifacts persist on disk after /locate."""
    temp_dir = tempfile.gettempdir()
    repo_dir = str(Path(".").resolve())

    def get_file_list(d: str) -> set[str]:
        try:
            return set(os.listdir(d))
        except Exception:
            return set()

    before_temp = get_file_list(temp_dir)
    before_repo = get_file_list(repo_dir)

    jpeg_bytes = create_synthetic_jpeg_no_gps()
    files = {"file": ("temp_upload.jpg", jpeg_bytes, "image/jpeg")}
    data = {"owner_confirmed": "false", "mode": "fast"}

    resp = client.post("/locate", files=files, data=data)
    assert resp.status_code == 200

    after_temp = get_file_list(temp_dir)
    after_repo = get_file_list(repo_dir)

    new_repo_files = [
        f for f in after_repo - before_repo if not f.endswith(".db") and not f.endswith(".log")
    ]
    assert not new_repo_files, f"Leaked files in working directory: {new_repo_files}"

    new_temp_files = [
        f for f in after_temp - before_temp if "upload" in f.lower() or "temp" in f.lower()
    ]
    assert not new_temp_files, f"Leaked temporary upload files: {new_temp_files}"


@pytest.mark.parametrize("granularity_level", ["city", "region", "country"])
def test_api_responses_never_contain_raw_high_precision_coordinates(granularity_level):
    """Assert that non-exact granularity API responses only contain coarsened coordinates."""
    jpeg_bytes = create_synthetic_jpeg_no_gps()
    files = {"file": ("query.jpg", jpeg_bytes, "image/jpeg")}
    data = {"owner_confirmed": "false", "mode": "fast"}

    resp = client.post("/locate", files=files, data=data)
    assert resp.status_code == 200
    res = resp.json()

    # The API output must enforce city/region/country granularity
    assert res["granularity"] in ["city", "region", "country"]

    # Maximum decimals allowed for coarse resolutions is 2 (city level)
    max_decimals = (
        2 if res["granularity"] == "city" else (1 if res["granularity"] == "region" else 0)
    )

    best_lat = res["best"]["lat"]
    best_lon = res["best"]["lon"]

    assert round(best_lat, max_decimals) == pytest.approx(best_lat, abs=1e-5), (
        f"Latitude {best_lat} exceeds allowed precision for {res['granularity']}"
    )
    assert round(best_lon, max_decimals) == pytest.approx(best_lon, abs=1e-5), (
        f"Longitude {best_lon} exceeds allowed precision for {res['granularity']}"
    )

    for cand in res["candidates"]:
        clat = cand["lat"]
        clon = cand["lon"]
        assert round(clat, max_decimals) == pytest.approx(clat, abs=1e-5)
        assert round(clon, max_decimals) == pytest.approx(clon, abs=1e-5)
