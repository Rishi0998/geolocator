"""API endpoint tests using FastAPI TestClient."""

import pytest
from fastapi.testclient import TestClient

from geolocator.api.main import app
from tests.helpers import create_synthetic_jpeg_no_gps, create_synthetic_jpeg_with_gps

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "healthy", "service": "geolocator-api"}


def test_config_endpoint():
    resp = client.get("/config")
    assert resp.status_code == 200
    data = resp.json()
    assert data["max_upload_size_mb"] == 25
    assert "image/jpeg" in data["allowed_mime_types"]


def test_locate_endpoint_with_exif():
    jpeg_bytes = create_synthetic_jpeg_with_gps(51.5074, -0.1278)  # London
    files = {"file": ("test.jpg", jpeg_bytes, "image/jpeg")}
    data = {"owner_confirmed": "true", "mode": "accurate"}

    resp = client.post("/locate", files=files, data=data)
    assert resp.status_code == 200
    result = resp.json()

    assert result["granularity"] == "exact"
    assert result["granularity_reason"] == "exif_exact"
    assert result["confidence_level"] == 1.0
    assert result["confidence_radius_km"] == 0.05  # Documented default (50 meters)
    assert result["best"]["lat"] == pytest.approx(51.5074, abs=1e-3)
    assert result["best"]["lon"] == pytest.approx(-0.1278, abs=1e-3)
    assert any(e["name"] == "exif" for e in result["evidences"])


def test_locate_endpoint_with_exif_positioning_error():
    # 25 meters positioning error specified in EXIF tag 31
    jpeg_bytes = create_synthetic_jpeg_with_gps(40.7128, -74.0060, positioning_error_meters=25.0)
    files = {"file": ("test_ny.jpg", jpeg_bytes, "image/jpeg")}
    data = {"owner_confirmed": "true", "mode": "accurate"}

    resp = client.post("/locate", files=files, data=data)
    assert resp.status_code == 200
    result = resp.json()

    assert result["granularity"] == "exact"
    assert result["granularity_reason"] == "exif_exact"
    assert result["confidence_radius_km"] == pytest.approx(0.025, abs=1e-4)


def test_locate_endpoint_without_gps_coarsens_coordinates_in_json():
    """Verify that when GPS is absent and owner permission is False, API JSON contains coarse coordinates."""
    jpeg_bytes = create_synthetic_jpeg_no_gps()
    files = {"file": ("scene.jpg", jpeg_bytes, "image/jpeg")}
    data = {"owner_confirmed": "false", "mode": "accurate"}

    resp = client.post("/locate", files=files, data=data)
    assert resp.status_code == 200
    result = resp.json()

    # Granularity must be coarsen to city, region, or country
    assert result["granularity"] in ["city", "region", "country"]
    assert result["granularity_reason"] in ["privacy", "low_confidence"]

    # EXIF must NOT be listed in actionable evidences when GPS was absent
    evidence_names = [e["name"] for e in result["evidences"]]
    assert "exif" not in evidence_names, f"EXIF should not be in evidences: {evidence_names}"

    # Best coordinate must be rounded to coarse precision (maximum 2 decimals for city)
    best_lat = result["best"]["lat"]
    best_lon = result["best"]["lon"]
    assert round(best_lat, 2) == pytest.approx(best_lat, abs=1e-5), (
        f"Latitude {best_lat} was not properly coarsened for privacy"
    )
    assert round(best_lon, 2) == pytest.approx(best_lon, abs=1e-5), (
        f"Longitude {best_lon} was not properly coarsened for privacy"
    )

    # All candidate locations must also be coarsened
    for cand in result["candidates"]:
        clat = cand["lat"]
        clon = cand["lon"]
        assert round(clat, 2) == pytest.approx(clat, abs=1e-5)
        assert round(clon, 2) == pytest.approx(clon, abs=1e-5)

    # Warnings must reflect privacy / low_confidence
    assert any("approximate" in w.lower() for w in result["warnings"])


def test_locate_unsupported_media():
    files = {"file": ("test.txt", b"not an image", "text/plain")}
    resp = client.post("/locate", files=files)
    assert resp.status_code == 415
