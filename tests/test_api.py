"""API endpoint tests using FastAPI TestClient."""

import pytest
from fastapi.testclient import TestClient

from geolocator.api.main import app
from tests.helpers import create_synthetic_jpeg_with_gps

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
    assert result["confidence_level"] == 1.0
    assert result["best"]["lat"] == pytest.approx(51.5074, abs=1e-3)
    assert result["best"]["lon"] == pytest.approx(-0.1278, abs=1e-3)


def test_locate_unsupported_media():
    files = {"file": ("test.txt", b"not an image", "text/plain")}
    resp = client.post("/locate", files=files)
    assert resp.status_code == 415
