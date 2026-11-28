"""Tests for ReverseGeocoder SQLite caching and Nominatim integration."""

import sqlite3
import tempfile
from pathlib import Path

from geolocator.schemas import Coordinate, GranularityLevel
from geolocator.toponym.reverse import ReverseGeocoder


def test_reverse_geocoder_real_nominatim_and_sqlite_cache():
    """Verify live Nominatim reverse geocode (network on), SQLite caching, and cache retrieval."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "test_geolocator.db"
        geocoder = ReverseGeocoder(db_path=db_path)

        # Coordinate for Eiffel Tower, Paris, France
        paris_coord = Coordinate(lat=48.8584, lon=2.2945)

        # 1. First call: Live network query to Nominatim
        address_call1 = geocoder.reverse_geocode(
            paris_coord,
            granularity=GranularityLevel.CITY,
            offline=False,
        )

        assert address_call1, "Address should not be empty"
        assert any(
            token in address_call1.lower() for token in ["paris", "france", "île-de-france"]
        ), f"Expected Paris/France in address, got: {address_call1}"

        # 2. Verify record exists in SQLite database
        lat_key = round(paris_coord.lat, 3)
        lon_key = round(paris_coord.lon, 3)
        conn = sqlite3.connect(db_path)
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT address FROM geocode_cache WHERE lat_key = ? AND lon_key = ?",
                (lat_key, lon_key),
            )
            row = cursor.fetchone()
            assert row is not None, "Coordinate was not cached in SQLite"
            cached_raw = row[0]
            assert "paris" in cached_raw.lower() or "france" in cached_raw.lower()
        finally:
            conn.close()

        # 3. Second call: Enforce offline=True to verify cache hit without network
        address_call2 = geocoder.reverse_geocode(
            paris_coord,
            granularity=GranularityLevel.CITY,
            offline=True,
        )

        print(f"\n[Nominatim Live Result]: {address_call1}")
        assert address_call2 == address_call1, (
            f"Cached address mismatch: {address_call2} != {address_call1}"
        )
