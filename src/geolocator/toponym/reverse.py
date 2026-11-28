"""Reverse geocoding with local SQLite caching and offline fallback."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Optional
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from geolocator.schemas import Coordinate, GranularityLevel

logger = logging.getLogger("geolocator.toponym.reverse")
DEFAULT_DB_PATH = Path("./data/geolocator.db")


class ReverseGeocoder:
    """Manages address resolution with SQLite cache and strict rate-limited Nominatim access."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._last_request_time: float = 0.0
        self._rate_limit_interval_sec: float = 1.0  # Respect OSM Nominatim 1 request/second policy
        self._init_db()

    def _init_db(self) -> None:
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS geocode_cache (
                        lat_key REAL,
                        lon_key REAL,
                        address TEXT,
                        created_at REAL,
                        PRIMARY KEY (lat_key, lon_key)
                    )
                    """
                )
        finally:
            conn.close()

    def _cache_get(self, lat: float, lon: float) -> Optional[str]:
        lat_key = round(lat, 3)
        lon_key = round(lon, 3)
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT address FROM geocode_cache WHERE lat_key = ? AND lon_key = ?",
                (lat_key, lon_key),
            )
            row = cursor.fetchone()
            return row[0] if row else None
        finally:
            conn.close()

    def _cache_set(self, lat: float, lon: float, address: str) -> None:
        lat_key = round(lat, 3)
        lon_key = round(lon, 3)
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO geocode_cache (lat_key, lon_key, address, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (lat_key, lon_key, address, time.time()),
                )
        finally:
            conn.close()

    def reverse_geocode(
        self,
        coord: Coordinate,
        granularity: GranularityLevel = GranularityLevel.CITY,
        offline: bool = False,
    ) -> str:
        """Resolve coordinate to human-readable address respecting privacy granularity."""
        # 1. Check local cache
        cached = self._cache_get(coord.lat, coord.lon)
        if cached:
            logger.info(
                "Reverse geocoding path: cache (key: %.3f, %.3f)",
                round(coord.lat, 3),
                round(coord.lon, 3),
            )
            return self._format_granularity(cached, granularity)

        # 2. Offline fallback
        if offline:
            logger.info("Reverse geocoding path: offline fallback")
            return self._format_offline_address(coord, granularity)

        # 3. Query OpenStreetMap Nominatim with polite rate limiting and timeout
        # Enforce minimum 1.0s gap between consecutive requests
        now = time.time()
        time_since_last = now - self._last_request_time
        if time_since_last < self._rate_limit_interval_sec:
            time.sleep(self._rate_limit_interval_sec - time_since_last)
        self._last_request_time = time.time()

        try:
            params = {
                "format": "jsonv2",
                "lat": coord.lat,
                "lon": coord.lon,
                "zoom": 18
                if granularity in [GranularityLevel.EXACT, GranularityLevel.STREET]
                else 10,
                "addressdetails": 1,
            }
            url = f"https://nominatim.openstreetmap.org/reverse?{urlencode(params)}"
            req = Request(
                url,
                headers={
                    "User-Agent": "GeolocatorProduction/0.1 (research@local; contact@geolocator.local)"
                },
            )

            with urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                display_name = data.get("display_name", "")
                if display_name:
                    logger.info("Reverse geocoding path: network (Nominatim live query)")
                    self._cache_set(coord.lat, coord.lon, display_name)
                    return self._format_granularity(display_name, granularity)
        except (URLError, TimeoutError, json.JSONDecodeError, Exception):
            pass

        logger.info("Reverse geocoding path: offline fallback (network failure or empty response)")
        return self._format_offline_address(coord, granularity)

    def _format_granularity(self, full_address: str, granularity: GranularityLevel) -> str:
        """Truncate street details if user has not authorized street-level output."""
        parts = [p.strip() for p in full_address.split(",") if p.strip()]
        if not parts:
            return full_address

        if granularity in [GranularityLevel.EXACT, GranularityLevel.STREET]:
            return ", ".join(parts[:4])
        elif granularity == GranularityLevel.CITY:
            # Skip house number and immediate street name
            return ", ".join(parts[-4:]) if len(parts) >= 4 else ", ".join(parts)
        elif granularity == GranularityLevel.REGION:
            return ", ".join(parts[-3:]) if len(parts) >= 3 else ", ".join(parts)
        elif granularity == GranularityLevel.COUNTRY:
            return parts[-1]
        return full_address

    def _format_offline_address(self, coord: Coordinate, granularity: GranularityLevel) -> str:
        lat_dir = "N" if coord.lat >= 0 else "S"
        lon_dir = "E" if coord.lon >= 0 else "W"
        if granularity in [GranularityLevel.EXACT, GranularityLevel.STREET]:
            return f"{abs(coord.lat):.5f}° {lat_dir}, {abs(coord.lon):.5f}° {lon_dir}"
        return (
            f"{abs(coord.lat):.2f}° {lat_dir}, {abs(coord.lon):.2f}° {lon_dir} (Approximate Region)"
        )
