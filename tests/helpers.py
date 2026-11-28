"""Test helper functions and synthetic fixtures."""

from __future__ import annotations

import io
from typing import Optional

from PIL import Image


def create_synthetic_jpeg_with_gps(
    lat: float, lon: float, positioning_error_meters: Optional[float] = None
) -> bytes:
    """Create in-memory JPEG with embedded GPS EXIF tags and optional positioning error."""
    img = Image.new("RGB", (64, 64), color="blue")
    exif_obj = img.getexif()

    lat_ref = "N" if lat >= 0 else "S"
    lon_ref = "E" if lon >= 0 else "W"
    abs_lat = abs(lat)
    abs_lon = abs(lon)

    lat_deg = int(abs_lat)
    lat_min = int((abs_lat - lat_deg) * 60)
    lat_sec = float((abs_lat - lat_deg - lat_min / 60) * 3600)

    lon_deg = int(abs_lon)
    lon_min = int((abs_lon - lon_deg) * 60)
    lon_sec = float((abs_lon - lon_deg - lon_min / 60) * 3600)

    # 34853 is GPSInfo IFD
    gps_dict = {
        1: lat_ref,
        2: (lat_deg, lat_min, lat_sec),
        3: lon_ref,
        4: (lon_deg, lon_min, lon_sec),
    }
    if positioning_error_meters is not None:
        gps_dict[31] = positioning_error_meters

    exif_obj[34853] = gps_dict

    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif_obj)
    return buf.getvalue()


def create_synthetic_jpeg_no_gps() -> bytes:
    """Create in-memory JPEG with camera metadata but no GPS tags."""
    img = Image.new("RGB", (64, 64), color="green")
    exif_obj = img.getexif()
    exif_obj[271] = "Sony"  # Make
    exif_obj[272] = "A7 IV"  # Model
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif_obj)
    return buf.getvalue()
