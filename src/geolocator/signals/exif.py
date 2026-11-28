"""EXIF GPS and camera metadata extraction signal."""

from __future__ import annotations

import io
from typing import Any, Dict, Optional, Tuple

from PIL import ExifTags, Image

from geolocator.schemas import Context, Coordinate, Evidence, ImageBundle, SignalResult


def _convert_dms_to_decimal(dms: Any, ref: str) -> Optional[float]:
    """Convert degrees, minutes, seconds tuple or rational to signed decimal degrees."""
    if not dms or len(dms) < 3:
        return None
    try:
        deg = float(dms[0])
        minute = float(dms[1])
        sec = float(dms[2])
        dec = deg + (minute / 60.0) + (sec / 3600.0)
        if ref.upper() in ["S", "W"]:
            dec = -dec
        return dec
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def extract_exif_metadata(image_bytes: bytes) -> Dict[str, Any]:
    """Extract and decode raw EXIF tags from image bytes."""
    metadata: Dict[str, Any] = {}
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            exif_data = img.getexif()
            if not exif_data:
                return metadata

            # Primary EXIF tags
            for tag_id, value in exif_data.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                metadata[tag_name] = value

            # GPS IFD
            gps_ifd = None
            if hasattr(ExifTags, "IFD") and hasattr(ExifTags.IFD, "GPSInfo"):
                try:
                    gps_ifd = exif_data.get_ifd(ExifTags.IFD.GPSInfo)
                except Exception:
                    gps_ifd = None

            if gps_ifd:
                gps_dict: Dict[str, Any] = {}
                for g_tag, g_val in gps_ifd.items():
                    name = ExifTags.GPSTAGS.get(g_tag, str(g_tag))
                    gps_dict[name] = g_val
                metadata["GPSInfo"] = gps_dict
    except Exception:
        pass
    return metadata


def parse_gps_coordinates(exif_dict: Dict[str, Any]) -> Optional[Tuple[Coordinate, Dict[str, Any]]]:
    """Parse, validate, and return exact GPS Coordinate from decoded EXIF dict."""
    gps_info = exif_dict.get("GPSInfo")
    if not isinstance(gps_info, dict):
        return None

    lat_dms = gps_info.get("GPSLatitude")
    lat_ref = gps_info.get("GPSLatitudeRef", "N")
    lon_dms = gps_info.get("GPSLongitude")
    lon_ref = gps_info.get("GPSLongitudeRef", "E")

    if not lat_dms or not lon_dms:
        return None

    lat = _convert_dms_to_decimal(lat_dms, lat_ref)
    lon = _convert_dms_to_decimal(lon_dms, lon_ref)

    if lat is None or lon is None:
        return None

    # Sanity checks: within physical boundaries and reject null island (0, 0)
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    if abs(lat) < 1e-4 and abs(lon) < 1e-4:
        return None

    raw_details: Dict[str, Any] = {
        "latitude": lat,
        "longitude": lon,
        "altitude": str(gps_info.get("GPSAltitude", "")),
        "timestamp": str(exif_dict.get("DateTimeOriginal", exif_dict.get("DateTime", ""))),
        "camera_make": str(exif_dict.get("Make", "")),
        "camera_model": str(exif_dict.get("Model", "")),
    }

    return Coordinate(lat=lat, lon=lon), raw_details


async def run(image: ImageBundle, ctx: Context) -> SignalResult:
    """Evaluate image EXIF headers for authentic GPS tags and camera metadata."""
    metadata = extract_exif_metadata(image.data)
    gps_result = parse_gps_coordinates(metadata)

    if gps_result:
        coord, details = gps_result
        evidence = Evidence(
            name="exif",
            description=(
                f"Authentic GPS coordinates extracted from camera EXIF tags. "
                f"Device: {details.get('camera_make', '')} {details.get('camera_model', '')}".strip()
            ),
            weight=1.0,
            raw_output=details,
        )
        return SignalResult(
            name="exif",
            evidence=evidence,
            exact_coordinate=coord,
            cell_log_probs=None,
        )

    # No GPS tags present
    camera_make = metadata.get("Make", "")
    camera_model = metadata.get("Model", "")
    timestamp = metadata.get("DateTimeOriginal", metadata.get("DateTime", ""))
    non_gps_details = {
        "camera": f"{camera_make} {camera_model}".strip(),
        "timestamp": str(timestamp),
    }

    evidence = Evidence(
        name="exif",
        description="No GPS tags present in image EXIF headers.",
        weight=0.0,
        raw_output=non_gps_details,
    )
    return SignalResult(
        name="exif",
        evidence=evidence,
        exact_coordinate=None,
        cell_log_probs=None,
    )
