"""Hierarchical spatial grid utilities using Uber H3 and geodesics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

if TYPE_CHECKING:
    from geolocator.schemas import Candidate

import numpy as np

try:
    import h3

    _HAS_H3 = True
except ImportError:
    _HAS_H3 = False

EARTH_RADIUS_KM = 6371.0088


def haversine_distance(
    lat1: float | np.ndarray,
    lon1: float | np.ndarray,
    lat2: float | np.ndarray,
    lon2: float | np.ndarray,
) -> float | np.ndarray:
    """Compute Great Circle distance between two points in kilometers using Haversine formula."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    delta_phi = np.radians(lat2 - lat1)
    delta_lambda = np.radians(lon2 - lon1)

    a = np.sin(delta_phi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return EARTH_RADIUS_KM * c


def point_to_cell(lat: float, lon: float, resolution: int = 4) -> str:
    """Map latitude and longitude coordinate to H3 hexagonal cell index."""
    if not _HAS_H3:
        raise RuntimeError("h3 library is required for spatial indexing.")

    # Support both H3 v4 and v3 APIs
    if hasattr(h3, "latlng_to_cell"):
        return h3.latlng_to_cell(lat, lon, resolution)
    elif hasattr(h3, "geo_to_h3"):
        return h3.geo_to_h3(lat, lon, resolution)
    raise AttributeError("No recognized lat/lng to cell method in h3 installation.")


def cell_to_point(cell: str) -> Tuple[float, float]:
    """Calculate the geographic centroid (latitude, longitude) of an H3 cell."""
    if not _HAS_H3:
        raise RuntimeError("h3 library is required for spatial indexing.")

    if hasattr(h3, "cell_to_latlng"):
        lat, lon = h3.cell_to_latlng(cell)
        return (float(lat), float(lon))
    elif hasattr(h3, "h3_to_geo"):
        lat, lon = h3.h3_to_geo(cell)
        return (float(lat), float(lon))
    raise AttributeError("No recognized cell to lat/lng method in h3 installation.")


def get_cell_resolution(cell: str) -> int:
    """Return the H3 hierarchical resolution level (0 to 15)."""
    if hasattr(h3, "get_resolution"):
        return h3.get_resolution(cell)
    return int(cell[1], 16) if len(cell) > 1 else 0


def is_pentagon_cell(cell: str) -> bool:
    """Check if the given H3 cell is one of the 12 pentagon cells at this resolution."""
    if hasattr(h3, "is_pentagon"):
        return bool(h3.is_pentagon(cell))
    elif hasattr(h3, "h3_is_pentagon"):
        return bool(h3.h3_is_pentagon(cell))
    return False


def get_neighbors(cell: str, ring: int = 1) -> Set[str]:
    """Retrieve neighbor H3 cells at exact distance k=ring (excludes origin).

    Returns 6 neighbors for standard hexagon cells, and 5 neighbors for pentagon cells.
    """
    if not _HAS_H3:
        raise RuntimeError("h3 library is required.")

    if hasattr(h3, "grid_ring"):
        return set(h3.grid_ring(cell, ring))
    elif hasattr(h3, "hex_ring"):
        return set(h3.hex_ring(cell, ring))
    raise AttributeError("No recognized grid_ring method in h3 installation.")


def get_disk(cell: str, ring: int = 1) -> Set[str]:
    """Retrieve all cells within k-rings of distance including the origin cell."""
    if not _HAS_H3:
        raise RuntimeError("h3 library is required.")

    if hasattr(h3, "grid_disk"):
        return set(h3.grid_disk(cell, ring))
    elif hasattr(h3, "k_ring"):
        return set(h3.k_ring(cell, ring))
    raise AttributeError("No recognized grid_disk method in h3 installation.")


def get_parent(cell: str, parent_res: int) -> str:
    """Get the coarser parent cell of the given cell."""
    if hasattr(h3, "cell_to_parent"):
        return h3.cell_to_parent(cell, parent_res)
    elif hasattr(h3, "h3_to_parent"):
        return h3.h3_to_parent(cell, parent_res)
    raise AttributeError("No recognized cell_to_parent method in h3 installation.")


def get_children(cell: str, child_res: Optional[int] = None) -> List[str]:
    """Get the finer child cells of the given cell."""
    current_res = get_cell_resolution(cell)
    target_res = current_res + 1 if child_res is None else child_res

    if hasattr(h3, "cell_to_children"):
        return list(h3.cell_to_children(cell, target_res))
    elif hasattr(h3, "h3_to_children"):
        return list(h3.h3_to_children(cell, target_res))
    raise AttributeError("No recognized cell_to_children method in h3 installation.")


def cell_boundary(cell: str) -> List[Tuple[float, float]]:
    """Return polygon boundary coordinates for an H3 cell."""
    if hasattr(h3, "cell_to_boundary"):
        boundary = h3.cell_to_boundary(cell)
        return [(float(pt[0]), float(pt[1])) for pt in boundary]
    elif hasattr(h3, "h3_to_geo_boundary"):
        boundary = h3.h3_to_geo_boundary(cell)
        return [(float(pt[0]), float(pt[1])) for pt in boundary]
    raise AttributeError("No recognized cell_to_boundary method.")


def get_base_cells(resolution: int = 2) -> List[str]:
    """Generate global grid cells at a given coarse resolution."""
    if not _HAS_H3:
        raise RuntimeError("h3 is required.")

    # Get resolution 0 base cells and expand to desired resolution
    if hasattr(h3, "get_res0_cells"):
        res0 = list(h3.get_res0_cells())
    else:
        # 122 base cells in H3
        res0 = [
            point_to_cell(lat, lon, 0) for lat in range(-80, 81, 30) for lon in range(-180, 180, 45)
        ]
        res0 = list(set(res0))

    if resolution == 0:
        return res0

    cells: Set[str] = set()
    for base in res0:
        cells.update(get_children(base, resolution))
    return list(cells)


def deduplicate_source_label(source_str: str) -> str:
    """Deduplicate source signal tags combined by '+' preserving order."""
    if not source_str:
        return ""
    parts = source_str.split("+")
    seen = set()
    deduped = []
    for p in parts:
        p_clean = p.strip()
        if p_clean and p_clean not in seen:
            seen.add(p_clean)
            deduped.append(p_clean)
    return "+".join(deduped)


def spatial_nms(
    candidates: List[Candidate],
    min_distance_km: float = 200.0,
    top_k: int = 5,
) -> List[Candidate]:
    """Perform Non-Maximum Suppression (NMS) on spatial candidate locations.

    - Ensures no duplicate coordinates.
    - Suppressed candidates within min_distance_km have their probabilities summed into the cluster leader.
    - All returned candidates are at least min_distance_km apart.
    - Labels each candidate's source by the contributing signals without duplicate tags.
    """
    if not candidates:
        return []

    # Sort candidates strictly descending by posterior probability
    sorted_cands = sorted(candidates, key=lambda c: c.prob, reverse=True)
    clusters: List[Dict[str, Any]] = []

    for cand in sorted_cands:
        merged = False
        for cluster in clusters:
            lead = cluster["leader"]
            dist = float(haversine_distance(lead.lat, lead.lon, cand.lat, cand.lon))
            if dist < min_distance_km:
                # Merge into this cluster
                cluster["total_prob"] += cand.prob
                if cand.source and cand.source not in cluster["sources"]:
                    cluster["sources"].append(cand.source)
                merged = True
                break
        if not merged:
            clusters.append(
                {
                    "leader": cand,
                    "total_prob": cand.prob,
                    "sources": [cand.source] if cand.source else [],
                }
            )

    # Sort merged clusters strictly descending by total posterior probability
    clusters.sort(key=lambda cl: cl["total_prob"], reverse=True)

    output: List[Candidate] = []
    # Avoid circular import at runtime
    from geolocator.schemas import Candidate as CandClass

    for cluster in clusters[:top_k]:
        lead = cluster["leader"]
        raw_source = "+".join(cluster["sources"]) if cluster["sources"] else (lead.source or "")
        combined_source = deduplicate_source_label(raw_source)
        output.append(
            CandClass(
                lat=lead.lat,
                lon=lead.lon,
                prob=round(min(float(cluster["total_prob"]), 1.0), 4),
                source=combined_source,
                cell_id=lead.cell_id,
            )
        )

    return output
