"""Spatial prior distributions over H3 geographic cells with vector land mask."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from geolocator.grid.cells import cell_to_point

try:
    from shapely.geometry import Point, Polygon
    from shapely.prepared import prep

    _HAS_SHAPELY = True
except ImportError:
    _HAS_SHAPELY = False

# Deep oceanic polygons where human presence / terrestrial photos are virtually zero
OCEAN_BASINS = [
    # Equatorial & Tropical Pacific Basin
    [(-175.0, -10.0), (-110.0, -10.0), (-110.0, 10.0), (-175.0, 10.0)],
    # North Pacific Basin (excluding Hawaiian archipelago: ~18-23N, 154-161W)
    [(-175.0, 10.0), (-165.0, 10.0), (-165.0, 18.0), (-175.0, 18.0)],
    [(-175.0, 24.0), (-150.0, 24.0), (-135.0, 48.0), (-175.0, 48.0)],
    [(-150.0, 10.0), (-130.0, 10.0), (-130.0, 30.0), (-150.0, 30.0)],
    # South Pacific Basin
    [(-160.0, -50.0), (-90.0, -50.0), (-90.0, -10.0), (-160.0, -10.0)],
    # Mid-Atlantic Trench (excluding Azores 36-40N, 25-32W and Canaries 27-30N, 13-19W)
    [(-45.0, 0.0), (-25.0, 0.0), (-25.0, 25.0), (-45.0, 25.0)],
    [(-48.0, -45.0), (-20.0, -45.0), (-20.0, -10.0), (-48.0, -10.0)],
    # Southern Indian Ocean
    [(65.0, -48.0), (105.0, -48.0), (105.0, -18.0), (65.0, -18.0)],
]

_PREPARED_OCEAN_POLYGONS: Optional[List[Any]] = None


def _get_prepared_ocean_polygons():
    global _PREPARED_OCEAN_POLYGONS
    if _PREPARED_OCEAN_POLYGONS is None and _HAS_SHAPELY:
        _PREPARED_OCEAN_POLYGONS = [prep(Polygon(coords)) for coords in OCEAN_BASINS]
    return _PREPARED_OCEAN_POLYGONS


def is_approximate_land(lat: float, lon: float) -> bool:
    """Check whether coordinate is on land using Shapely vector polygons with non-zero ocean probability."""
    # Polar ice caps / Antarctica
    if lat < -60.0:
        return True

    # Check Shapely prepared polygons if available
    if _HAS_SHAPELY:
        pt = Point(lon, lat)
        polys = _get_prepared_ocean_polygons()
        if polys:
            for p in polys:
                if p.contains(pt):
                    return False
            return True

    # Fallback bounding box heuristics if shapely unavailable
    if -45.0 < lat < 50.0 and -170.0 < lon < -125.0:
        if 18.0 <= lat <= 23.0 and -161.0 <= lon <= -154.0:
            return True  # Hawaii
        return False

    if -55.0 < lat < 0.0 and -140.0 < lon < -80.0:
        return False

    if -30.0 < lat < 45.0 and -45.0 < lon < -20.0:
        if 25.0 <= lat <= 40.0 and -32.0 <= lon <= -13.0:
            return True  # Azores / Canaries
        return False

    if -50.0 < lat < -15.0 and 60.0 < lon < 100.0:
        return False

    return True


class SpatialPrior:
    """Manages spatial prior log-probabilities over H3 cells."""

    def __init__(self, resolution: int = 4):
        self.resolution = resolution
        self._cache: Dict[str, float] = {}

    def get_log_prior(self, cell_id: str) -> float:
        """Compute the prior log-probability for a given H3 cell."""
        if cell_id in self._cache:
            return self._cache[cell_id]

        lat, lon = cell_to_point(cell_id)

        # Vector land mask check
        on_land = is_approximate_land(lat, lon)
        # Deep open ocean penalty: log_prob = -6.0 (~400x lower prior, but strictly above zero)
        log_prob = 0.0 if on_land else -6.0

        # Polar latitude attenuation
        if abs(lat) > 75.0:
            log_prob -= 3.0

        self._cache[cell_id] = log_prob
        return log_prob

    def compute_prior_distribution(self, cells: List[str]) -> np.ndarray:
        """Compute normalized prior probability distribution over a list of cells."""
        log_p = np.array([self.get_log_prior(c) for c in cells], dtype=np.float64)
        # Shift for numerical stability in softmax
        log_p -= np.max(log_p)
        probs = np.exp(log_p)
        norm = np.sum(probs)
        if norm > 0:
            probs /= norm
        return probs
