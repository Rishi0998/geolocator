"""Spatial prior distributions over H3 geographic cells."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from geolocator.grid.cells import cell_to_point


def is_approximate_land(lat: float, lon: float) -> bool:
    """Fast, dependency-free heuristic check whether coordinate is likely on land.

    Down-weights deep mid-ocean regions (Pacific, South Atlantic, Southern Ocean)
    when high-resolution raster masks are not available in offline baseline mode.
    """
    # Polar ice caps / Antarctica
    if lat < -60.0:
        return True  # Antarctica landmass

    # Deep Pacific Ocean basin
    if -45.0 < lat < 50.0 and -170.0 < lon < -125.0:
        # Exclude Hawaii approximate box
        if 18.0 <= lat <= 23.0 and -161.0 <= lon <= -154.0:
            return True
        return False

    # Deep South Pacific
    if -55.0 < lat < 0.0 and -140.0 < lon < -80.0:
        return False

    # Mid-Atlantic Ocean trench
    if -30.0 < lat < 45.0 and -45.0 < lon < -20.0:
        # Exclude Azores / Canary Islands
        if 25.0 <= lat <= 40.0 and -32.0 <= lon <= -13.0:
            return True
        return False

    # Southern Indian Ocean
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

        # Baseline: Land mask penalty
        on_land = is_approximate_land(lat, lon)
        log_prob = 0.0 if on_land else -6.0  # ~400x lower prior for deep open ocean

        # Latitude attenuation (extremely sparse human presence at extreme polar latitudes)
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
