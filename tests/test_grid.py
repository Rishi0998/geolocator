"""Tests for H3 spatial utilities, distance metrics, and spatial priors."""

import h3
import numpy as np
import pytest

from geolocator.grid.cells import (
    cell_to_point,
    get_children,
    get_neighbors,
    get_parent,
    haversine_distance,
    is_pentagon_cell,
    point_to_cell,
)
from geolocator.grid.priors import SpatialPrior


def test_haversine_distance_known_pairs():
    # London (51.5074, -0.1278) to Paris (48.8566, 2.3522) ~ 343-344 km
    d_london_paris = haversine_distance(51.5074, -0.1278, 48.8566, 2.3522)
    assert 340.0 < d_london_paris < 346.0

    # New York (40.7128, -74.0060) to Tokyo (35.6895, 139.6917) ~ 10,850 km
    d_ny_tokyo = haversine_distance(40.7128, -74.0060, 35.6895, 139.6917)
    assert 10800.0 < d_ny_tokyo < 10900.0

    # Distance to self must be 0
    assert haversine_distance(12.34, 56.78, 12.34, 56.78) == pytest.approx(0.0, abs=1e-6)


def test_haversine_vectorized():
    lats1 = np.array([51.5074, 40.7128])
    lons1 = np.array([-0.1278, -74.0060])
    lats2 = np.array([48.8566, 35.6895])
    lons2 = np.array([2.3522, 139.6917])

    dists = haversine_distance(lats1, lons1, lats2, lons2)
    assert len(dists) == 2
    assert 340.0 < dists[0] < 346.0
    assert 10800.0 < dists[1] < 10900.0


def test_point_to_cell_and_reverse():
    lat, lon = 37.7749, -122.4194  # San Francisco
    res = 4
    cell = point_to_cell(lat, lon, res)
    assert isinstance(cell, str)
    assert len(cell) > 0

    c_lat, c_lon = cell_to_point(cell)
    # Centroid should be within cell radius (~20-25 km at res 4)
    dist = haversine_distance(lat, lon, c_lat, c_lon)
    assert dist < 30.0


def test_h3_hierarchy():
    lat, lon = 48.8584, 2.2945  # Eiffel Tower
    c4 = point_to_cell(lat, lon, 4)
    c2 = get_parent(c4, 2)
    assert isinstance(c2, str)

    children_res5 = get_children(c4, 5)
    assert len(children_res5) == 7
    # One child must contain or neighbor the point
    found = any(point_to_cell(lat, lon, 5) == c for c in children_res5)
    assert found


def test_get_neighbors_hexagon():
    cell = point_to_cell(52.5200, 13.4050, 4)  # Berlin (standard hexagon)
    assert is_pentagon_cell(cell) is False

    neighbors = get_neighbors(cell, ring=1)
    # grid_ring(1) on standard hexagon returns exactly 6 neighbors (excluding origin)
    assert len(neighbors) == 6
    assert cell not in neighbors


def test_get_neighbors_pentagon():
    # In H3, each resolution level has exactly 12 pentagon cells
    res0_pentagons = [c for c in h3.get_res0_cells() if h3.is_pentagon(c)]
    assert len(res0_pentagons) == 12

    pentagon_res4 = None
    for child in h3.cell_to_children(res0_pentagons[0], 4):
        if h3.is_pentagon(child):
            pentagon_res4 = child
            break

    assert pentagon_res4 is not None
    assert is_pentagon_cell(pentagon_res4) is True

    # grid_ring(1) on pentagon cell must return exactly 5 neighbors (excluding origin)
    p_neighbors = get_neighbors(pentagon_res4, ring=1)
    assert len(p_neighbors) == 5
    assert pentagon_res4 not in p_neighbors


@pytest.mark.todo_phase2_landmask
def test_spatial_priors_and_landmask():
    prior = SpatialPrior(resolution=4)

    # Land coordinate (Paris)
    paris_cell = point_to_cell(48.8566, 2.3522, 4)
    paris_logp = prior.get_log_prior(paris_cell)
    assert paris_logp == 0.0

    # Deep Pacific Ocean (0.0, -150.0)
    ocean_cell = point_to_cell(0.0, -150.0, 4)
    ocean_logp = prior.get_log_prior(ocean_cell)
    assert ocean_logp < paris_logp  # Deep ocean is down-weighted

    # Distribution computation: ocean probability must remain strictly above zero
    cells = [paris_cell, ocean_cell]
    probs = prior.compute_prior_distribution(cells)
    assert len(probs) == 2
    assert probs[0] > probs[1]
    assert probs[1] > 0.0  # Ocean probability remains strictly positive (> 0)
    assert np.isclose(np.sum(probs), 1.0)


def test_granularity_rounding_rules_all_levels():
    """Verify coordinate rounding rules for exact, street, city, region, and country levels."""
    from geolocator.pipeline import round_coordinates_for_granularity
    from geolocator.schemas import GranularityLevel

    raw_lat = 48.8584321
    raw_lon = 2.2945678

    # EXACT: full precision preserved
    lat_exact, lon_exact = round_coordinates_for_granularity(
        raw_lat, raw_lon, GranularityLevel.EXACT
    )
    assert lat_exact == raw_lat
    assert lon_exact == raw_lon

    # STREET: 4 decimals (~11m)
    lat_street, lon_street = round_coordinates_for_granularity(
        raw_lat, raw_lon, GranularityLevel.STREET
    )
    assert lat_street == 48.8584
    assert lon_street == 2.2946

    # CITY: 2 decimals (~1.1km)
    lat_city, lon_city = round_coordinates_for_granularity(raw_lat, raw_lon, GranularityLevel.CITY)
    assert lat_city == 48.86
    assert lon_city == 2.29

    # REGION: 1 decimal (~11.1km)
    lat_reg, lon_reg = round_coordinates_for_granularity(raw_lat, raw_lon, GranularityLevel.REGION)
    assert lat_reg == 48.9
    assert lon_reg == 2.3

    # COUNTRY: 0 decimals (integer degree ~111km)
    lat_country, lon_country = round_coordinates_for_granularity(
        raw_lat, raw_lon, GranularityLevel.COUNTRY
    )
    assert lat_country == 49.0
    assert lon_country == 2.0
