#!/usr/bin/env python3
"""Phase 0 Demonstration Script: H3 Grid, Schemas, and Configuration."""

import sys
from pathlib import Path

# Ensure repo root is on python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from geolocator.grid.cells import (
    cell_to_point,
    get_children,
    get_neighbors,
    get_parent,
    haversine_distance,
    point_to_cell,
)
from geolocator.grid.priors import SpatialPrior
from geolocator.schemas import (
    Candidate,
    Coordinate,
    Evidence,
    GranularityLevel,
    HeatmapCell,
    Prediction,
)


def main():
    print("=" * 60)
    print(" GEOLOCATOR SYSTEM - PHASE 0 VERIFICATION DEMO")
    print("=" * 60)

    # 1. Load configuration
    config_path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    print(f"\n[1] Configuration Loaded from {config_path.name}")
    print(f"    - Offline Baseline: {config['pipeline']['offline_baseline']}")
    print(f"    - Conformal Alpha:  {config['pipeline']['conformal_alpha']} (Coverage: 90%)")
    print(f"    - Default H3 Res:   {config['grid']['default_res']}")

    # 2. Geodesic distance calculation
    places = {
        "New York": (40.7128, -74.0060),
        "London": (51.5074, -0.1278),
        "Tokyo": (35.6895, 139.6917),
        "Paris": (48.8566, 2.3522),
    }

    print("\n[2] Haversine Great Circle Distances:")
    d_lon_par = haversine_distance(*places["London"], *places["Paris"])
    d_ny_tok = haversine_distance(*places["New York"], *places["Tokyo"])
    print(f"    - London -> Paris:   {d_lon_par:.2f} km")
    print(f"    - New York -> Tokyo: {d_ny_tok:.2f} km")

    # 3. Hierarchical H3 Cell Indexing
    target_name = "Paris"
    target_lat, target_lon = places[target_name]
    res4_cell = point_to_cell(target_lat, target_lon, 4)
    res2_parent = get_parent(res4_cell, 2)
    res5_children = get_children(res4_cell, 5)
    neighbors_ring1 = get_neighbors(res4_cell, ring=1)

    c_lat, c_lon = cell_to_point(res4_cell)

    print(f"\n[3] H3 Spatial Indexing for {target_name} ({target_lat}, {target_lon}):")
    print(f"    - Cell ID (res 4):   {res4_cell}")
    print(f"    - Cell Centroid:     ({c_lat:.4f}, {c_lon:.4f})")
    print(f"    - Parent ID (res 2): {res2_parent}")
    print(f"    - Children Count:    {len(res5_children)} at resolution 5")
    print(f"    - Ring-1 Neighbors:  {len(neighbors_ring1)} cells")

    # 4. Spatial Prior Distribution
    prior = SpatialPrior(resolution=4)
    deep_ocean_cell = point_to_cell(0.0, -150.0, 4)  # Central Pacific
    candidate_cells = [res4_cell, deep_ocean_cell]
    dist = prior.compute_prior_distribution(candidate_cells)

    print("\n[4] Spatial Prior Evaluation (Land vs Ocean):")
    print(f"    - {target_name} Cell Log-Prior: {prior.get_log_prior(res4_cell):.2f}")
    print(f"    - Deep Ocean Cell Log-Prior: {prior.get_log_prior(deep_ocean_cell):.2f}")
    print(
        f"    - Normalized Probability:    {target_name}={dist[0] * 100:.1f}%, Deep Ocean={dist[1] * 100:.1f}%"
    )

    # 5. Core Pydantic Schemas Validation
    prediction = Prediction(
        best=Coordinate(lat=target_lat, lon=target_lon),
        address=f"{target_name}, France",
        candidates=[
            Candidate(
                lat=target_lat, lon=target_lon, prob=0.92, source="fusion", cell_id=res4_cell
            ),
        ],
        heatmap=[
            HeatmapCell(cell_id=res4_cell, prob=0.92, lat=c_lat, lon=c_lon),
        ],
        confidence_radius_km=18.5,
        confidence_level=0.90,
        granularity=GranularityLevel.CITY,
        evidences=[
            Evidence(
                name="geoclip",
                description="Visual feature embedding matched Western Europe",
                weight=0.8,
            )
        ],
        warnings=["ML-only prediction: approximate location."],
    )

    print("\n[5] Pydantic Domain Model Instantiation & Validation:")
    print(f"    - Best Coordinate:   {prediction.best.lat}, {prediction.best.lon}")
    print(f"    - Address:           {prediction.address}")
    print(
        f"    - Uncertainty Radius:{prediction.confidence_radius_km} km (Conformal 90% [PLACEHOLDER - learned in Phase 4])"
    )
    print(f"    - Granularity Policy:{prediction.granularity.value}")
    print(f"    - Evidences Count:   {len(prediction.evidences)}")

    print("\n" + "=" * 60)
    print(" ALL PHASE 0 COMPONENTS VERIFIED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
