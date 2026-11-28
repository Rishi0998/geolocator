#!/usr/bin/env python3
"""Run real-mode GeoCLIP baseline on holdout set and generate baseline_phase1.json."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

# Add repo root to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geolocator.grid.cells import haversine_distance
from geolocator.pipeline import GeolocationPipeline
from geolocator.schemas import Context, PipelineMode

HOLDOUT_DIR = Path("./data/holdout")
OUTPUT_PATH = HOLDOUT_DIR / "baseline_phase1.json"

TARGETS = [
    {
        "filename": "tokyo_plane.jpeg",
        "expected_country": "Japan",
        "expected_region": "Tokyo area",
        "expected_lat": 35.6895,
        "expected_lon": 139.6917,
        "notes": "Vintage photo with yellow trainer plane and Japanese signage",
    },
    {
        "filename": "nysc_manhattan.jpeg",
        "expected_country": "United States",
        "expected_region": "New York City (Manhattan)",
        "expected_lat": 40.7580,
        "expected_lon": -73.9855,
        "notes": "Glass/concrete building with red NYSC storefront in Manhattan",
    },
]


async def run_baseline():
    os.environ["GEOCLIP_MODE"] = "real"
    print("=" * 65)
    print(" EVALUATING PHASE 1 REAL-MODE BASELINE ON HOLDOUT SET")
    print("=" * 65)

    pipeline = GeolocationPipeline()
    results = []

    for target in TARGETS:
        img_path = HOLDOUT_DIR / target["filename"]
        if not img_path.exists():
            print(f"Error: {img_path} not found!")
            continue

        print(f"\nProcessing {target['filename']} ({target['expected_region']})...")
        img_bytes = img_path.read_bytes()

        t0 = time.perf_counter()
        pred = await pipeline.locate(
            img_bytes,
            Context(owner_confirmed=False, mode=PipelineMode.ACCURATE),
        )
        latency_ms = (time.perf_counter() - t0) * 1000

        # Compute distance for candidates
        candidates_out = []
        for rank, cand in enumerate(pred.candidates, start=1):
            dist_km = haversine_distance(
                cand.lat, cand.lon, target["expected_lat"], target["expected_lon"]
            )
            candidates_out.append(
                {
                    "rank": rank,
                    "lat": cand.lat,
                    "lon": cand.lon,
                    "prob": cand.prob,
                    "source": cand.source,
                    "distance_km_to_expected": round(float(dist_km), 2),
                }
            )

        best_dist_km = haversine_distance(
            pred.best.lat, pred.best.lon, target["expected_lat"], target["expected_lon"]
        )

        entry = {
            "filename": target["filename"],
            "expected": {
                "country": target["expected_country"],
                "region": target["expected_region"],
                "center_lat": target["expected_lat"],
                "center_lon": target["expected_lon"],
            },
            "latency_ms": round(latency_ms, 2),
            "timings": pred.timings,
            "granularity": pred.granularity.value,
            "granularity_reason": pred.granularity_reason.value,
            "confidence_radius_km": pred.confidence_radius_km,
            "best_prediction": {
                "lat": pred.best.lat,
                "lon": pred.best.lon,
                "address": pred.address,
                "distance_km_to_expected": round(float(best_dist_km), 2),
            },
            "top_candidates": candidates_out,
            "evidences": [
                {
                    "name": ev.name,
                    "description": ev.description,
                    "weight": ev.weight,
                    "raw_output": ev.raw_output,
                }
                for ev in pred.evidences
            ],
            "warnings": pred.warnings,
        }
        results.append(entry)

        print(f"  - Latency: {latency_ms:.1f} ms")
        print(f"  - Best: ({pred.best.lat}, {pred.best.lon})")
        print(f"  - Distance to expected center: {best_dist_km:.1f} km")
        print(f"  - Granularity: {pred.granularity.value} ({pred.granularity_reason.value})")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "phase": "phase1_baseline",
                "geoclip_mode": "real",
                "timestamp": time.time(),
                "holdout_results": results,
            },
            f,
            indent=2,
        )

    print(f"\nSaved baseline results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    asyncio.run(run_baseline())
