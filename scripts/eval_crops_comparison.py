#!/usr/bin/env python3
"""Evaluate fast mode (1 crop) vs accurate mode (6 crops) on holdout images."""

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
TARGETS = [
    {
        "filename": "tokyo_plane.jpeg",
        "expected_region": "Tokyo area",
        "center_lat": 35.6895,
        "center_lon": 139.6917,
    },
    {
        "filename": "nysc_manhattan.jpeg",
        "expected_region": "New York City (Manhattan)",
        "center_lat": 40.7580,
        "center_lon": -73.9855,
    },
]


async def run_comparison():
    os.environ["GEOCLIP_MODE"] = "real"
    pipeline = GeolocationPipeline()

    print("=" * 80)
    print(" CROP COUNT EVALUATION: FAST (1 CROP) VS ACCURATE (6 CROPS)")
    print("=" * 80)

    comparison_results = []

    for target in TARGETS:
        img_path = HOLDOUT_DIR / target["filename"]
        img_bytes = img_path.read_bytes()

        print(f"\nTarget: {target['filename']} ({target['expected_region']})")

        # 1. Fast Mode (1 crop)
        t0 = time.perf_counter()
        pred_fast = await pipeline.locate(
            img_bytes,
            Context(owner_confirmed=False, mode=PipelineMode.FAST, multi_crop_count=1),
        )
        fast_latency_ms = (time.perf_counter() - t0) * 1000
        fast_dist_km = haversine_distance(
            pred_fast.best.lat, pred_fast.best.lon, target["center_lat"], target["center_lon"]
        )

        print("  [FAST - 1 Crop]:")
        print(
            f"    - Latency:         {fast_latency_ms:.1f} ms (Inference: {pred_fast.timings.get('inference_ms', 0):.1f} ms)"
        )
        print(f"    - Best Guess:      ({pred_fast.best.lat}, {pred_fast.best.lon})")
        print(f"    - Dist to Expected:{fast_dist_km:.1f} km")
        print(
            f"    - Top-1 Prob:      {pred_fast.candidates[0].prob * 100:.2f}% (Source: {pred_fast.candidates[0].source})"
        )

        # 2. Accurate Mode (6 crops)
        t1 = time.perf_counter()
        pred_acc = await pipeline.locate(
            img_bytes,
            Context(owner_confirmed=False, mode=PipelineMode.ACCURATE, multi_crop_count=6),
        )
        acc_latency_ms = (time.perf_counter() - t1) * 1000
        acc_dist_km = haversine_distance(
            pred_acc.best.lat, pred_acc.best.lon, target["center_lat"], target["center_lon"]
        )

        print("  [ACCURATE - 6 Crops]:")
        print(
            f"    - Latency:         {acc_latency_ms:.1f} ms (Inference: {pred_acc.timings.get('inference_ms', 0):.1f} ms)"
        )
        print(f"    - Best Guess:      ({pred_acc.best.lat}, {pred_acc.best.lon})")
        print(f"    - Dist to Expected:{acc_dist_km:.1f} km")
        print(
            f"    - Top-1 Prob:      {pred_acc.candidates[0].prob * 100:.2f}% (Source: {pred_acc.candidates[0].source})"
        )
        print(
            f"    - Speedup Factor:  {acc_latency_ms / max(fast_latency_ms, 1.0):.1f}x slower for 6 crops"
        )

        comparison_results.append(
            {
                "filename": target["filename"],
                "expected_region": target["expected_region"],
                "fast_1_crop": {
                    "latency_ms": round(fast_latency_ms, 1),
                    "inference_ms": pred_fast.timings.get("inference_ms", 0),
                    "dist_km_to_expected": round(float(fast_dist_km), 1),
                    "top1_prob": pred_fast.candidates[0].prob,
                },
                "accurate_6_crops": {
                    "latency_ms": round(acc_latency_ms, 1),
                    "inference_ms": pred_acc.timings.get("inference_ms", 0),
                    "dist_km_to_expected": round(float(acc_dist_km), 1),
                    "top1_prob": pred_acc.candidates[0].prob,
                },
            }
        )

    out_file = HOLDOUT_DIR / "crop_count_comparison.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(comparison_results, f, indent=2)
    print(f"\nSaved comparison to {out_file}")


if __name__ == "__main__":
    asyncio.run(run_comparison())
