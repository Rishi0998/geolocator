#!/usr/bin/env python3
"""Phase 1 Demonstration Script: End-to-End MVP Pipeline with Follow-Up Fixes."""

import asyncio
import io
import os
import sys
import time
from pathlib import Path

# Ensure repo root is on python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from geolocator.pipeline import GeolocationPipeline
from geolocator.schemas import Context
from tests.helpers import create_synthetic_jpeg_with_gps


def main():
    print("=" * 70)
    print("  GEOLOCATOR SYSTEM - PHASE 1 MVP VERIFICATION & DEMO")
    print("=" * 70)

    pipeline = GeolocationPipeline()

    # -------------------------------------------------------------------------
    # Case 1: Photo with authentic GPS metadata and GPSHPositioningError
    # -------------------------------------------------------------------------
    print("\n[TEST 1] Testing Image WITH authentic GPS EXIF tags & Positioning Error...")
    gps_target_lat, gps_target_lon = 48.8584, 2.2945  # Eiffel Tower, Paris
    exif_jpeg = create_synthetic_jpeg_with_gps(
        gps_target_lat, gps_target_lon, positioning_error_meters=35.0
    )

    t0 = time.perf_counter()
    pred_exif = asyncio.run(pipeline.locate(exif_jpeg, Context(owner_confirmed=False)))
    exif_latency_ms = (time.perf_counter() - t0) * 1000

    print(f"    - Sub-second Latency:  {exif_latency_ms:.2f} ms (Target: < 2000 ms)")
    print(f"    - Best Guess Coord:    {pred_exif.best.lat:.4f}, {pred_exif.best.lon:.4f}")
    print(f"    - Output Granularity:  {pred_exif.granularity.value.upper()} (Exact claimed)")
    print(f"    - Granularity Reason:  {pred_exif.granularity_reason.value}")
    print(
        f"    - Confidence Radius:   ±{pred_exif.confidence_radius_km * 1000:.1f} meters (from EXIF tag 31)"
    )
    print(f"    - Top Source:          {pred_exif.candidates[0].source}")
    print(f"    - Evidences:           {[e.name for e in pred_exif.evidences]}")
    print(f"    - Address:             {pred_exif.address}")

    # -------------------------------------------------------------------------
    # Case 2: Photo WITHOUT EXIF - Mock Mode (Fast offline baseline)
    # -------------------------------------------------------------------------
    print("\n[TEST 2] Testing Image WITHOUT EXIF (GEOCLIP_MODE=mock)...")
    os.environ["GEOCLIP_MODE"] = "mock"
    plain_img = Image.new("RGB", (256, 256), color=(45, 120, 200))
    buf = io.BytesIO()
    plain_img.save(buf, format="JPEG")
    no_exif_jpeg = buf.getvalue()

    t1 = time.perf_counter()
    pred_mock = asyncio.run(pipeline.locate(no_exif_jpeg, Context(owner_confirmed=False)))
    mock_latency_ms = (time.perf_counter() - t1) * 1000

    print("    - Active GeoCLIP Mode: MOCK")
    print(f"    - Latency:             {mock_latency_ms:.2f} ms")
    print(
        f"    - Best Guess Coord:    {pred_mock.best.lat:.2f}, {pred_mock.best.lon:.2f} (Coarsened)"
    )
    print(f"    - Output Granularity:  {pred_mock.granularity.value.upper()}")
    print(f"    - Granularity Reason:  {pred_mock.granularity_reason.value}")
    print(
        f"    - Conformal Radius:    ±{pred_mock.confidence_radius_km:.1f} km [PLACEHOLDER - learned in Phase 4]"
    )
    print(f"    - Evidences Fired:     {[e.name for e in pred_mock.evidences]} (EXIF omitted)")
    print(f"    - Warnings:            {pred_mock.warnings}")

    # -------------------------------------------------------------------------
    # Case 3: Photo WITHOUT EXIF - Real Mode (CPU neural inference)
    # -------------------------------------------------------------------------
    print("\n[TEST 3] Testing Image WITHOUT EXIF (GEOCLIP_MODE=real on CPU)...")
    os.environ["GEOCLIP_MODE"] = "real"

    t2 = time.perf_counter()
    pred_real = asyncio.run(pipeline.locate(no_exif_jpeg, Context(owner_confirmed=False)))
    real_latency_ms = (time.perf_counter() - t2) * 1000

    print("    - Active GeoCLIP Mode: REAL (PyTorch CPU forward pass)")
    print(f"    - Real Neural Latency: {real_latency_ms:.2f} ms")
    print(
        f"    - Best Guess Coord:    {pred_real.best.lat:.2f}, {pred_real.best.lon:.2f} (Coarsened)"
    )
    print(f"    - Output Granularity:  {pred_real.granularity.value.upper()}")
    print(f"    - Granularity Reason:  {pred_real.granularity_reason.value}")
    print(
        f"    - Conformal Radius:    ±{pred_real.confidence_radius_km:.1f} km [PLACEHOLDER - learned in Phase 4]"
    )
    print(f"    - Candidates Count:    {len(pred_real.candidates)}")
    print(f"    - Top Candidate Prob:  {pred_real.candidates[0].prob * 100:.1f}%")
    print(f"    - Evidences Fired:     {[e.name for e in pred_real.evidences]}")
    print(
        f"    - GeoCLIP Evidence:    {pred_real.evidences[0].description if pred_real.evidences else 'None'}"
    )
    print(f"    - Address:             {pred_real.address}")
    print(f"    - Warnings:            {pred_real.warnings}")

    # -------------------------------------------------------------------------
    # Verification Assertions (Fail and exit non-zero if any invariant is broken)
    # -------------------------------------------------------------------------
    try:
        # Check 1: EXIF short-circuit latency < 2000 ms and exact reason
        assert exif_latency_ms < 2000.0, f"EXIF latency exceeded 2000 ms: {exif_latency_ms:.2f} ms"
        assert pred_exif.granularity_reason.value == "exif_exact", (
            "EXIF granularity reason mismatch"
        )
        assert pred_exif.confidence_radius_km == 0.035, "EXIF tag 31 error radius mismatch"
        assert "exif" in [e.name for e in pred_exif.evidences], (
            "EXIF evidence missing for GPS photo"
        )

        # Check 2: 'exif' not in evidences when no GPS is present
        assert "exif" not in [e.name for e in pred_mock.evidences], (
            "EXIF unexpectedly found in evidences"
        )
        assert "exif" not in [e.name for e in pred_real.evidences], (
            "EXIF unexpectedly found in real evidences"
        )

        # Check 3: Coarse coordinates rounded to at most 2 decimals for non-owner requests
        assert round(pred_mock.best.lat, 2) == pred_mock.best.lat, "Mock latitude was not coarsened"
        assert round(pred_mock.best.lon, 2) == pred_mock.best.lon, (
            "Mock longitude was not coarsened"
        )
        assert round(pred_real.best.lat, 2) == pred_real.best.lat, "Real latitude was not coarsened"
        assert round(pred_real.best.lon, 2) == pred_real.best.lon, (
            "Real longitude was not coarsened"
        )

        # Check 4: Granularity reason valid
        assert pred_mock.granularity_reason.value in ["privacy", "low_confidence"]
        assert pred_real.granularity_reason.value in ["privacy", "low_confidence"]

        print("\n" + "=" * 70)
        print(" ALL PHASE 1 DEMO ASSERTIONS PASSED (EXIF < 2s, evidences clean, coarsened coords)")
        print("=" * 70)
    except AssertionError as err:
        print("\n" + "!" * 70)
        print(f" DEMO VERIFICATION FAILED: {err}")
        print("!" * 70)
        sys.exit(1)


if __name__ == "__main__":
    main()
