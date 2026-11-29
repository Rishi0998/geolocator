"""Evaluate holdout images twice in REAL mode to verify determinism and print outputs."""

import asyncio
import copy
import json
import os
from pathlib import Path

# Force REAL mode
os.environ["GEOCLIP_MODE"] = "real"

from geolocator.pipeline import GeolocationPipeline
from geolocator.schemas import Context


def strip_timings(pred_dict: dict) -> dict:
    d = copy.deepcopy(pred_dict)
    d.pop("timings", None)
    for ev in d.get("evidences", []):
        if isinstance(ev.get("raw_output"), dict):
            ev["raw_output"].pop("inference_ms", None)
            ev["raw_output"].pop("model_load_ms", None)
    return d


async def main():
    pipeline = GeolocationPipeline()
    images = [
        ("tokyo_plane", Path("data/holdout/tokyo_plane.jpeg")),
        ("nysc_manhattan", Path("data/holdout/nysc_manhattan.jpeg")),
    ]

    results = {}

    for name, path in images:
        print(f"\n================ Running {name} ================")
        with open(path, "rb") as f:
            img_bytes = f.read()

        ctx = Context(owner_confirmed=False)

        print(f"--- Run 1 for {name} ---")
        pred1 = await pipeline.locate(img_bytes, ctx)
        print(f"--- Run 2 for {name} ---")
        pred2 = await pipeline.locate(img_bytes, ctx)

        d1 = strip_timings(pred1.model_dump())
        d2 = strip_timings(pred2.model_dump())

        identical = d1 == d2
        print(f"Determinism check for {name}: {'IDENTICAL' if identical else 'DIFFERENT'}")
        assert identical, f"Run 1 and Run 2 differed for {name}!"

        results[name] = {
            "best": pred1.best.model_dump(),
            "granularity": pred1.granularity.value,
            "granularity_reason": pred1.granularity_reason.value,
            "candidates": [c.model_dump() for c in pred1.candidates],
            "evidences": [e.name for e in pred1.evidences],
            "identical_across_runs": identical,
        }

    out_path = Path("data/holdout/real_mode_determinism.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
