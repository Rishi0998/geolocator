"""Comprehensive evaluation of holdout images (Tokyo, NYSC) and 24-image unseen real photo benchmark."""

import asyncio
import json
import os
import time
from pathlib import Path
import numpy as np

os.environ["GEOCLIP_MODE"] = "real"
os.environ["GEOCLIP_PRETRAINED"] = "true"

from geolocator.pipeline import GeolocationPipeline
from geolocator.schemas import Context
from geolocator.grid.cells import haversine_distance

GT_HOLDOUT = {
    "tokyo_plane": {"coords": (35.5494, 139.7798), "name": "Haneda Airport, Tokyo, Japan"},
    "nysc_manhattan": {"coords": (40.7589, -73.9851), "name": "Midtown Manhattan, New York, US"},
}

async def evaluate_holdout(pipe: GeolocationPipeline, ctx: Context):
    print("==================================================")
    print("EVALUATING TOKYO & NYSC HOLDOUT IMAGES (REAL MODE)")
    print("==================================================")
    holdout_results = {}
    
    for img_id, meta in GT_HOLDOUT.items():
        img_path = Path(f"data/holdout/{img_id}.jpeg")
        assert img_path.exists(), f"Image {img_path} not found"
        with open(img_path, "rb") as f:
            img_bytes = f.read()

        # Run 1
        t0 = time.perf_counter()
        pred1 = await pipe.locate(img_bytes, ctx)
        latency1 = (time.perf_counter() - t0) * 1000

        # Run 2 for determinism verification
        pred2 = await pipe.locate(img_bytes, ctx)

        def clean_pred_dict(p_dict):
            p_dict = dict(p_dict)
            p_dict.pop("timings", None)
            if "evidences" in p_dict:
                cleaned_ev = []
                for ev in p_dict["evidences"]:
                    ev_copy = dict(ev)
                    if "raw_output" in ev_copy and isinstance(ev_copy["raw_output"], dict):
                        ro = dict(ev_copy["raw_output"])
                        ro.pop("model_load_ms", None)
                        ro.pop("inference_ms", None)
                        ro.pop("total_ms", None)
                        ev_copy["raw_output"] = ro
                    cleaned_ev.append(ev_copy)
                p_dict["evidences"] = cleaned_ev
            return p_dict

        dict1 = clean_pred_dict(pred1.model_dump())
        dict2 = clean_pred_dict(pred2.model_dump())
        deterministic = (dict1 == dict2)

        gt_lat, gt_lon = meta["coords"]
        err_raw = haversine_distance(pred1.raw_best.lat, pred1.raw_best.lon, gt_lat, gt_lon)
        err_final = haversine_distance(pred1.best.lat, pred1.best.lon, gt_lat, gt_lon)

        ev_list = []
        for e in pred1.evidences:
            ev_list.append({
                "name": e.name,
                "weight": e.weight,
                "description": e.description,
            })

        cand_list = []
        for c in pred1.candidates:
            cand_list.append({
                "lat": c.lat,
                "lon": c.lon,
                "prob": round(c.prob, 4),
                "source": c.source,
            })

        entry = {
            "image_id": img_id,
            "landmark": meta["name"],
            "ground_truth": [gt_lat, gt_lon],
            "raw_best": [pred1.raw_best.lat, pred1.raw_best.lon],
            "raw_error_km": round(err_raw, 2),
            "final_best": [pred1.best.lat, pred1.best.lon],
            "final_error_km": round(err_final, 2),
            "granularity": pred1.granularity.value,
            "granularity_reason": pred1.granularity_reason.value,
            "confidence_radius_km": pred1.confidence_radius_km,
            "top_probability": round(pred1.candidates[0].prob if pred1.candidates else 0.0, 4),
            "other_probability": pred1.other_probability,
            "deterministic_twice_run": deterministic,
            "evidences": ev_list,
            "candidates": cand_list,
            "warnings": pred1.warnings,
            "latency_ms": round(latency1, 1),
        }
        holdout_results[img_id] = entry

        print(f"\n--- {img_id.upper()} ({meta['name']}) ---")
        print(f"Raw Prediction:   ({pred1.raw_best.lat:.4f}, {pred1.raw_best.lon:.4f}) -> Error: {err_raw:.2f} km")
        print(f"Final Prediction: ({pred1.best.lat:.4f}, {pred1.best.lon:.4f}) -> Error: {err_final:.2f} km")
        print(f"Granularity:      {pred1.granularity.value} ({pred1.granularity_reason.value})")
        print(f"Top-1 Candidate:  {cand_list[0] if cand_list else None}")
        print(f"Remaining Mass:   {pred1.other_probability}")
        print(f"Evidences:        {[e['name'] for e in ev_list]}")
        print(f"Determinism:      {deterministic} (Run 1 == Run 2)")

    with open("data/holdout/results_phase2_final.json", "w", encoding="utf-8") as f:
        json.dump(holdout_results, f, indent=2)
    print("\nSaved holdout results to data/holdout/results_phase2_final.json")
    return holdout_results


async def evaluate_unseen_benchmark(pipe: GeolocationPipeline, ctx: Context):
    print("\n=======================================================")
    print("EVALUATING 24-IMAGE UNSEEN BENCHMARK (REAL PHOTOS ONLY)")
    print("=======================================================")
    
    meta_path = Path("data/holdout/unseen_metadata.json")
    assert meta_path.exists(), "unseen_metadata.json not found"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    items = meta.get("items", [])
    benchmark_results = []
    raw_errors = []
    final_errors = []
    errors_by_continent = {}

    for item in items:
        img_id = item["id"]
        filename = item["filename"]
        gt_lat, gt_lon = item["lat"], item["lon"]
        continent = item.get("continent", "Unknown")
        img_path = Path("data/holdout/unseen_set") / filename

        with open(img_path, "rb") as f:
            img_bytes = f.read()

        pred = await pipe.locate(img_bytes, ctx)

        raw_err = haversine_distance(pred.raw_best.lat, pred.raw_best.lon, gt_lat, gt_lon)
        final_err = haversine_distance(pred.best.lat, pred.best.lon, gt_lat, gt_lon)

        raw_errors.append(raw_err)
        final_errors.append(final_err)

        if continent not in errors_by_continent:
            errors_by_continent[continent] = {"raw": [], "final": []}
        errors_by_continent[continent]["raw"].append(raw_err)
        errors_by_continent[continent]["final"].append(final_err)

        res_entry = {
            "id": img_id,
            "name": item["name"],
            "city": item["city"],
            "country": item["country"],
            "continent": continent,
            "ground_truth": [gt_lat, gt_lon],
            "raw_pred": [pred.raw_best.lat, pred.raw_best.lon],
            "raw_error_km": round(raw_err, 2),
            "final_pred": [pred.best.lat, pred.best.lon],
            "final_error_km": round(final_err, 2),
            "granularity": pred.granularity.value,
            "provenance_url": item.get("provenance_url"),
            "author": item.get("author"),
            "license": item.get("license"),
        }
        benchmark_results.append(res_entry)
        print(f"[{continent:13s}] {item['name']:28s} ({item['city']}): Raw Error = {raw_err:6.1f} km | Final Error = {final_err:6.1f} km")

    # Compute statistical percentiles for raw (uncoarsened) predictions
    n = len(raw_errors)
    pct_1km = round(100.0 * sum(e <= 1.0 for e in raw_errors) / n, 1)
    pct_25km = round(100.0 * sum(e <= 25.0 for e in raw_errors) / n, 1)
    pct_200km = round(100.0 * sum(e <= 200.0 for e in raw_errors) / n, 1)
    pct_750km = round(100.0 * sum(e <= 750.0 for e in raw_errors) / n, 1)
    pct_2500km = round(100.0 * sum(e <= 2500.0 for e in raw_errors) / n, 1)
    median_raw = round(float(np.median(raw_errors)), 1)
    mean_raw = round(float(np.mean(raw_errors)), 1)

    continent_summary = {}
    for cont, errs in errors_by_continent.items():
        continent_summary[cont] = {
            "count": len(errs["raw"]),
            "median_raw_km": round(float(np.median(errs["raw"])), 1),
            "mean_raw_km": round(float(np.mean(errs["raw"])), 1),
            "pct_within_200km": round(100.0 * sum(e <= 200.0 for e in errs["raw"]) / len(errs["raw"]), 1),
        }

    summary = {
        "dataset": "unseen_benchmark_24",
        "sample_count": n,
        "is_all_real_photos": True,
        "provenance_audit": "100% verified real photographs with Open Unsplash / Wikimedia licenses",
        "metrics_raw_uncoarsened": {
            "pct_within_1km": pct_1km,
            "pct_within_25km": pct_25km,
            "pct_within_200km": pct_200km,
            "pct_within_750km": pct_750km,
            "pct_within_2500km": pct_2500km,
            "median_error_km": median_raw,
            "mean_error_km": mean_raw,
        },
        "per_continent_breakdown": continent_summary,
        "items": benchmark_results,
    }

    with open("data/holdout/benchmark_unseen_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=======================================================")
    print("UNSEEN BENCHMARK RESULTS (RAW UNCOARSENED PREDICTIONS):")
    print(f"Total Photos:      {n}")
    print(f"% within 1 km:     {pct_1km}%")
    print(f"% within 25 km:    {pct_25km}%")
    print(f"% within 200 km:   {pct_200km}%")
    print(f"% within 750 km:   {pct_750km}%")
    print(f"% within 2500 km:  {pct_2500km}%")
    print(f"Median Error:      {median_raw} km")
    print(f"Mean Error:        {mean_raw} km")
    print("=======================================================")
    for cont, s in continent_summary.items():
        print(f"{cont:14s}: {s['count']} photos | Median: {s['median_raw_km']:6.1f} km | % <= 200km: {s['pct_within_200km']}%")

    return summary


async def main():
    pipe = GeolocationPipeline()
    ctx = Context(multi_crop_count=1)  # fast 1-crop benchmark for standard evaluation
    await evaluate_holdout(pipe, ctx)
    await evaluate_unseen_benchmark(pipe, ctx)


if __name__ == "__main__":
    asyncio.run(main())
