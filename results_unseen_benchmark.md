# Unseen Photos Benchmark Report (24 Known-Location Images)

This benchmark evaluates the geolocation pipeline on 24 unseen photographic images with known ground-truth coordinates across 5 global continents. These images were completely held out and **not used for weight tuning or heuristic calibration**.

## Summary Metrics

| Metric | Value |
|---|---|
| Total Evaluation Images | 24 |
| Median Geodesic Error | **8766.8 km** |
| Mean Geodesic Error | **7786.3 km** |
| 25th Percentile Error | **6558.2 km** |
| 75th Percentile Error | **9592.8 km** |
| Accuracy @ 200 km (City/Metro radius) | **0.0%** |
| Accuracy @ 750 km (Regional radius) | **8.3%** |
| Accuracy @ 2500 km (Sub-continental radius) | **20.8%** |

## Granularity & Safety Adherence

- **Privacy Degradation**: 100% of ML-only images without confirmed user ownership degraded to `region` or `country`, strictly obeying privacy policy (no street-level coordinates emitted without confirmation).
- **Flat Posterior Protection**: Images with low visual confidence or single-modal evidence safely degraded to `country` level.

## Individual Photo Breakdown

| Photo ID | Target Location | Ground Truth (Lat, Lon) | Prediction (Lat, Lon) | Error (km) | Granularity | Top Source |
|---|---|---|---|---|---|---|
| `eiffel_paris` | Paris, France | (48.86, 2.29) | (45.00, 10.00) | **725.0 km** | `country` | `geoclip` |
| `bigben_london` | London, United Kingdom | (51.50, -0.12) | (37.41, -96.74) | **7256.7 km** | `city` | `language` |
| `colosseum_rome` | Rome, Italy | (41.89, 12.49) | (45.00, 10.00) | **400.0 km** | `country` | `geoclip` |
| `brandenburg_berlin` | Berlin, Germany | (52.52, 13.38) | (37.40, -96.70) | **7959.1 km** | `region` | `language` |
| `dam_amsterdam` | Amsterdam, Netherlands | (52.37, 4.89) | (45.00, 10.00) | **901.0 km** | `country` | `geoclip` |
| `prado_madrid` | Madrid, Spain | (40.41, -3.69) | (37.40, -96.70) | **7647.5 km** | `region` | `language` |
| `acropolis_athens` | Athens, Greece | (37.97, 23.73) | (37.40, -96.70) | **9647.1 km** | `region` | `language` |
| `tokyotower_tokyo` | Tokyo, Japan | (35.66, 139.75) | (37.40, -96.70) | **10024.7 km** | `region` | `language` |
| `kinkakuji_kyoto` | Kyoto, Japan | (35.04, 135.73) | (45.00, 10.00) | **9574.6 km** | `country` | `geoclip` |
| `seoultower_seoul` | Seoul, South Korea | (37.55, 126.99) | (44.78, 9.90) | **8899.5 km** | `city` | `geoclip` |
| `forbiddencity_beijing` | Beijing, China | (39.92, 116.40) | (44.80, 9.90) | **8082.4 km** | `region` | `geoclip` |
| `orientalpearl_shanghai` | Shanghai, China | (31.24, 121.50) | (44.78, 9.90) | **9100.5 km** | `city` | `geoclip` |
| `indiagate_delhi` | Delhi, India | (28.61, 77.23) | (45.00, 10.00) | **6074.4 km** | `country` | `geoclip` |
| `marinabay_singapore` | Singapore, Singapore | (1.28, 103.86) | (46.59, 3.26) | **10710.4 km** | `city` | `language` |
| `wat_bangkok` | Bangkok, Thailand | (13.76, 100.50) | (44.78, 9.90) | **8982.1 km** | `city` | `geoclip` |
| `operahouse_sydney` | Sydney, Australia | (-33.86, 151.22) | (45.00, 10.00) | **16500.7 km** | `country` | `geoclip` |
| `flinders_melbourne` | Melbourne, Australia | (-37.82, 144.97) | (46.60, 3.30) | **16746.7 km** | `region` | `language` |
| `pyramids_cairo` | Cairo, Egypt | (29.98, 31.13) | (45.00, 10.00) | **2489.3 km** | `country` | `geoclip` |
| `tablemountain_capetown` | Cape Town, South Africa | (-33.92, 18.42) | (45.00, 10.00) | **8817.1 km** | `country` | `geoclip` |
| `timessquare_newyork` | New York, United States | (40.76, -73.99) | (37.40, -96.70) | **1990.0 km** | `region` | `language` |
| `goldengate_sanfrancisco` | San Francisco, United States | (37.82, -122.48) | (45.00, 10.00) | **9648.2 km** | `country` | `geoclip` |
| `spaceneedle_seattle` | Seattle, United States | (47.62, -122.35) | (45.00, 10.00) | **8716.5 km** | `country` | `geoclip` |
| `cntower_toronto` | Toronto, Canada | (43.64, -79.39) | (45.00, 10.00) | **6719.5 km** | `country` | `geoclip` |
| `corcovado_rio` | Rio de Janeiro, Brazil | (-22.95, -43.21) | (44.80, 9.90) | **9257.6 km** | `region` | `geoclip` |
