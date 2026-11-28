# Image Geolocation System (Geolocator)

A production-quality Image Geolocation System combining multi-source computer vision (EXIF, GeoCLIP, OCR toponyms, scene cues, landmark retrieval) with spatial H3 grid fusion and conformal uncertainty calibration.

---

## Key Principles & Hard Rules
1. **Honest Uncertainty & Provenance:** Exact location is only claimed when backed by authentic EXIF GPS or verified geometric inlier match. Pure ML predictions are labeled "approximate". Low confidence cases degrade to country or region.
2. **Privacy by Design:** Default output is city-level. Street-level precision requires verified owner consent (`owner_confirmed=True`). Images are processed in memory and never persisted. Coordinates and image bytes are never logged.
3. **Offline Baseline:** Works out of the box with zero paid APIs (EXIF + GeoCLIP + OCR).
4. **Conformal Calibration:** Every prediction includes a calibrated uncertainty region with guaranteed statistical coverage.

---

## Directory Layout
```
geolocator/
├── configs/             # YAML configurations
├── src/geolocator/
│   ├── schemas.py       # Pydantic v2 domain models
│   ├── pipeline.py      # Core orchestrator
│   ├── grid/            # H3 spatial utilities & priors
│   ├── signals/         # EXIF, GeoCLIP, OCR, language, scene cues
│   ├── fusion/          # Log-prob spatial fusion & calibration
│   ├── retrieval/       # DINOv2 descriptors & FAISS index
│   ├── verify/          # StreetView & Mapillary verification
│   ├── agent/           # Hypothesis-test agent loop
│   ├── api/             # FastAPI REST endpoints
│   └── ui/              # Streamlit interface
├── tests/               # Pytest suite
└── scripts/             # Execution demos and evaluation scripts
```

---

## Quickstart

### 1. Virtual Environment & Dependencies
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 2. Run Tests & Linter
```bash
make test
make lint
```

---

## Privacy & Granularity Rounding Rules

To prevent accidental coordinate leakage and adhere to privacy guidelines, output coordinates are coarsened depending on the enforced granularity level:

| Granularity | Precision Decimals | Approximate Scale | Justification & Requirement |
| :--- | :--- | :--- | :--- |
| **`EXACT`** | Raw float (sensor) | Camera accuracy (~5-50m) | Provenance verified via authentic EXIF GPS headers. |
| **`STREET`** | 4 decimals | ~11 meters | Requires `owner_confirmed=True` and visual confidence $\ge 0.85$. |
| **`CITY`** | 2 decimals | ~1.1 km | **Default privacy baseline** for public and unauthenticated requests. |
| **`REGION`** | 1 decimal | ~11.1 km | Applied when visual prediction confidence is intermediate ($0.25 - 0.50$). |
| **`COUNTRY`**| 0 decimals (integer) | ~111 km | Applied when visual prediction confidence is low ($< 0.25$). |

### Zero-Persistence Policy
- Query images are decoded in-memory and discarded upon request completion.
- Coordinates and image binaries are never recorded in system logs.


### 3. Run Phase 0 Demo
```bash
python scripts/demo_phase0.py
```
