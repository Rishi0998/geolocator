"""Unit and integration tests for Phase 2 signals: OCR, Language, Toponym, Scene Cues, and Fusion."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from geolocator.fusion.engine import FusionEngine
from geolocator.schemas import Context, ImageBundle, SignalResult
from geolocator.signals import language, ocr_text
from geolocator.toponym.resolve import run as resolve_run


@pytest.mark.asyncio
async def test_ocr_text_signal_omits_evidence_when_no_text():
    """Verify that images without readable text return evidence=None."""
    # Solid blue image with no text
    img = Image.new("RGB", (200, 200), color=(10, 50, 150))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    bundle = ImageBundle(data=buf.getvalue(), mime_type="image/jpeg", width=200, height=200)

    res = await ocr_text.run(bundle, Context())
    assert res.name == "ocr_text"
    assert res.evidence is None, "OCR should omit evidence when no text is detected"
    assert res.cell_log_probs is None


@pytest.mark.asyncio
async def test_language_script_detection():
    """Verify Unicode script detection and country mapping for Japanese, Cyrillic, and Devanagari."""
    bundle = ImageBundle(data=b"", mime_type="image/jpeg", width=100, height=100)

    # 1. Japanese Katakana & Hiragana
    jp_tokens = [{"text": "トーキョー"}, {"text": "とうきょう"}, {"text": "空港"}]
    res_jp = await language.run(
        bundle, Context(), ocr_tokens=jp_tokens, candidate_cells=["8428d45ffffffff"]
    )
    assert res_jp.evidence is not None
    assert "JP" in res_jp.evidence.raw_output["target_countries"]
    assert res_jp.evidence.raw_output["detected_script"] in ["katakana", "hiragana", "kanji"]

    # 2. Cyrillic
    ru_tokens = [{"text": "Москва"}, {"text": "станция"}]
    res_ru = await language.run(
        bundle, Context(), ocr_tokens=ru_tokens, candidate_cells=["8428d45ffffffff"]
    )
    assert res_ru.evidence is not None
    assert "RU" in res_ru.evidence.raw_output["target_countries"]
    assert res_ru.evidence.raw_output["detected_script"] == "cyrillic"

    # 3. Devanagari
    hi_tokens = [{"text": "नमस्ते"}, {"text": "दिल्ली"}]
    res_hi = await language.run(
        bundle, Context(), ocr_tokens=hi_tokens, candidate_cells=["8428d45ffffffff"]
    )
    assert res_hi.evidence is not None
    assert "IN" in res_hi.evidence.raw_output["target_countries"]
    assert res_hi.evidence.raw_output["detected_script"] == "devanagari"

    # 4. No tokens -> evidence is None
    res_empty = await language.run(bundle, Context(), ocr_tokens=[])
    assert res_empty.evidence is None


@pytest.mark.asyncio
async def test_toponym_and_brand_resolution():
    """Verify brand matching (NYSC -> Manhattan) and gazetteer toponym resolution (Tokyo)."""
    # 1. Brand match: NYSC
    tokens_nysc = [{"text": "NYSC"}, {"text": "fitness"}, {"text": "club"}]
    res_nysc = await resolve_run(tokens_nysc, Context(), candidate_cells=["842a107ffffffff"])
    assert res_nysc.evidence is not None
    assert res_nysc.evidence.raw_output["type"] == "brand"
    assert res_nysc.evidence.raw_output["country"] == "US"
    # Lat/Lon near Manhattan
    lat, lon = res_nysc.evidence.raw_output["target_coords"]
    assert 40.0 <= lat <= 41.5
    assert -74.5 <= lon <= -73.0

    # 2. Gazetteer city match: Tokyo
    tokens_tokyo = [{"text": "Welcome"}, {"text": "Tokyo"}, {"text": "station"}]
    res_tokyo = await resolve_run(tokens_tokyo, Context(), candidate_cells=["842f5b3ffffffff"])
    assert res_tokyo.evidence is not None
    assert res_tokyo.evidence.raw_output["type"] == "toponym"
    assert res_tokyo.evidence.raw_output["resolved_entity"] == "Tokyo"
    assert res_tokyo.evidence.raw_output["country"] == "JP"

    # 3. Unrecognized gibberish -> evidence is None
    tokens_none = [{"text": "xyzqwp99"}]
    res_none = await resolve_run(tokens_none, Context())
    assert res_none.evidence is None


def test_fusion_engine_multi_signal_integration():
    """Verify FusionEngine combines priors, respects weights, and outputs clean NMS candidates."""
    engine = FusionEngine()
    cells = ["8428d45ffffffff", "8428d47ffffffff", "842f5b3ffffffff"]
    prior_probs = [0.33, 0.33, 0.34]

    # Signal 1: GeoCLIP
    from geolocator.schemas import Evidence

    sig_geoclip = SignalResult(
        name="geoclip",
        evidence=Evidence(name="geoclip", description="Visual match", weight=0.8),
        cell_log_probs={"8428d45ffffffff": 2.0, "8428d47ffffffff": 1.5, "842f5b3ffffffff": -1.0},
    )

    # Signal 2: Toponym boost for cell 0
    sig_toponym = SignalResult(
        name="toponym",
        evidence=Evidence(name="toponym", description="Entity match", weight=0.8),
        cell_log_probs={"8428d45ffffffff": 3.0, "8428d47ffffffff": 0.0, "842f5b3ffffffff": -2.0},
    )

    # Signal 3: Unfired signal
    sig_unfired = SignalResult(name="scene_cues", evidence=None, cell_log_probs=None)

    out = engine.fuse(
        cells, prior_probs, [sig_geoclip, sig_toponym, sig_unfired], nms_radius_km=100.0
    )

    # Assertions
    assert len(out["candidates"]) >= 1
    assert out["candidates"][0].prob > 0.5
    # Contributing signals reflected in source
    assert "geoclip" in out["candidates"][0].source or "toponym" in out["candidates"][0].source
    # Unfired signal not in evidences
    evidence_names = [e.name for e in out["evidences"]]
    assert "geoclip" in evidence_names
    assert "toponym" in evidence_names
    assert "scene_cues" not in evidence_names
