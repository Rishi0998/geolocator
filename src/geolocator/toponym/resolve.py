"""Toponym and regional brand gazetteer resolution using SQLite FTS5 and RapidFuzz."""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import rapidfuzz
import yaml

from geolocator.grid.cells import cell_to_point, haversine_distance
from geolocator.schemas import Context, Evidence, SignalResult

logger = logging.getLogger("geolocator.toponym.resolve")

DEFAULT_GAZETTEER_DB = Path("./data/gazetteer.db")
BRANDS_CONFIG_PATH = Path("./configs/brand_regions.yaml")


def load_brands_config() -> Dict[str, Any]:
    """Load regional brands and retail chain profiles."""
    if not BRANDS_CONFIG_PATH.exists():
        return {}
    try:
        with open(BRANDS_CONFIG_PATH, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
            return data.get("brands", {})
    except Exception as e:
        logger.warning("Could not read %s: %s", BRANDS_CONFIG_PATH, e)
        return {}


class ToponymResolver:
    """Resolves recognized text tokens to geographic entities using gazetteer and brand priors."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or DEFAULT_GAZETTEER_DB
        self.brands = load_brands_config()

    def match_brands(self, tokens: List[str], cutoff: float = 75.0) -> Optional[Dict[str, Any]]:
        """Match token strings against known regional retail brands and chains.

        Generic Levenshtein edit-distance policy:
        - Exact substring match: 100% confidence.
        - Short acronyms (<= 4 chars, e.g. 'nysc'): maximum Levenshtein edit distance = 1.
        - Medium names (5-8 chars): maximum Levenshtein edit distance = 1.
        - Longer names (> 8 chars, e.g. 'sports club'): maximum Levenshtein edit distance = 2 or similarity ratio >= 80%.
        - Metro-area radius applied for regional chains (e.g. 100 km for NYSC).
        - No hardcoded OCR misread aliases (e.g. fbsc, fnsc, nsc) are permitted.
        """
        combined_text = " ".join(tokens).lower()

        for brand_id, meta in self.brands.items():
            aliases = meta.get("aliases", [brand_id])
            for alias in aliases:
                alias_lower = alias.lower()
                # 1. Exact substring check in combined text or individual tokens
                if alias_lower in combined_text or any(alias_lower in t.lower() for t in tokens):
                    return {
                        "type": "brand",
                        "id": brand_id,
                        "name": meta.get("name", brand_id),
                        "country": meta.get("country"),
                        "centroid": meta.get("centroid"),
                        "radius_km": meta.get("radius_km", 100.0),
                        "score": 100.0,
                    }

                # 2. Generic Levenshtein edit-distance matching
                max_edit = 1 if len(alias_lower) <= 8 else 2
                for t in tokens:
                    clean_t = t.lower().strip()
                    if not clean_t:
                        continue
                    edit_dist = rapidfuzz.distance.Levenshtein.distance(alias_lower, clean_t)
                    if edit_dist <= max_edit:
                        sim = 100.0 * (1.0 - edit_dist / max(len(alias_lower), len(clean_t)))
                        return {
                            "type": "brand",
                            "id": brand_id,
                            "name": meta.get("name", brand_id),
                            "country": meta.get("country"),
                            "centroid": meta.get("centroid"),
                            "radius_km": meta.get("radius_km", 100.0),
                            "score": sim,
                        }

                    # Multi-word alias partial match
                    if len(alias_lower) > 5:
                        score_part = float(rapidfuzz.fuzz.partial_ratio(alias_lower, clean_t))
                        score_ratio = float(rapidfuzz.fuzz.ratio(alias_lower, clean_t))
                        score = max(score_part, score_ratio)
                        if score >= cutoff:
                            return {
                                "type": "brand",
                                "id": brand_id,
                                "name": meta.get("name", brand_id),
                                "country": meta.get("country"),
                                "centroid": meta.get("centroid"),
                                "radius_km": meta.get("radius_km", 100.0),
                                "score": score,
                            }
        return None

    def query_gazetteer_fts(self, token: str, cutoff: float = 80.0) -> Optional[Dict[str, Any]]:
        """Search SQLite FTS5 gazetteer for matching city or toponym, including alternate names."""
        if not self.db_path.exists():
            return None

        clean_token = token.strip()
        if len(clean_token) < 2:
            return None

        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.cursor()
            # FTS5 prefix match
            fts_query = f'"{clean_token}"*'
            cursor.execute(
                """
                SELECT p.id, p.name, p.alt_names, p.country_code, p.admin1, p.lat, p.lon, p.population
                FROM places_fts f
                JOIN places p ON f.rowid = p.id
                WHERE places_fts MATCH ?
                ORDER BY p.population DESC
                LIMIT 10
                """,
                (fts_query,),
            )
            rows = cursor.fetchall()
            if not rows:
                # Try direct name / alt_name like query
                cursor.execute(
                    """
                    SELECT id, name, alt_names, country_code, admin1, lat, lon, population
                    FROM places
                    WHERE name LIKE ? OR ascii_name LIKE ? OR alt_names LIKE ?
                    ORDER BY population DESC
                    LIMIT 10
                    """,
                    (f"%{clean_token}%", f"%{clean_token}%", f"%{clean_token}%"),
                )
                rows = cursor.fetchall()

            if rows:
                # Evaluate fuzzy match against the best candidates and their alternate names
                best_match = None
                best_score = 0.0
                for row in rows:
                    name = row[1]
                    alt_names_str = row[2] or ""
                    variants = [name] + [a.strip() for a in alt_names_str.split(",") if a.strip()]

                    for v in variants:
                        if clean_token.lower() == v.lower():
                            score = 100.0
                        else:
                            score = float(
                                rapidfuzz.fuzz.token_sort_ratio(clean_token.lower(), v.lower())
                            )

                        if score > best_score and score >= cutoff:
                            best_score = score
                            best_match = {
                                "type": "toponym",
                                "name": name,
                                "matched_variant": v,
                                "country": row[3],
                                "admin1": row[4],
                                "centroid": (float(row[5]), float(row[6])),
                                "radius_km": 80.0,
                                "population": row[7],
                                "score": score,
                            }
                return best_match
        except Exception as e:
            logger.warning("Gazetteer FTS search error: %s", e)
        finally:
            conn.close()

        return None

    def resolve(
        self,
        tokens: List[str],
        cutoff: float = 80.0,
    ) -> Optional[Dict[str, Any]]:
        """Resolve a list of OCR tokens against brands first, then gazetteer."""
        if not tokens:
            return None

        # 1. Brand match
        brand_match = self.match_brands(tokens, cutoff=cutoff)
        if brand_match:
            return brand_match

        # 2. Gazetteer toponym match across each individual token and 2-token n-grams
        for token in tokens:
            match = self.query_gazetteer_fts(token, cutoff=cutoff)
            if match:
                return match

        # Check 2-token combinations (e.g. "New York")
        for i in range(len(tokens) - 1):
            ngram = f"{tokens[i]} {tokens[i + 1]}"
            match = self.query_gazetteer_fts(ngram, cutoff=cutoff)
            if match:
                return match

        return None


async def run(
    ocr_tokens: Optional[List[Dict[str, Any]]],
    ctx: Context,
    candidate_cells: Optional[List[str]] = None,
    cutoff: float = 80.0,
) -> SignalResult:
    """Resolve recognized text against gazetteer and brand locations and project spatial prior."""
    t0 = time.perf_counter()

    if not ocr_tokens:
        return SignalResult(name="toponym", evidence=None, cell_log_probs=None)

    token_strings = [t.get("text", "") for t in ocr_tokens if t.get("text")]
    resolver = ToponymResolver()
    match = resolver.resolve(token_strings, cutoff=cutoff)

    inference_ms = (time.perf_counter() - t0) * 1000

    if not match or not match.get("centroid"):
        return SignalResult(name="toponym", evidence=None, cell_log_probs=None)

    target_lat, target_lon = match["centroid"]
    radius_km = match.get("radius_km", 150.0)
    match_name = match.get("name", "Unknown")
    match_type = match.get("type", "toponym")

    # Project spatial log-probabilities over candidate cells and inject target H3 disk
    from geolocator.grid.cells import get_disk, point_to_cell

    cell_log_probs: Dict[str, float] = {}
    target_cell = point_to_cell(target_lat, target_lon, resolution=4)
    target_disk = get_disk(target_cell, ring=2)

    eval_cells = set(candidate_cells or [])
    eval_cells.update(target_disk)

    for c in eval_cells:
        clat, clon = cell_to_point(c)
        dist = float(haversine_distance(clat, clon, target_lat, target_lon))
        if dist <= radius_km:
            # Strong positive prior
            cell_log_probs[c] = float(4.0 * (1.0 - (dist / radius_km)))
        elif dist <= radius_km * 2.0:
            cell_log_probs[c] = 0.0
        else:
            cell_log_probs[c] = -4.0

    evidence = Evidence(
        name="toponym",
        description=(
            f"Resolved {match_type} '{match_name}' (match score: {match.get('score', 0):.0f}) "
            f"centered near ({target_lat:.2f}°, {target_lon:.2f}°) with radius ±{radius_km:.0f} km."
        ),
        weight=0.8,
        raw_output={
            "resolved_entity": match_name,
            "type": match_type,
            "score": match.get("score"),
            "country": match.get("country"),
            "target_coords": [target_lat, target_lon],
            "radius_km": radius_km,
            "inference_ms": round(inference_ms, 2),
        },
    )

    return SignalResult(
        name="toponym",
        evidence=evidence,
        cell_log_probs=cell_log_probs if cell_log_probs else None,
    )
