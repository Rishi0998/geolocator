#!/usr/bin/env python3
"""Build GeoNames SQLite FTS5 gazetteer database for toponym and entity resolution."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

# Add repo root to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATA_DIR = Path("./data")
DEFAULT_DB_PATH = DATA_DIR / "gazetteer.db"
SAMPLE_JSON_PATH = DATA_DIR / "gazetteer_sample.json"


def init_database(db_path: Path) -> sqlite3.Connection:
    """Initialize SQLite tables including FTS5 full-text search table."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    with conn:
        conn.execute("DROP TABLE IF EXISTS places_fts")
        conn.execute("DROP TABLE IF EXISTS places")

        conn.execute(
            """
            CREATE TABLE places (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                ascii_name TEXT,
                alt_names TEXT,
                country_code TEXT,
                admin1 TEXT,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                population INTEGER DEFAULT 0
            )
            """
        )

        conn.execute(
            """
            CREATE VIRTUAL TABLE places_fts USING fts5(
                name,
                ascii_name,
                alt_names,
                country_code,
                admin1,
                content='places',
                content_rowid='id'
            )
            """
        )

        conn.execute("CREATE INDEX IF NOT EXISTS idx_places_country ON places(country_code)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_places_name ON places(ascii_name)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_places_pop ON places(population)")
    return conn


def populate_from_sample(conn: sqlite3.Connection, sample_path: Path) -> int:
    """Populate database from bundled JSON sample."""
    if not sample_path.exists():
        print(f"Warning: sample file {sample_path} not found.")
        return 0

    with open(sample_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    with conn:
        for r in records:
            cursor = conn.execute(
                """
                INSERT INTO places (id, name, ascii_name, alt_names, country_code, admin1, lat, lon, population)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    r.get("geoname_id"),
                    r.get("name"),
                    r.get("ascii_name", r.get("name")),
                    r.get("alt_names", ""),
                    r.get("country_code", ""),
                    r.get("admin1", ""),
                    float(r["lat"]),
                    float(r["lon"]),
                    int(r.get("population", 0)),
                ),
            )
            row_id = cursor.lastrowid
            conn.execute(
                """
                INSERT INTO places_fts (rowid, name, ascii_name, alt_names, country_code, admin1)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    row_id,
                    r.get("name"),
                    r.get("ascii_name", r.get("name")),
                    r.get("alt_names", ""),
                    r.get("country_code", ""),
                    r.get("admin1", ""),
                ),
            )
    return len(records)


def main():
    parser = argparse.ArgumentParser(description="Build SQLite FTS5 Gazetteer Database")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Output SQLite DB path")
    parser.add_argument(
        "--sample", type=Path, default=SAMPLE_JSON_PATH, help="Sample JSON file path"
    )
    args = parser.parse_args()

    print("=" * 65)
    print(" BUILDING GEONAMES SQLITE FTS5 GAZETTEER DATABASE")
    print("=" * 65)

    t0 = time.perf_counter()
    conn = init_database(args.db)
    count = populate_from_sample(conn, args.sample)
    conn.close()
    elapsed_ms = (time.perf_counter() - t0) * 1000

    print(f"Successfully populated {count} places in {args.db}")
    print(f"Build time: {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    main()
