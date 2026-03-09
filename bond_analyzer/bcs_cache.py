from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


CACHE_DIR = Path.home() / ".cache" / "moexbonds"
CACHE_FILE = CACHE_DIR / "bcs_ratings_cache.csv"
META_FILE = CACHE_DIR / "bcs_ratings_cache_meta.json"


def load_bcs_ratings_cache() -> tuple[pd.DataFrame, dict[str, Any]]:
    if not CACHE_FILE.exists():
        return pd.DataFrame(), {}

    try:
        data = pd.read_csv(CACHE_FILE)
    except Exception:
        return pd.DataFrame(), {}

    meta: dict[str, Any] = {}
    if META_FILE.exists():
        try:
            meta = json.loads(META_FILE.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    return data, meta


def save_bcs_ratings_cache(df: pd.DataFrame, *, rating_mode: str) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE_FILE, index=False, encoding="utf-8")
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    meta = {
        "updated_at_utc": now,
        "rows": int(len(df)),
        "rating_mode": rating_mode,
    }
    META_FILE.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta

