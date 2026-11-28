"""Shared paths, imports and small helpers for the NCAAB focus work (quick 261127-ncaab-focus).

Research only. Earlier phase modules are imported unchanged (never edited); every runtime DB is opened read-only
through them (``forward._connect_ro`` uses ``mode=ro``). Nothing here writes outside
``outputs/ncaab/focus_261127/`` and ``data/research/ncaab_market/focus_261127/``.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent
for _p in (
    HERE,
    RES / "daily_261127",
    RES / "forward_261127",
    RES / "feature_lab_261127",
    RES / "challenger_261127",
    RES / "inv_calibration_261127",
    RES / "inv_ensemble_261127",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core  # daily_261127: sizing chain + day statistics
import daily  # daily_261127: rule application, bet tables, sizing wrapper

fw, fp = daily.fw, daily.fp
ev, lc = fw.ev, fw.lc
REPO = fw.REPO
OUT = REPO / "outputs" / "ncaab" / "focus_261127"
DATA = REPO / "data" / "research" / "ncaab_market" / "focus_261127"
EASTERN = ZoneInfo("America/New_York")

MODEL_ID = "ncaab-research-model-261127"
MARKETS = ("spread", "total", "moneyline")
SERVED_OF = {"spread": "ncaab-spread-v7", "total": "ncaab-total-v6", "moneyline": "ncaab-moneyline-v7m"}
FIRST_CLEAN_DAY = "2026-11-27"  # every game day <= 2026-11-26 was read by an earlier phase (PROVISIONAL)
PROVISIONAL_LAST = fw.LAST_GAME_DAY  # 2026-11-26
DEV_LAST = daily.DEV_LAST  # 2026-11-20: development days (totals only; spread v7 / moneyline start 11-21)
TEST_FIRST = daily.TEST_FIRST  # 2026-11-22
FEE = core.FEE
FEE_REBATED = core.FEE_REBATED
BOOT = {"resamples": 4000, "seed": 17}
QUOTE_MAX_AGE_MIN = (
    30.0  # NCAAB serving quote-freshness window (quick 261121-uuv); older -> NO_CALL_STALE_QUOTE
)
WIDE_MAX_OVERROUND = (
    0.06  # ask_home + ask_away - 1 above 6c -> NO_CALL_WIDE_QUOTE (fixed a priori, not tuned)
)


def canonical_sha(obj: Any) -> str:
    """sha256 of canonical JSON content (sorted keys, no whitespace): immune to CRLF/LF byte drift."""
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_jsonable).encode()
    ).hexdigest()


def _jsonable(o: Any) -> Any:
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer | np.floating):
        v = o.item()
        return None if isinstance(v, float) and not np.isfinite(v) else v
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, datetime):
        return o.isoformat()
    return str(o)


def clean(o: Any) -> Any:
    """Recursively replace NaN/inf floats with None so the JSON is valid and the sha is stable."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [clean(v) for v in o]
    if isinstance(o, float | np.floating):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_json(path: Path, obj: Any) -> None:
    """LF-only, sorted, NaN-free JSON (the pinned files are hashed on content, not bytes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(clean(obj), indent=1, sort_keys=True, default=_jsonable) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def json_sha(path: Path) -> str:
    return canonical_sha(read_json(path))


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(clean(r), sort_keys=True, default=_jsonable) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def utc_now() -> datetime:
    return datetime.now(UTC)


def et_today() -> str:
    return datetime.now(EASTERN).date().isoformat()


def refuse(msg: str) -> None:
    fw.refuse(msg)
