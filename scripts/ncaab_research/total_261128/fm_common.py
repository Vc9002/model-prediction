"""Shared paths, imports and numerics for ncaab-atlas (quick 261128-ncaab-total).

Research only. Earlier phase modules are imported unchanged (never edited): the phase-1 library and its <= 2025-26
outcome join (``forward_261127.forward.phase1_joined``), and the team-rating engines of the ratings investigation
(``inv_ratings_261127.engine`` / ``inv``). Nothing here writes outside ``outputs/ncaab/total_261128/``,
``data/research/ncaab_market/total_261128/`` and this directory. Every runtime DB is opened read-only.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent
for _p in (HERE, RES / "inv_ratings_261127", RES / "forward_261127", RES / "feature_lab_261127"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import engine as en  # noqa: F401  (re-exported as c.en) inv_ratings_261127: PIT team-rating engines (games strictly before the query day)
import forward as fw  # forward_261127: phase-1 library + guarded <= 2025-26 outcome join, read-only DB helpers

REPO = fw.REPO
OUT = REPO / "outputs" / "ncaab" / "total_261128"
DATA = REPO / "data" / "research" / "ncaab_market" / "total_261128"
EASTERN = ZoneInfo("America/New_York")

MODEL_ID = "ncaab-atlas"  # operator naming 2026-11-28 (working names were ncaab-full-research-model-261128, ncaab-research-v2)
MARKETS = ("total", "spread", "moneyline")
OPENER_2027 = "2026-11-02"
EARLY_GAMES = 8  # "early season": the team with fewer games has played < 8 (engine's D1-vs-D1 count)
REST_CAP = 7.0  # days of rest are capped here; a team's first game of the season counts as REST_CAP
BOOT = {"resamples": 2000, "seed": 17}


def canonical_sha(obj: Any) -> str:
    """sha256 of canonical JSON content (sorted keys, no whitespace): immune to CRLF/LF byte drift."""
    return hashlib.sha256(json.dumps(clean(obj), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def clean(o: Any) -> Any:
    """Recursively make JSON-safe: NaN / inf -> None, numpy scalars -> Python."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [clean(v) for v in o.tolist()]
    if isinstance(o, bool | np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, float | np.floating):
        v = float(o)
        return v if math.isfinite(v) else None
    return o


def write_json(path: Path, obj: Any) -> None:
    """LF-only, sorted, NaN-free JSON (pinned files are hashed on content, not bytes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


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
            fh.write(json.dumps(clean(r), sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def utc_now() -> datetime:
    return datetime.now(UTC)


def et_day(ts: datetime) -> str:
    return ts.astimezone(EASTERN).date().isoformat()


def days_between(a: str, b: str) -> int:
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def refuse(msg: str) -> None:
    fw.refuse(msg)


# ============================================================================================ numerics
def ncdf(z: np.ndarray) -> np.ndarray:
    from scipy.special import ndtr

    return ndtr(np.asarray(z, float))


def logloss(p: np.ndarray, o: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return -(o * np.log(q) + (1 - o) * np.log(1 - q))


def boot_day(days: np.ndarray, x: np.ndarray) -> dict[str, Any]:
    """Mean of x with a day-clustered bootstrap 95% CI and two-sided p (per-day sums / counts resampled)."""
    x = np.asarray(x, float)
    if not len(x):
        return {"n": 0}
    u, di = np.unique(np.asarray(days), return_inverse=True)
    s = np.bincount(di, weights=x, minlength=len(u))
    c = np.bincount(di, minlength=len(u)).astype(float)
    rng = np.random.default_rng(BOOT["seed"])
    w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=BOOT["resamples"]).astype(float)
    bm = (w @ s) / np.maximum(w @ c, 1e-12)
    p2 = float(min(1.0, 2 * min((bm <= 0).mean(), (bm >= 0).mean())))
    return {"point": float(x.mean()), "ci95": [float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))],
            "p_two_sided": max(p2, 1 / BOOT["resamples"]), "n": len(x), "n_days": len(u)}  # fmt: skip
