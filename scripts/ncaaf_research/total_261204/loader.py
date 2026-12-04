"""Read-only, prior-season-only loader shared by NCAAF-7 and NCAAF-8."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (HERE, REPO / "scripts", REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cfb_v7_fit as v7
import cfb_v71_fit as v71
import lib

OUT = REPO / "outputs" / "ncaaf" / "total_261204"
V71_SPEC = REPO / "outputs" / "ncaaf" / "cfb_v71_spec.json"
HEAD_SPEC = REPO / "outputs" / "ncaaf" / "challenger_261127" / "candidate_spec.json"


def lower_priority() -> None:
    """The host runs live scheduled jobs: research yields to them."""
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)  # BELOW_NORMAL_PRIORITY_CLASS


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_games() -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """(frame, walk rows) aligned row for row: every prior-season game with a v7.1 call, a v5 replay and a
    result. Walk rows carry ``margin`` and ``total``."""
    lower_priority()
    if v7.project is not v71.project:
        raise RuntimeError("v7.project is not v7.1's project (neutral intercept would be dropped)")
    outcomes: dict[str, tuple[float, float]] = {}
    for r in lib.jsonl(lib.INPUTS / "v5_replay_rows.jsonl"):
        if lib.is_allowed(r["season"], r["start_utc"]):
            outcomes[str(r["event_id"])] = (float(r["margin"]), float(r["total"]))
    snap = {}
    for r in lib.jsonl(lib.INPUTS / "history_snapshot.jsonl"):
        snap[str(r["event_id"])] = {k: r.get(k) for k in ("home", "game_class", "neutral", "start_utc")}
    walk: dict[str, dict[str, Any]] = {}
    for name in ("v71_walk.jsonl", "v71_walk_holdout.jsonl"):
        for r in lib.jsonl(lib.INPUTS / name):
            if int(r["season"]) <= lib.LAST_SEASON and "no_call" not in r:
                walk[str(r["event_id"])] = r
    base = pd.read_parquet(lib.BASELINE_PARQUET)
    base["event_id"] = base["event_id"].astype(str)
    base = base[base["season"] <= lib.LAST_SEASON]
    keep = base["event_id"].isin(walk) & base["event_id"].isin(outcomes) & base["v5_tot"].notna()
    df = base[keep].sort_values(["start_utc", "event_id"]).reset_index(drop=True)
    if not all(lib.is_allowed(s, k) for s, k in zip(df["season"], df["start_utc"], strict=True)):
        raise RuntimeError("a current-season row reached the frame")
    rows = []
    for e in df["event_id"]:
        margin, total = outcomes[e]
        rows.append({**walk[e], "margin": margin, "total": total})
    df["margin"] = [r["margin"] for r in rows]
    df["total"] = [r["total"] for r in rows]
    df["window"] = [lib.window_of(str(d)) for d in df["eastern_date"]]
    df["wk"] = [lib.week_label(str(d)) for d in df["eastern_date"]]
    df["home"] = [snap[e]["home"] for e in df["event_id"]]
    spec = json.loads(V71_SPEC.read_text(encoding="utf-8"))
    mu, tot = v7.project(rows, spec["stage2"])
    worst = max(float(np.abs(tot - df["v71_tot"]).max()), float(np.abs(mu - df["v71_mu"]).max()))
    if worst > 1e-9:
        raise RuntimeError(f"v7.1 rebuild differs from the baseline export by {worst}")
    return df, rows


def input_hashes() -> dict[str, str]:
    files = [
        lib.INPUTS / n
        for n in (
            "v5_replay_rows.jsonl",
            "v71_walk.jsonl",
            "v71_walk_holdout.jsonl",
            "history_snapshot.jsonl",
        )
    ]
    files += [lib.BASELINE_PARQUET, lib.QB_ROWS, V71_SPEC, HEAD_SPEC]
    return {p.name: sha256(p) for p in files}


def write_json(name: str, payload: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
