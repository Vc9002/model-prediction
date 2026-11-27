"""quick-261127-inv-ncaaf-line-correction: NCAAF margin and total as THE LINE PLUS A CORRECTION.

RESEARCH ONLY. Nothing served, promoted, configured, calibrated or written to a ledger / state file. Runtime
databases are opened read-only. No scraping: every input is already ingested locally.

Ideas (K, logged in the discovery rule before any fit):
  margin  S_ENS  precision-weighted ensemble: line + w_b * (v7.1 - line), w by games-played bucket (OLS, no icpt)
          S_RIDGE ridge correction on v7.1-minus-line, week / games interactions (V5 form), rest, FCS, conf, neutral
          S_GBM  gradient-boosted correction on the same columns
          S_LINE ridge correction on line-only columns (no model input): is the line itself biased?
          S_COVER cover probability from the residual distribution (heteroscedastic SD, temperature on validation)
  total   T_ENS / T_RIDGE / T_GBM / T_LINE (T_RIDGE / T_GBM add V7 pace x points per drive) and T_OVER
  opener  O_S / O_T: the selected recipe refit with the CFBD opener as the base line (2021 on); the tradable base
Every correction carries a shrink multiplier c in {0, 0.25, 0.5, 0.75, 1} chosen on validation (v7.1 is
in-sample on the train window, so a train-fit weight on v7.1-minus-line is inflated).

Commands: discovery-rule | build | discover | prior-check | freeze | coverage | rule | verify-pin | dryrun | run
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")  # host memory pressure: GBM / BLAS capped at 2 threads

import numpy as np

HERE = Path(__file__).resolve().parent
for _d in ("forward_261127", "feature_lab_261127", "baseline_261127", "challenger_261127", ""):
    sys.path.insert(0, str(HERE.parent / _d) if _d else str(HERE.parent))

import accuracy as acc

pnl = acc.pnl
fw = pnl.fw
fc = fw.fc
nc = fc.nc

REPO = fc.REPO
OUT = REPO / "outputs" / "ncaaf" / "inv_linecorr_261127"
DATA = REPO / "data" / "research" / "ncaaf_inv_linecorr_261127"  # gitignored working files
DOC = REPO / "outputs" / "ncaaf" / "ncaaf_inv_linecorr_261127.md"
RULE_DISC = HERE / "rule_discovery_linecorr_261127.json"
RULE_DISC_SHA = HERE / "rule_discovery_linecorr_261127.sha256"
RULE_ADD = HERE / "rule_addendum_linecorr_261127.json"
RULE_ADD_SHA = HERE / "rule_addendum_linecorr_261127.sha256"
BUILD_MANIFEST = OUT / "build_manifest.json"
SELECTION = OUT / "validation_selection.json"
PRIOR_CHECK = OUT / "prior_holdout_check.json"
FROZEN = OUT / "frozen_specs.json"
COVERAGE = OUT / "coverage_2026.json"
RESULT = OUT / "result_2026.json"
READ_LOG_PRIOR = OUT / "read_log_prior.jsonl"
READ_LOG = OUT / "read_log.jsonl"
PRIOR_PARQUET = DATA / "prior_frame.parquet"
F26_PARQUET = DATA / "f2026_frame.parquet"
W3_PARQUET = DATA / "w3_frame.parquet"
GBM_DIR = DATA / "gbm"
CHALLENGER_W3 = REPO / "outputs" / "ncaaf" / "challenger_261127" / "w3_rows.jsonl"

SHRINK_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
RIDGE_ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)
GBM_PARAMS = {
    "loss": "squared_error",
    "learning_rate": 0.03,
    "max_iter": 300,
    "max_depth": 3,
    "min_samples_leaf": 200,
    "l2_regularization": 1.0,
    "random_state": 0,
}
G_BUCKETS = ((0, 1), (2, 3), (4, 6), (7, 99))
REST_CAP = 21.0
ALPHA = 0.05
POWER_Z = 0.8416212335729143
MIN_N = 100
SMALLEST = {"mae": 0.25, "brier": 0.0043}
PRIOR_IDEAS = (
    "S_ENS",
    "S_RIDGE",
    "S_GBM",
    "S_LINE",
    "S_COVER",
    "T_ENS",
    "T_RIDGE",
    "T_GBM",
    "T_LINE",
    "T_OVER",
    "O_S",
    "O_T",
)
FAMILY_2026 = (
    "M1_margin_mae_vs_close",
    "M2_total_mae_vs_close",
    "M3_cover_brier_vs_50",
    "M4_over_brier_vs_50",
    "M5_cover_brier_vs_base_rate",
    "M6_over_brier_vs_base_rate",
)
REST_COLS = ("rest_h", "rest_a", "rest_diff", "bye_h", "bye_a", "short_h", "short_a")
CTX_COLS = ("early", "fcs", "neutral", "conf", "post")
S_MODEL = ("d", "d_w0_4", "d_w5_9", "d_w10p", "d_post", "d_g")
T_MODEL = ("dt", "dt7", "dt_w0_4", "dt_w5_9", "dt_w10p", "dt_post", "dt_g", "v7_pace_ppd")
COLS = {
    "S_RIDGE": ("L", "absL", *S_MODEL, *CTX_COLS, *REST_COLS),
    "S_LINE": ("L", "absL", *CTX_COLS, *REST_COLS),
    "T_RIDGE": ("Lt", "absL", *T_MODEL, *CTX_COLS, *REST_COLS),
    "T_LINE": ("Lt", "absL", *CTX_COLS, *REST_COLS),
}
COLS["S_GBM"], COLS["T_GBM"] = COLS["S_RIDGE"], COLS["T_RIDGE"]
NOT_BUILDABLE = {
    "travel distance / time zones (N7 travel, tz)": "prior-season values come from CFBD venue context; no 2026 CFBD "
    "venue context is held and the 2026 ledger travel field has a different definition and coverage",
    "weather": "no point-in-time prior-season weather in the library (observed weather NOT_WORTH_BUILDING); 2026 "
    "ledger weather is forecast-only for served rows",
    "N1-N6 play-by-play groups": "2026 play-by-play extras never extracted (the other agent's task B)",
    "V4 / N9 / N10 / N11 (CFBD SP+, polls, coaches, rivalry)": "need 2026 CFBD, not held",
    "N8 QB continuity, injuries, portal-in": "no point-in-time prior-season source",
    "decision-time lines before 2026-11-15": "only the CFBD opener (no timestamp) exists before the ESPN capture",
}


def now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


# ================================================================================================ rules
def _sha_ok(path: Path, sha_path: Path) -> tuple[bool, str]:
    sha = nc.canonical_sha256(json.loads(path.read_text(encoding="utf-8")))
    stamp = sha_path.read_text(encoding="utf-8").split()[0] if sha_path.exists() else ""
    return sha == stamp, sha


def _write_rule(obj: Mapping[str, Any], path: Path, sha_path: Path) -> str:
    nc.write_json(path, obj)
    sha = nc.canonical_sha256(obj)
    sha_path.write_text(f"{sha}  {path.name}\n", encoding="utf-8", newline="\n")
    return sha


def discovery_rule() -> dict[str, Any]:
    return {
        "id": "ncaaf-inv-linecorr-discovery-rule-1",
        "brief": ".planning/quick/261127-fwd-forward-read-2026-27/BRIEF-NCAAF-SPREAD.md task (C)",
        "data": "prior seasons only (season <= 2025, kickoff < 2026-08-01): phase-1 library cohort (8,620 v7.1-called "
        "games) with phase-1 windows (train to 2022-09-17, validation 2022-09-18..2024-09-07, holdout after); "
        "ESPN closes (phase-1 selected), CFBD multi-book median opener (2021 on); outcomes via nc.join_outcomes",
        "base_lines": {
            "close": "ESPN close home margin / total",
            "opener": "CFBD median opener (no timestamp)",
        },
        "ideas_K": list(PRIOR_IDEAS),
        "K": len(PRIOR_IDEAS),
        "columns": {k: list(v) for k, v in COLS.items()},
        "ens": {
            "buckets_min_games_played": [list(b) for b in G_BUCKETS],
            "fit": "OLS of y - L on d x bucket, no intercept, train",
        },
        "ridge": {
            "alphas": list(RIDGE_ALPHAS),
            "prep": "train-only mean impute, z-scale, missing indicators",
        },
        "gbm": GBM_PARAMS,
        "shrink_grid": list(SHRINK_GRID),
        "selection": "per idea: (alpha, shrink) minimising validation MAE; per market: the point idea (ENS / RIDGE / "
        "GBM / LINE) with the lowest validation MAE (ties to the simpler, in that order); thresholds and choices on "
        "validation only",
        "probability": "cover / over from the selected point spec: v7.1 keyed margin pmf (theta) balanced at "
        "line + correction (total: discretised normal at line + correction) with a heteroscedastic SD "
        "exp(Z gamma), Z = [1, |L|/10, (Lt - 55)/10, early, fcs, post] fit by normal NLL on train residuals, then "
        "one temperature on the logit fit on validation (pushes excluded); zero correction gives exactly 50% at the "
        "line",
        "opener_specs": "O_S / O_T: the selected margin / total recipe refit with the opener as base on train rows with "
        "an opener (2021 on); its own shrink / SD / temperature on validation",
        "prior_check": "one logged read of the phase-1 holdout (PROVISIONAL: every lined window was read before): "
        "paired per game line loss minus candidate loss (MAE; Brier vs 50% and vs the train base rate), "
        "date-clustered bootstrap 4000 seed 17, one-sided p, Holm over K = 12; 2024 vs 2025 split descriptive "
        "(2025 is the only season outside v7.1's fit / selection samples)",
        "features_note": "v7.1 is in-sample on train (stage 2 to 2022-11-11): train-fit v7.1 weights are inflated, "
        "hence the validation shrink",
        "not_buildable": NOT_BUILDABLE,
    }


def cmd_discovery_rule(_: argparse.Namespace) -> int:
    print(_write_rule(discovery_rule(), RULE_DISC, RULE_DISC_SHA))
    return 0


def _git(*args: str) -> str:
    return fw._git(*args)


def committed(paths: Sequence[Path]) -> bool:
    rel = [p.relative_to(REPO).as_posix() for p in paths]
    return all(_git("log", "-1", "--format=%H", "--", p) for p in rel) and not _git(
        "status", "--porcelain", "--", *rel
    )


# ================================================================================================ features
def kick_index(games: Sequence[Mapping[str, Any]]) -> dict[tuple[int, str], list[datetime]]:
    """(season, team) -> sorted kickoffs from schedule-like rows (kickoffs are pre-game facts)."""
    out: dict[tuple[int, str], set[datetime]] = defaultdict(set)
    for g in games:
        k = nc.parse_kickoff(g.get("start_utc") or g.get("kickoff_utc"))
        if k is None:
            continue
        s = int(g.get("season") or nc.season_of(k))
        for t in (g.get("home_id"), g.get("away_id")):
            if t is not None:
                out[(s, str(t))].add(k)
    return {k: sorted(v) for k, v in out.items()}


def rest_days(idx: Mapping[tuple[int, str], list[datetime]], season: int, team: Any, kick: Any) -> float:
    k = nc.parse_kickoff(kick)
    prev = [x for x in idx.get((int(season), str(team)), []) if k is not None and x < k]
    return (k - prev[-1]).total_seconds() / 86400.0 if prev else math.nan


def feature_table(
    *,
    L: np.ndarray,
    Lt: np.ndarray,
    mu: np.ndarray,
    tot: np.ndarray,
    v7adj: np.ndarray,
    pace_ppd: np.ndarray,
    g: np.ndarray,
    week: np.ndarray,
    post: np.ndarray,
    fcs: np.ndarray,
    neutral: np.ndarray,
    conf: np.ndarray,
    rest_h: np.ndarray,
    rest_a: np.ndarray,
) -> dict[str, np.ndarray]:
    """One builder for prior seasons, 2026 and any decision-time line (L home margin, Lt total)."""
    f = lambda a: np.asarray(a, dtype=float)
    L, Lt, mu, tot, g, week = f(L), f(Lt), f(mu), f(tot), f(g), f(week)
    post = np.asarray(post, bool)
    d, dt = mu - L, tot - Lt
    w0 = (week <= 4) & ~post
    w1 = (week >= 5) & (week <= 9) & ~post
    w2 = (week >= 10) & ~post
    gw = np.minimum(g, 8.0) / 8.0
    rh, ra = np.minimum(f(rest_h), REST_CAP), np.minimum(f(rest_a), REST_CAP)
    return {
        "L": L,
        "Lt": Lt,
        "absL": np.abs(L),
        "d": d,
        "d_w0_4": d * w0,
        "d_w5_9": d * w1,
        "d_w10p": d * w2,
        "d_post": d * post,
        "d_g": d * gw,
        "dt": dt,
        "dt7": tot + f(v7adj) - Lt,
        "dt_w0_4": dt * w0,
        "dt_w5_9": dt * w1,
        "dt_w10p": dt * w2,
        "dt_post": dt * post,
        "dt_g": dt * gw,
        "v7_pace_ppd": f(pace_ppd) - Lt,
        "early": (g < 3).astype(float),
        "fcs": f(fcs),
        "neutral": f(neutral),
        "conf": f(conf),
        "post": post.astype(float),
        "rest_h": rh,
        "rest_a": ra,
        "rest_diff": rh - ra,
        "bye_h": (np.nan_to_num(rh) >= 13).astype(float),
        "bye_a": (np.nan_to_num(ra) >= 13).astype(float),
        "short_h": ((rh <= 5.5) & np.isfinite(rh)).astype(float),
        "short_a": ((ra <= 5.5) & np.isfinite(ra)).astype(float),
        "g": g,
    }


def v7_pieces(rows: Sequence[Mapping[str, Any]], mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frozen phase-1 V7 head adjustment (a_total:V7, train window) and the raw pace x points-per-drive sum."""
    head = json.loads(pnl.HEADS.read_text(encoding="utf-8"))["heads"]["a_total:V7"]["head"]
    x = pnl.feature_matrix("V7", rows, mu, head["cols"])
    raw = pnl.v7_cols(rows)[:, 2]
    return pnl.head_predict(head, x), raw


def opener_reader(season: int) -> dict[str, dict[str, float | None]]:
    """CFBD multi-book median opener per ESPN event (cfb_v7_fit.load_cfbd_lines rule) through a field whitelist:
    scores and ``completed`` are never read into memory beyond the json parse."""
    import statistics

    keep = (
        "espn_event_id",
        "espn_match_status",
        "season",
        "spread_espn_home_open",
        "total_open",
        "ml_spread_sign_conflict",
        "open_close_sign_conflict",
    )
    accm: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for raw in fc._jsonl(fc.CFBD_LINES_RAW):
        if raw.get("season") != season:
            continue
        r = {k: raw.get(k) for k in keep}
        del raw
        e = r["espn_event_id"]
        if not e or str(r["espn_match_status"]).startswith("NO_CALL"):
            continue
        if r["ml_spread_sign_conflict"] or r["open_close_sign_conflict"]:
            continue
        if r["spread_espn_home_open"] is not None:
            accm[str(e)]["om"].append(-float(r["spread_espn_home_open"]))
        if r["total_open"] is not None:
            accm[str(e)]["ot"].append(float(r["total_open"]))
    return {
        e: {
            "om": statistics.median(a["om"]) if a.get("om") else None,
            "ot": statistics.median(a["ot"]) if a.get("ot") else None,
        }
        for e, a in accm.items()
    }


def _frame_from(
    rows: Sequence[Mapping[str, Any]], pr: Mapping[str, np.ndarray], extra: Mapping[str, Any]
) -> Any:
    import pandas as pd

    mu, tot = pr["mu"], pr["tot"]
    v7adj, pace = v7_pieces(rows, mu)
    df = pd.DataFrame(
        {
            "event_id": [str(r["event_id"]) for r in rows],
            "start_utc": [str(r["start_utc"]) for r in rows],
            "date": [nc.eastern_date(r["start_utc"]) for r in rows],
            "season": [int(r["season"]) for r in rows],
            "week": [int(r["week"]) for r in rows],
            "g": [float(min(r["home_games"], r["away_games"])) for r in rows],
            "fcs": [float(bool(r["is_fcs"])) for r in rows],
            "neutral": [float(bool(r["neutral"])) for r in rows],
            "v71_mu": mu,
            "v71_tot": tot,
            "v71_sd": pr["sd"],
            "v71_tsd": pr["tsd"],
            "v71_p_home": pr["p_home"],
            "v7adj": v7adj,
            "pace_ppd": pace,
        }
    )
    for k, v in extra.items():
        df[k] = v
    return df


def build_prior() -> tuple[Any, dict[str, Any]]:
    import baseline as b
    import pandas as pd

    lib = pd.read_parquet(nc.LAB_DIR / "feature_lab" / "library.parquet")
    lib["event_id"] = lib["event_id"].astype(str)
    lib = lib.set_index("event_id")
    base = pd.read_parquet(b.PARQUET)
    b.assert_outcome_free(base.columns)
    base["event_id"] = base["event_id"].astype(str)
    base = base.set_index("event_id")
    rows = [
        {k: v for k, v in r.items() if k not in fc.OUTCOME_KEYS}
        for r in fw.prior_walk()
        if "no_call" not in r
    ]
    rows = [r for r in rows if r["event_id"] in lib.index]
    pr = fc.arm_probs(rows, fc.arm_a())
    ids = [r["event_id"] for r in rows]
    bb, ll = base.reindex(ids), lib.reindex(ids)
    kidx = kick_index(fw.prior_walk())  # every walk game incl. v7.1 no-calls; kickoffs and team ids only
    extra = {
        "window": ll["window"].astype(str).to_numpy(),
        "post": ll["postseason"].to_numpy(bool),
        "conf": bb["is_conf"].astype(float).to_numpy(),
        "L": bb["close_home_margin"].to_numpy(float),
        "Lt": bb["close_total"].to_numpy(float),
        "Lo": bb["cfbd_open_margin"].to_numpy(float),
        "Lot": bb["cfbd_open_total"].to_numpy(float),
        "rest_h": [rest_days(kidx, r["season"], r["home_id"], r["start_utc"]) for r in rows],
        "rest_a": [rest_days(kidx, r["season"], r["away_id"], r["start_utc"]) for r in rows],
    }
    df = _frame_from(rows, pr, extra)
    # parity: research v7.1 path vs the phase-1 baseline export and library V7 columns
    head = json.loads(pnl.HEADS.read_text(encoding="utf-8"))["heads"]["a_total:V7"]["head"]
    lib_adj = pnl.head_predict(head, ll[head["cols"]].to_numpy(float))
    par = {
        "mu_max_abs_dev": float(np.nanmax(np.abs(df["v71_mu"].to_numpy() - bb["v71_mu"].to_numpy(float)))),
        "tot_max_abs_dev": float(np.nanmax(np.abs(df["v71_tot"].to_numpy() - bb["v71_tot"].to_numpy(float)))),
        "v7adj_max_abs_dev": float(np.nanmax(np.abs(df["v7adj"].to_numpy() - lib_adj))),
        "week_mismatch": int((df["week"].to_numpy() != ll["week"].to_numpy(int)).sum()),
    }
    if (
        max(par["mu_max_abs_dev"], par["tot_max_abs_dev"], par["v7adj_max_abs_dev"]) > 1e-4
        or par["week_mismatch"]
    ):
        raise SystemExit(f"STOP: prior parity failed {par}")
    return df, par


def build_2026(prep: Any) -> tuple[Any, dict[str, Any]]:
    rows = prep.called
    opens = opener_reader(2026)
    kidx = kick_index(prep.walk)
    cl = lambda e, k: (prep.closes.get(e) or {}).get(k)
    extra = {
        "window": ["f2026"] * len(rows),
        "post": [False] * len(rows),
        "conf": [float(bool(prep.meta[r["event_id"]]["is_conf"])) for r in rows],
        "L": [
            (-cl(r["event_id"], "hsl")) if cl(r["event_id"], "hsl") is not None else math.nan for r in rows
        ],
        "Lt": [
            cl(r["event_id"], "total") if cl(r["event_id"], "total") is not None else math.nan for r in rows
        ],
        "Lo": [_nan((opens.get(r["event_id"]) or {}).get("om")) for r in rows],
        "Lot": [_nan((opens.get(r["event_id"]) or {}).get("ot")) for r in rows],
        "rest_h": [rest_days(kidx, 2026, r["home_id"], r["start_utc"]) for r in rows],
        "rest_a": [rest_days(kidx, 2026, r["away_id"], r["start_utc"]) for r in rows],
    }
    df = _frame_from(rows, prep.pa, extra)
    dev = float(np.max(np.abs(df["v71_mu"].to_numpy() - prep.pa["mu"])))
    return df, {"rows": len(df), "pa_mu_dev": dev}


def _nan(v: Any) -> float:
    return math.nan if v is None else float(v)


def _w3_raw_lines() -> list[str]:
    return [ln for ln in CHALLENGER_W3.read_text(encoding="utf-8").splitlines() if ln.strip()]


def ledger_conf(ledgers_db: Path, events: set[str]) -> dict[str, bool]:
    """is_conference_matchup from any NCAAF ledger row's feature payload (no outcome field is selected)."""
    import sqlite3

    conn = sqlite3.connect(f"{Path(ledgers_db).resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    try:
        rows = conn.execute(
            "SELECT event_id, json_extract(feature_payload_json, '$.features.is_conference_matchup') FROM "
            "ledger_records WHERE sport = 'ncaaf'"
        ).fetchall()
    finally:
        conn.close()
    out: dict[str, bool] = {}
    for e, v in rows:
        if str(e) in events and v is not None and str(e) not in out:
            out[str(e)] = bool(v)
    return out


def build_w3(prep: Any) -> tuple[Any, dict[str, Any]]:
    """Fresh games after the cohort (challenger W3 rows, outcome-free): line = last ESPN pre-kickoff capture."""
    import challenger as ch

    sched = {str(g["event_id"]): g for g in ch.schedule_window(Path(fc.runtime_paths().runtime_root))}
    rows = [json.loads(x) for x in _w3_raw_lines()]
    ok = [r for r in rows if r["status"] == "ok"]
    conf = ledger_conf(fc.runtime_paths().ledgers_db, {str(r["event_id"]) for r in ok})
    keep, dropped = [], Counter()
    for r in ok:
        e = str(r["event_id"])
        if e not in conf:
            dropped["NO_CALL_CONF_UNKNOWN"] += 1
            continue
        if e not in sched:
            dropped["NO_CALL_NOT_IN_SCHEDULE"] += 1
            continue
        # every W3 kickoff is in season week >= 12, so only the week-10+ bucket applies
        keep.append(
            {**r, "event_id": e, "week": 13, "home_id": sched[e]["home_id"], "away_id": sched[e]["away_id"]}
        )
    kidx = kick_index(list(prep.walk) + list(sched.values()))
    pr = fc.arm_probs(keep, fc.arm_a())
    ln = lambda r, k: _nan((r.get("line") or {}).get(k))
    extra = {
        "window": ["w3"] * len(keep),
        "post": [False] * len(keep),
        "conf": [float(conf[r["event_id"]]) for r in keep],
        "L": [-ln(r, "hsl") for r in keep],
        "Lt": [ln(r, "total") for r in keep],
        "Lo": [math.nan] * len(keep),
        "Lot": [math.nan] * len(keep),
        "rest_h": [rest_days(kidx, 2026, r["home_id"], r["start_utc"]) for r in keep],
        "rest_a": [rest_days(kidx, 2026, r["away_id"], r["start_utc"]) for r in keep],
        "served_mu": [_nan((r.get("served") or {}).get("mu")) for r in keep],
        "served_tot": [_nan((r.get("served") or {}).get("tot")) for r in keep],
        "served_p_home": [_nan((r.get("served") or {}).get("p_home")) for r in keep],
        "line_observed_at": [(r.get("line") or {}).get("observed_at_utc") for r in keep],
    }
    df = _frame_from(keep, pr, extra)
    dev = float(np.max(np.abs(df["v71_mu"].to_numpy() - np.array([r["serving_mu"] for r in keep]))))
    return df, {"rows": len(df), "dropped": dict(dropped), "serving_mu_dev": dev}


def feats_of(df: Any, base: str = "close", L: Any = None, Lt: Any = None) -> dict[str, np.ndarray]:
    if L is None:
        L = df["L"] if base == "close" else df["Lo"]
        Lt = df["Lt"] if base == "close" else df["Lot"]
    return feature_table(
        L=np.asarray(L, float),
        Lt=np.asarray(Lt, float),
        mu=df["v71_mu"].to_numpy(float),
        tot=df["v71_tot"].to_numpy(float),
        v7adj=df["v7adj"].to_numpy(float),
        pace_ppd=df["pace_ppd"].to_numpy(float),
        g=df["g"].to_numpy(float),
        week=df["week"].to_numpy(float),
        post=df["post"].to_numpy(bool),
        fcs=df["fcs"].to_numpy(float),
        neutral=df["neutral"].to_numpy(float),
        conf=df["conf"].to_numpy(float),
        rest_h=df["rest_h"].to_numpy(float),
        rest_a=df["rest_a"].to_numpy(float),
    )


def cmd_build(_: argparse.Namespace) -> int:
    t0 = time.time()
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    prior, par = build_prior()
    prior.to_parquet(PRIOR_PARQUET, index=False)
    prep = fw.Prep(with_ledger=False)
    f26, a26 = build_2026(prep)
    for c in ("margin", "total", "home_score", "away_score"):
        if c in f26.columns:
            raise nc.PriorSeasonGuardError("outcome column in the 2026 frame")
    f26.to_parquet(F26_PARQUET, index=False)
    w3, a3 = build_w3(prep)
    w3.to_parquet(W3_PARQUET, index=False)
    fin = lambda df, c: int(np.isfinite(df[c].to_numpy(float)).sum())
    man = {
        "id": "ncaaf-inv-linecorr-build-261127",
        "as_of_utc": now_iso(),
        "outcome_free_2026": True,
        "prior": {
            "rows": len(prior),
            "by_window": dict(Counter(prior["window"])),
            "close_margin": fin(prior, "L"),
            "close_total": fin(prior, "Lt"),
            "open_margin": fin(prior, "Lo"),
            "open_total": fin(prior, "Lot"),
            "rest_h_missing": int(np.isnan(prior["rest_h"].to_numpy(float)).sum()),
            "parity": par,
            "sha256": nc.file_sha256(PRIOR_PARQUET),
        },
        "f2026": {
            **a26,
            "close_margin": fin(f26, "L"),
            "close_total": fin(f26, "Lt"),
            "open_margin": fin(f26, "Lo"),
            "open_total": fin(f26, "Lot"),
            "rest_h_missing": int(np.isnan(f26["rest_h"].to_numpy(float)).sum()),
            "kickoff_range": [str(f26["start_utc"].min()), str(f26["start_utc"].max())],
            "sha256": nc.file_sha256(F26_PARQUET),
        },
        "w3": {
            **a3,
            "capture_line_margin": fin(w3, "L"),
            "capture_line_total": fin(w3, "Lt"),
            "served_mu": fin(w3, "served_mu"),
            "sha256": nc.file_sha256(W3_PARQUET),
        },
        "seconds": round(time.time() - t0, 1),
    }
    nc.write_json(BUILD_MANIFEST, man)
    print(json.dumps(man, indent=1))
    return 0


# ================================================================================================ models
@dataclass
class Spec:
    """One fitted point correction: kind in ens | ridge | gbm | zero, then y_hat = base + shrink * raw_correction."""

    idea: str
    market: str  # margin | total
    base: str  # close | opener
    kind: str
    cols: tuple[str, ...]
    shrink: float
    alpha: float | None = None
    w: list[float] | None = None
    prep: dict[str, Any] | None = None
    beta: list[float] | None = None
    icpt: float = 0.0
    gbm_path: str | None = None
    sd_gamma: list[float] | None = None
    temp: float | None = None

    def raw(self, f: Mapping[str, np.ndarray]) -> np.ndarray:
        n = len(f["L"])
        if self.kind == "zero":
            return np.zeros(n)
        if self.kind == "ens":
            dd = f["d"] if self.market == "margin" else f["dt"]
            out = np.zeros(n)
            for (lo, hi), w in zip(G_BUCKETS, self.w or [], strict=True):
                m = (f["g"] >= lo) & (f["g"] <= hi)
                out = out + np.where(m, w * np.nan_to_num(dd), 0.0)
            return out
        x = np.column_stack([f[c] for c in self.cols])
        if self.kind == "ridge":
            p = self.prep or {}
            mean, sd, ind = np.array(p["mean"]), np.array(p["sd"]), np.array(p["ind"], int)
            miss = ~np.isfinite(x)
            z = (np.where(miss, mean, x) - mean) / sd
            if len(ind):
                z = np.column_stack([z, miss[:, ind].astype(float)])
            return z @ np.array(self.beta) + self.icpt
        return _gbm_load(self.gbm_path).predict(x)

    def line(self, f: Mapping[str, np.ndarray]) -> np.ndarray:
        return f["L"] if self.market == "margin" else f["Lt"]

    def predict(self, f: Mapping[str, np.ndarray]) -> np.ndarray:
        return self.line(f) + self.shrink * self.raw(f)

    def to_json(self) -> dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


_GBM_CACHE: dict[str, Any] = {}


def _gbm_load(path: str | None) -> Any:
    if path not in _GBM_CACHE:
        with (REPO / str(path)).open("rb") as fh:
            _GBM_CACHE[str(path)] = pickle.load(fh)
    return _GBM_CACHE[str(path)]


def spec_from_json(d: Mapping[str, Any]) -> Spec:
    return Spec(**{**d, "cols": tuple(d["cols"])})


def fit_raw(
    idea: str,
    market: str,
    base: str,
    f: Mapping[str, np.ndarray],
    y: np.ndarray,
    rows: np.ndarray,
    alpha: float | None,
) -> Spec:
    line = f["L"] if market == "margin" else f["Lt"]
    r = (y - line)[rows]
    kind = {"ENS": "ens", "RIDGE": "ridge", "GBM": "gbm", "LINE": "ridge"}[idea.split("_")[1]]
    cols = COLS.get(idea, ())
    if kind == "ens":
        dd = (f["d"] if market == "margin" else f["dt"])[rows]
        gg = f["g"][rows]
        w = []
        for lo, hi in G_BUCKETS:
            m = (gg >= lo) & (gg <= hi) & np.isfinite(dd)
            w.append(float((dd[m] @ r[m]) / max(dd[m] @ dd[m], 1e-9)) if m.sum() > 10 else 0.0)
        return Spec(idea, market, base, "ens", (), 1.0, w=w)
    x = np.column_stack([f[c] for c in cols])[rows]
    if kind == "gbm":
        from sklearn.ensemble import HistGradientBoostingRegressor

        m = HistGradientBoostingRegressor(**GBM_PARAMS).fit(x, r)
        GBM_DIR.mkdir(parents=True, exist_ok=True)
        p = GBM_DIR / f"{idea}_{base}.pkl"
        with p.open("wb") as fh:
            pickle.dump(m, fh)
        rel = p.relative_to(REPO).as_posix()
        _GBM_CACHE[rel] = m
        return Spec(idea, market, base, "gbm", tuple(cols), 1.0, gbm_path=rel)
    ev = pnl._ev()
    pp = ev.Prep().fit(x)
    beta, icpt = ev.ridge_fit(pp.transform(x), r, float(alpha))
    return Spec(
        idea,
        market,
        base,
        "ridge",
        tuple(cols),
        1.0,
        alpha=float(alpha),
        prep={"mean": pp.mean.tolist(), "sd": pp.sd.tolist(), "ind": pp.ind.tolist()},
        beta=beta.tolist(),
        icpt=float(icpt),
    )


def mae(pred: np.ndarray, y: np.ndarray, m: np.ndarray) -> float:
    ok = m & np.isfinite(pred) & np.isfinite(y)
    return float(np.mean(np.abs(y[ok] - pred[ok])))


def select_point(
    idea: str,
    market: str,
    base: str,
    f: Mapping[str, np.ndarray],
    y: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
) -> tuple[Spec, list[dict[str, Any]]]:
    log = []
    alphas = RIDGE_ALPHAS if idea.split("_")[1] in ("RIDGE", "LINE") else (None,)
    best: tuple[float, Spec] | None = None
    for a in alphas:
        s = fit_raw(idea, market, base, f, y, tr, a)
        raw = s.raw(f)
        line = s.line(f)
        for c in SHRINK_GRID:
            v = mae(line + c * raw, y, va)
            log.append({"alpha": a, "shrink": c, "val_mae": v})
            if best is None or v < best[0] - 1e-12:
                s2 = Spec(**{**s.__dict__, "shrink": c})
                best = (v, s2)
    assert best is not None
    return best[1], log


# ------------------------------------------------------------------------------------------------ probabilities
def _v7():
    return fc.v71()[0]


def key_g() -> np.ndarray:
    v7 = _v7()
    return v7.key_multipliers(np.array(fc.spec()["margin_pmf"]["theta"]))


def sd_design(f: Mapping[str, np.ndarray]) -> np.ndarray:
    lt = np.nan_to_num((f["Lt"] - 55.0) / 10.0)
    al = np.nan_to_num(f["absL"] / 10.0)
    return np.column_stack([np.ones(len(lt)), al, lt, f["early"], f["fcs"], f["post"]])


def fit_sd(f: Mapping[str, np.ndarray], resid: np.ndarray, rows: np.ndarray) -> list[float]:
    from scipy.optimize import minimize

    z = sd_design(f)[rows]
    r = resid[rows]
    ok = np.isfinite(r)
    z, r = z[ok], r[ok]

    def nll(gm: np.ndarray) -> float:
        ls = z @ gm
        return float(np.sum(ls + 0.5 * r * r * np.exp(-2 * ls)))

    x0 = np.zeros(z.shape[1])
    x0[0] = math.log(float(np.std(r)))
    return minimize(nll, x0, method="BFGS").x.tolist()


def sd_of(f: Mapping[str, np.ndarray], gamma: Sequence[float]) -> np.ndarray:
    return np.exp(sd_design(f) @ np.array(gamma))


def margin_pmf_at(center: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """v7.1 keyed margin pmf, balanced (P(M > center) = P(M < center)) at center = line + correction."""
    c = np.asarray(center, float)
    ok = np.isfinite(c) & np.isfinite(sd)
    out = np.full((len(c), len(_v7().M_GRID)), np.nan)
    if ok.any():
        out[ok] = _v7().margin_pmf(c[ok], np.asarray(sd, float)[ok], key_g(), balanced=True)
    return out


def total_pmf_at(center: np.ndarray, sd: np.ndarray) -> np.ndarray:
    c = np.asarray(center, float)
    ok = np.isfinite(c) & np.isfinite(sd)
    out = np.full((len(c), len(_v7().T_GRID)), np.nan)
    if ok.any():
        out[ok] = _v7().total_pmf(c[ok], np.asarray(sd, float)[ok])
    return out


def temper(p: np.ndarray, t: float | None) -> np.ndarray:
    if t is None:
        return p
    q = np.clip(p, 1e-9, 1 - 1e-9)
    return 1 / (1 + np.exp(-t * np.log(q / (1 - q))))


def side_probs(
    market: str,
    center: np.ndarray,
    sd: np.ndarray,
    lines: np.ndarray,
    t: float | None,
    *,
    home_margin_line: bool = True,
) -> np.ndarray:
    """P(home cover | home margin line) or P(over | total line), pushes excluded, then temperature."""
    pm = margin_pmf_at(center, sd) if market == "margin" else total_pmf_at(center, sd)
    out = np.full(len(center), np.nan)
    for i in range(len(center)):
        if np.isfinite(lines[i]) and np.isfinite(pm[i]).all():
            out[i] = (
                fc.cover_prob(pm[i], float(lines[i]))
                if market == "margin"
                else fc.over_prob(pm[i], float(lines[i]))
            )
    return temper(out, t)


def side_outcome(market: str, y: np.ndarray, line: np.ndarray) -> np.ndarray:
    r = y - line
    return np.where(np.isfinite(r) & (r != 0), (r > 0).astype(float), np.nan)


def fit_temp(p: np.ndarray, yo: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    ok = np.isfinite(p) & np.isfinite(yo)
    q = np.clip(p[ok], 1e-9, 1 - 1e-9)
    lg = np.log(q / (1 - q))
    yy = yo[ok]

    def ll(t: float) -> float:
        s = np.clip(1 / (1 + np.exp(-t * lg)), 1e-9, 1 - 1e-9)
        return float(-np.mean(yy * np.log(s) + (1 - yy) * np.log(1 - s)))

    return float(minimize_scalar(ll, bounds=(0.0, 5.0), method="bounded").x)


def attach_prob(s: Spec, f: Mapping[str, np.ndarray], y: np.ndarray, tr: np.ndarray, va: np.ndarray) -> Spec:
    pred = s.predict(f)
    s.sd_gamma = fit_sd(f, y - pred, tr & np.isfinite(pred))
    line = s.line(f)
    p = side_probs(s.market, np.where(va, pred, np.nan), sd_of(f, s.sd_gamma), line, None)
    s.temp = fit_temp(p, side_outcome(s.market, y, line))
    return s


# ================================================================================================ discovery
def prior_data() -> tuple[Any, np.ndarray, np.ndarray]:
    import pandas as pd

    df = pd.read_parquet(PRIOR_PARQUET)
    outcomes, _ = nc.join_outcomes(df["event_id"].tolist())
    ym = np.array([outcomes[e]["margin"] for e in df["event_id"]], float)
    yt = np.array([outcomes[e]["total"] for e in df["event_id"]], float)
    return df, ym, yt


def cmd_discover(_: argparse.Namespace) -> int:
    ok, sha = _sha_ok(RULE_DISC, RULE_DISC_SHA)
    if not ok or not committed([RULE_DISC, RULE_DISC_SHA]):
        print("discovery rule not pinned / committed", file=sys.stderr)
        return 2
    df, ym, yt = prior_data()
    win = df["window"].to_numpy()
    tr, va = win == "train", win == "validation"
    out: dict[str, Any] = {
        "id": "ncaaf-inv-linecorr-validation-selection",
        "rule_sha256": sha,
        "as_of_utc": now_iso(),
        "note": "train fit, validation choice; holdout NOT touched",
        "ideas": {},
        "selected": {},
    }
    specs: dict[str, Spec] = {}
    for market, y, ideas in (
        ("margin", ym, ("S_ENS", "S_RIDGE", "S_GBM", "S_LINE")),
        ("total", yt, ("T_ENS", "T_RIDGE", "T_GBM", "T_LINE")),
    ):
        f = feats_of(df, "close")
        line = f["L"] if market == "margin" else f["Lt"]
        lined = np.isfinite(line)
        ref = mae(line, y, va & lined)
        for idea in ideas:
            s, log = select_point(idea, market, "close", f, y, tr & lined, va & lined)
            specs[idea] = s
            out["ideas"][idea] = {
                "chosen": {"alpha": s.alpha, "shrink": s.shrink},
                "val_mae": mae(s.predict(f), y, va & lined),
                "val_mae_line": ref,
                "grid": log,
                "w": s.w,
            }
        order = list(ideas)
        best = min(order, key=lambda k: (round(out["ideas"][k]["val_mae"], 9), order.index(k)))
        pidea = "S_COVER" if market == "margin" else "T_OVER"
        prob = attach_prob(Spec(**{**specs[best].__dict__, "idea": pidea}), f, y, tr & lined, va & lined)
        specs[pidea] = prob
        out["selected"][market] = {"point": best, "prob": pidea, "sd_gamma": prob.sd_gamma, "temp": prob.temp}
        # opener: the selected recipe refit with the opener as base (train rows with an opener)
        fo = feats_of(df, "opener")
        lo = np.isfinite(fo["L"] if market == "margin" else fo["Lt"])
        s_o, log_o = select_point(best, market, "opener", fo, y, tr & lo, va & lo)
        s_o.idea = "O_S" if market == "margin" else "O_T"
        s_o = attach_prob(s_o, fo, y, tr & lo, va & lo)
        specs[s_o.idea] = s_o
        out["ideas"][s_o.idea] = {
            "recipe": best,
            "chosen": {"alpha": s_o.alpha, "shrink": s_o.shrink},
            "val_mae": mae(s_o.predict(fo), y, va & lo),
            "val_mae_line": mae(fo["L"] if market == "margin" else fo["Lt"], y, va & lo),
            "grid": log_o,
            "train_rows": int((tr & lo).sum()),
            "val_rows": int((va & lo).sum()),
            "sd_gamma": s_o.sd_gamma,
            "temp": s_o.temp,
        }
    out["base_rates_train"] = {
        "home_cover": float(np.nanmean(side_outcome("margin", ym, feats_of(df)["L"])[tr])),
        "over": float(np.nanmean(side_outcome("total", yt, feats_of(df)["Lt"])[tr])),
    }
    out["specs"] = {k: v.to_json() for k, v in specs.items()}
    out["gbm_sha256"] = {p.name: nc.file_sha256(p) for p in sorted(GBM_DIR.glob("*.pkl"))}
    nc.write_json(SELECTION, out)
    print(
        json.dumps(
            {
                "selected": out["selected"],
                "val": {
                    k: (round(v["val_mae"], 4), round(v["val_mae_line"], 4), v["chosen"])
                    for k, v in out["ideas"].items()
                },
            },
            indent=1,
        )
    )
    return 0


def load_specs(path: Path = SELECTION) -> tuple[dict[str, Spec], dict[str, Any]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return {k: spec_from_json(v) for k, v in d["specs"].items()}, d


# ------------------------------------------------------------------------------------------------ prior check
def claim(log: Path, tag: str, what: str) -> dict[str, Any]:
    if fw.read_log_has(tag, log):
        raise SystemExit(f"{what}: already read under {tag[:16]}; a second read is refused")
    entry = {"rule_sha256": tag, "read_at_utc": now_iso(), "head": _git("rev-parse", "HEAD"), "what": what}
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def idea_losses(
    specs: Mapping[str, Spec], df: Any, ym: np.ndarray, yt: np.ndarray, base_rates: Mapping[str, float]
) -> dict[str, dict[str, np.ndarray]]:
    """Per game (line loss, candidate loss) for each idea; NaN where the idea does not apply."""
    out: dict[str, dict[str, np.ndarray]] = {}
    fcl, fop = feats_of(df, "close"), feats_of(df, "opener")
    for k in PRIOR_IDEAS:
        s = specs[k]
        f = fop if s.base == "opener" else fcl
        y = ym if s.market == "margin" else yt
        line = s.line(f)
        pred = s.predict(f)
        if k in ("S_COVER", "T_OVER"):
            p = side_probs(s.market, pred, sd_of(f, s.sd_gamma), line, s.temp)
            yo = side_outcome(s.market, y, line)
            br = base_rates["home_cover" if s.market == "margin" else "over"]
            out[k] = {"line": (0.5 - yo) ** 2, "cand": (p - yo) ** 2, "base_rate": (br - yo) ** 2}
        else:
            out[k] = {"line": np.abs(y - line), "cand": np.abs(y - pred)}
    return out


def cmd_prior_check(_: argparse.Namespace) -> int:
    ok, sha = _sha_ok(RULE_DISC, RULE_DISC_SHA)
    if not ok or not committed([RULE_DISC, RULE_DISC_SHA, SELECTION]):
        print("discovery rule / selection not committed", file=sys.stderr)
        return 2
    specs, sel = load_specs()
    df, ym, yt = prior_data()
    entry = claim(
        READ_LOG_PRIOR, f"{sha}:{nc.file_sha256(SELECTION)}", "prior-season holdout check (PROVISIONAL)"
    )
    ev = pnl._ev()
    ho = df["window"].to_numpy() == "holdout"
    dates = df["date"].to_numpy()
    seasons = df["season"].to_numpy()
    boot = ev.Boot(dates)
    L = idea_losses(specs, df, ym, yt, sel["base_rates_train"])
    rows = {}
    for k in PRIOR_IDEAS:
        d = L[k]["line"] - L[k]["cand"]
        m = ho & np.isfinite(d)
        s = ev.summarise(np.nan_to_num(d), boot, m)
        rec = {
            "n": s["n"],
            "estimate": s["estimate"],
            "ci95": s["ci95"],
            "p_one_sided": s["p_one_sided"],
            "line_loss": float(np.mean(L[k]["line"][m])),
            "cand_loss": float(np.mean(L[k]["cand"][m])),
        }
        if "base_rate" in L[k]:
            d2 = L[k]["base_rate"] - L[k]["cand"]
            s2 = ev.summarise(np.nan_to_num(d2), boot, m)
            rec["vs_base_rate"] = {
                "estimate": s2["estimate"],
                "ci95": s2["ci95"],
                "base_rate_loss": float(np.mean(L[k]["base_rate"][m])),
            }
        rec["by_season"] = {
            str(y): float(np.mean(d[m & (seasons == y)])) for y in (2024, 2025) if (m & (seasons == y)).any()
        }
        rec["n_by_season"] = {str(y): int((m & (seasons == y)).sum()) for y in (2024, 2025)}
        rows[k] = rec
    adj = ev.holm([rows[k]["p_one_sided"] for k in PRIOR_IDEAS])
    for k, a in zip(PRIOR_IDEAS, adj, strict=True):
        rows[k]["holm_p"] = a
        rows[k]["verdict"] = (
            "BEATS-LINE-PROVISIONAL" if a < ALPHA and rows[k]["estimate"] > 0 else "NO-BETTER-THAN-LINE"
        )
    # per-game SD and week design effect of the paired differences (2026 MDE proxy)
    weeks = np.array([f"{s}-{w:02d}" for s, w in zip(df["season"], df["week"], strict=True)])
    proxy = {}
    for k in PRIOR_IDEAS:
        for comp in ("line", "base_rate"):
            if comp not in L[k]:
                continue
            d = L[k][comp] - L[k]["cand"]
            m = ho & np.isfinite(d)
            sd = float(np.std(d[m], ddof=1))
            se = sd / math.sqrt(m.sum())
            deff = float(np.std(fc.boot_dist(d[m], weeks[m]))) / se if se > 0 else 1.0
            proxy[f"{k}:{comp}"] = {"sd": sd, "deff_week": deff}
    res = {
        "id": "ncaaf-inv-linecorr-prior-holdout",
        "status": "PROVISIONAL (every lined prior window was read before)",
        "rule_sha256": sha,
        "selection_sha256": nc.file_sha256(SELECTION),
        "read": entry,
        "K": len(PRIOR_IDEAS),
        "holm": "over K",
        "ideas": rows,
        "mde_proxy": proxy,
        "holdout_range": [str(df["date"][ho].min()), str(df["date"][ho].max())],
    }
    nc.write_json(PRIOR_CHECK, res)
    print(
        json.dumps(
            {
                k: (
                    v["n"],
                    round(v["estimate"], 4),
                    [round(x, 4) for x in v["ci95"]],
                    round(v["holm_p"], 3),
                    v["by_season"],
                )
                for k, v in rows.items()
            },
            indent=1,
        )
    )
    return 0


# ================================================================================================ 2026 addendum
def pinned() -> dict[str, Any]:
    specs, sel = load_specs()
    pm, pt = sel["selected"]["margin"], sel["selected"]["total"]
    return {
        "margin": specs[pm["point"]].to_json(),
        "cover": specs["S_COVER"].to_json(),
        "total": specs[pt["point"]].to_json(),
        "over": specs["T_OVER"].to_json(),
        "opener_margin": specs["O_S"].to_json(),
        "opener_total": specs["O_T"].to_json(),
        "base_rates_train": sel["base_rates_train"],
    }


def mde(n: int, p: Mapping[str, float], k: int) -> float:
    if n <= 0:
        return math.inf
    return (fc.z(1 - ALPHA / (2 * k)) + POWER_Z) * p["sd"] * p["deff_week"] / math.sqrt(n)


FAMILY_SRC = {  # family member -> (prior-check idea, comparator, smallest effect)
    "M1_margin_mae_vs_close": ("S_COVER", "line", "mae"),
    "M2_total_mae_vs_close": ("T_OVER", "line", "mae"),
    "M3_cover_brier_vs_50": ("S_COVER", "line", "brier"),
    "M4_over_brier_vs_50": ("T_OVER", "line", "brier"),
    "M5_cover_brier_vs_base_rate": ("S_COVER", "base_rate", "brier"),
    "M6_over_brier_vs_base_rate": ("T_OVER", "base_rate", "brier"),
}


def cmd_coverage(_: argparse.Namespace) -> int:
    import pandas as pd

    pc = json.loads(PRIOR_CHECK.read_text(encoding="utf-8"))
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    f26 = pd.read_parquet(F26_PARQUET)
    w3 = pd.read_parquet(W3_PARQUET)
    nm, nt = int(np.isfinite(f26["L"]).sum()), int(np.isfinite(f26["Lt"]).sum())
    point_m = sel["selected"]["margin"]["point"]
    point_t = sel["selected"]["total"]["point"]
    n = {
        "M1_margin_mae_vs_close": nm,
        "M2_total_mae_vs_close": nt,
        "M3_cover_brier_vs_50": nm,
        "M4_over_brier_vs_50": nt,
        "M5_cover_brier_vs_base_rate": nm,
        "M6_over_brier_vs_base_rate": nt,
    }
    fam = {}
    for k, (idea, comp, sm) in FAMILY_SRC.items():
        src = (point_m if "margin" in k else point_t) if "mae" in k else idea
        prox = pc["mde_proxy"][f"{src}:{comp}"]
        nn = int(n[k] * (0.97 if "brier" in k else 1.0))  # pushes excluded on cover / over (about 3%)
        m = mde(nn, prox, len(FAMILY_2026))
        fam[k] = {
            "n_games_max": n[k],
            "n_used_for_mde": nn,
            "proxy": f"{src}:{comp}",
            "sd": prox["sd"],
            "deff_week": prox["deff_week"],
            "mde": m,
            "smallest_effect": SMALLEST[sm],
            "label_if_not_significant": "INSUFFICIENT-N"
            if (nn < MIN_N or m > SMALLEST[sm])
            else "NO-DIFFERENCE",
        }
    out = {
        "id": "ncaaf-inv-linecorr-coverage-2026",
        "as_of_utc": now_iso(),
        "outcome_free_2026": True,
        "family": fam,
        "f2026": {
            "rows": len(f26),
            "close_margin": nm,
            "close_total": nt,
            "open_margin": int(np.isfinite(f26["Lo"]).sum()),
            "open_total": int(np.isfinite(f26["Lot"]).sum()),
            "kickoff_range": [str(f26["start_utc"].min()), str(f26["start_utc"].max())],
            "games_by_week": dict(
                Counter(f"{s}-{w:02d}" for s, w in zip(f26["season"], f26["week"], strict=True))
            ),
        },
        "w3": {
            "rows": len(w3),
            "capture_line_margin": int(np.isfinite(w3["L"]).sum()),
            "served": int(np.isfinite(w3["served_mu"]).sum()),
        },
        "note": "MDE: prior-holdout per-game SD x week design effect of the paired difference, two-sided alpha "
        "0.05 / K (Bonferroni bound for Holm), 80% power",
    }
    nc.write_json(COVERAGE, out)
    print(json.dumps(out["family"], indent=1))
    return 0


def addendum_rule() -> dict[str, Any]:
    _ok, dsha = _sha_ok(RULE_DISC, RULE_DISC_SHA)
    fwr = json.loads(fw.RULE_PATH.read_text(encoding="utf-8"))
    return {
        "id": "ncaaf-inv-linecorr-addendum-2026",
        "extends": {
            "discovery_rule_sha256": dsha,
            "forward_addendum_sha256": fw.rule_sha()[1],
            "forward_rule_id": fwr.get("id"),
        },
        "pinned_specs": pinned(),
        "selection": {"file": SELECTION.relative_to(REPO).as_posix(), "sha256": nc.file_sha256(SELECTION)},
        "gbm_sha256": {p.name: nc.file_sha256(p) for p in sorted(GBM_DIR.glob("*.pkl"))},
        "prior_check": {
            "file": PRIOR_CHECK.relative_to(REPO).as_posix(),
            "sha256": nc.file_sha256(PRIOR_CHECK),
        },
        "coverage": {"file": COVERAGE.relative_to(REPO).as_posix(), "sha256": nc.file_sha256(COVERAGE)},
        "frames": {"f2026_sha256": nc.file_sha256(F26_PARQUET), "w3_sha256": nc.file_sha256(W3_PARQUET)},
        "frozen": "every fit on seasons <= 2025 (train window; shrink / alpha / SD / temperature on validation); no "
        "2026 fit, no 2026 threshold",
        "read_set": "W2: the 764 settled 2026 cohort games (kickoff 2026-08-29..2026-11-21T01:00Z), 747 with an ESPN "
        "close; outcomes via forward_outcomes (pinned v5 replay). W3 (descriptive, read once before by "
        "the challenger): fresh games after the cohort with an ESPN pre-kickoff capture line and a local final",
        "family": {
            "members": list(FAMILY_2026),
            "K": len(FAMILY_2026),
            "holm": True,
            "comparator": "the line (close) with zero correction: M1/M2 MAE of the close; M3/M4 the "
            "line-implied 50%; M5/M6 the train base rate constant",
            "verdict": "IMPROVES-ACCURACY / WORSE if n >= 100 and Holm p < 0.05 (week-clustered bootstrap, "
            "two-sided); else INSUFFICIENT-N if n < 100 or MDE > smallest effect (MAE 0.25 points, Brier "
            "0.0043); else NO-DIFFERENCE",
        },
        "descriptive": "candidate vs served v5.2 (v5 engine replay) and vs v7.1 on the same games (the candidate "
        "contains the line, so beating them is expected and is NOT evidence of edge); opener spec vs "
        "the opener; W3 vs its capture line and the served champion",
        "pnl": {
            "keys": "first-sighting key (earliest per event, market, contract over every model and tier), verified "
            "Polymarket quote, recovered snapshot ask, 1U flat, fee 0.07 p (1 - p), one row per key",
            "rule": "bet when the rule's contract probability - ask - fee >= 0 (same rule for every row)",
            "decision_line": "the last ESPN pre-kickoff capture observed at or before the key's created_at (close-like: "
            "close-fit specs); else the CFBD opener (ASSUMPTION: posted before the decision; no "
            "timestamp): opener-fit specs; else NO_CALL",
            "rows": "candidate (PIT line + correction), CONTROL (same line, same SD / pmf, correction zero = "
            "line-implied 50% at the line), literal flat 50%, raw v7.1, Main-tier as-served probability (any "
            "model on Main at the time; not v5.2-only), and LOOK-AHEAD (close-based; not tradable) candidate "
            "and control",
            "status": "descriptive; ROI MDE reported",
        },
        "shuffle": "within-week derangement of the candidate's margin and total corrections (5 seeds each); "
        "LEAK_SUSPECT if more than 10% of trials show a plain 95% lower bound above 0",
        "reads": "one logged read in outputs/ncaaf/inv_linecorr_261127/read_log.jsonl under this sha; opt-in token "
        "required (forward_core.require_opt_in)",
    }


def cmd_rule(_: argparse.Namespace) -> int:
    print(_write_rule(addendum_rule(), RULE_ADD, RULE_ADD_SHA))
    return 0


def verify_pin() -> tuple[bool, str]:
    ok, sha = _sha_ok(RULE_ADD, RULE_ADD_SHA)
    r = json.loads(RULE_ADD.read_text(encoding="utf-8"))
    ok = (
        ok
        and nc.file_sha256(SELECTION) == r["selection"]["sha256"]
        and nc.file_sha256(PRIOR_CHECK) == r["prior_check"]["sha256"]
        and nc.file_sha256(COVERAGE) == r["coverage"]["sha256"]
        and nc.file_sha256(F26_PARQUET) == r["frames"]["f2026_sha256"]
        and nc.file_sha256(W3_PARQUET) == r["frames"]["w3_sha256"]
        and all(nc.file_sha256(GBM_DIR / n) == h for n, h in r["gbm_sha256"].items())
    )
    return ok, sha


def cmd_verify_pin(_: argparse.Namespace) -> int:
    ok, sha = verify_pin()
    print(("OK " if ok else "MISMATCH ") + sha)
    return 0 if ok else 2


# ================================================================================================ 2026 read
def week_labels(df: Any) -> np.ndarray:
    return np.array([f"{s}-{int(w):02d}" for s, w in zip(df["season"], df["week"], strict=True)])


def cand_block(df: Any, P: Mapping[str, Any], base: str = "close") -> dict[str, np.ndarray]:
    sm = spec_from_json(P["opener_margin" if base == "opener" else "cover"])
    st = spec_from_json(P["opener_total" if base == "opener" else "over"])
    f = feats_of(df, base)
    mu, tot = sm.predict(f), st.predict(f)
    sdm, sdt = sd_of(f, sm.sd_gamma), sd_of(f, st.sd_gamma)
    pm = margin_pmf_at(mu, sdm)
    ph = np.array([fc.cover_prob(pm[i], 0.0) if np.isfinite(pm[i]).all() else np.nan for i in range(len(mu))])
    return {
        "mu": mu,
        "tot": tot,
        "p_home": ph,
        "p_cover": side_probs("margin", mu, sdm, sm.line(f), sm.temp),
        "p_over": side_probs("total", tot, sdt, st.line(f), st.temp),
        "corr_m": mu - sm.line(f),
        "corr_t": tot - st.line(f),
        "sdm": sdm,
        "sdt": sdt,
    }


def control_block(df: Any, P: Mapping[str, Any], base: str = "close") -> dict[str, np.ndarray]:
    sm = spec_from_json(P["opener_margin" if base == "opener" else "cover"])
    st = spec_from_json(P["opener_total" if base == "opener" else "over"])
    f = feats_of(df, base)
    L, Lt = sm.line(f), st.line(f)
    pm = margin_pmf_at(L, sd_of(f, sm.sd_gamma))
    ph = np.array([fc.cover_prob(pm[i], 0.0) if np.isfinite(pm[i]).all() else np.nan for i in range(len(L))])
    return {
        "mu": L,
        "tot": Lt,
        "p_home": ph,
        "p_cover": np.where(np.isfinite(L), 0.5, np.nan),
        "p_over": np.where(np.isfinite(Lt), 0.5, np.nan),
    }


def accuracy_block(
    df: Any,
    preds: Mapping[str, Mapping[str, np.ndarray]],
    ym: np.ndarray,
    yt: np.ndarray,
    hsl: np.ndarray,
    tcl: np.ndarray,
) -> dict[str, Any]:
    L = {k: acc.losses(v, ym, yt, hsl, tcl) for k, v in preds.items()}
    return {"losses": L, "table": acc.metric_table(L)}


def paired(
    a: np.ndarray, b: np.ndarray, weeks: np.ndarray, dates: np.ndarray, games: np.ndarray
) -> dict[str, Any]:
    s = acc.paired_stats(a - b, weeks, dates, games)
    return {x: s.get(x) for x in ("n", "estimate", "ci95", "ci95_date", "ci95_game", "p", "n_clusters")}


def decision_lines(
    keys: Sequence[Mapping[str, Any]], root: Path, f26: Any, w3: Any
) -> dict[str, dict[str, Any]]:
    """Per key: the last ESPN pre-kickoff capture at or before created_at, else the CFBD opener, else nothing."""
    kick = {
        str(e): str(k)
        for e, k in zip(
            list(f26["event_id"]) + list(w3["event_id"]),
            list(f26["start_utc"]) + list(w3["start_utc"]),
            strict=True,
        )
    }
    caps: dict[str, list[tuple[str, float | None, float | None]]] = defaultdict(list)
    for r in fc._jsonl(root / "ncaaf_pregame_capture" / "espn_pregame_snapshots.jsonl"):
        e = str(r.get("event_id"))
        if e not in kick:
            continue
        obs = str(r.get("observed_at_utc") or "")
        ko = nc.parse_kickoff(obs)
        if ko is None or ko >= fc._kick(kick[e]):
            continue
        prov = ((r.get("core_odds") or {}).get("providers") or [None])[0]
        if not prov or prov.get("is_live"):
            continue
        caps[e].append((obs, prov.get("home_spread_current"), prov.get("total_current")))
    opens = {str(e): (lo, lt) for e, lo, lt in zip(f26["event_id"], f26["Lo"], f26["Lot"], strict=True)}
    out = {}
    for k in keys:
        e, ts = str(k["event_id"]), nc.parse_kickoff(k["created_at_utc"])
        best = None
        for obs, hs, tt in caps.get(e, []):
            if ts is not None and nc.parse_kickoff(obs) <= ts and (best is None or obs > best[0]):
                best = (obs, hs, tt)
        if best is not None and (best[1] is not None or best[2] is not None):
            out[k["key"]] = {
                "src": "espn_capture",
                "L": _nan(-best[1] if best[1] is not None else None),
                "Lt": _nan(best[2]),
                "observed_at": best[0],
            }
        elif e in opens and (np.isfinite(opens[e][0]) or np.isfinite(opens[e][1])):
            out[k["key"]] = {"src": "cfbd_opener", "L": float(opens[e][0]), "Lt": float(opens[e][1])}
    return out


def contract_p(
    market: str,
    sel: str,
    line: float,
    center_m: float,
    center_t: float,
    sdm: float,
    sdt: float,
    tm: float | None,
    tt: float | None,
) -> float:
    if market == "moneyline":
        pm = margin_pmf_at(np.array([center_m]), np.array([sdm]))[0]
        if not np.isfinite(pm).all():
            return math.nan
        ph = fc.cover_prob(pm, 0.0)
        return ph if sel == "home" else 1 - ph
    if market == "spread":
        hm = -line if sel == "home" else line
        ph = float(side_probs("margin", np.array([center_m]), np.array([sdm]), np.array([hm]), tm)[0])
        return ph if sel == "home" else 1 - ph
    po = float(side_probs("total", np.array([center_t]), np.array([sdt]), np.array([line]), tt)[0])
    return po if sel == "over" else 1 - po


def pnl_rows(
    prep: Any,
    f26: Any,
    w3: Any,
    P: Mapping[str, Any],
    outcomes: Mapping[str, Mapping[str, float]],
    served_probs: Mapping[str, Mapping[tuple, float]],
) -> dict[str, Any]:
    import pandas as pd

    both = pd.concat([f26, w3[f26.columns.intersection(w3.columns)]], ignore_index=True)
    pos = {e: i for i, e in enumerate(both["event_id"])}
    keys = [
        k
        for k in pnl.key_rows(prep, per_model=False)
        if str(k["event_id"]) in pos and str(k["event_id"]) in outcomes
    ]
    lines = decision_lines(keys, Path(fc.runtime_paths().runtime_root), f26, w3)
    v7rows = both
    bets: dict[str, list] = defaultdict(list)
    counts = Counter()
    specs = {n: spec_from_json(P[n]) for n in ("cover", "over", "opener_margin", "opener_total")}
    for k in keys:
        e = str(k["event_id"])
        i = pos[e]
        g = pnl.graded(k, outcomes)
        if g is None:
            continue
        ask = float(k["ask"])
        hurdle = ask + float(fc.taker_fee(ask))
        mk, sel, cl = k["market"], k["sel"], k["cline"]
        g = {**g, "market": mk}
        row = v7rows.iloc[[i]]
        # literal flat 50% control
        if mk != "moneyline" and 0.5 >= hurdle:
            bets[f"flat 50% control {mk}"].append(g)
        # raw v7.1 (mean-centred keyed pmf of v7.1 itself)
        pv = _v71_contract(row, mk, sel, cl)
        if math.isfinite(pv) and pv >= hurdle:
            bets[f"raw v7.1 {mk}"].append(g)
        sp = served_probs.get(e, {})
        ps = _served_lookup(sp, mk, sel, cl)
        if ps is not None and ps >= hurdle:
            bets[f"Main-tier as served (same rule) {mk}"].append(g)
        for lab, src in (("PIT", lines.get(k["key"])), ("LOOK-AHEAD close", "close")):
            if src is None:
                counts[f"{lab} no line {mk}"] += 1
                continue
            if src == "close":
                base, Lm, Lt = "close", float(row["L"].iloc[0]), float(row["Lt"].iloc[0])
            else:
                base = "opener" if src["src"] == "cfbd_opener" else "close"
                Lm, Lt = src["L"], src["Lt"]
                counts[f"PIT line {src['src']} {mk}"] += 1
            sm, st = (
                (specs["opener_margin"], specs["opener_total"])
                if base == "opener"
                else (specs["cover"], specs["over"])
            )
            need = Lm if mk in ("spread", "moneyline") else Lt
            if not math.isfinite(need):
                counts[f"{lab} line missing {mk}"] += 1
                continue
            f = feats_of(row, L=np.array([Lm]), Lt=np.array([Lt]))
            cm, ct = float(sm.predict(f)[0]), float(st.predict(f)[0])
            sdm, sdt = float(sd_of(f, sm.sd_gamma)[0]), float(sd_of(f, st.sd_gamma)[0])
            for nm, (xm, xt) in (("candidate", (cm, ct)), ("CONTROL correction zero", (Lm, Lt))):
                p = contract_p(mk, sel, cl, xm, xt, sdm, sdt, sm.temp, st.temp)
                if math.isfinite(p) and p >= hurdle:
                    src_lab = "" if lab != "PIT" else f" [{base}-fit]"
                    bets[f"{lab} {nm} {mk}"].append({**g, "src": src_lab})
    out = {name: pnl.summary(v) for name, v in sorted(bets.items())}
    for name, v in bets.items():
        if name.startswith("PIT"):
            out[name]["by_line_source"] = dict(Counter(b.get("src", "") for b in v))
    return {
        "keys": len(keys),
        "keys_by_market": dict(Counter(k["market"] for k in keys)),
        "line_counts": dict(counts),
        "rules": out,
    }


def _v71_contract(row: Any, mk: str, sel: str, cl: float | None) -> float:
    v7 = _v7()
    mu = row["v71_mu"].to_numpy(float)
    sd = row["v71_sd"].to_numpy(float)
    pmf_m = v7.margin_pmf(mu, sd, key_g(), balanced=False)
    if mk == "moneyline":
        ph = fc.cover_prob(pmf_m[0], 0.0)
        return ph if sel == "home" else 1 - ph
    if mk == "spread":
        hm = -cl if sel == "home" else cl
        ph = fc.cover_prob(pmf_m[0], hm)
        return ph if sel == "home" else 1 - ph
    tp = v7.total_pmf(row["v71_tot"].to_numpy(float), row["v71_tsd"].to_numpy(float))
    return fc.over_prob(tp[0], cl, sel)


def _served_lookup(sp: Mapping[tuple, float], mk: str, sel: str, cl: float | None) -> float | None:
    ps = sp.get((mk, sel, cl if mk != "moneyline" else None))
    if ps is None and mk != "moneyline":
        other = {"home": "away", "away": "home", "over": "under", "under": "over"}[sel]
        q = sp.get((mk, other, -cl if mk == "spread" else cl))
        ps = None if q is None else 1 - q
    if ps is None and mk == "moneyline":
        q = sp.get(("moneyline", {"home": "away", "away": "home"}[sel], None))
        ps = None if q is None else 1 - q
    return ps


def pipeline(
    prep: Any,
    outcomes26: Mapping[str, Mapping[str, float]],
    outcomes_w3: Mapping[str, Mapping[str, float]],
    *,
    with_pnl: bool = True,
) -> dict[str, Any]:
    import challenger as ch
    import pandas as pd

    r = json.loads(RULE_ADD.read_text(encoding="utf-8"))
    P = r["pinned_specs"]
    br = P["base_rates_train"]
    f26 = pd.read_parquet(F26_PARQUET)
    w3 = pd.read_parquet(W3_PARQUET)
    ids = f26["event_id"].to_numpy()
    ym = np.array([outcomes26[e]["margin"] for e in ids], float)
    yt = np.array([outcomes26[e]["total"] for e in ids], float)
    hsl, tcl = -f26["L"].to_numpy(float), f26["Lt"].to_numpy(float)
    weeks, dates = week_labels(f26), f26["date"].to_numpy()
    cand = cand_block(f26, P)
    ctrl = control_block(f26, P)
    rowsd = {r["event_id"]: r for r in prep.called}
    v52 = acc.v52_block([rowsd[e] for e in ids], acc.v5_close_cache(prep))
    v71 = {
        "mu": f26["v71_mu"].to_numpy(float),
        "tot": f26["v71_tot"].to_numpy(float),
        "p_home": f26["v71_p_home"].to_numpy(float),
    }
    v71["p_cover"] = np.array(
        [
            fc.cover_prob(prep.pa["pmf"][i], -hsl[i]) if np.isfinite(hsl[i]) else np.nan
            for i in range(len(ids))
        ]
    )
    v71["p_over"] = np.array(
        [fc.over_prob(prep.pa["tpmf"][i], tcl[i]) if np.isfinite(tcl[i]) else np.nan for i in range(len(ids))]
    )
    baser = {
        "p_cover": np.where(np.isfinite(hsl), br["home_cover"], np.nan),
        "p_over": np.where(np.isfinite(tcl), br["over"], np.nan),
    }
    lined = np.isfinite(hsl) & np.isfinite(tcl)
    sub = lambda d, m: {k: np.where(m, v, np.nan) for k, v in d.items()}
    preds = {
        "served v5.2 (v5 engine)": v52,
        "v7.1": v71,
        "close (line, correction zero)": ctrl,
        "candidate (close + correction)": cand,
        "train base rate": baser,
        "served v5.2, lined games": sub(v52, lined),
        "v7.1, lined games": sub(v71, lined),
    }
    ab = accuracy_block(f26, preds, ym, yt, hsl, tcl)
    Ls = ab["losses"]
    C, K = Ls["candidate (close + correction)"], Ls["close (line, correction zero)"]
    B = Ls["train base rate"]
    fam_src = {
        "M1_margin_mae_vs_close": (K["margin_abs"], C["margin_abs"]),
        "M2_total_mae_vs_close": (K["total_abs"], C["total_abs"]),
        "M3_cover_brier_vs_50": (K["cover_brier"], C["cover_brier"]),
        "M4_over_brier_vs_50": (K["over_brier"], C["over_brier"]),
        "M5_cover_brier_vs_base_rate": (B["cover_brier"], C["cover_brier"]),
        "M6_over_brier_vs_base_rate": (B["over_brier"], C["over_brier"]),
    }
    cov = json.loads(COVERAGE.read_text(encoding="utf-8"))["family"]
    fam = {k: paired(a, b, weeks, dates, ids) for k, (a, b) in fam_src.items()}
    adj = fc.holm([fam[k]["p"] for k in FAMILY_2026])
    for k, a in zip(FAMILY_2026, adj, strict=True):
        sm = SMALLEST["mae" if "mae" in k else "brier"]
        fam[k].update(
            holm_p=a,
            mde=cov[k]["mde"],
            verdict=acc.label(fam[k]["estimate"], a, fam[k]["n"], cov[k]["mde"], sm),
        )
    desc = {}
    for lab, other in (("vs served v5.2", "served v5.2 (v5 engine)"), ("vs v7.1", "v7.1")):
        for met in ("margin_abs", "total_abs", "ml_brier", "cover_brier", "over_brier"):
            if met in Ls[other] and met in C:
                desc[f"{lab} {met}"] = paired(Ls[other][met], C[met], weeks, dates, ids)
    desc["close vs v7.1 margin_abs"] = paired(Ls["v7.1"]["margin_abs"], K["margin_abs"], weeks, dates, ids)
    # opener-based spec vs the opener (descriptive)
    co, oo = cand_block(f26, P, "opener"), control_block(f26, P, "opener")
    hso, tco = -f26["Lo"].to_numpy(float), f26["Lot"].to_numpy(float)
    Lo_c = acc.losses(co, ym, yt, hso, tco)
    Lo_l = acc.losses(oo, ym, yt, hso, tco)
    opener = {
        met: paired(Lo_l[met], Lo_c[met], weeks, dates, ids)
        for met in ("margin_abs", "total_abs", "cover_brier", "over_brier")
    }
    opener["table"] = acc.metric_table(
        {
            "opener (correction zero)": Lo_l,
            "opener + correction": Lo_c,
            "close": {k: np.where(np.isfinite(hso), v, np.nan) for k, v in K.items()},
        }
    )
    # weekly breakdown (descriptive): close minus candidate margin / total MAE, v7.1 minus close
    wk = {}
    for w in sorted(set(weeks)):
        m = weeks == w
        wk[w] = {
            "n": int(m.sum()),
            "close_minus_cand_margin_mae": _nm(K["margin_abs"][m] - C["margin_abs"][m]),
            "close_minus_cand_total_mae": _nm(K["total_abs"][m] - C["total_abs"][m]),
            "v71_minus_close_margin_mae": _nm(Ls["v7.1"]["margin_abs"][m] - K["margin_abs"][m]),
            "mean_abs_corr_m": _nm(np.abs(cand["corr_m"][m])),
        }
    # shuffled-outcome plumbing (derange the corrections within week)
    trials = []
    for key, base_, loss in (("corr_m", "mu", "margin_abs"), ("corr_t", "tot", "total_abs")):
        for seed in (101, 102, 103, 104, 105):
            perm = fw.within_week_derangement(weeks, np.ones(len(ids), bool), np.random.default_rng(seed))
            sh = {base_: ctrl[base_] + np.nan_to_num(cand[key][perm])}
            l2 = acc.losses(sh, ym, yt, hsl, tcl)
            d = K[loss] - l2[loss]
            ok = np.isfinite(d)
            s = fc.summarise(d[ok], weeks[ok], two_sided=False, alpha=0.025)
            trials.append(
                {
                    "metric": loss,
                    "seed": seed,
                    "estimate": s["estimate"],
                    "pass": s["lower_bound_at_alpha"] > 0,
                }
            )
    share = sum(t["pass"] for t in trials) / len(trials)
    # W3 fresh (descriptive)
    w3res = None
    if outcomes_w3:
        m3 = np.array([e in outcomes_w3 for e in w3["event_id"]])
        w3s = w3[m3].reset_index(drop=True)
        if len(w3s):
            y3m = np.array([outcomes_w3[e]["margin"] for e in w3s["event_id"]], float)
            y3t = np.array([outcomes_w3[e]["total"] for e in w3s["event_id"]], float)
            h3, t3 = -w3s["L"].to_numpy(float), w3s["Lt"].to_numpy(float)
            c3, k3 = cand_block(w3s, P), control_block(w3s, P)
            v3 = {
                "mu": w3s["v71_mu"].to_numpy(float),
                "tot": w3s["v71_tot"].to_numpy(float),
                "p_home": w3s["v71_p_home"].to_numpy(float),
            }
            s3 = {
                "mu": w3s["served_mu"].to_numpy(float),
                "tot": w3s["served_tot"].to_numpy(float),
                "p_home": w3s["served_p_home"].to_numpy(float),
            }
            L3 = {
                "candidate": acc.losses(c3, y3m, y3t, h3, t3),
                "capture line": acc.losses(k3, y3m, y3t, h3, t3),
                "v7.1": acc.losses(v3, y3m, y3t, h3, t3),
                "served champion": acc.losses(s3, y3m, y3t, h3, t3),
            }
            d3 = w3s["date"].to_numpy()
            wk3 = np.array([pnl.iso_week(x) for x in d3])
            g3 = w3s["event_id"].to_numpy()
            w3res = {
                "n": len(w3s),
                "table": acc.metric_table(L3),
                "cand_vs_line_margin": paired(
                    L3["capture line"]["margin_abs"], L3["candidate"]["margin_abs"], wk3, d3, g3
                ),
                "cand_vs_line_total": paired(
                    L3["capture line"]["total_abs"], L3["candidate"]["total_abs"], wk3, d3, g3
                ),
                "cand_vs_served_margin": paired(
                    L3["served champion"]["margin_abs"], L3["candidate"]["margin_abs"], wk3, d3, g3
                ),
                "status": "DESCRIPTIVE (W3 games were read once before by the challenger)",
            }
    res = {
        "n_games": len(ids),
        "n_lined": int(lined.sum()),
        "accuracy_table": ab["table"],
        "family": fam,
        "descriptive": desc,
        "opener": opener,
        "weekly": wk,
        "shuffle": {
            "trials": trials,
            "pass_share": share,
            "status": "LEAK_SUSPECT" if share > 0.10 else "OK",
        },
        "w3": w3res,
        "correction_size": {
            "mean_abs_corr_margin": _nm(np.abs(cand["corr_m"])),
            "mean_abs_corr_total": _nm(np.abs(cand["corr_t"])),
            "mean_abs_cover_minus_50": _nm(np.abs(cand["p_cover"] - 0.5)),
            "mean_abs_over_minus_50": _nm(np.abs(cand["p_over"] - 0.5)),
        },
    }
    if with_pnl:
        allout = {**outcomes26, **outcomes_w3}
        res["pnl"] = pnl_rows(prep, f26, w3, P, allout, ch.served_probs_w2(prep))
    return res


def _nm(x: np.ndarray) -> float | None:
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else None


def synthetic(df: Any, seed: int) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    out = {}
    for e, L, Lt, mu, tot in zip(df["event_id"], df["L"], df["Lt"], df["v71_mu"], df["v71_tot"], strict=True):
        m = (L if np.isfinite(L) else mu) + rng.normal(0, 15)
        t = (Lt if np.isfinite(Lt) else tot) + rng.normal(0, 15)
        out[str(e)] = {"margin": float(round(m)), "total": float(max(round(t), 3))}
    return out


def cmd_dryrun(_: argparse.Namespace) -> int:
    import pandas as pd

    if cmd_verify_pin(_) != 0:
        return 2
    prep = fw.Prep()
    f26, w3 = pd.read_parquet(F26_PARQUET), pd.read_parquet(W3_PARQUET)
    t0 = time.time()
    res = pipeline(prep, synthetic(f26, 7), synthetic(w3, 8))
    res["SYNTHETIC"] = "synthetic outcomes (line + N(0, 15)); not a read"
    DATA.mkdir(parents=True, exist_ok=True)
    nc.write_json(DATA / "dryrun_result.json", res)
    DOC_DRY = DATA / "dryrun_card.md"
    DOC_DRY.write_text(render(res, dry=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "seconds": round(time.time() - t0, 1),
                "shuffle": res["shuffle"]["status"],
                "fam": {k: (round(v["estimate"], 4), v["verdict"]) for k, v in res["family"].items()},
                "pnl_rules": {k: v.get("n") for k, v in res["pnl"]["rules"].items()},
            },
            indent=1,
        )
    )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    fc.require_opt_in(args.opt_in)
    ok, sha = verify_pin()
    if not ok:
        print("addendum pin mismatch", file=sys.stderr)
        return 2
    if not committed([RULE_ADD, RULE_ADD_SHA, SELECTION, PRIOR_CHECK, COVERAGE, BUILD_MANIFEST]):
        print("addendum inputs not committed", file=sys.stderr)
        return 2
    import pandas as pd

    prep = fw.Prep()
    entry = claim(READ_LOG, sha, "linecorr 2026 read (W2 settled cohort + W3 fresh, descriptive)")
    f26, w3 = pd.read_parquet(F26_PARQUET), pd.read_parquet(W3_PARQUET)
    o26, aud = fc.forward_outcomes(f26["event_id"].tolist(), opt_in=args.opt_in)
    scores, aud3 = fc.forward_scores(opt_in=args.opt_in)
    w3ids = set(w3["event_id"])
    o3 = {e: {"margin": s["margin"], "total": s["total"]} for e, s in scores.items() if e in w3ids}
    res = pipeline(prep, o26, o3)
    res.update(rule_sha256=sha, read=entry, outcome_audit={"w2": aud, "w3": aud3, "w3_final": len(o3)})
    nc.write_json(RESULT, res)
    (OUT / "result_card.md").write_text(render(res), encoding="utf-8")
    print(
        json.dumps(
            {
                "shuffle": res["shuffle"]["status"],
                "fam": {
                    k: (round(v["estimate"], 4), v["ci95"], round(v["holm_p"], 4), v["verdict"])
                    for k, v in res["family"].items()
                },
            },
            indent=1,
        )
    )
    return 0


# ================================================================================================ render
def _f(x: Any, nd: int = 3) -> str:
    return "" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def _ci(c: Any, nd: int = 3) -> str:
    return "" if not c else f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


def render(r: Mapping[str, Any], dry: bool = False) -> str:
    L = ["# linecorr 2026 result card" + (" (DRY RUN, synthetic outcomes)" if dry else ""), ""]
    L.append(
        "| Model | n | Margin MAE | Margin RMSE | Margin bias | Total MAE | Total RMSE | Total bias | Winner acc % | "
        "ML Brier | Cover Brier | Over Brier |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, m in r["accuracy_table"].items():
        L.append(
            f"| {k} | {m.get('n_margin', m.get('n_cover', ''))} | {_f(m.get('margin_abs'), 2)} | {_f(m.get('margin_rmse'), 2)} | "
            f"{_f(m.get('margin_bias'), 2)} | {_f(m.get('total_abs'), 2)} | {_f(m.get('total_rmse'), 2)} | "
            f"{_f(m.get('total_bias'), 2)} | {_f(m.get('ml_accuracy_pct'), 1)} | {_f(m.get('ml_brier'), 4)} | "
            f"{_f(m.get('cover_brier'), 4)} | {_f(m.get('over_brier'), 4)} |"
        )
    L += [
        "",
        "| Family member | n | Estimate | 95% CI week | Holm p | MDE | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, v in r["family"].items():
        L.append(
            f"| {k} | {v['n']} | {_f(v['estimate'], 4)} | {_ci(v['ci95'], 4)} | {_f(v['holm_p'], 3)} | "
            f"{_f(v['mde'], 4)} | {v['verdict']} |"
        )
    if "pnl" in r:
        L += [
            "",
            "| PnL rule | n | W-L-P | Units net | ROI net % | 95% CI game | ROI MDE |",
            "|---|---|---|---|---|---|---|",
        ]
        for k, s in r["pnl"]["rules"].items():
            if not s.get("n"):
                continue
            L.append(
                f"| {k} | {s['n']} | {'-'.join(map(str, s['w_l_p']))} | {_f(s['units_net'], 2)} | "
                f"{_f(s['roi_net_pct'], 1)} | {_ci(s.get('ci95_game_pct'), 1)} | {_f(s.get('iid_roi_mde_pts'), 0)} |"
            )
    L.append("")
    return "\n".join(L)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (
        ("discovery-rule", cmd_discovery_rule),
        ("build", cmd_build),
        ("discover", cmd_discover),
        ("prior-check", cmd_prior_check),
        ("coverage", cmd_coverage),
        ("rule", cmd_rule),
        ("verify-pin", cmd_verify_pin),
        ("dryrun", cmd_dryrun),
    ):
        sub.add_parser(name).set_defaults(fn=fn)
    r = sub.add_parser("run")
    r.add_argument("--opt-in", default=None)
    r.set_defaults(fn=cmd_run)
    a = ap.parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    raise SystemExit(main())
