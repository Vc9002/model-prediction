"""NCAAB investigation: team ratings, early-season priors and recency (quick 261127-inv-ncaab-ratings-recency).

Research only. Nothing served, promoted or wired; no src/, config, calibrator, ledger or state write. The runtime
ledger is read only through the forward modules (mode=ro). Prices are percent / cents.

Stages (OPENBLAS_NUM_THREADS=1):
    engines                       run every pre-declared engine over seasons 2017..2026 (outcome-free cache)
    discover                      prior seasons only: blends fit on the phase-1 TRAIN window, chosen on
                                  VALIDATION (games-played < 8 subset), holdout reported PROVISIONAL
    features --allow-2027-history engine means for the 2026-27 served cohort and first-sighting keys
                                  (history cut at the decision, outcome-free)
    pin / verify-pin              addendum (spec + artifact + feature shas)
    coverage                      outcome-free counts + MDE for the pinned family
    read --allow-2027-outcomes    ONE logged read of settled 2026-27 games
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FWD = HERE.parent / "forward_261127"
LAB = HERE.parent / "feature_lab_261127"
CHAL = HERE.parent / "challenger_261127"
for _p in (HERE, FWD, LAB, CHAL):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import engine as en
import forward as fw

ev, lc = fw.ev, fw.lc
REPO = fw.REPO
OUT = REPO / "outputs" / "ncaab" / "inv_ratings_261127"
DATA = REPO / "data" / "research" / "ncaab_market" / "inv_ratings_261127"
ENGINE_CACHE = DATA / "engines_prior.parquet"
EVENTS_CACHE = DATA / "events_prior.pkl"
DISCOVERY = OUT / "discovery.json"
ARTIFACT = OUT / "inv_ratings_candidate.json"
FEAT_SERVED = DATA / "features_2027_served.parquet"
FEAT_KEYS = DATA / "features_2027_keys.parquet"
FEAT_MANIFEST = OUT / "features_2027_manifest.json"
COVERAGE = OUT / "coverage_mde.json"
READ_LOG = OUT / "read_log.jsonl"
RESULT = OUT / "result_2027.json"
ADD_PATH = HERE / "addendum_inv_ratings_261127.json"
ADD_STAMP = HERE / "addendum_inv_ratings_261127.sha256"
ADD_REL = "scripts/ncaab_research/inv_ratings_261127/addendum_inv_ratings_261127.json"
ADD_STAMP_REL = "scripts/ncaab_research/inv_ratings_261127/addendum_inv_ratings_261127.sha256"

SEASONS = tuple(range(2017, 2027))  # 2017 only seeds 2018; library cohort seasons are 2019-2026 (no 2021)
EARLY = 8  # "early season": min games played (either team) < 8
EB_CUTS = (8, 16)  # report buckets <8 | 8-15 | 16+ (the brief's <8, 8-15, 15+)
# Pre-declared grid (fixed before any outcome is read): 8 ridge x 2 rho + 4 Kalman + 4 points x 2 rho.
RIDGE_GRID = [
    en.RidgeSpec(lam0=l0, rhos=(0.5, 0.8), half_life=hl, cap=cap)
    for l0 in (2.0, 5.0)
    for hl in (None, 30.0)
    for cap in (None, 20.0)
]
KALMAN_GRID = [en.KalmanSpec(p0=p0, q=q) for p0 in (16.0, 49.0) for q in (0.02, 0.15)]
POINTS_GRID = [
    en.PointsSpec(lam0=l0, rhos=(0.5, 0.8), half_life=hl) for l0 in (2.0, 5.0) for hl in (None, 30.0)
]
# decomposition arm: the league scoring level frozen at last season's (isolates the in-season level from team terms)
POINTS_GRID += [en.PointsSpec(lam0=5.0, rhos=(0.5, 0.8), half_life=30.0, lam_mu=1e9)]
# phase-1 library columns already built for prior seasons AND the 2026-27 served rows (blend-only candidates)
LIB_MARGIN = ("v1_l3_margin", "v2_h8_margin", "v3_w20_margin", "v4_k6_margin")
LIB_TOTAL = ("v1_l3_total", "v2_h8_total", "v4_k6_total")


def ridge_name(s: en.RidgeSpec, rho: float) -> str:
    return f"rg_l{s.lam0:g}_r{rho:g}_h{s.half_life or 0:g}_c{s.cap or 0:g}"


def kalman_name(s: en.KalmanSpec) -> str:
    return f"kf_p{s.p0:g}_q{s.q:g}"


def points_name(s: en.PointsSpec, rho: float) -> str:
    return f"pt_l{s.lam0:g}_r{rho:g}_h{s.half_life or 0:g}" + ("_mufix" if s.lam_mu != en.LAM_MU else "")


def run_engines(
    seasons: dict[int, tuple[list[en.Game], dict[str, str]]], queries: dict[int, list[en.Query]]
) -> pd.DataFrame:
    """Every pre-declared engine -> one column per (engine, rho): m_<name> margins, t_<name> totals."""
    cols: dict[str, dict[str, float]] = {}
    for rs in RIDGE_GRID:
        for rho, d in en.ridge_margin_chain(seasons, queries, rs).items():
            cols[f"m_{ridge_name(rs, rho)}"] = d
        print("ridge", rs, flush=True)
    for ks in KALMAN_GRID:
        cols[f"m_{kalman_name(ks)}"] = en.kalman_margin_chain(seasons, queries, ks)
        print("kalman", ks, flush=True)
    for ps in POINTS_GRID:
        for rho, dp in en.points_chain(seasons, queries, ps).items():
            cols[f"t_{points_name(ps, rho)}"] = {k: v[0] for k, v in dp.items()}
            cols[f"m_{points_name(ps, rho)}"] = {k: v[1] for k, v in dp.items()}
        print("points", ps, flush=True)
    keys = [q.key for qs in queries.values() for q in qs]
    df = pd.DataFrame({"key": keys})
    for c, d in cols.items():
        df[c] = [d.get(k, np.nan) for k in keys]
    return df


def n_min_for(seasons: dict, queries: dict[int, list[en.Query]]) -> dict[str, tuple[int, int]]:
    out = {}
    for s, qs in queries.items():
        played = en.games_played(seasons[s][0]) if s in seasons else {}
        for q in qs:
            out[q.key] = (en.n_before(played, q.home, q.day), en.n_before(played, q.away, q.day))
    return out


# ============================================================================================ prior seasons
def load_prior_events() -> dict[str, dict]:
    if EVENTS_CACHE.exists():
        return pickle.loads(EVENTS_CACHE.read_bytes())
    import build_library as bl

    events = bl.load_events({})
    DATA.mkdir(parents=True, exist_ok=True)
    EVENTS_CACHE.write_bytes(pickle.dumps(events))
    return events


def prior_seasons(events: dict[str, dict]) -> dict[int, tuple[list[en.Game], dict[str, str]]]:
    vals = list(events.values())
    return {s: en.season_games(vals, s) for s in SEASONS}


def prior_frame() -> pd.DataFrame:
    """Phase-1 library rows with windows and outcomes (<= 2025-26 only, through the guarded phase-1 path)."""
    _rule, j = fw.phase1_joined()
    j = j.loc[:, ~j.columns.duplicated()]
    keep = [
        "event_id",
        "season",
        "game_date",
        "window",
        "home_team_id",
        "away_team_id",
        "neutral",
        "line_spread_home",
        "line_total",
        "served_mu_margin",
        "served_scale_margin",
        "served_dist",
        "served_mu_total",
        "served_scale_total",
        "served_dist_total",
        "y_a_spread",
        "y_a_total",
        *LIB_MARGIN,
        *LIB_TOTAL,
    ]
    d = j[keep].copy()
    d["actual_margin"] = d["served_mu_margin"] + d["y_a_spread"]
    d["actual_total"] = d["served_mu_total"] + d["y_a_total"]
    return d


def cmd_engines(_a: argparse.Namespace) -> int:
    events = load_prior_events()
    seasons = prior_seasons(events)
    lib = prior_frame()
    queries: dict[int, list[en.Query]] = {}
    for r in lib.itertuples():
        queries.setdefault(int(r.season), []).append(
            en.Query(
                str(r.event_id),
                str(r.game_date),
                str(r.home_team_id),
                str(r.away_team_id),
                0.0 if bool(r.neutral) else 1.0,
            )
        )
    eng = run_engines(seasons, queries)
    nm = n_min_for(seasons, queries)
    eng["n_h"] = [nm[k][0] for k in eng["key"]]
    eng["n_a"] = [nm[k][1] for k in eng["key"]]
    lc.assert_outcome_free([c for c in eng.columns if c != "key"])
    DATA.mkdir(parents=True, exist_ok=True)
    eng.to_parquet(ENGINE_CACHE, index=False)
    # actual margin from the events must agree with the phase-1 outcome join (orientation anchor)
    pts = {e["eid"]: e["home"]["pts"] - e["away"]["pts"] for e in events.values()}
    am = lib["event_id"].astype(str).map(pts).to_numpy(float)
    bad = np.nanmax(np.abs(am - lib["actual_margin"].to_numpy(float)))
    print("engine rows", len(eng), "max |events margin - phase-1 margin|", bad)
    return 0


# ============================================================================================ discovery
WINDOWS = ("train", "validation", "holdout")


def eb_bucket(n_min: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.array(EB_CUTS), np.asarray(n_min, float), side="right")


EB_LABELS = ("<8", "8-15", "16+")


def candidate_specs(cols: list[str]) -> dict[str, list[tuple[str, str]]]:
    """market -> [(candidate id, source column)]; ids 'solo:<col>' or 'blend:<col>'."""
    out: dict[str, list[tuple[str, str]]] = {"spread": [], "total": []}
    for c in cols:
        if c.startswith("m_"):
            out["spread"] += [(f"solo:{c}", c), (f"blend:{c}", c)]
        elif c.startswith("t_"):
            out["total"] += [(f"solo:{c}", c), (f"blend:{c}", c)]
    out["spread"] += [(f"blend:{c}", c) for c in LIB_MARGIN]
    out["spread"] += [("hca:venue", "venue")]  # home-edge correction by games-played bucket (venue term)
    out["total"] += [(f"blend:{c}", c) for c in LIB_TOTAL]
    return out


def market_cols(market: str) -> tuple[str, str, str, str, str]:
    return (
        ("served_mu_margin", "actual_margin", "line_spread_home", "served_scale_margin", "served_dist")
        if market == "spread"
        else ("served_mu_total", "actual_total", "line_total", "served_scale_total", "served_dist_total")
    )


def predict(
    cid: str, d: pd.DataFrame, market: str, betas: list[float] | None, served_col: str | None = None
) -> np.ndarray:
    """Candidate mean; a missing engine/library input falls back to served (fail closed to what serves)."""
    srv = d[served_col or market_cols(market)[0]].to_numpy(float)
    kind, col = cid.split(":", 1)
    if kind == "hca":
        assert betas is not None
        g = np.asarray(betas)[en.bucket_of(d["n_min"].to_numpy(float))]
        return srv + g * d[col].to_numpy(float)
    x = d[col].to_numpy(float)
    x = np.where(np.isnan(x), srv, x)
    if kind == "solo":
        return x
    assert betas is not None
    return en.apply_bucket_betas(srv, x, d["n_min"].to_numpy(float), betas)


def dstat(dates: np.ndarray, diff: np.ndarray) -> dict[str, Any]:
    ok = ~np.isnan(diff)
    if not ok.any():
        return {"n": 0, "point": None, "ci95": [None, None]}
    bt = ev.Boot(dates[ok], 2000, 17)
    s = ev.mean_stat(bt, dates[ok], diff[ok])
    return {"n": int(ok.sum()), "point": s["point"], "ci95": s["ci95"], "n_dates": len(set(dates[ok]))}


def fit_venue(v: np.ndarray, r: np.ndarray) -> float:
    den = float((v**2).sum())
    return float((v * r).sum() / den) if den > 0 else 0.0


def discovery_frame() -> pd.DataFrame:
    lib = prior_frame()
    eng = pd.read_parquet(ENGINE_CACHE)
    d = lib.assign(key=lib["event_id"].astype(str)).merge(eng, on="key", how="left")
    d["n_min"] = np.minimum(d["n_h"], d["n_a"])
    d["venue"] = np.where(d["neutral"].astype(bool), 0.0, 1.0)
    return d


def weak_spot(d: pd.DataFrame) -> dict[str, Any]:
    """Served and the ESPN close by games-played bucket, per season (prior seasons, descriptive)."""
    out: dict[str, Any] = {}
    for market in ("spread", "total"):
        mu, act, line, _sc, _di = market_cols(market)
        x = d[d[mu].notna() & d[act].notna() & d[line].notna()]
        rows = []
        for (season, b), g in x.groupby([x["season"], eb_bucket(x["n_min"])]):
            rows.append(
                {
                    "season": int(season),
                    "bucket": EB_LABELS[b],
                    "n": len(g),
                    "served_mae": float((g[act] - g[mu]).abs().mean()),
                    "close_mae": float((g[act] - g[line]).abs().mean()),
                    "served_bias": float((g[act] - g[mu]).mean()),
                }
            )
        for b in range(3):
            g = x[eb_bucket(x["n_min"]) == b]
            rows.append(
                {
                    "season": "all",
                    "bucket": EB_LABELS[b],
                    "n": len(g),
                    "served_mae": float((g[act] - g[mu]).abs().mean()),
                    "close_mae": float((g[act] - g[line]).abs().mean()),
                    "served_bias": float((g[act] - g[mu]).mean()),
                }
            )
        out[market] = rows
    return out


def evaluate_market(d: pd.DataFrame, market: str, specs: list[tuple[str, str]]) -> dict[str, Any]:
    mu, act, _line, _sc, _di = market_cols(market)
    x = d[d[mu].notna() & d[act].notna()].reset_index(drop=True)
    tr = (x["window"] == "train").to_numpy()
    srv, a = x[mu].to_numpy(float), x[act].to_numpy(float)
    nmin = x["n_min"].to_numpy(float)
    early = nmin < EARLY
    dates = x["game_date"].to_numpy()
    res: dict[str, Any] = {"n_rows": len(x), "candidates": {}}
    ae_s = np.abs(a - srv)
    for cid, col in specs:
        betas = None
        if cid.startswith("hca:"):
            v = x[col].to_numpy(float)
            # no-intercept fit of the served residual on the venue sign, per bucket (unclipped: a home-edge
            # correction may go either way)
            betas = [
                float(fit_venue(v[tr & (en.bucket_of(nmin) == k)], (a - srv)[tr & (en.bucket_of(nmin) == k)]))
                for k in range(len(en.BUCKETS) + 1)
            ]
        elif cid.startswith("blend:"):
            xc = x[col].to_numpy(float)
            xc = np.where(np.isnan(xc), srv, xc)
            betas = en.fit_bucket_betas(srv[tr], xc[tr], a[tr], nmin[tr])
        pred = predict(cid, x, market, betas)
        ae = np.abs(a - pred)
        rec: dict[str, Any] = {"betas": betas, "input_missing_share": float(x[col].isna().mean())}
        for w in WINDOWS:
            m = (x["window"] == w).to_numpy()
            rec[w] = {
                "mae": float(ae[m].mean()),
                "served_mae": float(ae_s[m].mean()),
                "early_mae": float(ae[m & early].mean()),
                "served_early_mae": float(ae_s[m & early].mean()),
                "n": int(m.sum()),
                "n_early": int((m & early).sum()),
                "by_bucket": {
                    EB_LABELS[b]: float((ae_s - ae)[m & (eb_bucket(nmin) == b)].mean())
                    for b in range(3)
                    if (m & (eb_bucket(nmin) == b)).any()
                },
            }
        res["candidates"][cid] = rec
    # selection: validation early-season MAE; gate = date-clustered 95% LB of the gain vs served > 0
    best = min(res["candidates"], key=lambda c: res["candidates"][c]["validation"]["early_mae"])
    va = (x["window"] == "validation").to_numpy()
    rec = res["candidates"][best]
    pred = predict(best, x, market, rec["betas"])
    gain = ae_s - np.abs(a - pred)
    res["chosen"] = {
        "id": best,
        "validation_early_gain": dstat(dates[va & early], gain[va & early]),
        "validation_all_gain": dstat(dates[va], gain[va]),
        "holdout_all_gain_PROVISIONAL": dstat(
            dates[x["window"].to_numpy() == "holdout"], gain[x["window"].to_numpy() == "holdout"]
        ),
        "holdout_early_gain_PROVISIONAL": dstat(
            dates[(x["window"].to_numpy() == "holdout") & early],
            gain[(x["window"].to_numpy() == "holdout") & early],
        ),
    }
    res["chosen"]["gate_passed"] = bool(
        res["chosen"]["validation_early_gain"]["ci95"][0] is not None
        and res["chosen"]["validation_early_gain"]["ci95"][0] > 0
    )
    # per-season early-season gain of the chosen candidate (2025 and 2026 are the least served-in-sample)
    res["chosen"]["by_season_early"] = {
        int(s): dstat(
            dates[(x["season"] == s).to_numpy() & early], gain[(x["season"] == s).to_numpy() & early]
        )
        for s in sorted(x["season"].unique())
    }
    return res


def cmd_discover(_a: argparse.Namespace) -> int:
    d = discovery_frame()
    eng_cols = [c for c in pd.read_parquet(ENGINE_CACHE).columns if c.startswith(("m_", "t_"))]
    specs = candidate_specs(eng_cols)
    out = {
        "protocol": "fit on phase-1 TRAIN (< 2023-12-18), choose on VALIDATION (2023-12-18..2025-02-08) by MAE on "
        "games with min games played < 8; holdout (>= 2025-02-09) was already read in phase 1 -> PROVISIONAL",
        "K_ideas": {m: len(v) for m, v in specs.items()},
        "weak_spot": weak_spot(d),
        "spread": evaluate_market(d, "spread", specs["spread"]),
        "total": evaluate_market(d, "total", specs["total"]),
    }
    fw.write_json(DISCOVERY, out)
    for m in ("spread", "total"):
        c = out[m]["chosen"]
        print(
            m,
            c["id"],
            "gate",
            c["gate_passed"],
            c["validation_early_gain"],
            c["holdout_all_gain_PROVISIONAL"],
        )
    return 0


# ============================================================================================ 2026-27 features
class _Cut:
    """Minimal stand-in for ``build_library.Season`` in ``forward.pit_cut`` (it reads only ``games``)."""

    def __init__(self, games: list[dict]) -> None:
        self.games = games


def ledger_query(r: Any, cut: str, key: str) -> en.Query:
    """Ledger home/away orientation; the home edge goes to the ESPN home team (sign -1 when reversed)."""
    rev = bool(r.espn_reversed)
    th, ta = (
        (str(r.espn_away_team_id), str(r.espn_home_team_id))
        if rev
        else (str(r.espn_home_team_id), str(r.espn_away_team_id))
    )
    venue = 0.0 if bool(r.espn_neutral) else (-1.0 if rev else 1.0)
    return en.Query(key, cut, th, ta, venue)


def forward_inputs(opt_in: bool) -> tuple[dict, list[dict], dict[str, str]]:
    fw.require_opt_in(opt_in, "2026-27 prior-game history (rating engines)")
    seasons = prior_seasons(load_prior_events())
    evs, _boxes, _pb, dig = fw.load_2027_history(opt_in, fw.LAST_GAME_DAY)
    seasons[2027] = en.season_games(evs, 2027)
    d1d1 = [e for e in evs if e["home"]["conf"] and e["away"]["conf"]]
    return seasons, d1d1, dig


def cmd_features(a: argparse.Namespace) -> int:
    import forward_accuracy as fa

    seasons, d1d1, dig = forward_inputs(a.allow_2027_history)
    cutter = _Cut(d1d1)
    srv = fa.load_served()
    srv = srv[srv["espn_event_id"].notna()].reset_index(drop=True)
    rows = pd.DataFrame(fw.read_jsonl(fw.ROWS_PATH))
    keys = rows[rows["no_call"].isna() & rows["market_type"].isin(["spread", "total"])].reset_index(drop=True)
    qs: list[en.Query] = []
    for r in srv.itertuples():
        cut = r.history_cut_day
        if not isinstance(cut, str) or not cut:  # rows phase-1 could not rate carry no cut: same rule here
            cut = fw.pit_cut(min(r.game_day, r.decision_day), fw.parse_utc(r.created_at_utc), cutter)
        qs.append(ledger_query(r, str(cut), f"S|{r.pick_id}"))
    for r in keys.itertuples():
        cut = fw.pit_cut(min(r.game_day, r.decision_day), fw.parse_utc(r.created_at_utc), cutter)
        qs.append(ledger_query(r, cut, f"K|{r.pick_id}"))
    queries = {2027: qs}
    eng = run_engines(seasons, queries)
    nm = n_min_for(seasons, queries)
    eng["n_h"] = [nm[k][0] for k in eng["key"]]
    eng["n_a"] = [nm[k][1] for k in eng["key"]]
    eng["cut"] = [q.day for q in qs]
    eng["venue"] = [q.venue for q in qs]
    lc.assert_outcome_free([c for c in eng.columns if c != "key"])
    es = eng[eng["key"].str.startswith("S|")].assign(pick_id=lambda x: x["key"].str[2:])
    ek = eng[eng["key"].str.startswith("K|")].assign(pick_id=lambda x: x["key"].str[2:])
    DATA.mkdir(parents=True, exist_ok=True)
    es.to_parquet(FEAT_SERVED, index=False)
    ek.to_parquet(FEAT_KEYS, index=False)
    # outcome-free consistency: games-played counts vs the phase-1 build of the same served rows
    chk = srv[["pick_id", "n_home", "n_away"]].merge(es[["pick_id", "n_h", "n_a"]], on="pick_id")
    man = {
        "input_sha256": dig,
        "served_rows": len(es),
        "key_rows": len(ek),
        "served_features_sha256": fw.sha_file(FEAT_SERVED),
        "key_features_sha256": fw.sha_file(FEAT_KEYS),
        "forward_rows_sha256": fw.sha_file(fw.ROWS_PATH),
        "reversed_non_neutral_served": int(
            (srv["espn_reversed"].astype(bool) & ~srv["espn_neutral"].astype(bool)).sum()
        ),
        "reversed_non_neutral_keys": int(
            (keys["espn_reversed"].astype(bool) & ~keys["espn_neutral"].astype(bool)).sum()
        ),
        "unrated_served": int(es.filter(like="m_rg").isna().any(axis=1).sum()),
        "n_games_vs_phase1_counts": {
            "rows_compared": len(chk),
            "home_equal_share": float((chk["n_home"] == chk["n_h"]).mean()),
            "away_equal_share": float((chk["n_away"] == chk["n_a"]).mean()),
            "mean_abs_diff": float(
                ((chk["n_home"] - chk["n_h"]).abs() + (chk["n_away"] - chk["n_a"]).abs()).mean() / 2
            ),
        },
        "season_2027_d1_games_in_history": len(seasons[2027][0]),
    }
    fw.write_json(FEAT_MANIFEST, man)
    print(json.dumps(man, indent=1))
    return 0


# ============================================================================================ artifact / pin
def build_artifact() -> dict[str, Any]:
    disc = json.loads(DISCOVERY.read_text(encoding="utf-8"))
    art: dict[str, Any] = {"id": "inv-ratings-261127-candidate", "not_served": True}
    for m in ("spread", "total"):
        cid = disc[m]["chosen"]["id"]
        art[m] = {
            "id": cid,
            "betas": disc[m]["candidates"][cid]["betas"],
            "buckets": "min games played 0-3 | 4-7 | 8-15 | 16+ (betas, served + beta * (engine - served))",
            "gate_passed_on_validation": disc[m]["chosen"]["gate_passed"],
            "base_model": "ncaab-spread-v7" if m == "spread" else "ncaab-total-v6",
        }
    art["engine_grid"] = {
        "ridge": [vars(s) for s in RIDGE_GRID],
        "kalman": [vars(s) for s in KALMAN_GRID],
        "points": [vars(s) for s in POINTS_GRID],
        "constants": {
            "LAM_H": en.LAM_H,
            "LAM_MU": en.LAM_MU,
            "H_INIT": en.H_INIT,
            "MU_INIT": en.MU_INIT,
            "SIGMA_OBS": en.SIGMA_OBS,
            "KALMAN_H_GAIN": en.KALMAN_H_GAIN,
            "LOW_PRIOR_QUANTILE": en.LOW_PRIOR_QUANTILE,
        },
    }
    art["engine_py_sha256"] = fw.sha_file(HERE / "engine.py")
    art["discovery_sha256"] = fw.sha_file(DISCOVERY)
    art["artifact_sha256"] = lc.canonical_sha256(ev._jsonable(art))
    return art


FAMILY = ("spread_margin_mae", "total_mae")


def build_addendum() -> dict[str, Any]:
    art = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    man = json.loads(FEAT_MANIFEST.read_text(encoding="utf-8"))
    return {
        "id": "ncaab-inv-ratings-261127-addendum",
        "date": "2026-11-27",
        "angle": "team ratings, early-season priors and recency",
        "not_a_promotion": "research only; not served, not wired, no src/config/calibrator/ledger/state edit",
        "relation": {"phase1_rule": fw.PHASE1_RULE_SHA, "addendum_1": fw.addendum_sha()},
        "discovery": {
            "seasons": "2017-18 .. 2025-26 events (D1 vs D1); evaluation on the phase-1 library rows",
            "fit": "blend betas on the phase-1 TRAIN window (< 2023-12-18)",
            "choice": "lowest VALIDATION MAE on games with min games played < 8 among every pre-declared "
            "candidate; gate = date-clustered 95% LB of the gain vs served > 0 (recorded, read either way)",
            "K_ideas": json.loads(DISCOVERY.read_text(encoding="utf-8"))["K_ideas"],
        },
        "artifact": {
            "path": str(ARTIFACT.relative_to(REPO)).replace("\\", "/"),
            "artifact_sha256": art["artifact_sha256"],
            "file_sha256": fw.sha_file(ARTIFACT),
            "spread": art["spread"],
            "total": art["total"],
        },
        "features": {
            "manifest_sha256": fw.sha_file(FEAT_MANIFEST),
            "served_features_sha256": man["served_features_sha256"],
            "key_features_sha256": man["key_features_sha256"],
        },
        "read": {
            "window": f"settled 2026-27 games, Eastern game days through {fw.LAST_GAME_DAY} (local finals)",
            "accuracy_cohort": "addendum-3 served cohort, one row per game: spread v7 from 2026-11-21, total v6",
            "pnl_keys": "addendum-1 first-sighting keys at the archived two-sided ask, 1U flat, fee 0.07 p (1 - p)",
            "family": {
                "members": list(FAMILY),
                "K": len(FAMILY),
                "correction": "Holm, two-sided 5%",
                "metric": "paired served AE - candidate AE, date-clustered bootstrap (4000, seed 17)",
                "insufficient_n": f"fewer than {fw.N_MIN_DATES} date clusters",
            },
            "labels": "IMPROVES-ACCURACY / NO-DIFFERENCE / WORSE / INSUFFICIENT-N; PnL descriptive only",
            "pnl_rules": [
                "served as served",
                "CONTROL: served prob - ask - fee >= 0",
                "CANDIDATE: candidate prob - ask - fee >= 0",
                "paired candidate - control",
            ],
            "probability": "served scale and distribution around the candidate mean at the row's own line",
            "breakdown": "min games played <8 | 8-15 | 16+ (this engine's D1-vs-D1 counts)",
            "plumbing": "shuffled outcomes within date, seeds 1-5; stop if > 10% of family tests pass",
        },
        "price_format": "percent or cents only",
    }


def add_sha() -> str:
    return lc.canonical_sha256(json.loads(ADD_PATH.read_text(encoding="utf-8")))


def cmd_pin(_a: argparse.Namespace) -> int:
    fw.write_json(ARTIFACT, build_artifact())
    ADD_PATH.write_text(json.dumps(build_addendum(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    sha = add_sha()
    ADD_STAMP.write_text(f"{sha}  addendum_inv_ratings_261127.json\n", encoding="utf-8")
    print(sha)
    return 0


def cmd_verify_pin(_a: argparse.Namespace) -> int:
    sha = add_sha()
    ok = sha == ADD_STAMP.read_text(encoding="utf-8").split()[0]
    print(f"{'OK' if ok else 'MISMATCH'} {sha}")
    return 0 if ok else 1


def _git(args: list[str]) -> bool:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, check=False).returncode == 0


def guard(git: Callable[[list[str]], bool] | None = _git) -> str:
    sha = add_sha()
    if sha != ADD_STAMP.read_text(encoding="utf-8").split()[0]:
        fw.refuse("addendum sha differs from its stamp")
    add = json.loads(ADD_PATH.read_text(encoding="utf-8"))
    if fw.sha_file(REPO / add["artifact"]["path"]) != add["artifact"]["file_sha256"]:
        fw.refuse("artifact differs from the addendum")
    if fw.sha_file(FEAT_SERVED) != add["features"]["served_features_sha256"]:
        fw.refuse("served-row features differ from the addendum")
    if fw.sha_file(FEAT_KEYS) != add["features"]["key_features_sha256"]:
        fw.refuse("key features differ from the addendum")
    if git is not None:
        for rel in (ADD_REL, ADD_STAMP_REL):
            if not git(["ls-files", "--error-unmatch", rel]) or not git(
                ["diff", "--quiet", "HEAD", "--", rel]
            ):
                fw.refuse(f"{rel} is not committed clean")
    return sha


def read_logged(sha: str, path: Path | None = None) -> bool:
    p = path or READ_LOG
    if not p.exists():
        return False
    return any(
        json.loads(x).get("addendum_sha256") == sha
        for x in p.read_text(encoding="utf-8").splitlines()
        if x.strip()
    )


def append_read_line(sha: str, path: Path | None = None) -> None:
    """One read per addendum sha: a second read under the same sha is refused."""
    p = path or READ_LOG
    if read_logged(sha, p):
        fw.refuse("settled 2026-27 games were already read under this addendum sha (one read)")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(
            json.dumps(
                {
                    "addendum_sha256": sha,
                    "at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    "inv_py_sha256": fw.sha_file(Path(__file__)),
                },
                sort_keys=True,
            )
            + "\n"
        )


# ============================================================================================ coverage
def served_cohorts() -> dict[str, pd.DataFrame]:
    """Accuracy cohort (one row per game) with this engine's features; NO outcome columns."""
    import forward_accuracy as fa

    srv = fa.load_served()
    feats = pd.read_parquet(FEAT_SERVED).drop(columns=["key"])
    srv = srv.merge(feats, on="pick_id", how="left", suffixes=("", "_inv"))
    srv["n_min"] = np.minimum(srv["n_h"], srv["n_a"])
    out = {}
    for m, model in (("spread", "ncaab-spread-v7"), ("total", "ncaab-total-v6")):
        out[m] = srv[srv["no_call"].isna() & (srv["model_id"] == model).to_numpy()].reset_index(drop=True)
    return out


def cmd_coverage(_a: argparse.Namespace) -> int:
    disc = json.loads(DISCOVERY.read_text(encoding="utf-8"))
    coh = served_cohorts()
    out: dict[str, Any] = {"outcome_free": True, "as_of_utc": datetime.now(UTC).isoformat(timespec="seconds")}
    for m, d in coh.items():
        # per-game SD of the AE difference on the prior-season holdout early subset (outcome of prior seasons only)
        x = discovery_frame()
        mu, act = market_cols(m)[:2]
        x = x[x[mu].notna() & x[act].notna() & (x["window"] == "holdout")]
        cid = disc[m]["chosen"]["id"]
        pred = predict(cid, x, m, disc[m]["candidates"][cid]["betas"])
        sd = float(np.std(np.abs(x[act] - x[mu]) - np.abs(x[act] - pred), ddof=1))
        n = len(d)
        dates = d["game_day"].nunique()
        out[m] = {
            "games": n,
            "dates": int(dates),
            "date_range": [str(d["game_day"].min()), str(d["game_day"].max())],
            "by_bucket": {EB_LABELS[b]: int((eb_bucket(d["n_min"]) == b).sum()) for b in range(3)},
            "unrated": int(d[disc[m]["chosen"]["id"].split(":", 1)[1]].isna().sum())
            if disc[m]["chosen"]["id"].split(":", 1)[1] in d
            else None,
            "per_game_sd_of_gain_prior_holdout": sd,
            "mde_mae_points_iid": round(2.8016 * sd / math.sqrt(max(n, 1)), 4),
            "mde_note": "two-sided 5%, 80% power, iid per game; date clustering widens it",
            "insufficient_n": bool(dates < fw.N_MIN_DATES),
            "prior_holdout_gain_PROVISIONAL": disc[m]["chosen"]["holdout_all_gain_PROVISIONAL"]["point"],
        }
    fw.write_json(COVERAGE, out)
    print(json.dumps(out, indent=1))
    return 0


# ============================================================================================ the read
def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj.tolist()


def verdict(stat: dict[str, Any], p_holm: float) -> str:
    if not stat.get("n") or stat.get("n_dates", 0) < fw.N_MIN_DATES:
        return "INSUFFICIENT-N"
    if p_holm < 0.05:
        return "IMPROVES-ACCURACY" if stat["point"] > 0 else "WORSE"
    return "NO-DIFFERENCE"


def shuffle_within_date(act: np.ndarray, dates: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = act.copy()
    for d in np.unique(dates):
        i = np.flatnonzero(dates == d)
        out[i] = act[rng.permutation(i)]
    return out


def cand_mean(d: pd.DataFrame, market: str, art: dict) -> np.ndarray:
    return predict(art[market]["id"], d, market, art[market]["betas"], served_col="mu")


def read_accuracy(coh: dict[str, pd.DataFrame], art: dict) -> dict[str, Any]:
    import challenger as ch
    import forward_accuracy as fa

    out: dict[str, Any] = {}
    for m, d in coh.items():
        act = d["actual_margin" if m == "spread" else "actual_total"].to_numpy(float)
        line, mu_s = d["line_home"].to_numpy(float), d["mu"].to_numpy(float)
        mu_c = cand_mean(d, m, art)
        p_c = ch.prob_home_over(mu_c, d, m, line)
        dates = d["game_day"].to_numpy()
        acc = ch.accuracy_block(
            dates, act, line, mu_s, d["p_home_or_over_served"].to_numpy(float), {"candidate": (mu_c, p_c)}
        )
        b = eb_bucket(d["n_min"].to_numpy(float))
        buckets = {}
        for k in range(3):
            m_k = b == k
            if not m_k.any():
                buckets[EB_LABELS[k]] = {"games": 0}
                continue
            ok = m_k & ~np.isnan(act)
            buckets[EB_LABELS[k]] = {
                "games": int(ok.sum()),
                "served_mae": float(np.abs(act - mu_s)[ok].mean()) if ok.any() else None,
                "candidate_mae": float(np.abs(act - mu_c)[ok].mean()) if ok.any() else None,
                "served_bias": float((act - mu_s)[ok].mean()) if ok.any() else None,
                "d_mae": fa.paired_stat(dates[m_k], (np.abs(act - mu_s) - np.abs(act - mu_c))[m_k]),
            }
        out[m] = {
            "games": int((~np.isnan(act)).sum()),
            "accuracy": acc,
            "by_games_played": buckets,
            "mean_abs_shift_vs_served": float(np.nanmean(np.abs(mu_c - mu_s))),
        }
    return out


def read_pnl(art: dict, finals: dict) -> dict[str, Any]:
    import challenger as ch
    import forward_accuracy as fa
    import forward_pnl as fp

    rows = pd.DataFrame(fw.read_jsonl(fw.ROWS_PATH))
    k = rows[rows["no_call"].isna() & rows["market_type"].isin(["spread", "total"])].reset_index(drop=True)
    k = k.merge(pd.read_parquet(FEAT_KEYS).drop(columns=["key"]), on="pick_id", how="left")
    k["n_min"] = np.minimum(k["n_h"], k["n_a"])
    k, _ = fw.join_outcomes(k, finals, True)
    out: dict[str, Any] = {}
    for m, model in (("spread", "ncaab-spread-v7"), ("total", "ncaab-total-v6")):
        d = k[k["model_id"] == model].reset_index(drop=True)
        act = d["actual_margin" if m == "spread" else "actual_total"].to_numpy(float)
        sel = d["selection"].str.lower().to_numpy()
        home = np.isin(sel, ["home", "over"])
        side = np.where(home, 1.0, -1.0)
        ask = d["ask"].astype(float).to_numpy()
        allin = ask + fp.fee(ask)
        line = d["line_home"].to_numpy(float)

        def psel(
            mu: np.ndarray, d: pd.DataFrame = d, line: np.ndarray = line, home: np.ndarray = home, m: str = m
        ) -> np.ndarray:
            ph = ch.prob_home_over(mu, d, m, line)
            return np.where(home, ph, 1 - ph)

        p_s, p_c = psel(d["mu"].to_numpy(float)), psel(cand_mean(d, m, art))
        sides = {
            "served_as_served": side,
            "control_served_prob_rule": np.where(p_s - allin >= 0, side, 0.0),
            "candidate_rule": np.where(p_c - allin >= 0, side, 0.0),
        }
        res: dict[str, Any] = {k_: fp.block(d, s, ask, act) for k_, s in sides.items()}

        def pnl(
            s: np.ndarray, act: np.ndarray = act, line: np.ndarray = line, ask: np.ndarray = ask
        ) -> np.ndarray:
            return fp.bet_pnl(fp.side_won(s, act, line), np.where(s != 0, ask, np.nan))

        diff = pnl(sides["candidate_rule"]) - pnl(sides["control_served_prob_rule"])
        ok = ~np.isnan(act)
        dates = d["game_day"].to_numpy()
        c, ctl = sides["candidate_rule"] != 0, sides["control_served_prob_rule"] != 0
        res["candidate_minus_control"] = {
            **fa.paired_stat(dates[ok], diff[ok]),
            "units": float(diff[ok].sum()),
            "both": int((c & ctl).sum()),
            "only_candidate": int((c & ~ctl).sum()),
            "only_control": int((~c & ctl).sum()),
        }
        res["keys"] = len(d)
        res["dates"] = int(d["game_day"].nunique())
        out[m] = res
    return out


def read_family(coh: dict[str, pd.DataFrame], art: dict) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import forward_accuracy as fa

    stats, members = {}, []
    for name, m in zip(FAMILY, ("spread", "total"), strict=True):
        d = coh[m]
        act = d["actual_margin" if m == "spread" else "actual_total"].to_numpy(float)
        diff = np.abs(act - d["mu"].to_numpy(float)) - np.abs(act - cand_mean(d, m, art))
        stats[name] = fa.paired_stat(d["game_day"].to_numpy(), diff)
    ph = holm([float(stats[n]["p_two_sided"]) for n in FAMILY])
    for n, p in zip(FAMILY, ph, strict=True):
        members.append({"member": n, **stats[n], "p_holm": p, "verdict": verdict(stats[n], p)})
    return stats, members


def plumbing(coh: dict[str, pd.DataFrame], art: dict) -> dict[str, Any]:
    import forward_accuracy as fa

    passes, tests = 0, 0
    for seed in fw.PLUMB_SEEDS:
        for m in ("spread", "total"):
            d = coh[m]
            act = d["actual_margin" if m == "spread" else "actual_total"].to_numpy(float)
            ok = ~np.isnan(act)
            sh = act.copy()
            sh[ok] = shuffle_within_date(act[ok], d["game_day"].to_numpy()[ok], seed)
            diff = np.abs(sh - d["mu"].to_numpy(float)) - np.abs(sh - cand_mean(d, m, art))
            s = fa.paired_stat(d["game_day"].to_numpy(), diff)
            tests += 1
            passes += int(s["ci95"][0] is not None and s["ci95"][0] > 0)
    share = passes / tests
    return {"tests": tests, "passing": passes, "share": share, "stop": share > fw.LEAK_SHARE}


def cmd_read(a: argparse.Namespace) -> int:
    sha = guard()
    fw.require_opt_in(a.allow_2027_outcomes, "2026-27 target-game outcomes (inv ratings read)")
    art = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    append_read_line(sha)
    finals = fw.index_final_scores()
    coh = {m: fw.join_outcomes(d, finals, True)[0] for m, d in served_cohorts().items()}
    _stats, family = read_family(coh, art)
    res = {
        "addendum_sha256": sha,
        "family": family,
        "plumbing_shuffled": plumbing(coh, art),
        "accuracy": read_accuracy(coh, art),
        "pnl_DESCRIPTIVE": read_pnl(art, finals),
        "last_game_day": fw.LAST_GAME_DAY,
    }
    fw.write_json(RESULT, res)
    print(json.dumps({"family": family, "plumbing": res["plumbing_shuffled"]}, indent=1, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=list(STAGES))
    p.add_argument("--ledgers-db", default=str(fw.DEFAULT_LEDGER))
    p.add_argument("--allow-2027-history", action="store_true")
    p.add_argument("--allow-2027-outcomes", action="store_true")
    a = p.parse_args(argv)
    return STAGES[a.stage](a)


STAGES: dict[str, Callable[[argparse.Namespace], int]] = {
    "engines": cmd_engines,
    "discover": cmd_discover,
    "features": cmd_features,
    "pin": cmd_pin,
    "verify-pin": cmd_verify_pin,
    "coverage": cmd_coverage,
    "read": cmd_read,
}

if __name__ == "__main__":
    raise SystemExit(main())
