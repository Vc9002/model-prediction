"""NCAAB forward ACCURACY read on settled 2026-27 games (quick 261127-fwd-ncaab-forward-read, addendum-3).

Operator clarification 2026-11-27, verbatim: "we are not trying to beat the market, we are trying to be more
accurate with predicting result". Accuracy only: no PnL, no ask, no fee, no CLV, no quote filter.

Two cohorts, one row per GAME (dedupe on event):

* SERVED cohort: every 2026-27 event the served model predicted (Flat-tier ledger, any quote provenance), at
  the earliest pre-tip row per (model, event): ncaab-spread-v7 (from 2026-11-21), ncaab-total-v6,
  ncaab-moneyline-v7m. Candidates (A1 shift, V10, every buildable phase-1 (a)-cell ridge) are compared with
  the served numbers on the same games, at the served row's own line.
* ESPN cohort (descriptive): every D1-vs-D1 2026-27 game with an ESPN closing line (outcome-free ext archive),
  served or not. Phase-1 (b)-cell candidates vs the line-only baseline (close + phase-1 train intercept).

Arms: A (phase-1 train-window fit), A_full (every <= 2025-26 row, frozen), B (A_full pool + 2026-27 games of
the same cohort that had ended, tip + 3 h + 3 h buffer, by the daily 09:00 UTC refit anchor before the
decision). Stages (OPENBLAS_NUM_THREADS=1):

    extract                         outcome-free event rows (ledger read-only) + ESPN cohort
    features --allow-2027-history   2026-27 PIT library rows for both cohorts
    coverage                        outcome-free n, dates and MDE per family member
    pin / verify-pin                addendum-3 + sha256
    read --allow-2027-outcomes      ONE logged read
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import forward as fw
import forward_pnl as fp

ev, lc = fw.ev, fw.lc
REPO = fw.REPO
OUT = REPO / "outputs" / "ncaab" / "forward_accuracy_261127"
DATA = REPO / "data" / "research" / "ncaab_market" / "forward_261127"
SERVED_ROWS = OUT / "served_event_rows.jsonl"
ESPN_ROWS = OUT / "espn_cohort_rows.jsonl"
EXTRACT_MANIFEST = OUT / "extract_manifest.json"
FEAT_SERVED = DATA / "acc_features_served.parquet"
FEAT_ESPN = DATA / "acc_features_espn.parquet"
FEAT_MANIFEST = OUT / "features_manifest.json"
COVERAGE_PATH = OUT / "coverage_mde.json"
READ_LOG = OUT / "read_log.jsonl"
RESULT_PATH = OUT / "accuracy_result.json"
ADD3_PATH = HERE / "addendum_accuracy_261127.json"
ADD3_STAMP = HERE / "addendum_accuracy_261127.sha256"
ADD3_REL = "scripts/ncaab_research/forward_261127/addendum_accuracy_261127.json"
ADD3_STAMP_REL = "scripts/ncaab_research/forward_261127/addendum_accuracy_261127.sha256"
EPS = 1e-6
N_MIN_DATES = 10
FAMILY = (
    ("V10_spread_cover_brier", "a:spread:V10", "cover_brier"),
    ("V10_total_over_brier", "a:total:V10", "over_brier"),
    ("J1_margin_mae", "a:spread:J1", "mae"),
    ("N3_total_over_brier", "a:total:N3", "over_brier"),
    ("A1_total_mae", "A1:total", "mae"),
    ("A1_total_over_brier", "A1:total", "over_brier"),
)
K = len(FAMILY)


# ============================================================================================ extract
def event_rows(rows: list[dict[str, Any]], archived: set[str]) -> tuple[list[dict[str, Any]], Counter]:
    """Earliest pre-tip Flat row per (model, event), any quote provenance; spread v7 from 2026-11-21."""
    scope = {m: (mk, since) for m, mk, since in fw.SCOPES}
    by: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        mk, since = scope[r["model_id"]]
        if str(r["market_type"]).lower() != mk or not r.get("event_id") or not r.get("event_start_utc"):
            continue
        if since is not None and fw.parse_utc(r["created_at_utc"]) < fw.parse_utc(since):
            continue
        if fw.parse_utc(r["created_at_utc"]) >= fw.parse_utc(r["event_start_utc"]):
            continue
        by[(r["model_id"], str(r["event_id"]))].append(r)
    out, st = [], Counter()
    for (model, event), krs in by.items():
        first = dict(min(krs, key=lambda r: (fw.parse_utc(r["created_at_utc"]), str(r["pick_id"]))))
        st[f"{model}:events"] += 1
        if event in archived:
            st[f"{model}:archived_collision"] += 1
            continue
        first["game_day"] = fw.et_day(first["event_start_utc"])
        first["decision_day"] = fw.et_day(first["created_at_utc"])
        if first["game_day"] > fw.LAST_GAME_DAY:
            st[f"{model}:after_window"] += 1
            continue
        out.append(first)
    return out, st


def served_numbers(r: dict[str, Any]) -> None:
    """mu/scale/line_home and home-or-over probability; moneyline: home win probability as served."""
    if r["market_type"] == "moneyline":
        p = fw._float(r.get("serving_probability"))
        mu, sc = fw._float(r.get("f_expected_margin")), fw._float(r.get("f_margin_scale"))
        sel = str(r["selection"]).lower()
        if p is None or sel not in ("home", "away"):
            r["no_call"] = "NO_CALL_MISSING_SERVED"
            return
        r.update(
            p_home_or_over_served=p if sel == "home" else 1 - p, mu=mu, scale=sc, dist="t8", line_home=0.0
        )
        r["repro_abs_err"] = None
        return
    fw.served_reproduction(r)


def espn_cohort() -> list[dict[str, Any]]:
    """Every 2026-27 game day <= LAST_GAME_DAY with an ESPN closing line (outcome-free ext archive)."""
    lines = {}
    for r in fw.read_jsonl(fw.EXT_LINES):
        sel = r.get("selected") or {}
        hs, tl = fw._float(sel.get("home_spread_line")), fw._float(sel.get("total_line"))
        if hs is not None or tl is not None:
            lines[str(r["event_id"])] = (None if hs is None else -hs, tl)
    out = []
    for day, evs in sorted(fw.load_ext_schedule().items()):
        if day > fw.LAST_GAME_DAY:
            continue
        for e in evs:
            ln = lines.get(str(e["event_id"]))
            if ln is None:
                continue
            out.append(
                {
                    "pick_id": f"espn:{e['event_id']}",
                    "espn_event_id": str(e["event_id"]),
                    "home_team": e["home_team"],
                    "away_team": e["away_team"],
                    "espn_home_team_id": str(e["home_team_id"]),
                    "espn_away_team_id": str(e["away_team_id"]),
                    "espn_reversed": False,
                    "espn_neutral": bool(e.get("neutral")),
                    "espn_conference_competition": bool(e.get("conference_competition")),
                    "event_start_utc": e["start_utc"],
                    "created_at_utc": e["start_utc"],  # the close is taken at tip
                    "game_day": day,
                    "decision_day": day,
                    "line_spread_home": ln[0],
                    "line_total": ln[1],
                }
            )
    return out


def cmd_extract(a: argparse.Namespace) -> int:
    rows, archived = fw.load_ledger_rows(Path(a.ledgers_db))
    evr, st = event_rows(rows, archived)
    fw.map_espn(evr, fw.load_ext_schedule())
    for r in evr:
        if r.get("no_call"):
            continue
        served_numbers(r)
    keep = [
        "pick_id", "model_id", "market_type", "selection", "line", "created_at_utc", "event_id",
        "event_start_utc", "serving_probability", "calibration_method", "home_team", "away_team", "game_day",
        "decision_day", "espn_event_id", "espn_reversed", "espn_neutral", "espn_home_team_id",
        "espn_away_team_id", "espn_conference_competition", "p_home_or_over_served", "mu", "scale", "dist",
        "line_home", "repro_abs_err", "no_call", "market_quote_provenance",
    ]  # fmt: skip
    out = [{k: r.get(k) for k in keep} for r in evr]
    out.sort(key=lambda r: (r["model_id"], r["game_day"], str(r["event_id"])))
    fw.write_jsonl(SERVED_ROWS, out)
    esp = espn_cohort()
    fw.write_jsonl(ESPN_ROWS, esp)
    man = {
        "served_rows_sha256": fw.sha_file(SERVED_ROWS),
        "espn_rows_sha256": fw.sha_file(ESPN_ROWS),
        "event_stats": dict(sorted(st.items())),
        "status_by_model": {
            f"{m}|{s}": n
            for (m, s), n in sorted(Counter((r["model_id"], r["no_call"] or "OK") for r in out).items())
        },
        "provenance_by_model": {
            m: dict(Counter(str(r["market_quote_provenance"]) for r in out if r["model_id"] == m))
            for m, _, _ in fw.SCOPES
        },
        "espn_cohort_games": len(esp),
        "ledger_open_mode": "sqlite mode=ro URI; explicit outcome-free columns only",
    }
    fw.write_json(EXTRACT_MANIFEST, man)
    print(json.dumps(man, indent=1))
    return 0


# ============================================================================================ features
def feature_points(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates("pick_id").reset_index(drop=True)


def cmd_features(a: argparse.Namespace) -> int:
    srv = pd.DataFrame(fw.read_jsonl(SERVED_ROWS))
    srv = srv[srv["no_call"].isna() & srv["market_type"].isin(["spread", "total"])].reset_index(drop=True)
    f1, m1 = fp.build_features(srv, a.allow_2027_history)
    esp = pd.DataFrame(fw.read_jsonl(ESPN_ROWS))
    f2, m2 = fp.build_features(esp, a.allow_2027_history)
    DATA.mkdir(parents=True, exist_ok=True)
    f1.to_parquet(FEAT_SERVED, index=False)
    f2.to_parquet(FEAT_ESPN, index=False)
    man = {
        "served": {**m1, "sha256": fw.sha_file(FEAT_SERVED)},
        "espn": {**m2, "sha256": fw.sha_file(FEAT_ESPN)},
        "served_rows_sha256": fw.sha_file(SERVED_ROWS),
        "espn_rows_sha256": fw.sha_file(ESPN_ROWS),
    }
    fw.write_json(FEAT_MANIFEST, man)
    print(
        json.dumps(
            {
                k: {kk: v[kk] for kk in ("rows", "rated")}
                for k, v in man.items()
                if isinstance(v, dict) and "rows" in v
            }
        )
    )
    return 0


# ============================================================================================ frames
def _phase1_cols(d: pd.DataFrame, served: bool) -> pd.DataFrame:
    d = d.copy()
    spread = (d["market_type"] == "spread").to_numpy() if "market_type" in d else None
    if served:
        d["served_mu_margin"] = np.where(spread, d["mu"], np.nan)
        d["served_scale_margin"] = np.where(spread, d["scale"], np.nan)
        d["served_dist"] = np.where(spread, "t8", None)
        d["line_spread_home"] = np.where(spread, d["line_home"], np.nan)
        d["served_mu_total"] = np.where(~spread, d["mu"], np.nan)
        d["served_scale_total"] = np.where(~spread, d["scale"], np.nan)
        d["served_dist_total"] = np.where(~spread, "normal", None)
        d["line_total"] = np.where(~spread, d["line_home"], np.nan)
    d["decision_utc"] = d["created_at_utc"].map(fw.parse_utc)
    d["tip_utc"] = d["event_start_utc"].map(fw.parse_utc)
    return d


def load_served() -> pd.DataFrame:
    srv = pd.DataFrame(fw.read_jsonl(SERVED_ROWS))
    feats = pd.read_parquet(FEAT_SERVED)
    srv = srv.merge(feats, on="pick_id", how="left")
    srv["rated"] = srv["rated"].astype("boolean").fillna(False).astype(bool)
    return _phase1_cols(srv, True)


def load_espn() -> pd.DataFrame:
    esp = pd.DataFrame(fw.read_jsonl(ESPN_ROWS))
    esp = esp.merge(pd.read_parquet(FEAT_ESPN), on="pick_id", how="left")
    esp["rated"] = esp["rated"].astype("boolean").fillna(False).astype(bool)
    return _phase1_cols(esp, False)


# ============================================================================================ metrics
def prob_above(mu: np.ndarray, sc: np.ndarray, line: np.ndarray, dist: np.ndarray) -> np.ndarray:
    return ev.p_above_line(
        np.asarray(mu, float), np.asarray(sc, float), np.asarray(line, float), np.asarray(dist)
    )


def per_row(mu: np.ndarray, p: np.ndarray, actual: np.ndarray, line: np.ndarray) -> dict[str, np.ndarray]:
    """Per-row losses (lower is better): abs error, squared error, Brier, log-loss, 0/1 miss at the line."""
    o = np.where(np.isnan(actual), np.nan, np.where(actual > line, 1.0, np.where(actual < line, 0.0, np.nan)))
    pc = np.clip(p, EPS, 1 - EPS)
    return {
        "ae": np.abs(actual - mu),
        "se": (actual - mu) ** 2,
        "brier": (p - o) ** 2,
        "logloss": -(o * np.log(pc) + (1 - o) * np.log(1 - pc)),
        "miss": np.where(np.isnan(o), np.nan, ((p > 0.5) != (o == 1)).astype(float)),
    }


def summarize_losses(L: dict[str, np.ndarray]) -> dict[str, Any]:
    ae = L["ae"][~np.isnan(L["ae"])]
    out = {
        "mae": float(np.nanmean(L["ae"])) if len(ae) else None,
        "rmse": float(np.sqrt(np.nanmean(L["se"]))) if len(ae) else None,
        "brier": float(np.nanmean(L["brier"])),
        "logloss": float(np.nanmean(L["logloss"])),
        "accuracy": float(1 - np.nanmean(L["miss"])),
        "n_scored": int((~np.isnan(L["brier"])).sum()),
        "n_margin": len(ae),
    }
    return out


def paired_stat(dates: np.ndarray, d: np.ndarray, alpha_two: float | None = None) -> dict[str, Any]:
    """Mean of (served loss - candidate loss): > 0 means the candidate is MORE accurate. Date-clustered."""
    ok = ~np.isnan(d)
    if not ok.any():
        return {"n": 0, "point": None, "ci95": [None, None], "p_two_sided": 1.0, "n_dates": 0}
    bt = ev.Boot(dates[ok], fw.BOOT["resamples"], fw.BOOT["seed"])
    s = ev.mean_stat(bt, dates[ok], d[ok])
    neg = ev.mean_stat(bt, dates[ok], -d[ok])
    s["p_two_sided"] = min(1.0, 2 * min(s["p_one_sided"], neg["p_one_sided"]))
    s["n_dates"] = len(set(dates[ok].tolist()))
    if alpha_two:
        s["ci_family"] = [
            ev.q_low(_boot(bt, dates[ok], d[ok]), alpha_two / 2),
            ev.q_high(_boot(bt, dates[ok], d[ok]), alpha_two / 2),
        ]
    return s


def _boot(bt: Any, dates: np.ndarray, d: np.ndarray) -> np.ndarray:
    return bt.ratio(bt.inv(dates), d, np.ones_like(d))


def rmse_diff(dates: np.ndarray, se_s: np.ndarray, se_c: np.ndarray) -> dict[str, Any]:
    ok = ~np.isnan(se_s) & ~np.isnan(se_c)
    if not ok.any():
        return {"point": None, "ci95": [None, None]}
    bt = ev.Boot(dates[ok], fw.BOOT["resamples"], fw.BOOT["seed"])
    s = ev.rmse_stat(bt, dates[ok], np.sqrt(se_s[ok]), np.sqrt(se_c[ok]))
    return {"point": s["point"], "ci95": s["ci95"]}


def calibration_table(p: np.ndarray, o: np.ndarray, bins: int = 10) -> list[dict[str, Any]]:
    ok = ~np.isnan(o) & ~np.isnan(p)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for i in range(bins):
        m = ok & (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= 1))
        if m.any():
            out.append(
                {"bin": f"{100 * edges[i]:.0f}-{100 * edges[i + 1]:.0f}%", "n": int(m.sum()),
                 "mean_p_pct": 100 * float(p[m].mean()), "observed_pct": 100 * float(o[m].mean())}
            )  # fmt: skip
    return out


def mde_two(sd: float, n: int, k: int = K, power: float = 0.80) -> float | None:
    if n < 1 or sd is None or not math.isfinite(sd):
        return None
    from scipy import stats

    return float((stats.norm.ppf(1 - 0.05 / k / 2) + stats.norm.ppf(power)) * sd / math.sqrt(n))


# ============================================================================================ candidates
def a_specs() -> list[dict[str, Any]]:
    return [s for s in fp.candidate_specs() if s["id"].startswith("a:") and s["buildable"]]


def b_specs() -> list[dict[str, Any]]:
    return [s for s in fp.candidate_specs() if s["id"].startswith("b:") and s["buildable"]]


def cand_predict(c: Any, spec: dict, fit: Any, d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(mean, home/over probability at the row's line). (a): served + adj at served scale; V10: served mean,
    beta-mapped probability; (b): line + predicted residual, probability from the train residual SD."""
    if c.kind == "v10":
        return d["mu"].to_numpy(float), fit(d["p_home_or_over_served"].to_numpy(float))
    x, _ = ev.design(d, c.grids[spec["grid"]], c, c.market)
    adj = fit.predict(x)
    if c.target == "a":
        mu = d["mu"].to_numpy(float) + adj
        return mu, prob_above(mu, d["scale"], d["line_home"], d["dist"])
    line = d["line_spread_home" if c.market == "spread" else "line_total"].to_numpy(float)
    from scipy import stats

    return line + adj, 1.0 - stats.norm.cdf(-adj / fit.sigma)


def fit_arm(c: Any, spec: dict, joined: pd.DataFrame, window: str | None, extra: tuple | None = None) -> Any:
    hx, hy = fp.hist_xy(c, spec, fp.hist_rows(joined, c, window))
    if extra is not None:
        hx = np.concatenate([hx, extra[0]]) if c.kind == "v10" else np.vstack([hx, extra[0]])
        hy = np.concatenate([hy, extra[1]])
    fit = fp.fit_on(c, spec, hx, hy)
    if c.target == "b" and c.kind != "v10":
        fit.sigma = max(float(np.std(hy - fit.predict(hx))), 1e-6)
    return fit


def fwd_xy(c: Any, spec: dict, d: pd.DataFrame, actual: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if c.kind == "v10":
        return d["p_home_or_over_served"].to_numpy(float), fw.outcome_vec(d, c.market, actual)
    x, _ = ev.design(d, c.grids[spec["grid"]], c, c.market)
    base = d["mu"] if c.target == "a" else d["line_spread_home" if c.market == "spread" else "line_total"]
    return x, actual - base.to_numpy(float)


def arm_b(c: Any, spec: dict, joined: pd.DataFrame, d: pd.DataFrame, actual: np.ndarray):
    """Walk-forward: one refit per daily anchor on <= 2025-26 rows + cohort games ended by the anchor."""
    xf, yf = fwd_xy(c, spec, d, actual)
    okf = ~np.isnan(yf)
    mu = np.full(len(d), np.nan)
    p = np.full(len(d), np.nan)
    anchors = np.array([fw.anchor_of(t) for t in d["decision_utc"]])
    sizes = []
    for a in sorted(set(anchors)):
        pool = fw.arm_b_pool_mask(d["tip_utc"].to_numpy(), a) & okf
        rows = anchors == a
        if (pool & rows).any():
            raise AssertionError("a scored game is inside its own ARM B pool")
        fit = fit_arm(c, spec, joined, None, (xf[pool], yf[pool]))
        mu[rows], p[rows] = cand_predict(c, spec, fit, d.loc[rows])
        sizes.append(int(pool.sum()))
    return mu, p, {"refits": len(sizes), "pool_sizes": sizes}


# ============================================================================================ coverage
def holdout_sds() -> dict[str, Any]:
    """Per-row SD of each family member's paired loss difference on the <= 2025-26 phase-1 holdout."""
    fits = json.loads(fw.FITS_PATH.read_text(encoding="utf-8"))["members"]
    rule, joined = fw.phase1_joined()
    c = next(x for x in ev.build_candidates(rule) if x.cid == "a:total:V10")
    rows = ev.window_rows(joined, c, [], "holdout")
    k0 = fits["a:total:V10"]["k0_train_mean_residual"]
    y = rows.y
    d_mae = np.abs(y) - np.abs(y - k0)
    praw, _, o = ev.served_prob(rows.df, "total", np.zeros(len(y)))
    pk = ev.served_prob(rows.df, "total", np.zeros(len(y)), k0)[0]
    ok = ~np.isnan(o)
    d_b = (praw[ok] - o[ok]) ** 2 - (pk[ok] - o[ok]) ** 2
    return {
        "V10_spread_cover_brier": (fits["a:spread:V10"]["holdout_row_sd"]["vs_raw_served"],
                                   fits["a:spread:V10"]["holdout_point"]["vs_raw_served"]),
        "V10_total_over_brier": (fits["a:total:V10"]["holdout_row_sd"]["vs_raw_served"],
                                 fits["a:total:V10"]["holdout_point"]["vs_raw_served"]),
        "J1_margin_mae": (fits["a:spread:J1"]["holdout_row_sd"]["mae"], fits["a:spread:J1"]["holdout_point"]["mae"]),
        "N3_total_over_brier": (fits["a:total:N3"]["holdout_row_sd"]["brier"],
                                fits["a:total:N3"]["holdout_point"]["brier"]),
        "A1_total_mae": (float(d_mae.std(ddof=1)), float(d_mae.mean())),
        "A1_total_over_brier": (float(d_b.std(ddof=1)), float(d_b.mean())),
    }  # fmt: skip


def cmd_coverage(_a: argparse.Namespace) -> int:
    srv = load_served()
    ok = srv["no_call"].isna().to_numpy()
    sds = holdout_sds()
    out: dict[str, Any] = {"outcome_free": True, "K": K, "power": 0.8, "alpha_two_sided_bonferroni": 0.05 / K,
                           "n_min_dates": N_MIN_DATES, "members": {}, "served": {}}  # fmt: skip
    for m, _, _ in fw.SCOPES:
        sub = srv[ok & (srv["model_id"] == m).to_numpy()]
        days = sorted(set(sub["game_day"]))
        out["served"][m] = {"games": len(sub), "dates": len(days), "range": [days[0], days[-1]] if days else None,
                            "with_features": int(sub["rated"].sum())}  # fmt: skip
    for name, cid, _metric in FAMILY:
        market = "spread" if "spread" in cid else "total"
        model = "ncaab-spread-v7" if market == "spread" else "ncaab-total-v6"
        sub = srv[ok & (srv["model_id"] == model).to_numpy()]
        n = 0 if cid == "a:spread:J1" else (int(sub["rated"].sum()) if cid == "a:total:N3" else len(sub))
        sd, bar = sds[name]
        mde = None if n == 0 else mde_two(sd, n)
        nd = len(set(sub["game_day"])) if n else 0
        out["members"][name] = {
            "candidate": cid, "n_games_pre_join": n, "n_dates": nd, "holdout_row_sd": sd,
            "bar_phase1_holdout_effect_vs_raw_served": bar, "mde": mde,
            "insufficient_n_pre_join": bool(n == 0 or nd < N_MIN_DATES),
            "mde_above_phase1_effect": bool(mde is None or mde > abs(bar)),
            "n_for_mde_eq_bar": None if not bar else math.ceil((mde_two(sd, 1) / abs(bar)) ** 2),
        }  # fmt: skip
    esp = load_espn()
    out["espn_cohort"] = {"games": len(esp), "rated": int(esp["rated"].sum()),
                          "dates": len(set(esp["game_day"]))}  # fmt: skip
    fw.write_json(COVERAGE_PATH, out)
    print(json.dumps(out, indent=1))
    return 0


# ============================================================================================ addendum-3
def build_addendum3() -> dict[str, Any]:
    return {
        "id": "ncaab-forward-261127-addendum-3-accuracy",
        "date": "2026-11-27",
        "operator_clarification": "we are not trying to beat the market, we are trying to be more accurate with predicting result",
        "relation": {
            "addendum_1_sha256": fw.addendum_sha(),
            "a2_sha256": fw.a2_sha(),
            "addendum_2_sha256": fp.add2_sha(),
            "earlier_addenda_unedited": True,
        },
        "seal_spend": (
            "THIRD look at 2026-27 outcomes through Eastern game day 2026-11-26, now over every served game (not "
            "only Polymarket-quoted first sightings) plus every ESPN-lined D1 game. Outcomes of a subset were seen "
            "under addendum-1 (Brier) and addendum-2 (PnL). One read under this sha, own read_log.jsonl."
        ),
        "no_market_inputs": "no ask, fee, CLV or quote filter; the served row's own line is used only to define cover/over",
        "cohorts": {
            "served": "earliest pre-tip Flat ledger row per (model, event), any quote provenance; spread v7 from "
            "2026-11-21; game day <= 2026-11-26; archived-collision events excluded; ESPN id by team identity; "
            "served probability re-derived from mean/scale and checked (|diff| <= 0.005) for spread/total",
            "espn": "every 2026-27 event with an ESPN closing line (ext archive, outcome-free), game day <= 2026-11-26",
            "served_rows_sha256": fw.sha_file(SERVED_ROWS),
            "espn_rows_sha256": fw.sha_file(ESPN_ROWS),
            "features_manifest_sha256": fw.sha_file(FEAT_MANIFEST),
        },
        "metrics": {
            "moneyline": "winner accuracy, Brier, log-loss of the served home-win probability",
            "spread": "margin MAE/RMSE of the mean; cover Brier/log-loss/accuracy at the served row's line (push excluded)",
            "total": "total MAE/RMSE; over Brier/log-loss/accuracy at the served row's line (push excluded)",
            "paired": "served loss - candidate loss per game (> 0 = candidate more accurate), date-clustered bootstrap",
            "calibration": "served probability in 10 bins vs observed rate; bias = mean(actual - served mean)",
        },
        "candidates": {
            "A1": "served mean + frozen phase-1 k0 (spread +0.066, total -1.787 points) at served scale/dist",
            "V10": "frozen phase-1 beta map of the served probability (mean unchanged)",
            "a_cell": "every buildable phase-1 (a)-cell ridge (V1-V8, N1-N5, N9-N11): served mean + adjustment; "
            "nulls follow phase-1 preprocessing; NO_CALL if a team is unrated",
            "b_cell_espn": "every buildable (b)-cell ridge: ESPN close + predicted residual vs line-only (close + "
            "train intercept); cover probability from the train residual SD",
            "not_buildable": "V9, N6, N7, N8, N12, N13, N15, J1, J2 (2027 player-feature rows / CBBD absent)",
            "arms": "A = phase-1 train-window fit; A_full = all <= 2025-26 rows; B = A_full + cohort games ended "
            "(tip + 3 h + 3 h) by the daily 09:00 UTC anchor; pinned grid/alpha; no tuning on 2026-27",
        },
        "family": {
            "K": K,
            "members": [f"{n} ({cid}, {m}; arm A vs served as served)" for n, cid, m in FAMILY],
            "test": "two-sided date-clustered bootstrap p of the paired loss difference vs served; Holm over K",
            "verdict": "INSUFFICIENT-N if n = 0 or < 10 Eastern game dates; else IMPROVES-ACCURACY (Holm p < 0.05, "
            "candidate better) / WORSE (Holm p < 0.05, candidate worse) / NO-DIFFERENCE. The MDE (two-sided alpha "
            "0.05/K, power 80%, per-row SD from the <= 2025-26 holdout) is reported beside every label; a "
            "NO-DIFFERENCE whose MDE exceeds the phase-1 effect cannot rule that effect out (flagged, not relabelled)",
            "provisional": "every label is PROVISIONAL (phase-1 holdouts overlapped earlier reads)",
            "descriptive": "everything else: other candidates, arms A_full/B, RMSE, log-loss, accuracy, ESPN cohort, moneyline",
        },
        "price_format": "no prices are used",
    }


def cmd_pin(_a: argparse.Namespace) -> int:
    ADD3_PATH.write_text(json.dumps(build_addendum3(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    sha = lc.canonical_sha256(json.loads(ADD3_PATH.read_text(encoding="utf-8")))
    ADD3_STAMP.write_text(f"{sha}  addendum_accuracy_261127.json\n", encoding="utf-8")
    print(sha)
    return 0


def add3_sha() -> str:
    return lc.canonical_sha256(json.loads(ADD3_PATH.read_text(encoding="utf-8")))


def cmd_verify_pin(_a: argparse.Namespace) -> int:
    sha = add3_sha()
    ok = sha == ADD3_STAMP.read_text(encoding="utf-8").split()[0]
    print(f"{'OK' if ok else 'MISMATCH'} {sha}")
    return 0 if ok else 1


def _git(args: list[str]) -> bool:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, check=False).returncode == 0


def guard3(git: Callable[[list[str]], bool] | None = _git) -> str:
    sha = add3_sha()
    if sha != ADD3_STAMP.read_text(encoding="utf-8").split()[0]:
        fw.refuse("addendum-3 sha differs from its stamp")
    add = json.loads(ADD3_PATH.read_text(encoding="utf-8"))["cohorts"]
    for key, path in (("served_rows_sha256", SERVED_ROWS), ("espn_rows_sha256", ESPN_ROWS),
                      ("features_manifest_sha256", FEAT_MANIFEST)):  # fmt: skip
        if add[key] != fw.sha_file(path):
            fw.refuse(f"{path.name} differs from addendum-3")
    man = json.loads(FEAT_MANIFEST.read_text(encoding="utf-8"))
    if man["served"]["sha256"] != fw.sha_file(FEAT_SERVED) or man["espn"]["sha256"] != fw.sha_file(FEAT_ESPN):
        fw.refuse("feature parquet differs from its manifest")
    if git is not None:
        for rel in (ADD3_REL, ADD3_STAMP_REL, "outputs/ncaab/forward_accuracy_261127/coverage_mde.json"):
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
        json.loads(x).get("addendum3_sha256") == sha
        for x in p.read_text(encoding="utf-8").splitlines()
        if x.strip()
    )


def append_read_line(sha: str, path: Path | None = None) -> None:
    p = path or READ_LOG
    if read_logged(sha, p):
        fw.refuse("an accuracy read under this addendum-3 sha is already logged (one read only)")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"addendum3_sha256": sha, "kind": "forward_accuracy_2026_27",
                             "at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                             "forward_accuracy_py_sha256": fw.sha_file(Path(__file__))}, sort_keys=True) + "\n")  # fmt: skip


# ============================================================================================ read
def join_espn(d: pd.DataFrame, finals: dict) -> pd.DataFrame:
    d2, _ = fw.join_outcomes(d, finals, True)
    return d2


def compare(d: pd.DataFrame, market: str, mu_c: np.ndarray, p_c: np.ndarray, base_mu: np.ndarray,
            base_p: np.ndarray, line: np.ndarray) -> dict[str, Any]:  # fmt: skip
    act = d["actual_margin" if market == "spread" else "actual_total"].to_numpy(float)
    Ls, Lc = per_row(base_mu, base_p, act, line), per_row(mu_c, p_c, act, line)
    dates = d["game_day"].to_numpy()
    use = ~np.isnan(mu_c) | ~np.isnan(p_c)
    out = {"baseline": summarize_losses({k: np.where(use, v, np.nan) for k, v in Ls.items()}),
           "candidate": summarize_losses({k: np.where(use, v, np.nan) for k, v in Lc.items()})}  # fmt: skip
    for k, key in (("ae", "mae"), ("brier", "brier"), ("logloss", "logloss"), ("miss", "accuracy")):
        out[f"d_{key}"] = paired_stat(dates, np.where(use, Ls[k] - Lc[k], np.nan))
    out["d_rmse"] = rmse_diff(dates, np.where(use, Ls["se"], np.nan), np.where(use, Lc["se"], np.nan))
    return out


def cmd_read(a: argparse.Namespace) -> int:
    fw.require_opt_in(a.allow_2027_outcomes, "2026-27 target-game outcomes (accuracy read)")
    sha = guard3()
    srv0, esp0 = load_served(), load_espn()
    rule, joined = fw.phase1_joined()
    fits = json.loads(fw.FITS_PATH.read_text(encoding="utf-8"))["members"]
    append_read_line(sha)
    finals = fw.index_final_scores()
    srv = join_espn(srv0, finals)
    esp = join_espn(esp0, finals)
    res: dict[str, Any] = {"addendum3_sha256": sha, "served": {}, "candidates": {}, "espn_b": {}}
    ok = srv["no_call"].isna().to_numpy()
    # ---------------------------------------------------------------- served as served
    for model, mk, _ in fw.SCOPES:
        d = srv[ok & (srv["model_id"] == model).to_numpy()].reset_index(drop=True)
        act = d["actual_margin" if mk != "total" else "actual_total"].to_numpy(float)
        line = d["line_home"].to_numpy(float)
        p = d["p_home_or_over_served"].to_numpy(float)
        mu = d["mu"].to_numpy(float)
        L = per_row(mu, p, act, line)
        o = np.where(np.isnan(act), np.nan, np.where(act > line, 1.0, np.where(act < line, 0.0, np.nan)))
        rec = {"games_joined": int((~np.isnan(act)).sum()), "dates": len(set(d.loc[~np.isnan(act), "game_day"])),
               **summarize_losses(L), "calibration": calibration_table(p, o),
               "bias_mean_error": float(np.nanmean(act - mu)) if np.isfinite(mu).any() else None}  # fmt: skip
        if np.isfinite(mu).any():
            dd = d["game_day"].to_numpy()
            okb = ~np.isnan(act - mu)
            bt = ev.Boot(dd[okb], fw.BOOT["resamples"], fw.BOOT["seed"])
            rec["bias_ci95"] = ev.mean_stat(bt, dd[okb], (act - mu)[okb])["ci95"]
        res["served"][model] = rec
    # ---------------------------------------------------------------- candidates on served games
    for market, model in (("spread", "ncaab-spread-v7"), ("total", "ncaab-total-v6")):
        d = srv[ok & (srv["model_id"] == model).to_numpy()].reset_index(drop=True)
        act = d["actual_margin" if market == "spread" else "actual_total"].to_numpy(float)
        line = d["line_home"].to_numpy(float)
        base_mu, base_p = d["mu"].to_numpy(float), d["p_home_or_over_served"].to_numpy(float)
        k0 = fits[f"a:{market}:V10"]["k0_train_mean_residual"]
        a1_mu = base_mu + k0
        res["candidates"][f"A1:{market}"] = {
            "A": compare(
                d, market, a1_mu, prob_above(a1_mu, d["scale"], line, d["dist"]), base_mu, base_p, line
            )
        }
        rated = d["rated"].to_numpy(bool)
        for spec in a_specs():
            if spec["id"].split(":")[1] != market:
                continue
            c = fp.cand_obj(spec, rule)
            rec = {"provisional_passer": spec["provisional_passer"]}
            mask = np.ones(len(d), bool) if c.kind == "v10" else rated
            for arm, window in (("A", "train"), ("A_full", None)):
                fit = fit_arm(c, spec, joined, window)
                mu_c, p_c = cand_predict(c, spec, fit, d)
                rec[arm] = compare(d, market, np.where(mask, mu_c, np.nan), np.where(mask, p_c, np.nan),
                                   base_mu, base_p, line)  # fmt: skip
            dm = d.loc[mask].reset_index(drop=True)
            mu_b, p_b, info = arm_b(c, spec, joined, dm, act[mask])
            full_mu, full_p = np.full(len(d), np.nan), np.full(len(d), np.nan)
            full_mu[mask], full_p[mask] = mu_b, p_b
            rec["B"] = compare(d, market, full_mu, full_p, base_mu, base_p, line)
            rec["B_info"] = info
            # B vs A_full and B vs A on the same games (candidate vs candidate, > 0 = B more accurate)
            fitA = fit_arm(c, spec, joined, "train")
            muA, pA = cand_predict(c, spec, fitA, d)
            rec["B_vs_A"] = compare(d, market, full_mu, full_p, np.where(mask, muA, np.nan),
                                    np.where(mask, pA, np.nan), line)  # fmt: skip
            res["candidates"][spec["id"]] = rec
    # ---------------------------------------------------------------- family
    rows = []
    for name, cid, metric in FAMILY:
        if cid == "a:spread:J1":
            rows.append({"name": name, "n": 0, "p": 1.0, "point": None, "ci95": [None, None], "n_dates": 0})
            continue
        r = res["candidates"][cid]["A"]
        s = r["d_mae" if metric == "mae" else "d_brier"]
        rows.append({"name": name, "n": s["n"], "p": s["p_two_sided"], "point": s["point"], "ci95": s["ci95"],
                     "n_dates": s["n_dates"]})  # fmt: skip
    adj = ev.holm([r["p"] for r in rows], m=K)
    sds = holdout_sds()
    for r, h in zip(rows, adj, strict=True):
        sd, bar = sds[r["name"]]
        r["holm_p"] = h
        r["mde"] = mde_two(sd, r["n"]) if r["n"] else None
        r["bar"] = bar
        if r["n"] == 0 or r["n_dates"] < N_MIN_DATES:
            r["verdict"] = "INSUFFICIENT-N"
        elif h < 0.05:
            r["verdict"] = "IMPROVES-ACCURACY" if r["point"] > 0 else "WORSE"
        else:
            r["verdict"] = "NO-DIFFERENCE"
    res["family"] = rows
    # ---------------------------------------------------------------- ESPN cohort, (b) cell (descriptive)
    for market in ("spread", "total"):
        lcol = "line_spread_home" if market == "spread" else "line_total"
        d = esp[esp[lcol].notna() & esp["rated"].to_numpy(bool)].reset_index(drop=True)
        d = d.assign(line_home=d[lcol], market_type=market)
        act = d["actual_margin" if market == "spread" else "actual_total"].to_numpy(float)
        line = d[lcol].to_numpy(float)
        spec0 = next(s for s in b_specs() if s["id"].split(":")[1] == market)
        c0 = fp.cand_obj(spec0, rule)
        y0 = fp.hist_rows(joined, c0, "train")[ev.y_col("b", market)].to_numpy(float)
        kb, sb = float(y0.mean()), float(y0.std())
        from scipy import stats

        base_mu = line + kb
        base_p = 1.0 - stats.norm.cdf(-kb / sb) * np.ones(len(d))
        blk = {"games": len(d), "line_only": summarize_losses(per_row(base_mu, base_p, act, line)),
               "line_only_intercept": kb, "candidates": {}}  # fmt: skip
        for spec in b_specs():
            if spec["id"].split(":")[1] != market:
                continue
            c = fp.cand_obj(spec, rule)
            rec = {}
            for arm, window in (("A", "train"), ("A_full", None)):
                fit = fit_arm(c, spec, joined, window)
                mu_c, p_c = cand_predict(c, spec, fit, d)
                rec[arm] = compare(d, market, mu_c, p_c, base_mu, base_p, line)
            mu_b, p_b, info = arm_b(c, spec, joined, d, act)
            rec["B"] = compare(d, market, mu_b, p_b, base_mu, base_p, line)
            rec["B_info"] = info
            blk["candidates"][spec["id"]] = rec
        res["espn_b"][market] = blk
    fw.write_json(RESULT_PATH, res)
    print(json.dumps([{k: r[k] for k in ("name", "n", "point", "ci95", "holm_p", "mde", "verdict")} for r in rows],
                     indent=1, default=str))  # fmt: skip
    return 0


STAGES: dict[str, Callable[[argparse.Namespace], int]] = {
    "extract": cmd_extract,
    "features": cmd_features,
    "coverage": cmd_coverage,
    "pin": cmd_pin,
    "verify-pin": cmd_verify_pin,
    "read": cmd_read,
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=list(STAGES))
    p.add_argument("--ledgers-db", default=str(fw.DEFAULT_LEDGER))
    p.add_argument("--allow-2027-history", action="store_true")
    p.add_argument("--allow-2027-outcomes", action="store_true")
    a = p.parse_args(argv)
    return STAGES[a.stage](a)


if __name__ == "__main__":
    raise SystemExit(main())
