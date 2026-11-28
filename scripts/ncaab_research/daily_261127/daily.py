"""NCAAB daily-profit and accuracy rerun (quick 261127-daily-ncaab; brief BRIEF-DAILY-PROFIT.md).

Operator goal (2026-11-27): accuracy against actual results and PnL measured DAILY, on 1U flat and on the live
edge-scaled sizing chain. Research only: the ledger and runtime root are opened read-only; nothing served,
promoted, configured or bought is changed.

Split (one calendar cut, fixed outcome-free from the forward_rows game-day counts):
    development days  = Eastern game days <= 2026-11-20 (7 days with real two-sided asks, all totals-only)
    TEST days         = 2026-11-22 .. 2026-11-26 (5 days with spread, total and moneyline asks)
Spread and moneyline have no 2026-27 development day, so their pinned rules come from the prior-season PROXY
price (ESPN close, 51c each side + fee for spread/total; spread-implied fair + 1c for moneyline). The 2026-27 test
window is NOT blind (earlier phases read it), so every test number is PROVISIONAL; only scoreboard days
>= 2026-11-27 are clean.

Stages (repo root, OPENBLAS_NUM_THREADS=1):
    prior      prior-season proxy-price daily PnL of the rule grid (validation selects; holdout PROVISIONAL)
    inputs     outcome-free 2026-27 frame: first-sighting keys, decision quotes, units, every source probability
    dev        development-day outcomes ONLY (finals indexed through 2026-11-20): grid + features + accuracy
    pin        addendum JSON + sha256 stamp (canonical content hash)          verify-pin
    read       --allow-test-outcomes   ONE logged read: test days, full window, walk-forward, features, accuracy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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
RES = HERE.parent
for _p in (
    HERE,
    RES / "forward_261127",
    RES / "feature_lab_261127",
    RES / "challenger_261127",
    RES / "inv_calibration_261127",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core
import forward as fw
import forward_pnl as fp

ev, lc = fw.ev, fw.lc
REPO = fw.REPO
OUT = REPO / "outputs" / "ncaab" / "daily_261127"
DATA = REPO / "data" / "research" / "ncaab_market" / "daily_261127"
INPUTS = DATA / "inputs_2027.parquet"
INPUTS_MANIFEST = OUT / "inputs_manifest.json"
COVERAGE = OUT / "coverage.json"
PRIOR = OUT / "prior_proxy.json"
DEV = OUT / "dev_selection.json"
READ_LOG = OUT / "read_log.jsonl"
RESULT = OUT / "read_result.json"
ADD_PATH = HERE / "addendum_daily_261127.json"
ADD_STAMP = HERE / "addendum_daily_261127.sha256"
ADD_REL = "scripts/ncaab_research/daily_261127/addendum_daily_261127.json"
ADD_STAMP_REL = "scripts/ncaab_research/daily_261127/addendum_daily_261127.sha256"
CHAL_OUT = REPO / "outputs" / "ncaab" / "challenger_261127"
CAL_OUT = REPO / "outputs" / "ncaab" / "inv_calibration_261127"

DEV_LAST = "2026-11-20"
TEST_FIRST = "2026-11-22"
LAST_DAY = fw.LAST_GAME_DAY  # 2026-11-26
MARKETS = ("spread", "total", "moneyline")
MODEL_OF = {"spread": "ncaab-spread-v7", "total": "ncaab-total-v6", "moneyline": "ncaab-moneyline-v7m"}
PROXY_ASK = 0.51  # fair 50% + 1c, both sides (spread/total prior seasons)
ML_PROXY_PAD = 0.01  # moneyline: spread-implied fair + 1c
N_MIN_DATES = 10
MIN_BETS = {"prior": 100, "dev": 15}
BOOT = {"resamples": 4000, "seed": 17}

# ---- the rule grid (mechanical cross-product of pinned axes; K_rule stated in the pin) ----
SOURCES = {
    "spread": ("served", "a1", "c4", "v10", "bc"),
    "total": ("served", "a1", "c4", "v10", "bc"),
    "moneyline": ("served", "m6"),
}
T_GRID = (0.0, 0.02, 0.04)  # p_side - ask - fee >= t
CAP_GRID = (None, 0.12)  # p_side - ask < cap (the buyer's phantom-edge ceiling)
PRICE_GRID = {"spread": ("all",), "total": ("all",), "moneyline": ("all", "35_65")}
PRICE_BAND = (0.35, 0.65)


def rule_grid() -> list[dict[str, Any]]:
    out = []
    for m in MARKETS:
        for s in SOURCES[m]:
            for t in T_GRID:
                for cap in CAP_GRID:
                    for pr in PRICE_GRID[m]:
                        rid = f"{m}|{s}|t{t:g}|cap{'none' if cap is None else f'{cap:g}'}|{pr}"
                        out.append({"id": rid, "market": m, "source": s, "t": t, "cap": cap, "price": pr})
    return out


# ============================================================================================ hashing / io
def canonical_sha(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def frame_sha(df: pd.DataFrame) -> str:
    """Content hash of a frame (sorted columns, records as JSON): immune to parquet / CRLF byte drift."""
    d = df[sorted(df.columns)].sort_values("pick_id").reset_index(drop=True)
    recs = json.loads(d.to_json(orient="records", double_precision=10, date_format="iso"))
    return canonical_sha(recs)


def json_sha(path: Path) -> str:
    return canonical_sha(json.loads(path.read_text(encoding="utf-8")))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=1, sort_keys=True, default=_jsonable) + "\n", encoding="utf-8", newline="\n"
    )


def _jsonable(o: Any) -> Any:
    if isinstance(o, np.integer | np.floating):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


# ============================================================================================ rule application
def rule_sides(d: pd.DataFrame, rule: dict[str, Any], coef: float = core.FEE) -> dict[str, np.ndarray]:
    """Outcome-free: side (+1 home/over, -1 away/under, 0 none), p of the chosen side, its ask and raw edge.

    Spread/total: the side with the larger p_side - (ask + fee) (both asks needed). Moneyline: the served side
    only (the ledger logs one side per event; the other side's ask is not recorded)."""
    p_home = d[f"p_{rule['source']}"].to_numpy(float)
    if rule["market"] == "moneyline":
        home = d["selection"].str.lower().eq("home").to_numpy()
        ask = d["ask"].astype(float).to_numpy()
        p_side = np.where(home, p_home, 1 - p_home)
        base_side = np.where(home, 1.0, -1.0)
        ok = np.isfinite(p_side) & np.isfinite(ask)
    else:
        ah, aa = d["ask_home_over"].to_numpy(float), d["ask_away_under"].to_numpy(float)
        eh = p_home - (ah + core.fee(ah, coef))
        ea = (1 - p_home) - (aa + core.fee(aa, coef))
        eh, ea = np.where(np.isnan(eh), -np.inf, eh), np.where(np.isnan(ea), -np.inf, ea)
        base_side = np.where(eh >= ea, 1.0, -1.0)
        ask = np.where(base_side > 0, ah, aa)
        p_side = np.where(base_side > 0, p_home, 1 - p_home)
        ok = np.isfinite(p_side) & np.isfinite(ask)
    with np.errstate(invalid="ignore"):
        after = p_side - ask - core.fee(ask, coef)
        raw = p_side - ask
    take = ok & (np.nan_to_num(after, nan=-1) >= rule["t"])
    if rule["cap"] is not None:
        take &= np.nan_to_num(raw, nan=1) < rule["cap"]
    if rule["price"] == "35_65":
        take &= (ask >= PRICE_BAND[0]) & (ask <= PRICE_BAND[1])
    side = np.where(take, base_side, 0.0)
    return {"side": side, "p_side": p_side, "ask": ask, "edge": raw}


def won_of(d: pd.DataFrame, side: np.ndarray) -> np.ndarray:
    """1 / 0 / NaN (push, no bet, no outcome). Moneyline: home win = actual margin > 0."""
    market = d["market_type"].iloc[0] if len(d) else "spread"
    if market == "moneyline":
        act, line = d["actual_margin"].to_numpy(float), np.zeros(len(d))
    elif market == "spread":
        act, line = d["actual_margin"].to_numpy(float), d["line_home"].to_numpy(float)
    else:
        act, line = d["actual_total"].to_numpy(float), d["line_home"].to_numpy(float)
    return fp.side_won(side, act, line)


def bet_table(d: pd.DataFrame, rs: dict[str, np.ndarray], coef: float = core.FEE) -> pd.DataFrame:
    """One row per placed bet: day, game, times, ask, p, edge, ledger units, outcome, flat PnL per unit."""
    side = rs["side"]
    won = won_of(d, side)
    m = side != 0
    t = pd.DataFrame(
        {
            "pick_id": d["pick_id"].to_numpy()[m],
            "market": d["market_type"].to_numpy()[m],
            "day": d["game_day"].to_numpy()[m],
            "game": d["espn_event_id"].astype(str).to_numpy()[m],
            "decision_ts": d["decision_ts"].to_numpy(float)[m],
            "tip_ts": d["tip_ts"].to_numpy(float)[m],
            "side": side[m],
            "ask": rs["ask"][m],
            "p_side": rs["p_side"][m],
            "edge": rs["edge"][m],
            "unc": d["model_uncertainty"].to_numpy(float)[m],
            "won": won[m],
            "spread_width": (d["ask_home_over"].to_numpy(float) + d["ask_away_under"].to_numpy(float))[m]
            if "ask_home_over" in d
            else np.full(int(m.sum()), np.nan),
        }
    )
    t["pnl_unit"] = core.pnl_per_unit(t["won"].to_numpy(), t["ask"].to_numpy(), coef)
    t["units_rule"] = [
        core.ledger_units(p, e, a, u)
        for p, e, a, u in zip(t["p_side"], t["edge"], t["ask"], t["unc"], strict=True)
    ]
    return t


def size(t: pd.DataFrame, sizing: str, units_col: str = "units_rule", loss_stop: bool = True) -> np.ndarray:
    if not len(t):
        return np.zeros(0)
    if sizing == "flat":
        return np.ones(len(t))
    return core.buyer_stakes(
        t[units_col].to_numpy(float),
        t["edge"].to_numpy(float),
        t["game"].tolist(),
        t["day"].tolist(),
        t["decision_ts"].to_numpy(float),
        t["tip_ts"].to_numpy(float),
        t["pnl_unit"].to_numpy(float),
        loss_stop=loss_stop,
    )


def summarise(t: pd.DataFrame, stake: np.ndarray, days: list[str]) -> dict[str, Any]:
    graded = ~np.isnan(t["won"].to_numpy(float)) if len(t) else np.zeros(0, bool)
    pnl = stake * t["pnl_unit"].to_numpy(float) if len(t) else np.zeros(0)
    st = np.where(graded, stake, 0.0) if len(t) else np.zeros(0)
    series = core.daily_series(t["day"].tolist() if len(t) else [], st, pnl, days)
    s = core.day_stats(series, BOOT["resamples"], BOOT["seed"])
    w = t["won"].to_numpy(float) if len(t) else np.zeros(0)
    s.update(
        wins=int((w == 1).sum()),
        losses=int((w == 0).sum()),
        hit_pct=100 * float((w == 1).sum() / max(1, ((w == 0) | (w == 1)).sum())),
    )
    s["series"] = series
    return s


# ============================================================================================ prior seasons
def _p_line(mu: np.ndarray, scale: np.ndarray, line: np.ndarray, dist: np.ndarray) -> np.ndarray:
    return ev.p_above_line(mu, scale, line, dist)


def prior_frames() -> dict[str, pd.DataFrame]:
    """Prior seasons (<= 2025-26) in the 2026-27 frame layout with every source probability, at the proxy ask.

    Fits used here are TRAIN-window fits (phase-1 train < 2023-12-18): A1 k0 and bc ridge from the challenger
    artifacts (train fits), V10 beta from the forward frozen fits (train), C4 / M6 refit on train with the calib
    code (the frozen calibrators are all <= 2025-26 fits, which would be in-sample on validation)."""
    import calib
    import challenger as ch

    rule, joined = fw.phase1_joined()
    fits = json.loads(fw.FITS_PATH.read_text(encoding="utf-8"))
    arts = {
        "total": json.loads(ch.ART_TOTAL.read_text(encoding="utf-8")),
        "spread": json.loads(ch.ART_SPREAD.read_text(encoding="utf-8")),
    }
    out = {}
    for market in ("spread", "total"):
        c = next(x for x in ev.build_candidates(rule) if x.cid == f"a:{market}:V10")
        rows = joined.loc[ev.eligible(joined, c)].reset_index(drop=True)
        if market == "spread":
            mu, sc, di, L = (
                rows["served_mu_margin"],
                rows["served_scale_margin"],
                rows["served_dist"],
                rows["line_spread_home"],
            )
            act = rows["served_mu_margin"] + rows["y_a_spread"]
        else:
            mu, sc, di, L = (
                rows["served_mu_total"],
                rows["served_scale_total"],
                rows["served_dist_total"],
                rows["line_total"],
            )
            act = rows["served_mu_total"] + rows["y_a_total"]
        mu, sc, L = mu.to_numpy(float), sc.to_numpy(float), L.to_numpy(float)
        di = di.to_numpy()
        d = pd.DataFrame(
            {
                "pick_id": rows["event_id"].astype(str).to_numpy(),
                "market_type": market,
                "game_day": rows["game_date"].astype(str).to_numpy(),
                "window": rows["window"].to_numpy(),
                "espn_event_id": rows["event_id"].astype(str),
                "line_home": L,
                "mu": mu,
            }
        )
        d["actual_margin" if market == "spread" else "actual_total"] = act.to_numpy(float)
        d["p_served"] = _p_line(mu, sc, L, di)
        k0 = float(arts[market]["k0_shift_points"])
        d["p_a1"] = _p_line(mu + k0, sc, L, di)
        d["mu_a1"] = mu + k0
        corr = ch.correction(arts[market], rows, rule)
        d["p_bc"] = _p_line(mu + corr, sc, L, di)
        d["mu_bc"] = mu + corr
        b = fits["members"][f"a:{market}:V10"]["beta"]
        d["p_v10"] = fw.Beta(b["a"], b["b"], b["c"])(d["p_served"].to_numpy(float))
        H = calib.history_frame(joined, market)
        spec = {s.sid: s for s in calib.spec_list(market)}["C4_shrink"]
        f = calib.fit_spec(spec, H[H["window"] == "train"])
        d["p_c4"] = 0.5 + f["lam"] * (d["p_served"].to_numpy(float) - 0.5)
        d["ask_home_over"] = PROXY_ASK
        d["ask_away_under"] = PROXY_ASK
        out[market] = d
    # moneyline: the calib history layout; served p = served margin model at line 0; proxy ask = fair + 1c
    H = calib.history_frame(joined, "moneyline")
    tr = H[H["window"] == "train"]
    fair_fit = calib.ml_fair_fit(tr)
    fair = calib.ml_fair(fair_fit, H)
    spec = {s.sid: s for s in calib.spec_list("moneyline")}["M6_line_hetero"]
    f6 = calib.fit_spec(spec, tr)
    p6, _ = calib.predict_spec(spec, f6, H)
    ps = H["p_served"].to_numpy(float)
    # the ledger logs the side the served model prefers against the price: emulate with the side of max p - ask
    ah, aa = fair + ML_PROXY_PAD, (1 - fair) + ML_PROXY_PAD
    home = (ps - ah) >= ((1 - ps) - aa)
    d = pd.DataFrame(
        {
            "pick_id": H["event_id"].astype(str).to_numpy(),
            "market_type": "moneyline",
            "game_day": H["date"].astype(str).to_numpy(),
            "window": H["window"].to_numpy(),
            "espn_event_id": H["event_id"].astype(str).to_numpy(),
            "selection": np.where(home, "home", "away"),
            "ask": np.where(home, ah, aa),
            "p_served": ps,
            "p_m6": p6,
            "actual_margin": H["actual"].to_numpy(float),
            "line_home": 0.0,
        }
    )
    out["moneyline"] = d
    for d in out.values():
        d["decision_ts"] = 0.0
        d["tip_ts"] = 0.0
        d["model_uncertainty"] = 0.04
    return out


def evaluate_grid(
    frames: dict[str, pd.DataFrame],
    days_of: dict[str, list[str]],
    grid: list[dict],
    sizings: tuple[str, ...] = ("flat", "edge"),
) -> dict[str, Any]:
    res = {}
    for r in grid:
        d = frames[r["market"]]
        if not len(d):
            res[r["id"]] = {"flat": {"bets": 0}, "edge": {"bets": 0}}
            continue
        t = bet_table(d, rule_sides(d, r))
        res[r["id"]] = {s: _drop_series(summarise(t, size(t, s), days_of[r["market"]])) for s in sizings}
    return res


def _drop_series(s: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in s.items() if k != "series"}


def choose(res: dict[str, Any], grid: list[dict], market: str, min_bets: int) -> str | None:
    """Pinned selection with abstention: the best rule (``choose_forced``) only if its mean daily flat PnL on
    the selection window is > 0; otherwise None = do not bet this market."""
    rid = choose_forced(res, grid, market, min_bets)
    if rid is None:
        return None
    s = res[rid]["flat"]
    return rid if s["units_net"] / max(1, s["days"]) > 0 else None


def choose_forced(res: dict[str, Any], grid: list[dict], market: str, min_bets: int) -> str | None:
    """Max mean daily flat PnL over the window's days (zero-bet days count 0), >= min_bets; ties -> higher %
    positive bet-days, then grid order."""
    best, key = None, None
    for i, r in enumerate(grid):
        if r["market"] != market:
            continue
        s = res[r["id"]]["flat"]
        if s.get("bets", 0) < min_bets:
            continue
        k = (s["units_net"] / max(1, s["days"]), s.get("pct_positive_bet_days") or 0.0, -i)
        if key is None or k > key:
            best, key = r["id"], k
    return best


def cmd_prior(_a: argparse.Namespace) -> int:
    frames = prior_frames()
    grid = rule_grid()
    out: dict[str, Any] = {
        "proxy": {"spread_total_ask": PROXY_ASK, "moneyline": "spread-implied fair + 1c"},
        "outcome_seasons": "<= 2025-26 only",
        "windows": {},
    }
    for w in ("validation", "holdout"):
        fw_ = {m: d[d["window"] == w].reset_index(drop=True) for m, d in frames.items()}
        days = {m: sorted(set(d["game_day"])) for m, d in fw_.items()}
        res = evaluate_grid(fw_, days, grid)
        out["windows"][w] = {"days": {m: len(v) for m, v in days.items()}, "rules": res}
    out["selection_validation"] = {
        m: choose(out["windows"]["validation"]["rules"], grid, m, MIN_BETS["prior"]) for m in MARKETS
    }
    out["forced_best_validation"] = {
        m: choose_forced(out["windows"]["validation"]["rules"], grid, m, MIN_BETS["prior"]) for m in MARKETS
    }
    out["K_rule"] = len(grid)
    write_json(PRIOR, out)
    for m in MARKETS:
        for lab, rid in (
            ("pick", out["selection_validation"][m]),
            ("forced", out["forced_best_validation"][m]),
        ):
            if rid is None:
                print(m, lab, "ABSTAIN")
                continue
            w = {
                w: {
                    k: out["windows"][w]["rules"][rid]["flat"].get(k)
                    for k in ("bets", "units_net", "mean_daily")
                }
                for w in out["windows"]
            }
            print(m, lab, rid, w)
    return 0


# ============================================================================================ 2026-27 inputs
def _ledger_extras(db: Path, picks: list[str]) -> pd.DataFrame:
    conn = fw._connect_ro(db)
    try:
        q = (
            "SELECT pick_id, units, json_extract(decision_payload_json, '$.model_uncertainty') FROM ledger_records "
            f"WHERE ledger_tier = 'flat' AND pick_id IN ({', '.join('?' for _ in picks)})"
        )
        rows = conn.execute(q, picks).fetchall()
    finally:
        conn.close()
    e = pd.DataFrame(rows, columns=["pick_id", "units_stored", "model_uncertainty"])
    e["units_stored"] = e["units_stored"].astype(float)
    e["model_uncertainty"] = pd.to_numeric(e["model_uncertainty"], errors="coerce")
    return e.drop_duplicates("pick_id")


def feature_candidates() -> list[dict[str, Any]]:
    """K_feat members: every buildable phase-1 (a)-cell ridge (spread/total), excluding V10 (a rule source)."""
    return [
        s for s in fp.candidate_specs() if s["buildable"] and s["id"].startswith("a:") and s["kind"] != "v10"
    ]


def build_inputs(ledger_db: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    import challenger as ch

    rows = pd.DataFrame(fw.read_jsonl(fw.ROWS_PATH))
    rows = rows[rows["no_call"].isna()].reset_index(drop=True)
    pts = fp.load_frame()  # spread/total decision points + features + both-side quotes (sha-checked)
    pts["role"] = "point"
    ml = rows[rows["market_type"] == "moneyline"].copy()
    ml["role"] = "point"  # one moneyline key per event already
    keys = rows[rows["market_type"] != "moneyline"].copy()
    keys["role"] = "key"
    keys = keys.merge(pd.DataFrame(fw.read_jsonl(fp.QUOTES_PATH)), on="pick_id", how="left")
    # source probabilities on the decision points (outcome-free; frozen <= 2025-26 fits only)
    rule, joined = fw.phase1_joined()
    fits = json.loads(fw.FITS_PATH.read_text(encoding="utf-8"))
    arts = {
        "total": json.loads(ch.ART_TOTAL.read_text(encoding="utf-8")),
        "spread": json.loads(ch.ART_SPREAD.read_text(encoding="utf-8")),
    }
    cal = pd.DataFrame(fw.read_jsonl(CAL_OUT / "cohort_2027.jsonl"))
    cal = cal[cal["role"] == "key"][["pick_id", "p_cal_home"]]
    p_home = pts["p_home_or_over_served"].to_numpy(float)
    pts["p_served"] = p_home
    feat_meta = {}
    for market in ("spread", "total"):
        m = (pts["market_type"] == market).to_numpy()
        sub = pts.loc[m].reset_index(drop=True)
        k0 = float(arts[market]["k0_shift_points"])
        pts.loc[m, "p_a1"] = fp.p_home_at(sub, np.full(len(sub), k0))
        pts.loc[m, "mu_a1"] = sub["mu"].to_numpy(float) + k0
        corr = ch.correction(arts[market], sub, rule)
        rated = sub["rated"].fillna(False).to_numpy(bool)
        pts.loc[m, "p_bc"] = np.where(rated, fp.p_home_at(sub, corr), np.nan)
        pts.loc[m, "mu_bc"] = np.where(rated, sub["mu"].to_numpy(float) + corr, np.nan)
        b = fits["members"][f"a:{market}:V10"]["beta"]
        pts.loc[m, "p_v10"] = fw.Beta(b["a"], b["b"], b["c"])(sub["p_home_or_over_served"].to_numpy(float))
    res = fp.arm_a_sides(
        pts[pts["market_type"].isin(["spread", "total"])].reset_index(drop=True), joined, rule
    )
    for spec in feature_candidates():
        r = res.get(spec["id"])
        if r is None:
            continue
        c, sub, x, comp = r["c"], r["sub"], r["x"], r["complete"]
        adj = r["fits"]["A"].predict(x)
        col = "f_" + spec["id"].replace(":", "_")
        mp = dict(zip(sub["pick_id"], np.where(comp, fp.p_home_at(sub, adj), np.nan), strict=True))
        mm = dict(zip(sub["pick_id"], np.where(comp, sub["mu"].to_numpy(float) + adj, np.nan), strict=True))
        pts[f"p_{col}"] = pts["pick_id"].map(mp)
        pts[f"mu_{col}"] = pts["pick_id"].map(mm)
        feat_meta[spec["id"]] = {
            "market": c.market,
            "grid": spec["grid"],
            "alpha": spec["alpha"],
            "complete_rows": int(comp.sum()),
        }
    pts = pts.merge(cal, on="pick_id", how="left")
    pts["p_c4"] = pts["p_cal_home"]
    ml = ml.merge(cal, on="pick_id", how="left")
    ml["p_served"] = np.where(ml["selection"].str.lower() == "home", ml["p_serving"], 1 - ml["p_serving"])
    ml["p_m6"] = ml["p_cal_home"]
    keep = [
        "pick_id",
        "role",
        "model_id",
        "market_type",
        "selection",
        "game_day",
        "decision_day",
        "espn_event_id",
        "event_id",
        "created_at_utc",
        "event_start_utc",
        "line_home",
        "mu",
        "scale",
        "dist",
        "ask",
        "edge",
        "home_team",
        "away_team",
        "ask_home_over",
        "ask_away_under",
        "p_served",
    ]
    pcols = sorted(
        {c for c in pts.columns if c.startswith(("p_", "mu_")) and c not in keep}
        - {"p_home_or_over_served", "p_serving", "p_cal_home"}
    )
    frame = pd.concat(
        [
            pts[[c for c in keep + pcols if c in pts.columns]],
            ml[[c for c in keep + ["p_m6"] if c in ml.columns]],
            keys[[c for c in keep if c in keys.columns]].assign(p_served=keys["p_home_or_over_served"]),
        ],
        ignore_index=True,
    )
    lc.assert_outcome_free([c for c in frame.columns if c not in ("pick_id",)])
    ex = _ledger_extras(ledger_db, sorted(set(frame["pick_id"])))
    frame = frame.merge(ex, on="pick_id", how="left")
    frame["espn_event_id"] = frame["espn_event_id"].astype(str)
    frame["edge"] = frame["edge"].astype(float)
    frame["ask"] = frame["ask"].astype(float)
    meta = {
        "feature_candidates": feat_meta,
        "rows_by_role_market": frame.groupby(["role", "market_type"]).size().rename(lambda x: x).to_dict(),
    }
    meta["rows_by_role_market"] = {f"{k[0]}:{k[1]}": int(v) for k, v in meta["rows_by_role_market"].items()}
    return frame, meta


def load_inputs(check: bool = True) -> pd.DataFrame:
    df = pd.read_parquet(INPUTS)
    if check:
        man = json.loads(INPUTS_MANIFEST.read_text(encoding="utf-8"))
        if frame_sha(df) != man["inputs_content_sha256"]:
            fw.refuse("inputs parquet content differs from its manifest")
    df["decision_ts"] = df["created_at_utc"].map(lambda s: fw.parse_utc(s).timestamp())
    df["tip_ts"] = df["event_start_utc"].map(lambda s: fw.parse_utc(s).timestamp())
    return df


def cmd_inputs(a: argparse.Namespace) -> int:
    frame, meta = build_inputs(Path(a.ledgers_db))
    DATA.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(INPUTS, index=False)
    man = {
        "inputs_content_sha256": frame_sha(frame),
        "rows": len(frame),
        **meta,
        "sources": {
            "forward_rows_sha256": fw.sha_file(fw.ROWS_PATH),
            "pnl_features_sha256": fw.sha_file(fp.FEAT_PATH),
            "decision_quotes_sha256": fw.sha_file(fp.QUOTES_PATH),
            "calib_cohort_sha256": fw.sha_file(CAL_OUT / "cohort_2027.jsonl"),
            "frozen_fits_sha256": fw.sha_file(fw.FITS_PATH),
            "total_bc_artifact_sha256": json.loads(
                (CHAL_OUT / "total_v6_bc_candidate.json").read_text(encoding="utf-8")
            )["artifact_sha256"],
            "spread_bc_artifact_sha256": json.loads(
                (CHAL_OUT / "spread_v7_bc_exploratory.json").read_text(encoding="utf-8")
            )["artifact_sha256"],
        },
        "outcome_free": True,
    }
    write_json(INPUTS_MANIFEST, man)
    df = load_inputs()
    pts = df[df["role"] == "point"]
    cov: dict[str, Any] = {
        "outcome_free": True,
        "split": {"dev_last": DEV_LAST, "test_first": TEST_FIRST, "last_day": LAST_DAY},
    }
    for m in MARKETS:
        x = pts[pts["market_type"] == m]
        cov[m] = {
            "points_by_day": x.groupby("game_day").size().to_dict(),
            "dev_points": int((x["game_day"] <= DEV_LAST).sum()),
            "test_points": int((x["game_day"] >= TEST_FIRST).sum()),
            "dev_days": int(x.loc[x["game_day"] <= DEV_LAST, "game_day"].nunique()),
            "test_days": int(x.loc[x["game_day"] >= TEST_FIRST, "game_day"].nunique()),
            "both_asks": int((x["ask_home_over"].notna() & x["ask_away_under"].notna()).sum())
            if m != "moneyline"
            else None,
            "keys_served_as_served": int(
                ((df["role"] == ("key" if m != "moneyline" else "point")) & (df["market_type"] == m)).sum()
            ),
        }
    # outcome-free MDE: mean daily PnL detectable at the test-day count, at a daily SD of sqrt(bets/day) units
    for m in MARKETS:
        bpd = cov[m]["test_points"] / max(1, cov[m]["test_days"])
        sd = math.sqrt(max(1.0, bpd))
        cov[m]["test_bets_per_day_max"] = bpd
        cov[m]["mde_mean_daily_units_at_test_days"] = (
            2.8 * sd / math.sqrt(cov[m]["test_days"]) if cov[m]["test_days"] else None
        )
    write_json(COVERAGE, cov)
    print(json.dumps({k: v for k, v in man.items() if k != "feature_candidates"}, indent=1, default=str))
    print(json.dumps(cov, indent=1, default=str))
    return 0


# ============================================================================================ outcomes
def join_days(df: pd.DataFrame, last_day: str, opt_in: bool, first_day: str | None = None) -> pd.DataFrame:
    """Outcomes for rows with game_day <= last_day ONLY: later rows are dropped BEFORE the finals index is read,
    and the finals index itself stops at last_day (box directories are Eastern game days)."""
    keep = df["game_day"] <= last_day
    if first_day is not None:
        keep &= df["game_day"] >= first_day
    sub = df.loc[keep].reset_index(drop=True)
    finals = fw.index_final_scores(last_day)
    joined, _stats = fw.join_outcomes(sub, finals, opt_in)
    return joined


def _win(d: pd.DataFrame, col: str, f: Callable[[str], bool]) -> pd.DataFrame:
    """Rows whose ``col`` passes ``f`` (boolean positional mask: safe on empty frames)."""
    if not len(d):
        return d
    return d.loc[np.array([bool(f(x)) for x in d[col]], dtype=bool)]


def frames_of(d: pd.DataFrame, role: str = "point") -> dict[str, pd.DataFrame]:
    return {m: d[(d["role"] == role) & (d["market_type"] == m)].reset_index(drop=True) for m in MARKETS}


# ============================================================================================ accuracy
def accuracy(d: pd.DataFrame, market: str, sources: list[str]) -> dict[str, Any]:
    """Served vs each source on the decision points: MAE of the mean (where the source moves it), Brier of the
    home/over (moneyline: home win) probability, hit rate; paired served - candidate with day-bootstrap CI."""
    if market == "moneyline":
        act = d["actual_margin"].to_numpy(float)
        o = np.where(np.isnan(act), np.nan, np.where(act > 0, 1.0, np.where(act < 0, 0.0, np.nan)))
    else:
        act = d["actual_margin" if market == "spread" else "actual_total"].to_numpy(float)
        o = fw.outcome_vec(d, market, act)
    days = d["game_day"].to_numpy()
    out: dict[str, Any] = {"n": int((~np.isnan(o)).sum()), "n_days": len(set(days[~np.isnan(o)]))}
    ps = d["p_served"].to_numpy(float)
    mu_s = d["mu"].to_numpy(float) if market != "moneyline" else None
    for s in sources:
        p = d[f"p_{s}"].to_numpy(float)
        ok = ~np.isnan(o) & ~np.isnan(p) & ~np.isnan(ps)
        rec: dict[str, Any] = {"n": int(ok.sum())}
        if ok.any():
            bs, bc = (ps - o) ** 2, (p - o) ** 2
            rec["brier"] = float(bc[ok].mean())
            rec["brier_served"] = float(bs[ok].mean())
            rec["d_brier"] = _boot_day(days[ok], (bs - bc)[ok])
            rec["hit_pct"] = 100 * float(((p[ok] > 0.5) == (o[ok] == 1)).mean())
            rec["hit_pct_served"] = 100 * float(((ps[ok] > 0.5) == (o[ok] == 1)).mean())
        mcol = f"mu_{s}" if s != "served" else "mu"
        if mu_s is not None and mcol in d:
            mu = d[mcol].to_numpy(float)
            okm = ~np.isnan(act) & ~np.isnan(mu) & ~np.isnan(mu_s)
            if okm.any():
                rec["mae"] = float(np.abs(act - mu)[okm].mean())
                rec["mae_served"] = float(np.abs(act - mu_s)[okm].mean())
                rec["bias_actual_minus_pred"] = float((act - mu)[okm].mean())
                rec["d_mae"] = _boot_day(days[okm], (np.abs(act - mu_s) - np.abs(act - mu))[okm])
        out[s] = rec
    return out


def _boot_day(days: np.ndarray, x: np.ndarray) -> dict[str, Any]:
    """Mean of x with a day-clustered bootstrap CI and two-sided p (sum per day / n per day resampled)."""
    if not len(x):
        return {"n": 0}
    u = sorted(set(days.tolist()))
    idx = {d: i for i, d in enumerate(u)}
    di = np.array([idx[d] for d in days])
    s = np.bincount(di, weights=x, minlength=len(u))
    c = np.bincount(di, minlength=len(u)).astype(float)
    rng = np.random.default_rng(BOOT["seed"])
    w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=BOOT["resamples"]).astype(float)
    bm = (w @ s) / np.maximum(w @ c, 1e-12)
    point = float(x.mean())
    p2 = float(min(1.0, 2 * min((bm <= 0).mean(), (bm >= 0).mean())))
    return {
        "point": point,
        "ci95": [float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))],
        "p_two_sided": max(p2, 1 / BOOT["resamples"]),
        "n": len(x),
        "n_days": len(u),
    }


def sources_for(market: str, d: pd.DataFrame) -> list[str]:
    base = list(SOURCES[market])
    return base + sorted(c[2:] for c in d.columns if c.startswith("p_f_a_" + market))


# ============================================================================================ dev stage
def feature_rule(market: str, source: str) -> dict[str, Any]:
    return {
        "id": f"feat|{market}|{source}",
        "market": market,
        "source": source,
        "t": 0.0,
        "cap": None,
        "price": "all",
    }


def feature_pnl(d: pd.DataFrame, market: str, source: str, days: list[str]) -> dict[str, Any]:
    """Fixed rule (p - ask - fee >= 0, one bet per game-market) for a feature source, paired against the same
    rule on the served probability (adjustment 0): per-day PnL difference, flat."""
    out = {}
    for name, src in (("feature", source), ("control", "served")):
        t = bet_table(d, rule_sides(d, feature_rule(market, src)))
        s = summarise(t, size(t, "flat"), days)
        out[name] = _drop_series(s)
        out[f"_{name}_series"] = s["series"]
    diff = np.array(
        [a["pnl"] - b["pnl"] for a, b in zip(out["_feature_series"], out["_control_series"], strict=True)]
    )
    out["diff_daily"] = {
        "mean": float(diff.mean()) if len(diff) else None,
        "units": float(diff.sum()),
        "p_two_sided": _p2(diff),
    }
    del out["_feature_series"], out["_control_series"]
    return out


def _p2(x: np.ndarray) -> float | None:
    if len(x) < 2:
        return None
    rng = np.random.default_rng(BOOT["seed"])
    bm = x[rng.integers(0, len(x), size=(BOOT["resamples"], len(x)))].mean(axis=1)
    return float(max(min(1.0, 2 * min((bm <= 0).mean(), (bm >= 0).mean())), 1 / BOOT["resamples"]))


def cmd_dev(a: argparse.Namespace) -> int:
    fw.require_opt_in(a.allow_dev_outcomes, "2026-27 DEVELOPMENT-day outcomes (game days <= 2026-11-20)")
    df = load_inputs()
    j = join_days(df, DEV_LAST, True)
    if (j["game_day"] > DEV_LAST).any():
        raise AssertionError("a test-day row reached the dev join")
    fr = frames_of(j)
    days = {m: sorted(set(fr[m]["game_day"])) for m in MARKETS}
    grid = rule_grid()
    res = evaluate_grid(fr, days, grid)
    out: dict[str, Any] = {"dev_last": DEV_LAST, "days": days, "K_rule": len(grid), "rules": res}
    out["selection_dev"] = {m: choose(res, grid, m, MIN_BETS["dev"]) for m in MARKETS}
    out["forced_best_dev"] = {m: choose_forced(res, grid, m, MIN_BETS["dev"]) for m in MARKETS}
    out["accuracy_dev"] = {m: accuracy(fr[m], m, sources_for(m, fr[m])) for m in MARKETS if len(fr[m])}
    out["features_dev"] = {}
    for spec in feature_candidates():
        m = spec["id"].split(":")[1]
        src = "f_" + spec["id"].replace(":", "_")
        if len(fr[m]) and f"p_{src}" in fr[m]:
            out["features_dev"][spec["id"]] = feature_pnl(fr[m], m, src, days[m])
    write_json(DEV, out)
    print(json.dumps(out["selection_dev"], indent=1))
    for m, rid in out["selection_dev"].items():
        if rid:
            print(m, rid, {k: res[rid]["flat"].get(k) for k in ("bets", "units_net", "mean_daily")})
    return 0


# ============================================================================================ pin
def pinned_rules(prior: dict[str, Any], dev: dict[str, Any]) -> dict[str, str]:
    """The confirmatory picks: prior-proxy pick per market and the dev pick where a market has dev days."""
    out = {
        f"prior_pick:{m}": prior["selection_validation"][m]
        for m in MARKETS
        if prior["selection_validation"][m]
    }
    for m in MARKETS:
        if dev["selection_dev"].get(m):
            out[f"dev_pick:{m}"] = dev["selection_dev"][m]
    return out


def build_addendum() -> dict[str, Any]:
    prior = json.loads(PRIOR.read_text(encoding="utf-8"))
    dev = json.loads(DEV.read_text(encoding="utf-8"))
    picks = pinned_rules(prior, dev)
    grid = rule_grid()
    feats = [s["id"] for s in feature_candidates()]
    return {
        "quick": "261127-daily-ncaab",
        "brief": ".planning/quick/261127-fwd-forward-read-2026-27/BRIEF-DAILY-PROFIT.md",
        "extends": {
            "addendum2_pnl_sha256": fp.add2_sha(),
            "challenger_addendum4_sha256": (RES / "challenger_261127" / "addendum_challenger_261127.sha256")
            .read_text(encoding="utf-8")
            .split()[0],
        },
        "split": {
            "dev_days": f"<= {DEV_LAST} (totals only)",
            "test_days": f"{TEST_FIRST}..{LAST_DAY}",
            "rationale": "one calendar cut fixed outcome-free from forward_rows game-day counts: 7 totals-only "
            "days then 5 days with all three markets; spread/moneyline have no dev day, so their pick is the "
            "prior-season proxy pick",
        },
        "provisional": "test days were read by earlier phases (addenda 1-4, inv reads); the live total 5-8% cohort "
        "window was narrowed by the operator on these same days, so its test PnL is in-sample; only scoreboard "
        "days >= 2026-11-27 are clean",
        "grid": {
            "sources": SOURCES,
            "t": T_GRID,
            "cap": CAP_GRID,
            "price": PRICE_GRID,
            "price_band": PRICE_BAND,
        },
        "K_rule": len(grid),
        "rule_ids": [r["id"] for r in grid],
        "selection_rule": "max mean daily flat PnL over the window's days (zero-bet days count 0), bets >= "
        f"{MIN_BETS}; ties -> higher % positive bet-days, then grid order; ABSTAIN (no pick, the market is not bet) "
        "when the best rule's mean daily PnL on the selection window is <= 0",
        "pinned_picks": picks,
        "confirm_family": {
            "members": [*picks.keys(), "portfolio:prior_picks", "walk_forward:portfolio"],
            "test": "mean daily net PnL > 0 on TEST days, flat, one-sided day bootstrap; Holm over "
            "the family",
            "verdict_rule": f"INSUFFICIENT-N when < {N_MIN_DATES} test days",
        },
        "features": {
            "K_feat": len(feats),
            "members": feats,
            "fixed_rule": "p - ask - fee >= 0, one bet per game-market, flat, paired vs the same rule on "
            "the served probability (adjustment 0)",
            "fits": "arm A = phase-1 train-window ridge (pinned grid/alpha)",
            "test": "test-day dMAE (served - candidate) two-sided day bootstrap, Holm over K_feat; PnL "
            "difference descriptive",
        },
        "sizing": {
            "flat": "1U cost per bet at the ask + fee",
            "edge": "ledger units (model 1 + (edge - 0.035)/0.045 in [1, 2]; 1.0U at p >= 0.80; else "
            "edge_scaled_units + bump) -> buyer: min(units, game room 5U shared across markets) x "
            "(0.5 + 0.5 x clip((edge - 0.035)/0.085)), daily spend 100U, daily loss stop 10U (games ended tip "
            "+ 3 h before the decision)",
            "buyer_cfg": core.BUYER,
            "served_as_served_units": "stored ledger units",
        },
        "fees": {"primary": core.FEE, "rebated_sensitivity": core.FEE_REBATED},
        "conventions": {
            "zero_bet_days": "% positive reported over bet-days and over all days",
            "pushes": "0 PnL, not graded",
            "no_outcome": "0 PnL, not graded",
            "walk_forward": "per market, day d uses the rule with the best cumulative flat PnL on that "
            "market's days < d with >= 5 graded bets, abstaining when that cumulative PnL is <= 0; no qualifying "
            "history -> the pinned pick (dev pick, else prior pick, else abstain)",
            "risk_controls_descriptive": [
                "max 10 bets/day",
                "15U/day exposure",
                "skip wide quotes (ask sum > 1.04)",
                "one bet per game across markets",
            ],
        },
        "inputs": {
            "inputs_content_sha256": json.loads(INPUTS_MANIFEST.read_text(encoding="utf-8"))[
                "inputs_content_sha256"
            ],
            "prior_proxy_sha256": json_sha(PRIOR),
            "dev_selection_sha256": json_sha(DEV),
            "coverage_sha256": json_sha(COVERAGE),
        },
        "one_read": "read_log.jsonl in outputs/ncaab/daily_261127; exactly one read under this sha",
    }


def add_sha() -> str:
    return json_sha(ADD_PATH)


def cmd_pin(_a: argparse.Namespace) -> int:
    write_json(ADD_PATH, build_addendum())
    sha = add_sha()
    ADD_STAMP.write_text(f"{sha}  addendum_daily_261127.json\n", encoding="utf-8", newline="\n")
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
    if frame_sha(pd.read_parquet(INPUTS)) != add["inputs"]["inputs_content_sha256"]:
        fw.refuse("inputs differ from the pinned content sha")
    for k, p in (("prior_proxy_sha256", PRIOR), ("dev_selection_sha256", DEV), ("coverage_sha256", COVERAGE)):
        if json_sha(p) != add["inputs"][k]:
            fw.refuse(f"{p.name} differs from the pinned sha")
    if git is not None:
        for rel in (
            ADD_REL,
            ADD_STAMP_REL,
            "outputs/ncaab/daily_261127/dev_selection.json",
            "outputs/ncaab/daily_261127/prior_proxy.json",
            "outputs/ncaab/daily_261127/coverage.json",
        ):
            if not git(["ls-files", "--error-unmatch", rel]) or not git(
                ["diff", "--quiet", "HEAD", "--", rel]
            ):
                fw.refuse(f"{rel} is not committed clean (the pin must be committed before the test read)")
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
    p = path or READ_LOG
    if read_logged(sha, p):
        fw.refuse("this addendum's one test read is already logged")
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "addendum_sha256": sha,
        "read_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "daily_py_sha256": fw.sha_file(Path(__file__)),
        "window": f"test {TEST_FIRST}..{LAST_DAY} + full",
    }
    with p.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")


# ============================================================================================ read
def _rule_by_id(rid: str) -> dict[str, Any]:
    return next(r for r in rule_grid() if r["id"] == rid)


def served_tables(
    d: pd.DataFrame,
    days_test: dict[str, list[str]],
    days_all: dict[str, list[str]],
    windows: dict[str, Callable[[pd.Series], pd.Series]],
) -> dict[str, Any]:
    """Served as served (every key, stored units), deduped one per game-market, and the buyer cohort bands."""
    out: dict[str, Any] = {}
    for m in MARKETS:
        role = "point" if m == "moneyline" else "key"
        k = d[(d["role"] == role) & (d["market_type"] == m)].reset_index(drop=True)
        pts = d[(d["role"] == "point") & (d["market_type"] == m)].reset_index(drop=True)
        edge = k["edge"].to_numpy(float)
        variants = {
            "every_key": (k, np.ones(len(k), bool)),
            "one_per_game_market": (pts, np.ones(len(pts), bool)),
        }
        if m == "spread":
            variants["cohort_live_5_12"] = (k, (edge >= 0.05) & (edge < 0.12))
        if m == "total":
            variants["cohort_live_5_8_IN_SAMPLE"] = (k, (edge >= 0.05) & (edge < 0.08))
            variants["cohort_5_12_until_11_26"] = (k, (edge >= 0.05) & (edge < 0.12))
        if m == "moneyline":
            variants["cohort_paper_ge_12"] = (k, edge >= 0.12)
        out[m] = {}
        for name, (x, mask) in variants.items():
            sel = x["selection"].str.lower().to_numpy()
            side = np.where(np.isin(sel, ["home", "over"]), 1.0, -1.0) * mask
            rs = {
                "side": side,
                "ask": x["ask"].astype(float).to_numpy(),
                "p_side": np.full(len(x), np.nan),
                "edge": x["edge"].astype(float).to_numpy(),
            }
            t = bet_table(x, rs)
            t["units_stored"] = x.set_index("pick_id").loc[t["pick_id"], "units_stored"].to_numpy(float)
            rec = {}
            for wname, wf in windows.items():
                tw = t[wf(t["day"])].reset_index(drop=True)
                dd = (
                    days_test[m]
                    if wname == "test"
                    else (days_all[m] if wname == "all" else [x_ for x_ in days_all[m] if x_ <= DEV_LAST])
                )
                rec[wname] = {
                    "flat": summarise(tw, size(tw, "flat"), dd),
                    "edge": summarise(tw, size(tw, "edge", "units_stored"), dd),
                }
            out[m][name] = rec
    return out


def walk_forward(
    fr: dict[str, pd.DataFrame], grid: list[dict], fallback: dict[str, str | None]
) -> dict[str, Any]:
    """Per market, day d bets the rule with the best cumulative flat PnL on that market's days < d (>= 5 graded
    bets), abstaining when that best cumulative PnL is <= 0; no qualifying history -> the pinned pick (None =
    abstain). Both sizings; day series."""
    out: dict[str, Any] = {}
    for m in MARKETS:
        d = fr[m]
        if not len(d):
            continue
        days = sorted(set(d["game_day"]))
        mgrid = [r for r in grid if r["market"] == m]
        tables = {r["id"]: bet_table(d, rule_sides(d, r)) for r in mgrid}
        chosen, bets = [], []
        for day in days:
            best, key = None, None
            n_prev = len([x for x in days if x < day])
            for i, r in enumerate(mgrid):
                t = tables[r["id"]]
                h = t[t["day"] < day]
                g = h[~np.isnan(h["won"].to_numpy(float))]
                if len(g) < 5:
                    continue
                k = (float(g["pnl_unit"].sum()) / max(1, n_prev), -i)
                if key is None or k > key:
                    best, key = r["id"], k
            if best is not None:
                rid = best if key[0] > 0 else None
            else:
                rid = fallback.get(m)
            chosen.append({"day": day, "rule": rid, "from_history": best is not None})
            if rid is not None:
                t = tables[rid]
                bets.append(t[t["day"] == day])
        empty = next(iter(tables.values())).iloc[:0]
        out[m] = {"chosen_by_day": chosen, "bets": pd.concat(bets, ignore_index=True) if bets else empty}
    return out


def portfolio(tables: list[pd.DataFrame]) -> pd.DataFrame:
    t = pd.concat([x for x in tables if len(x)], ignore_index=True)
    return t.sort_values(["decision_ts", "pick_id"]).reset_index(drop=True)


def risk_variants(t: pd.DataFrame) -> dict[str, pd.DataFrame]:
    t = t.sort_values(["decision_ts", "pick_id"]).reset_index(drop=True)
    first10 = t.groupby("day").cumcount() < 10
    one_game = ~t.duplicated("game", keep="first")
    wide = t["spread_width"].to_numpy(float)
    narrow = ~(np.nan_to_num(wide, nan=0.0) > 1.04)
    return {
        "max_10_bets_per_day": t[first10.to_numpy()],
        "one_bet_per_game": t[one_game.to_numpy()],
        "skip_wide_quotes": t[narrow],
    }


def cap_exposure(t: pd.DataFrame, stake: np.ndarray, cap_u: float = 15.0) -> np.ndarray:
    out = stake.copy()
    spent: dict[str, float] = {}
    for i in np.argsort(t["decision_ts"].to_numpy(float), kind="stable"):
        d = t["day"].iloc[i]
        room = cap_u - spent.get(d, 0.0)
        out[i] = max(0.0, min(out[i], room))
        spent[d] = spent.get(d, 0.0) + out[i]
    return out


def cmd_read(a: argparse.Namespace) -> int:
    fw.require_opt_in(a.allow_test_outcomes, "2026-27 TEST-day outcomes (the one logged read)")
    sha = guard()
    add = json.loads(ADD_PATH.read_text(encoding="utf-8"))
    append_read_line(sha)
    df = load_inputs()
    j = join_days(df, LAST_DAY, True)
    grid = rule_grid()
    fr = frames_of(j)
    is_test = lambda s: s >= TEST_FIRST
    is_dev = lambda s: s <= DEV_LAST
    days_all = {m: sorted(set(fr[m]["game_day"])) for m in MARKETS}
    days_test = {m: [x for x in v if is_test(x)] for m, v in days_all.items()}
    windows = {"dev": lambda s: s.map(is_dev), "test": lambda s: s.map(is_test), "all": lambda s: s.map(bool)}
    res: dict[str, Any] = {"addendum_sha256": sha, "days_all": days_all, "days_test": days_test}
    # ---- every grid rule, test and full, both sizings (descriptive; selection was pinned)
    rules = {}
    tables = {}
    for r in grid:
        d = fr[r["market"]]
        t = bet_table(d, rule_sides(d, r))
        tables[r["id"]] = t
        rules[r["id"]] = {}
        for w, dd in (("test", days_test[r["market"]]), ("all", days_all[r["market"]])):
            tw = _win(t, "day", is_test) if w == "test" else t
            rules[r["id"]][w] = {s: _drop_series(summarise(tw, size(tw, s), dd)) for s in ("flat", "edge")}
    res["rules"] = rules
    # ---- pinned picks, portfolio, walk-forward: the confirm family on TEST days
    picks = add["pinned_picks"]
    fam: dict[str, Any] = {}
    union_test = sorted({x for v in days_test.values() for x in v})
    union_all = sorted({x for v in days_all.values() for x in v})
    for name, rid in picks.items():
        m = rid.split("|")[0]
        t = tables[rid]
        fam[name] = {"rule": rid}
        for w, dd in (
            ("test", days_test[m]),
            ("all", days_all[m]),
            ("dev", [x for x in days_all[m] if is_dev(x)]),
        ):
            tw = _win(t, "day", is_test if w == "test" else (is_dev if w == "dev" else bool))
            fam[name][w] = {s: summarise(tw, size(tw, s), dd) for s in ("flat", "edge")}
    prior_ids = [picks[f"prior_pick:{m}"] for m in MARKETS if f"prior_pick:{m}" in picks]
    pt = portfolio([tables[r] for r in prior_ids])
    fam["portfolio:prior_picks"] = {"rules": prior_ids}
    for w, dd in (("test", union_test), ("all", union_all)):
        tw = _win(pt, "day", is_test) if w == "test" else pt
        fam["portfolio:prior_picks"][w] = {
            s: summarise(tw.reset_index(drop=True), size(tw.reset_index(drop=True), s), dd)
            for s in ("flat", "edge")
        }
    fallback = {m: picks.get(f"dev_pick:{m}") or picks.get(f"prior_pick:{m}") for m in MARKETS}
    wf = walk_forward(fr, grid, fallback)
    wpt = portfolio([v["bets"] for v in wf.values()])
    fam["walk_forward:portfolio"] = {"chosen_by_day": {m: v["chosen_by_day"] for m, v in wf.items()}}
    for w, dd in (("test", union_test), ("all", union_all)):
        tw = (_win(wpt, "day", is_test) if w == "test" else wpt).reset_index(drop=True)
        fam["walk_forward:portfolio"][w] = {s: summarise(tw, size(tw, s), dd) for s in ("flat", "edge")}
    for m, v in wf.items():
        tw = _win(v["bets"], "day", is_test).reset_index(drop=True)
        fam[f"walk_forward:{m}"] = {
            "test": {s: summarise(tw, size(tw, s), days_test[m]) for s in ("flat", "edge")}
        }
    # Holm over the pinned confirm family (test days, flat, mean daily > 0)
    members = add["confirm_family"]["members"]
    ps = []
    for mname in members:
        ser = fam[mname]["test"]["flat"]["series"]
        x = np.array([r["pnl"] for r in ser if r["bets"] > 0])
        ps.append(core.boot_p_mean_gt0(x, BOOT["resamples"], BOOT["seed"]))
    hp = core.holm(ps)
    for mname, p, h in zip(members, ps, hp, strict=True):
        n_days = fam[mname]["test"]["flat"]["bet_days"]
        fam[mname]["confirm"] = {
            "p_one_sided": p,
            "holm_p": h,
            "n_test_bet_days": n_days,
            "verdict": "INSUFFICIENT-N"
            if n_days < N_MIN_DATES
            else ("PROFITABLE" if h is not None and h < 0.05 else "NOT-DISTINGUISHABLE-FROM-ZERO"),
        }
    res["family"] = fam
    # ---- risk controls (descriptive) on the prior-pick portfolio, test + all
    rc: dict[str, Any] = {}
    for w, dd in (("test", union_test), ("all", union_all)):
        base = (_win(pt, "day", is_test) if w == "test" else pt).reset_index(drop=True)
        rc[w] = {}
        for name, tv in risk_variants(base).items():
            tv = tv.reset_index(drop=True)
            rc[w][name] = {s: _drop_series(summarise(tv, size(tv, s), dd)) for s in ("flat", "edge")}
        rc[w]["exposure_cap_15u_per_day"] = {
            s: _drop_series(summarise(base, cap_exposure(base, size(base, s)), dd)) for s in ("flat", "edge")
        }
        rc[w]["edge_no_loss_stop"] = _drop_series(summarise(base, size(base, "edge", loss_stop=False), dd))
    res["risk_controls"] = rc
    # ---- rebated-fee sensitivity for the pinned picks (flat)
    reb = {}
    for name, rid in picks.items():
        m = rid.split("|")[0]
        t = bet_table(fr[m], rule_sides(fr[m], _rule_by_id(rid), core.FEE_REBATED), core.FEE_REBATED)
        reb[name] = {
            w: _drop_series(summarise(tw.reset_index(drop=True), np.ones(len(tw)), dd))
            for w, tw, dd in (("test", _win(t, "day", is_test), days_test[m]), ("all", t, days_all[m]))
        }
    res["rebated_fee_sensitivity"] = reb
    # ---- served as served and buyer cohorts
    jk = j  # keys and points both joined
    res["served"] = served_tables(jk, days_test, days_all, windows)
    # ---- accuracy: served vs every source, dev / test / all
    acc: dict[str, Any] = {}
    for m in MARKETS:
        d = fr[m]
        srcs = sources_for(m, d)
        acc[m] = {
            w: accuracy(_win(d, "game_day", f).reset_index(drop=True), m, srcs)
            for w, f in (("dev", is_dev), ("test", is_test), ("all", bool))
            if d["game_day"].map(f).any()
        }
    res["accuracy"] = acc
    # ---- features: fixed rule paired PnL + accuracy, Holm over K_feat on test dMAE
    feats: dict[str, Any] = {}
    for fid in add["features"]["members"]:
        m = fid.split(":")[1]
        src = "f_" + fid.replace(":", "_")
        d = fr[m]
        if f"p_{src}" not in d:
            feats[fid] = {"not_built": True}
            continue
        feats[fid] = {
            w: {
                "pnl": feature_pnl(_win(d, "game_day", f).reset_index(drop=True), m, src, dd),
                "acc": accuracy(_win(d, "game_day", f).reset_index(drop=True), m, [src])[src],
            }
            for w, f, dd in (("test", is_test, days_test[m]), ("all", bool, days_all[m]))
        }
    fp_ = [
        feats[f]["test"]["acc"].get("d_mae", {}).get("p_two_sided") if "test" in feats[f] else None
        for f in add["features"]["members"]
    ]
    for f, h in zip(add["features"]["members"], core.holm(fp_), strict=True):
        if "test" in feats[f]:
            feats[f]["test"]["holm_p_dmae"] = h
    res["features"] = feats
    write_json(RESULT, res)
    print(f"wrote {RESULT}")
    for mname in members:
        f = fam[mname]["test"]["flat"]
        print(
            mname,
            fam[mname].get("rule"),
            f.get("bets"),
            round(f.get("units_net", 0), 2),
            f.get("mean_daily"),
            fam[mname]["confirm"],
        )
    return 0


# ============================================================================================ cli
STAGES: dict[str, Callable[[argparse.Namespace], int]] = {
    "prior": cmd_prior,
    "inputs": cmd_inputs,
    "dev": cmd_dev,
    "pin": cmd_pin,
    "verify-pin": cmd_verify_pin,
    "read": cmd_read,
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=sorted(STAGES))
    p.add_argument("--ledgers-db", default=str(fw.DEFAULT_LEDGER))
    p.add_argument("--allow-dev-outcomes", action="store_true")
    p.add_argument("--allow-test-outcomes", action="store_true")
    a = p.parse_args(argv)
    return STAGES[a.stage](a)


if __name__ == "__main__":
    raise SystemExit(main())
