"""NCAAB forward PnL read on settled 2026-27 games (quick 261127-fwd-ncaab-forward-read, addendum-2).

Operator request 2026-11-27, verbatim: "the pnl when test new and improved feature, and the comparison of
training of using today's years games vs previous season". DESCRIPTIVE only: no verdict, no tuning on 2026-27.
A second logged read of the same 2026-27 window as addendum-1 (Eastern game day <= 2026-11-26), under its own
addendum (``addendum_pnl_261127.json``) and its own read log; exactly one read is allowed under that sha.

Stages (repo root, OPENBLAS_NUM_THREADS=1):
    features   --allow-2027-history   2026-27 PIT library rows for every decision point (outcome-free)
    quotes     both sides' executable asks at each decision from archived BBO snapshots (outcome-free)
    pin        addendum-2 JSON + sha256 stamp          verify-pin
    coverage   decision points, ARM A bet counts, ROI MDE (outcome-free)
    read       --allow-2027-outcomes   ONE logged read: PnL per rule for ARM A, A_full and ARM B

Arms: A = the phase-1 train-window fit (game_date < 2023-12-18, pinned grid/alpha/threshold); A_full = the same
estimator on every <= 2025-26 row, frozen; B = A_full's pool plus 2026-27 decision rows whose game ended (tip +
3 h + 3 h buffer) by the daily 09:00 UTC refit anchor. B vs A_full isolates "this season's games"; B vs A is
the operator's pinned pair. Research only; the runtime root, ledger and snapshots are read-only.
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

import forward as fw  # addendum-1 module (its loaders, guards and frozen fits), imported unchanged

ev, lc = fw.ev, fw.lc
REPO = fw.REPO
OUT = REPO / "outputs" / "ncaab" / "forward_pnl_261127"
FEAT_PATH = REPO / "data" / "research" / "ncaab_market" / "forward_261127" / "pnl_features_2027.parquet"
FEAT_MANIFEST = OUT / "features_manifest.json"
QUOTES_PATH = OUT / "decision_quotes.jsonl"
COVERAGE_PATH = OUT / "coverage.json"
READ_LOG = OUT / "read_log.jsonl"
RESULT_PATH = OUT / "pnl_result.json"
ADD2_PATH = HERE / "addendum_pnl_261127.json"
ADD2_STAMP = HERE / "addendum_pnl_261127.sha256"
ADD2_REL = "scripts/ncaab_research/forward_261127/addendum_pnl_261127.json"
ADD2_STAMP_REL = "scripts/ncaab_research/forward_261127/addendum_pnl_261127.sha256"
FEE = 0.07
EDGE_BAND = (0.05, 0.12)  # the live cohort band (operator setting 2026-11-25), not a phase-1 pin
NOT_BUILDABLE = {
    "V9": "needs 2026-27 P2 returning-share rows (pit_player_features: none for 2027)",
    "N7": "needs 2026-27 P1 availability rows (pit_player_features: none for 2027)",
    "N8": "needs 2026-27 P2 continuity rows (pit_player_features: none for 2027)",
    "N12": "needs 2026-27 P2 returning-share rows (pit_player_features: none for 2027)",
    "N13": "needs CBBD 2027 roster (not cached; fetching is new scraping)",
    "N15": "needs CBBD 2027 AP poll (not cached; fetching is new scraping)",
    "N6": "n6_star_dep needs the 2026-27 P1 top1_out_prev1 field (pit_player_features: none for 2027)",
    "J1": "design includes N7/N8/N12/N13/N15",
    "J2": "design includes N7/N8/N12/N13/N15",
}
PROVISIONAL_PASSERS = {"a:spread:V10", "a:total:V10", "a:spread:J1", "a:total:N3"}


# ============================================================================================ money
def fee(p: Any) -> Any:
    return FEE * np.asarray(p, float) * (1.0 - np.asarray(p, float))


def bet_pnl(won: Any, ask: Any, net: bool = True) -> np.ndarray:
    """1U flat at the ask (+ taker fee when ``net``): win 1/price - 1, loss -1, push 0. ``won``: 1, 0 or NaN
    (push); a NaN ask means no bet (0)."""
    won, ask = np.asarray(won, float), np.asarray(ask, float)
    price = ask + (fee(ask) if net else 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(won == 1.0, 1.0 / price - 1.0, np.where(won == 0.0, -1.0, 0.0))
    return np.where(np.isnan(ask), 0.0, out)


def side_won(side: np.ndarray, actual: np.ndarray, line_home: np.ndarray) -> np.ndarray:
    """side +1 = home/over, -1 = away/under, 0 = no bet. 1 win, 0 loss, NaN push / no bet / no outcome."""
    side = np.asarray(side, float)
    v = (np.asarray(actual, float) - np.asarray(line_home, float)) * side
    return np.where((side == 0) | np.isnan(v) | (v == 0), np.nan, (v > 0).astype(float))


# ============================================================================================ decision points
def decision_points(rows: pd.DataFrame) -> pd.DataFrame:
    """Earliest first-sighting key per (event, market) among spread v7 / total v6 rows (one bet per game-market
    for the alternative rules); the served baseline uses every key."""
    d = rows[rows["no_call"].isna() & rows["market_type"].isin(["spread", "total"])].copy()
    d = d.sort_values(["created_at_utc", "pick_id"])
    return d.drop_duplicates(["espn_event_id", "market_type"], keep="first").reset_index(drop=True)


# ============================================================================================ features
def build_features(points: pd.DataFrame, opt_in: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Every phase-1 library column for each decision point (``build_library.build_season_rows``), in LEDGER
    home/away orientation, history cut at the decision (``forward.pit_cut``)."""
    import build_library as bl

    fin26, fin25, d1 = fw.season_2026_finals()
    events, boxes, pboxes, dig = fw.load_2027_history(opt_in, fw.LAST_GAME_DAY)
    rule = json.loads((fw.LAB / "rule_feature_lab_261127.json").read_text(encoding="utf-8"))
    keep = [e for e in events if e["home"]["team"] in d1 and e["away"]["team"] in d1]
    saved = bl.D1_MIN_GAMES
    bl.D1_MIN_GAMES = 1
    try:
        S = bl.Season(2027, keep, boxes, pboxes, rule["fixed_definitions"]["orb_tov"])
    finally:
        bl.D1_MIN_GAMES = saved
    cohort, key_of = [], {}
    for r in points.itertuples():
        cut = fw.pit_cut(min(r.game_day, r.decision_day), fw.parse_utc(r.created_at_utc), S)
        th, ta = (
            (r.espn_away_team_id, r.espn_home_team_id)
            if r.espn_reversed
            else (
                r.espn_home_team_id,
                r.espn_away_team_id,
            )
        )
        key = f"{r.espn_event_id}|{cut}|{th}"
        key_of[r.pick_id] = key
        cohort.append(
            {
                "eid": key,
                "day": cut,
                "home": th,
                "away": ta,
                "neutral": bool(r.espn_neutral),
                "conf_game": bool(r.espn_conference_competition),
                "identity": {
                    "feature_key": key,
                    "season": 2027,
                    "game_date": r.game_day,
                    "history_cut_day": cut,
                },
            }
        )
    uniq = list({c["eid"]: c for c in cohort}.values())
    built = {
        b["feature_key"]: b
        for b in bl.build_season_rows(S, uniq, fin26, fin25, {}, bl.load_arenas({}), bl.load_cbbd(2027))
    }
    out = []
    for r in points.itertuples():
        b = built.get(key_of[r.pick_id])
        rec = {"pick_id": r.pick_id, "feature_key": key_of[r.pick_id], "rated": b is not None}
        if b is not None:
            rec.update({k: v for k, v in b.items() if k not in ("feature_key", "season", "game_date")})
        out.append(rec)
    df = pd.DataFrame(out)
    lc.assert_outcome_free([c for c in df.columns if c not in ("pick_id",)])
    groups = {}
    for g, prefixes in bl.GROUP_PREFIXES.items():
        cols = [c for c in df.columns if c.startswith(prefixes) and not c.endswith("_known")]
        cols = [c for c in cols if not c.startswith("n15_team_mapped")]
        df[f"miss_{g}"] = df[cols].isna().any(axis=1).astype(float) if cols else 1.0
        groups[g] = {"cols": len(cols), "complete_rows": int((df[f"miss_{g}"] == 0).sum())}
    man = {
        "input_sha256": dig,
        "rows": len(df),
        "rated": int(df["rated"].sum()),
        "groups": groups,
        "season_2027_teams_rated": S.n,
    }
    return df, man


def cmd_features(a: argparse.Namespace) -> int:
    rows = pd.DataFrame(fw.read_jsonl(fw.ROWS_PATH))
    pts = decision_points(rows)
    df, man = build_features(pts, a.allow_2027_history)
    FEAT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FEAT_PATH, index=False)
    man["features_sha256"] = fw.sha_file(FEAT_PATH)
    man["forward_rows_sha256"] = fw.sha_file(fw.ROWS_PATH)
    man["decision_points"] = {m: int((pts["market_type"] == m).sum()) for m in ("spread", "total")}
    fw.write_json(FEAT_MANIFEST, man)
    print(json.dumps(man, indent=1, default=str))
    return 0


# ============================================================================================ quotes
def side_asks(snap: dict[str, Any], market: str, home_team: str, away_team: str) -> tuple[float | None, ...]:
    """(ask home/over, ask away/under) from one snapshot. Totals: long = Over. Spreads: long = the snapshot's
    ``team`` at the long handicap; mapped to home/away by team name."""
    lo, sh = fw._side_quote(snap.get("long")), fw._side_quote(snap.get("short"))
    al, ash = fw._float(lo.get("ask")), fw._float(sh.get("ask"))
    if market == "total":
        if str(lo.get("description", "")).lower() != "over":
            return None, None
        return al, ash
    side = team_side(snap.get("team"), home_team, away_team)
    if side == "home":
        return al, ash
    if side == "away":
        return ash, al
    return None, None


def team_side(team: Any, home_team: str, away_team: str) -> str | None:
    """Snapshot ``team`` is the school name without mascot ("Wright State"); ledger names carry the mascot.
    Prefix match on whole words; if both match ("Kansas" vs "Kansas State ..."), the shorter remainder wins."""
    t = fw.norm_name(team)
    if not t:
        return None
    rem = {}
    for side, name in (("home", fw.norm_name(home_team)), ("away", fw.norm_name(away_team))):
        if name == t or name.startswith(t + " "):
            rem[side] = len(name[len(t) :].split())
    if not rem:
        return None
    best = min(rem.values())
    winners = [k for k, v in rem.items() if v == best]
    return winners[0] if len(winners) == 1 else None


def cmd_quotes(a: argparse.Namespace) -> int:
    import re

    rows = pd.DataFrame(fw.read_jsonl(fw.ROWS_PATH))
    pts = decision_points(rows)
    slugs = set(pts["f_research_quote_join_market_slug"].dropna())
    pat = re.compile(r'"market_slug":\s*"([^"]+)"')
    snaps: dict[str, list[tuple[datetime, dict]]] = defaultdict(list)
    for f in sorted((Path(a.runtime_root) / "odds" / "ncaab").glob("*/polymarket_snapshots.jsonl")):
        if not ("2026-11-08" <= f.parent.name <= fw.LAST_GAME_DAY):
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                m = pat.search(line)
                if m and m.group(1) in slugs:
                    r = json.loads(line)
                    keep = {k: r.get(k) for k in ("team", "long", "short", "line", "market_type")}
                    snaps[r["market_slug"]].append((fw.parse_utc(r["observed_at_utc"]), keep))
    out, stats = [], Counter()
    for r in pts.itertuples():
        s = sorted(snaps.get(r.f_research_quote_join_market_slug, []), key=lambda x: x[0])
        dec = fw.parse_utc(r.created_at_utc)
        before = [x for x in s if x[0] <= dec]
        rec = {"pick_id": r.pick_id, "ask_home_over": None, "ask_away_under": None}
        if not before:
            stats["no_snapshot"] += 1
        else:
            t, snap = before[-1]
            h, aw = side_asks(snap, r.market_type, r.home_team, r.away_team)
            rec.update(
                ask_home_over=h,
                ask_away_under=aw,
                snapshot_utc=t.isoformat(),
                snapshot_age_min=(dec - t).total_seconds() / 60,
            )
            served = h if str(r.selection) in ("home", "over") else aw
            agree = served is not None and abs(served - float(r.ask)) < 0.005
            rec["served_side_matches_ledger_ask"] = bool(agree)
            stats["two_sided" if h is not None and aw is not None else "one_side_missing"] += 1
            stats["served_ask_agrees"] += int(agree)
        out.append(rec)
    fw.write_jsonl(QUOTES_PATH, out)
    print(json.dumps(dict(stats), indent=1))
    return 0


# ============================================================================================ candidates
def candidate_specs() -> list[dict[str, Any]]:
    """Phase-1 screen candidates (spread/total) with their PINNED grid/alpha/threshold; buildability."""
    screen = json.loads(fw.PHASE1_SCREEN.read_text(encoding="utf-8"))
    out = []
    for e in screen["entries"]:
        if not e["is_screen_test"] or e["cell"].endswith("moneyline"):
            continue
        out.append(
            {
                "id": e["id"],
                "unit": e["unit"],
                "kind": e["kind"],
                "grid": e["grid"],
                "alpha": e["alpha"],
                "threshold": e["threshold"],
                "buildable": e["unit"] not in NOT_BUILDABLE,
                "why_not": NOT_BUILDABLE.get(e["unit"]),
                "provisional_passer": e["id"] in PROVISIONAL_PASSERS,
            }
        )
    return out


# ============================================================================================ frame
def load_frame(check: bool = True) -> pd.DataFrame:
    rows = pd.DataFrame(fw.read_jsonl(fw.ROWS_PATH))
    pts = decision_points(rows)
    if check:
        man = json.loads(FEAT_MANIFEST.read_text(encoding="utf-8"))
        if fw.sha_file(FEAT_PATH) != man["features_sha256"]:
            fw.refuse("features parquet differs from its manifest")
    feats = pd.read_parquet(FEAT_PATH)
    q = pd.DataFrame(fw.read_jsonl(QUOTES_PATH))
    d = pts.merge(feats, on="pick_id", how="left").merge(q, on="pick_id", how="left")
    d["decision_utc"] = d["created_at_utc"].map(fw.parse_utc)
    d["tip_utc"] = d["event_start_utc"].map(fw.parse_utc)
    spread = (d["market_type"] == "spread").to_numpy()
    # phase-1 column names: served mean and the decision line (home-margin / total semantics)
    d["served_mu_margin"] = np.where(spread, d["mu"], np.nan)
    d["served_scale_margin"] = np.where(spread, d["scale"], np.nan)
    d["served_dist"] = np.where(spread, "t8", None)
    d["line_spread_home"] = np.where(spread, d["line_home"], np.nan)
    d["served_mu_total"] = np.where(~spread, d["mu"], np.nan)
    d["served_scale_total"] = np.where(~spread, d["scale"], np.nan)
    d["served_dist_total"] = np.where(~spread, "normal", None)
    d["line_total"] = np.where(~spread, d["line_home"], np.nan)
    return d


def cand_obj(spec: dict[str, Any], rule: dict[str, Any]) -> Any:
    return next(c for c in ev.build_candidates(rule) if c.cid == spec["id"])


def fwd_design(d: pd.DataFrame, c: Any, grid: str) -> tuple[np.ndarray, np.ndarray]:
    """(x, usable) on the candidate's market rows. Per-row nulls follow the phase-1 preprocessing rule (train
    mean after z-scoring + the group's miss_ indicator); a row is NO_CALL only if a team was not rated."""
    cols = c.grids[grid]
    complete = d["rated"].fillna(False).to_numpy(bool)
    x, _ = ev.design(d, cols, c, c.market)
    return x, complete


# ============================================================================================ rules
def edge_side(
    p_home: np.ndarray, ask_h: np.ndarray, ask_a: np.ndarray, band: tuple | None = None
) -> np.ndarray:
    """+1 / -1 / 0: the side with the larger p_side - (ask + fee), if >= 0 (``band``: p_side - ask in band)."""
    eh = p_home - (ask_h + fee(ask_h))
    ea = (1 - p_home) - (ask_a + fee(ask_a))
    eh, ea = np.where(np.isnan(eh), -np.inf, eh), np.where(np.isnan(ea), -np.inf, ea)
    side = np.where(eh >= ea, 1.0, -1.0)
    best = np.maximum(eh, ea)
    if band is None:
        return np.where(best >= 0, side, 0.0)
    raw = np.where(side > 0, p_home - ask_h, (1 - p_home) - ask_a)
    return np.where((raw >= band[0]) & (raw < band[1]), side, 0.0)


def threshold_side(pred: np.ndarray, thr: float) -> np.ndarray:
    return np.where(np.abs(pred) >= thr, np.sign(pred), 0.0)


def p_home_at(d: pd.DataFrame, adj: np.ndarray) -> np.ndarray:
    return ev.p_above_line(
        d["mu"].to_numpy(float) + adj,
        d["scale"].to_numpy(float),
        d["line_home"].to_numpy(float),
        d["dist"].to_numpy(),
    )


# ============================================================================================ fits
def hist_rows(joined: pd.DataFrame, c: Any, window: str | None) -> pd.DataFrame:
    m = ev.eligible(joined, c)
    if window is not None:
        m &= (joined["window"] == window).to_numpy()
    return joined.loc[m]


def fit_on(c: Any, spec: dict, x: np.ndarray, y: np.ndarray) -> Any:
    if c.kind == "v10":
        return fw.fit_beta(x, y)
    return ev.fit_ridge(x, y, float(spec["alpha"]))


def hist_xy(c: Any, spec: dict, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if c.kind == "v10":
        return fw.v10_pool(rows, c.market)
    x, _ = ev.design(rows, c.grids[spec["grid"]], c, c.market)
    return x, rows[ev.y_col(c.target, c.market)].to_numpy(float)


def fwd_target(d: pd.DataFrame, c: Any) -> np.ndarray:
    act = d["actual_margin" if c.market == "spread" else "actual_total"].to_numpy(float)
    if c.kind == "v10":
        return fw.outcome_vec(d, c.market, act)
    base = d["mu"] if c.target == "a" else d["line_home"]
    return act - base.to_numpy(float)


def rule_sides(c: Any, spec: dict, fit: Any, d: pd.DataFrame, x: np.ndarray) -> np.ndarray:
    ah, aa = d["ask_home_over"].to_numpy(float), d["ask_away_under"].to_numpy(float)
    if c.kind == "v10":
        return edge_side(fit(d["p_home_or_over_served"].to_numpy(float)), ah, aa)
    pred = fit.predict(x)
    if c.target == "a":
        return edge_side(p_home_at(d, pred), ah, aa)
    return threshold_side(pred, float(spec["threshold"]))


# ============================================================================================ stats
def block(d: pd.DataFrame, side: np.ndarray, ask: np.ndarray, actual: np.ndarray) -> dict[str, Any]:
    # a side without an executable ask cannot be bought: no bet (fixed after the read, see the PnL doc)
    side = np.where(np.isnan(np.asarray(ask, float)), 0.0, np.asarray(side, float))
    won = side_won(side, actual, d["line_home"].to_numpy(float))
    bet = side != 0
    graded = bet & ~np.isnan(won)
    net, gross = bet_pnl(won, np.where(bet, ask, np.nan)), bet_pnl(won, np.where(bet, ask, np.nan), net=False)
    out: dict[str, Any] = {
        "bets": int(bet.sum()),
        "graded": int(graded.sum()),
        "wins": int((won[graded] == 1).sum()),
        "losses": int((won[graded] == 0).sum()),
        "pushes_or_no_outcome": int((bet & np.isnan(won)).sum()),
        "units_net": float(net[graded].sum()),
        "units_gross": float(gross[graded].sum()),
    }
    if graded.any():
        dates = d["game_day"].to_numpy()[graded]
        bt = ev.Boot(dates, fw.BOOT["resamples"], fw.BOOT["seed"])
        s_net, s_gross = ev.mean_stat(bt, dates, net[graded]), ev.mean_stat(bt, dates, gross[graded])
        q = float(np.mean(ask[graded] + fee(ask[graded])))
        out.update(
            hit_pct=100 * out["wins"] / out["graded"],
            mean_ask_cents=100 * float(np.mean(ask[graded])),
            roi_net_pct=100 * s_net["point"],
            roi_net_ci95_pct=[100 * v for v in s_net["ci95"]],
            roi_gross_pct=100 * s_gross["point"],
            roi_gross_ci95_pct=[100 * v for v in s_gross["ci95"]],
            n_dates=len(set(dates.tolist())),
            roi_mde_pct=100 * (1.96 + 0.8416) * math.sqrt((1 - q) / q) / math.sqrt(out["graded"]),
        )
        by = pd.Series(net[graded]).groupby(dates).sum().sort_index()
        out["cumulative_units_net_by_date"] = {k: float(v) for k, v in by.cumsum().items()}
    return out


def paired(d: pd.DataFrame, s1: np.ndarray, s2: np.ndarray, actual: np.ndarray) -> dict[str, Any]:
    """Second arm minus first arm, per decision point (no bet = 0)."""
    ah, aa = d["ask_home_over"].to_numpy(float), d["ask_away_under"].to_numpy(float)
    lh = d["line_home"].to_numpy(float)

    def pnl(s: np.ndarray) -> np.ndarray:
        ask = np.where(s > 0, ah, np.where(s < 0, aa, np.nan))
        return bet_pnl(side_won(s, actual, lh), ask)

    p1, p2 = pnl(s1), pnl(s2)
    cats = {
        "both_same_side": (s1 != 0) & (s1 == s2),
        "both_opposite": (s1 != 0) & (s2 != 0) & (s1 != s2),
        "first_only": (s1 != 0) & (s2 == 0),
        "second_only": (s1 == 0) & (s2 != 0),
    }
    out = {
        k: {"n": int(m.sum()), "units_first": float(p1[m].sum()), "units_second": float(p2[m].sum())}
        for k, m in cats.items()
    }
    ok = ~np.isnan(actual)
    dates = d["game_day"].to_numpy()[ok]
    bt = ev.Boot(dates, fw.BOOT["resamples"], fw.BOOT["seed"])
    s = ev.mean_stat(bt, dates, (p2 - p1)[ok])
    out["diff_units_total"] = float((p2 - p1)[ok].sum())
    out["diff_per_decision_point"] = {"point": s["point"], "ci95": s["ci95"], "n": s["n"]}
    return out


# ============================================================================================ addendum-2
def build_addendum2() -> dict[str, Any]:
    specs = candidate_specs()
    return {
        "id": "ncaab-forward-261127-addendum-2-pnl",
        "date": "2026-11-27",
        "descriptive_only": True,
        "operator_request": (
            "the pnl when test new and improved feature, and the comparison of training of using today's years "
            "games vs previous season"
        ),
        "relation": {
            "addendum_1_sha256": fw.addendum_sha(),
            "a2_sha256": fw.a2_sha(),
            "addendum_1_and_A2_unedited": True,
            "phase1_rule_sha256": fw.PHASE1_RULE_SHA,
        },
        "seal_spend": (
            "SECOND look at the same 2026-27 window (Eastern game day <= 2026-11-26) already spent once under "
            "addendum-1 (read 2026-11-27T19:50:43Z). Its outcomes were seen in aggregate (Brier, first-sighting "
            "ROI). Nothing here is confirmatory; no verdict; one read under this sha (own read_log.jsonl)."
        ),
        "rows": {
            "forward_rows_sha256": fw.sha_file(fw.ROWS_PATH),
            "decision_points": "earliest first-sighting key per (event, market) among spread v7 / total v6 rows",
            "served_baseline_rows": "every first-sighting key (spread v7, total v6, moneyline v7m) at its ledger ask",
            "features_sha256": json.loads(FEAT_MANIFEST.read_text(encoding="utf-8"))["features_sha256"],
            "quotes_sha256": fw.sha_file(QUOTES_PATH),
        },
        "pnl": {
            "stake": "1U flat per bet at the executable ask; net adds the taker fee 0.07 x p x (1 - p) to the price",
            "win": "1 / price - 1",
            "loss": "-1",
            "push": "0 and excluded from n and ROI",
            "price_served": "the ledger row's ask (archived_two_sided_bbo first sighting)",
            "price_alternative_rules": "the latest archived snapshot of the same slug at or before the decision, "
            "both sides; a side without an ask cannot be bet",
            "ci": "date-clustered bootstrap, 4000 resamples, seed 17",
            "roi_mde": "two-sided 5%, power 80%, per-bet SD sqrt((1 - q) / q) at the mean all-in price q",
        },
        "rules_fixed_before_join": {
            "served": "every key as served; also served ledger edge >= 0 and served edge in [5%, 12%) (live cohort band)",
            "a_cell_and_V10": (
                "NEW rule (phase 1 pinned no edge rule): candidate home/over probability (V10: beta map of the served "
                "probability; ridge: served mean + adjustment at served scale/dist, row's own line) -> bet the side "
                "with the larger p_side - (ask_side + fee) if >= 0; V10 and N3 also with the [5%, 12%) band on "
                "p_side - ask"
            ),
            "b_cell": "phase-1 pinned (b) rule: |predicted (actual - line)| >= the candidate's pinned validation "
            "threshold, side = sign; line = the row's Polymarket decision line (phase 1 used the ESPN close)",
            "edge_band_note": "no phase-1 pinned edge band exists; [5%, 12%) is the operator's live cohort band",
        },
        "arms": {
            "A": "phase-1 train-window fit (game_date < 2023-12-18) at the pinned grid/alpha",
            "A_full": "same estimator on every <= 2025-26 eligible row (all windows), frozen",
            "B": "A_full pool + 2026-27 decision points ended (tip + 3 h + 3 h) by the daily 09:00 UTC anchor; "
            "never the scored game; same grid/alpha/threshold",
            "contrasts": "B vs A (operator's pair) and B vs A_full (isolates this season's games); paired PnL "
            "per decision point with categories both / opposite / one arm only",
        },
        "feature_build": (
            "phase-1 build_library code (Season, build_season_rows) on local 2026-27 ESPN boxes; ledger home/away "
            "orientation; D1 = 2025-26 D1 set; history cut so every history game ended before the decision; a "
            "row-level nulls (travel on a neutral floor, early-season home/away split) follow the phase-1 "
            "preprocessing rule (train mean + miss_ indicator); a candidate is buildable only if every design "
            "column has a 2026-27 source; a row is NO_CALL if a team is not rated (not D1 in 2025-26)"
        ),
        "candidates": specs,
        "price_format": "percent or cents only",
    }


def cmd_pin(_a: argparse.Namespace) -> int:
    ADD2_PATH.write_text(json.dumps(build_addendum2(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    sha = lc.canonical_sha256(json.loads(ADD2_PATH.read_text(encoding="utf-8")))
    ADD2_STAMP.write_text(f"{sha}  addendum_pnl_261127.json\n", encoding="utf-8")
    print(sha)
    return 0


def add2_sha() -> str:
    return lc.canonical_sha256(json.loads(ADD2_PATH.read_text(encoding="utf-8")))


def cmd_verify_pin(_a: argparse.Namespace) -> int:
    sha = add2_sha()
    ok = sha == ADD2_STAMP.read_text(encoding="utf-8").split()[0]
    print(f"{'OK' if ok else 'MISMATCH'} {sha}")
    return 0 if ok else 1


def _git(args: list[str]) -> bool:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, check=False).returncode == 0


def guard2(git: Callable[[list[str]], bool] | None = _git) -> str:
    sha = add2_sha()
    if sha != ADD2_STAMP.read_text(encoding="utf-8").split()[0]:
        fw.refuse("addendum-2 sha differs from its stamp")
    add = json.loads(ADD2_PATH.read_text(encoding="utf-8"))
    if add["rows"]["features_sha256"] != fw.sha_file(FEAT_PATH):
        fw.refuse("features differ from addendum-2")
    if add["rows"]["quotes_sha256"] != fw.sha_file(QUOTES_PATH):
        fw.refuse("quotes differ from addendum-2")
    if git is not None:
        for rel in (ADD2_REL, ADD2_STAMP_REL):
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
        json.loads(x).get("addendum2_sha256") == sha
        for x in p.read_text(encoding="utf-8").splitlines()
        if x.strip()
    )


def append_read_line(sha: str, path: Path | None = None) -> None:
    p = path or READ_LOG
    if read_logged(sha, p):
        fw.refuse("a PnL read under this addendum-2 sha is already logged (one read only)")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(
            json.dumps(
                {
                    "addendum2_sha256": sha,
                    "kind": "forward_pnl_2026_27",
                    "at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    "forward_pnl_py_sha256": fw.sha_file(Path(__file__)),
                },
                sort_keys=True,
            )
            + "\n"
        )


# ============================================================================================ coverage
def arm_a_sides(d: pd.DataFrame, joined: pd.DataFrame, rule: dict) -> dict[str, Any]:
    """Outcome-free: ARM A and A_full fits and their sides on every forward decision point."""
    res = {}
    for spec in candidate_specs():
        if not spec["buildable"]:
            continue
        c = cand_obj(spec, rule)
        sub = d[d["market_type"] == c.market].reset_index(drop=True)
        if c.kind == "v10":
            x = None
            complete = np.ones(len(sub), bool)
        else:
            x, complete = fwd_design(sub, c, spec["grid"])
        fits = {}
        for arm, window in (("A", "train"), ("A_full", None)):
            hx, hy = hist_xy(c, spec, hist_rows(joined, c, window))
            fits[arm] = fit_on(c, spec, hx, hy)
        sides = {arm: np.where(complete, rule_sides(c, spec, f, sub, x), 0.0) for arm, f in fits.items()}
        res[spec["id"]] = {
            "c": c,
            "spec": spec,
            "sub": sub,
            "x": x,
            "complete": complete,
            "fits": fits,
            "sides": sides,
        }
    return res


def cmd_coverage(_a: argparse.Namespace) -> int:
    d = load_frame()
    rule, joined = fw.phase1_joined()
    res = arm_a_sides(d, joined, rule)
    out = {
        "decision_points": {m: int((d["market_type"] == m).sum()) for m in ("spread", "total")},
        "two_sided_quotes": int((d["ask_home_over"].notna() & d["ask_away_under"].notna()).sum()),
        "candidates": {},
    }
    for cid, r in res.items():
        nb = int((r["sides"]["A"] != 0).sum())
        out["candidates"][cid] = {
            "complete_rows": int(r["complete"].sum()),
            "arm_A_bets": nb,
            "arm_A_full_bets": int((r["sides"]["A_full"] != 0).sum()),
            "roi_mde_pct_at_A_bets": 100 * 2.80 * 0.97 / math.sqrt(nb) if nb else None,
        }
    out["not_buildable"] = {s["id"]: s["why_not"] for s in candidate_specs() if not s["buildable"]}
    fw.write_json(COVERAGE_PATH, out)
    print(json.dumps(out, indent=1, default=str))
    return 0


# ============================================================================================ read
def arm_b_sides(r: dict, d_sub: pd.DataFrame, joined: pd.DataFrame) -> tuple[np.ndarray, dict]:
    c, spec, x, complete = r["c"], r["spec"], r["x"], r["complete"]
    hx, hy = hist_xy(c, spec, hist_rows(joined, c, None))
    yf = fwd_target(d_sub, c)
    if c.kind == "v10":
        xf = d_sub["p_home_or_over_served"].to_numpy(float)
        ok_f = ~np.isnan(yf)
    else:
        xf = x
        ok_f = ~np.isnan(yf) & complete

    def fit_fn(pool: np.ndarray) -> Any:
        m = pool & ok_f
        if c.kind == "v10":
            return fw.fit_beta(np.concatenate([hx, xf[m]]), np.concatenate([hy, yf[m]]))
        return ev.fit_ridge(np.vstack([hx, xf[m]]), np.concatenate([hy, yf[m]]), float(spec["alpha"]))

    def pred_fn(fit: Any, rows: np.ndarray) -> np.ndarray:
        s = rule_sides(c, spec, fit, d_sub.loc[rows], None if x is None else x[rows])
        return np.where(complete[rows], s, 0.0)

    sides, info = fw.arm_b_predict(
        d_sub["decision_utc"].to_numpy(),
        d_sub["tip_utc"].to_numpy(),
        np.where(ok_f, 0.0, np.nan),
        fit_fn,
        pred_fn,
    )
    return sides, info


def served_blocks(all_rows: pd.DataFrame) -> dict[str, Any]:
    out = {}
    ok = all_rows["no_call"].isna().to_numpy()
    for model, _mk, _s in fw.SCOPES:
        sub = all_rows.loc[ok & (all_rows["model_id"] == model).to_numpy()].reset_index(drop=True)
        mt = sub["market_type"].iloc[0]
        sel = sub["selection"].str.lower().to_numpy()
        if mt == "moneyline":
            side = np.where(sel == "home", 1.0, -1.0)
            line = np.zeros(len(sub))
            actual = sub["actual_margin"].to_numpy(float)
        else:
            side = np.where(np.isin(sel, ["home", "over"]), 1.0, -1.0)
            line = sub["line_home"].to_numpy(float)
            actual = sub["actual_margin" if mt == "spread" else "actual_total"].to_numpy(float)
        s2 = sub.assign(line_home=line)
        ask = sub["ask"].astype(float).to_numpy()
        edge = sub["edge"].astype(float).to_numpy()
        out[model] = {
            "all": block(s2, side, ask, actual),
            "ledger_edge_ge_0": block(s2, np.where(edge >= 0, side, 0.0), ask, actual),
            "ledger_edge_5_12": block(s2, np.where((edge >= 0.05) & (edge < 0.12), side, 0.0), ask, actual),
        }
    return out


def cmd_read(a: argparse.Namespace) -> int:
    fw.require_opt_in(a.allow_2027_outcomes, "2026-27 target-game outcomes (PnL read)")
    sha = guard2()
    d = load_frame()
    rule, joined = fw.phase1_joined()
    res = arm_a_sides(d, joined, rule)  # outcome-free part first
    append_read_line(sha)
    finals = fw.index_final_scores()
    all_rows = pd.DataFrame(fw.read_jsonl(fw.ROWS_PATH))
    all_rows, jst = fw.join_outcomes(all_rows, finals, True)
    d, _ = fw.join_outcomes(d, finals, True)
    out: dict[str, Any] = {
        "addendum2_sha256": sha,
        "join": dict(jst),
        "served": served_blocks(all_rows),
        "candidates": {},
    }
    for cid, r in res.items():
        c = r["c"]
        sub = d[d["market_type"] == c.market].reset_index(drop=True)
        actual = sub["actual_margin" if c.market == "spread" else "actual_total"].to_numpy(float)
        ah, aa = sub["ask_home_over"].to_numpy(float), sub["ask_away_under"].to_numpy(float)
        sides = dict(r["sides"])
        sides["B"], info = arm_b_sides(r, sub, joined)

        def ask_of(s: np.ndarray, ah: np.ndarray = ah, aa: np.ndarray = aa) -> np.ndarray:
            return np.where(s > 0, ah, np.where(s < 0, aa, np.nan))

        rec: dict[str, Any] = {
            "spec": r["spec"],
            "complete_rows": int(r["complete"].sum()),
            "b_refits": len(info["anchors"]),
            "b_fwd_pool": info["pool_sizes"],
        }
        for arm, s in sides.items():
            rec[arm] = block(sub, s, ask_of(s), actual)
        rec["B_vs_A"] = paired(sub, sides["A"], sides["B"], actual)
        rec["B_vs_A_full"] = paired(sub, sides["A_full"], sides["B"], actual)
        if c.kind == "v10" or cid == "a:total:N3":  # band variant (served-band style) for V10 and N3
            for arm, f in (("A", r["fits"]["A"]),):
                p = (
                    f(sub["p_home_or_over_served"].to_numpy(float))
                    if c.kind == "v10"
                    else p_home_at(sub, f.predict(r["x"]))
                )
                sb = np.where(r["complete"], edge_side(p, ah, aa, band=EDGE_BAND), 0.0)
                rec[f"{arm}_band_5_12"] = block(sub, sb, ask_of(sb), actual)
        out["candidates"][cid] = rec
    out["not_buildable"] = {s["id"]: s["why_not"] for s in candidate_specs() if not s["buildable"]}
    fw.write_json(RESULT_PATH, out)
    print(
        json.dumps(
            {
                k: (v["A"]["bets"], v["A"].get("roi_net_pct"), v["B"]["bets"], v["B"].get("roi_net_pct"))
                for k, v in out["candidates"].items()
            },
            indent=1,
            default=str,
        )
    )
    return 0


STAGES: dict[str, Callable[[argparse.Namespace], int]] = {
    "features": cmd_features,
    "quotes": cmd_quotes,
    "pin": cmd_pin,
    "verify-pin": cmd_verify_pin,
    "coverage": cmd_coverage,
    "read": cmd_read,
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=list(STAGES))
    p.add_argument("--runtime-root", default=str(fw.DEFAULT_RUNTIME))
    p.add_argument("--allow-2027-history", action="store_true")
    p.add_argument("--allow-2027-outcomes", action="store_true")
    a = p.parse_args(argv)
    return STAGES[a.stage](a)


if __name__ == "__main__":
    raise SystemExit(main())
