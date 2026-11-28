"""NCAAB player-level feature additions, second pinned stage of the daily-profit rerun (quick 261127-daily-ncaab,
addendum-2 of this work; the first addendum ``addendum_daily_261127.json`` is not edited).

Operator 2026-11-27: "consider features improvement, additions, etc" - build them. This module:

1. PIT player rows for 2026-27 with the phase-1 pipeline (``player_features_261121``: P1 availability, P2 returning
   production / continuity / transfers-in), over the local 2025-26 research boxes + the 2026-27 serving boxes.
2. NEW starter-continuity and lineup-experience features (group "SC") from the same box trees, for every season,
   point in time: only the team's games on EARLIER Eastern days plus the complete previous season.
3. The phase-1 library rows of every 2026-27 decision point rebuilt WITH those player rows, so the phase-1 player
   groups (N6 roster structure / star dependence, N7 availability, N8 continuity, N12 returning prior, V9 carry)
   become buildable; their phase-1 TRAIN-window ridge fits (pinned grid/alpha) are applied unchanged.

Discovery is on prior seasons only: phase-1 train (< 2023-12-18) / validation (2023-12-18..2025-02-09) / holdout
(>= 2025-02-09, read in phase 1: PROVISIONAL). Player groups were screened in phase 1 (K 97 screen tests, 36 of
them player / joint groups); SC is screened here (K 8 = 2 markets x 4 alphas, alpha chosen on validation).
CBBD groups (N13, N15, and J1/J2 which contain them) are skipped: no 2026-27 CBBD cache, and the key check was
refused by the session's permission guard. Coach (phase-1 DATA-GAP) and referee data do not exist locally.

Stages (repo root, OPENBLAS_NUM_THREADS=1):
    build      outcome-free: 2026-27 PIT player rows, SC features (all seasons), 2026-27 library + candidates
    discover   prior seasons only: SC ridge on train, alpha on validation, holdout PROVISIONAL
    pin        addendum-2 JSON + sha256 stamp                                  verify-pin
    read       --allow-second-look   ONE logged read of the same 2026-27 days (SECOND-LOOK, PROVISIONAL)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import core
import daily

fw, fp, ev, lc = daily.fw, daily.fp, daily.ev, daily.lc
REPO = daily.REPO
OUT = daily.OUT
DATA = daily.DATA
PIT_2027 = DATA / "pit_player_features_2027.jsonl"
SC_ALL = DATA / "sc_features_all.parquet"
FEATS_2027 = DATA / "player_library_2027.parquet"
INPUTS2 = DATA / "players_inputs_2027.parquet"
MANIFEST2 = OUT / "players_inputs_manifest.json"
DISCOVERY2 = OUT / "players_discovery.json"
COVERAGE2 = OUT / "players_coverage.json"
RESULT2 = OUT / "players_read_result.json"
READ_LOG = daily.READ_LOG
ADD2_PATH = HERE / "addendum_players_261127.json"
ADD2_STAMP = HERE / "addendum_players_261127.sha256"
ADD2_REL = "scripts/ncaab_research/daily_261127/addendum_players_261127.json"
ADD2_STAMP_REL = "scripts/ncaab_research/daily_261127/addendum_players_261127.sha256"
EXT_SCOREBOARD = fw.EXT_SCOREBOARD
SCOREBOARD_PRIOR = REPO / "data" / "research" / "ncaab_market" / "scoreboard.jsonl"

PHASE1_PLAYER_GROUPS = ("N6", "N7", "N8", "N12", "V9")
SC_ALPHAS = (1.0, 10.0, 100.0, 1000.0)
SC_MIN_HIST = 3  # fewer prior same-season team games -> SC null (miss indicator)
SC_PRIOR_STARTS = 5  # a "returning starter" started >= 5 games for the same team last season
SC_PRIOR_MIN_TEAM_GAMES = 10  # a team with fewer prior-season boxes has no usable prior season


def _load_pf():
    path = REPO / "scripts" / "ncaab_research" / "player_features_261121.py"
    spec = importlib.util.spec_from_file_location("player_features_261121", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ============================================================================================ SC features
def _compact(record: dict[str, Any]) -> list[tuple]:
    """(season, team, date, start_utc, event, {athlete: minutes}, {starters}) per side with a usable box."""
    out = []
    for side in ("home", "away"):
        t = record[side]
        if not t.get("player_box_available"):
            continue
        mins, starters = {}, set()
        for p in t.get("players") or []:
            aid = p.get("athlete_id")
            if aid is None:
                continue
            m = float(p.get("minutes") or 0)
            if m > 0:
                mins[str(aid)] = m
            if p.get("starter"):
                starters.add(str(aid))
        if not mins:
            continue
        out.append(
            (
                int(record["season_year"]),
                str(t["team_id"]),
                str(record["game_date"]),
                str(record["event_start_utc"]),
                str(record["event_id"]),
                mins,
                frozenset(starters),
            )
        )
    return out


def iter_all_boxes(last_day: str):
    pf = _load_pf()
    yield from pf.iter_box_records(pf.BOX_ROOT)
    for d in sorted(fw.SERVING_PBOXES.iterdir()):
        if d.is_dir() and fw.SEASON_2027_FIRST_DAY <= d.name <= last_day:
            for f in sorted(d.glob("*.json")):
                yield json.loads(f.read_bytes())


def sc_features(last_day: str) -> pd.DataFrame:
    """Starter continuity and lineup experience per (event, team), PIT (earlier Eastern days only).

    sc_cont: share of this season's prior starts made by athletes who started >= 5 games for the same team
    last season. sc_exp: mean last-season minutes (any team, / 1000) of the 5 athletes with the most starts so far
    this season (ties: minutes). sc_tin: share of this season's prior minutes played by athletes who played for a
    DIFFERENT team last season (transfers-in, by athlete id). Null when < 3 prior games or no usable prior season.
    """
    games: dict[tuple[int, str], list[tuple]] = defaultdict(list)
    seen = set()
    for r in iter_all_boxes(last_day):
        for g in _compact(r):
            key = (g[1], g[4])
            if key in seen:
                continue
            seen.add(key)
            games[(g[0], g[1])].append(g)
    prev_starts: dict[int, dict[tuple[str, str], int]] = defaultdict(Counter)
    prev_min_any: dict[int, Counter] = defaultdict(Counter)
    prev_team_of: dict[int, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    team_games_n: dict[int, Counter] = defaultdict(Counter)
    for (season, team), gl in games.items():
        team_games_n[season][team] += len(gl)
        for g in gl:
            for a, m in g[5].items():
                prev_min_any[season][a] += m
                prev_team_of[season][a].add(team)
            for a in g[6]:
                prev_starts[season][(team, a)] += 1
    rows = []
    for (season, team), gl in games.items():
        gl = sorted(gl, key=lambda g: (g[2], g[3], g[4]))
        prior_ok = team_games_n[season - 1].get(team, 0) >= SC_PRIOR_MIN_TEAM_GAMES
        for g in gl:
            hist = [h for h in gl if h[2] < g[2]]
            rec = {
                "event_id": g[4],
                "team_id": team,
                "season": season,
                "game_date": g[2],
                "sc_cont": None,
                "sc_exp": None,
                "sc_tin": None,
                "sc_n_hist": len(hist),
            }
            if len(hist) >= SC_MIN_HIST and prior_ok:
                starts = Counter(a for h in hist for a in h[6])
                mins = Counter()
                for h in hist:
                    mins.update(h[5])
                tot_st = sum(starts.values())
                if tot_st:
                    ret = sum(
                        n
                        for a, n in starts.items()
                        if prev_starts[season - 1].get((team, a), 0) >= SC_PRIOR_STARTS
                    )
                    rec["sc_cont"] = ret / tot_st
                top5 = sorted(starts, key=lambda a: (-starts[a], -mins[a], a))[:5]
                if len(top5) == 5:
                    rec["sc_exp"] = float(
                        np.mean([prev_min_any[season - 1].get(a, 0.0) for a in top5]) / 1000
                    )
                tm = sum(mins.values())
                if tm:
                    tin = sum(
                        m
                        for a, m in mins.items()
                        if prev_team_of[season - 1].get(a) and team not in prev_team_of[season - 1][a]
                    )
                    rec["sc_tin"] = tin / tm
            rows.append(rec)
    return pd.DataFrame(rows)


SC_COLS = ("sc_cont", "sc_exp", "sc_tin")


def sc_design(d: pd.DataFrame, market: str) -> np.ndarray:
    """home - away (spread) / home + away (total) per SC column, plus one miss indicator; NaN kept for the
    ridge preprocessing (train-mean imputation after z-scoring, as phase 1)."""
    cols = []
    miss = np.zeros(len(d))
    for c in SC_COLS:
        h, a = d[f"{c}_h"].to_numpy(float), d[f"{c}_a"].to_numpy(float)
        cols.append(h - a if market == "spread" else h + a)
        miss = np.maximum(miss, (np.isnan(h) | np.isnan(a)).astype(float))
    return np.column_stack([*cols, miss])


def attach_sc(d: pd.DataFrame, sc: pd.DataFrame, ev_col: str, h_col: str, a_col: str) -> pd.DataFrame:
    s = sc.set_index(["event_id", "team_id"])[list(SC_COLS)]
    out = d.copy()
    for side, col in (("h", h_col), ("a", a_col)):
        idx = pd.MultiIndex.from_arrays([out[ev_col].astype(str), out[col].astype(str)])
        vals = s.reindex(idx)
        for c in SC_COLS:
            out[f"{c}_{side}"] = vals[c].to_numpy(float)
    return out


# ============================================================================================ 2026-27 PIT rows
def pit_rows_2027(last_day: str) -> list[dict[str, Any]]:
    pf = _load_pf()
    recs = [r for r in pf.iter_box_records(pf.BOX_ROOT) if int(r["season_year"]) == 2026]
    for d in sorted(fw.SERVING_PBOXES.iterdir()):
        if d.is_dir() and fw.SEASON_2027_FIRST_DAY <= d.name <= last_day:
            recs += [json.loads(f.read_bytes()) for f in sorted(d.glob("*.json"))]
    tgs = [tg for r in recs if int(r["season_year"]) in (2026, 2027) for tg in pf.team_games_from_record(r)]
    # schedule rows in scoreboard.jsonl format: 2025-26 from the research scoreboard; 2026-27 from the ext
    # scoreboard, an event counting as completed once its Eastern day is <= last_day (the game happened)
    ev_path = DATA / "schedule_2026_2027.jsonl"
    with ev_path.open("w", encoding="utf-8", newline="\n") as out:
        for line in SCOREBOARD_PRIOR.open(encoding="utf-8"):
            if line.strip():  # load_schedule keeps only the requested seasons
                out.write(line if line.endswith("\n") else line + "\n")
        for line in EXT_SCOREBOARD.open(encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            if row["date"] > last_day:
                continue
            for e in row.get("events") or []:
                e["completed"] = True
            out.write(json.dumps(row) + "\n")
    rows = pf.build_feature_rows(tgs, pf.load_schedule((2026, 2027), ev_path))
    return [r for r in rows if r["season"] == 2027]


def library_with_players(points: pd.DataFrame, pit: list[dict[str, Any]]) -> pd.DataFrame:
    """``forward_pnl.build_features`` with the 2026-27 PIT player rows injected (it passes ``{}``)."""
    import build_library as bl

    by_team = {(str(r["event_id"]), str(r["team_id"])): {k: r.get(k) for k in bl.PF_FIELDS} for r in pit}
    fin26, fin25, d1 = fw.season_2026_finals()
    events, boxes, pboxes, _dig = fw.load_2027_history(True, fw.LAST_GAME_DAY)
    rule = json.loads((fw.LAB / "rule_feature_lab_261127.json").read_text(encoding="utf-8"))
    keep = [e for e in events if e["home"]["team"] in d1 and e["away"]["team"] in d1]
    saved = bl.D1_MIN_GAMES
    bl.D1_MIN_GAMES = 1
    try:
        S = bl.Season(2027, keep, boxes, pboxes, rule["fixed_definitions"]["orb_tov"])
    finally:
        bl.D1_MIN_GAMES = saved
    cohort, key_of, pfd = [], {}, {}
    for r in points.itertuples():
        cut = fw.pit_cut(min(r.game_day, r.decision_day), fw.parse_utc(r.created_at_utc), S)
        th, ta = (
            (r.espn_away_team_id, r.espn_home_team_id)
            if r.espn_reversed
            else (r.espn_home_team_id, r.espn_away_team_id)
        )
        key = f"{r.espn_event_id}|{cut}|{th}"
        key_of[r.pick_id] = key
        for side, t in (("home", th), ("away", ta)):
            row = by_team.get((str(r.espn_event_id), str(t)))
            if row is not None:
                pfd[(key, side)] = row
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
        for b in bl.build_season_rows(S, uniq, fin26, fin25, pfd, bl.load_arenas({}), bl.load_cbbd(2027))
    }
    out = []
    for r in points.itertuples():
        b = built.get(key_of[r.pick_id])
        rec = {"pick_id": r.pick_id, "rated": b is not None}
        if b is not None:
            rec.update({k: v for k, v in b.items() if k not in ("feature_key", "season", "game_date")})
        out.append(rec)
    df = pd.DataFrame(out)
    lc.assert_outcome_free([c for c in df.columns if c != "pick_id"])
    for g, prefixes in bl.GROUP_PREFIXES.items():
        cols = [c for c in df.columns if c.startswith(prefixes) and not c.endswith("_known")]
        cols = [c for c in cols if not c.startswith("n15_team_mapped")]
        df[f"miss_{g}"] = df[cols].isna().any(axis=1).astype(float) if cols else 1.0
    return df


# ============================================================================================ build
def player_specs() -> list[dict[str, Any]]:
    out = []
    for s in fp.candidate_specs():
        if s["id"].startswith("a:") and s["unit"] in PHASE1_PLAYER_GROUPS:
            out.append({**s, "buildable": True, "why_not": None})
    return out


def cmd_build(a: argparse.Namespace) -> int:
    fw.require_opt_in(a.allow_2027_history, "2026-27 box history (features only, no outcome)")
    pit = pit_rows_2027(fw.LAST_GAME_DAY)
    with PIT_2027.open("w", encoding="utf-8", newline="\n") as fh:
        for r in pit:
            fh.write(json.dumps(r, sort_keys=True, allow_nan=False) + "\n")
    sc = sc_features(fw.LAST_GAME_DAY)
    sc.to_parquet(SC_ALL, index=False)
    base = daily.load_inputs()
    pts = base[base["role"] == "point"].reset_index(drop=True)
    rows = pd.DataFrame(fw.read_jsonl(fw.ROWS_PATH))
    rows = rows[rows["no_call"].isna()]
    meta_cols = [
        "pick_id",
        "decision_day",
        "espn_reversed",
        "espn_home_team_id",
        "espn_away_team_id",
        "espn_neutral",
        "espn_conference_competition",
    ]
    P = pts.merge(rows[meta_cols], on="pick_id", how="left", suffixes=("", "_r"))
    lib = library_with_players(P, pit)
    lib.to_parquet(FEATS_2027, index=False)
    # candidate probabilities on every decision point
    rule, joined = fw.phase1_joined()
    d = P.merge(lib, on="pick_id", how="left")
    spread = (d["market_type"] == "spread").to_numpy()
    total = (d["market_type"] == "total").to_numpy()
    d["served_mu_margin"] = np.where(spread, d["mu"], np.nan)
    d["served_scale_margin"] = np.where(spread, d["scale"], np.nan)
    d["served_dist"] = np.where(spread, "t8", None)
    d["line_spread_home"] = np.where(spread, d["line_home"], np.nan)
    d["served_mu_total"] = np.where(total, d["mu"], np.nan)
    d["served_scale_total"] = np.where(total, d["scale"], np.nan)
    d["served_dist_total"] = np.where(total, "normal", None)
    d["line_total"] = np.where(total, d["line_home"], np.nan)
    # moneyline rows: served margin and scale from the ledger snapshot (expected_margin, margin_scale)
    ml = (d["market_type"] == "moneyline").to_numpy()
    lr, _ = fw.load_ledger_rows(Path(a.ledgers_db))
    by_pick = {r["pick_id"]: r for r in lr}
    d.loc[ml, "mu"] = [fw._float(by_pick[p].get("f_expected_margin")) for p in d.loc[ml, "pick_id"]]
    d.loc[ml, "scale"] = [fw._float(by_pick[p].get("f_margin_scale")) for p in d.loc[ml, "pick_id"]]
    d.loc[ml, "served_mu_margin"] = d.loc[ml, "mu"]
    d.loc[ml, "served_scale_margin"] = d.loc[ml, "scale"]
    d.loc[ml, "served_dist"] = "t8"
    meta: dict[str, Any] = {"candidates": {}}
    fits_all = {}
    for spec in player_specs():
        c = fp.cand_obj(spec, rule)
        hx, hy = fp.hist_xy(c, spec, fp.hist_rows(joined, c, "train"))
        fit = fp.fit_on(c, spec, hx, hy)
        fits_all[spec["id"]] = (c, spec, fit)
        for market in (c.market, "moneyline") if c.market == "spread" else (c.market,):
            m = (d["market_type"] == market).to_numpy()
            sub = d.loc[m].reset_index(drop=True)
            x, _ = ev.design(sub, c.grids[spec["grid"]], c, c.market)
            adj = fit.predict(x)
            rated = sub["rated"].fillna(False).to_numpy(bool)
            name = spec["id"].replace(":", "_") if market == c.market else f"a_moneyline_{spec['unit']}_sf"
            if market == "moneyline":
                p_base = ev.p_above_line(
                    sub["mu"].to_numpy(float),
                    sub["scale"].to_numpy(float),
                    np.zeros(len(sub)),
                    np.full(len(sub), "t8"),
                )
                shifted = ev.p_above_line(
                    sub["mu"].to_numpy(float) + adj,
                    sub["scale"].to_numpy(float),
                    np.zeros(len(sub)),
                    np.full(len(sub), "t8"),
                )
                p = np.clip(sub["p_served"].to_numpy(float) + shifted - p_base, 0.01, 0.99)
                mu = np.full(len(sub), np.nan)
            else:
                p = fp.p_home_at(sub, adj)
                mu = sub["mu"].to_numpy(float) + adj
            d.loc[m, f"p_f_{name}"] = np.where(rated, p, np.nan)
            d.loc[m, f"mu_f_{name}"] = np.where(rated, mu, np.nan)
            meta["candidates"][name] = {
                "spec": spec["id"],
                "market": market,
                "rated": int(rated.sum()),
                "rows": int(m.sum()),
            }
    # SC: the discovery-chosen alpha per market (``discover`` must have run first)
    disc = json.loads(DISCOVERY2.read_text(encoding="utf-8"))
    hist = attach_sc(
        joined[["event_id", "home_team_id", "away_team_id"]].astype(str),
        sc,
        "event_id",
        "home_team_id",
        "away_team_id",
    )
    dd = attach_sc(d, sc, "espn_event_id", "espn_home_team_id", "espn_away_team_id")
    # ledger orientation: swap sides where ESPN home is the ledger away team
    rev = dd["espn_reversed"].astype(bool).to_numpy()
    for c_ in SC_COLS:
        h, aw = dd[f"{c_}_h"].to_numpy(float).copy(), dd[f"{c_}_a"].to_numpy(float).copy()
        dd[f"{c_}_h"], dd[f"{c_}_a"] = np.where(rev, aw, h), np.where(rev, h, aw)
    for market in ("spread", "total"):
        ch = disc[market]["chosen_alpha"]
        c = next(x for x in ev.build_candidates(rule) if x.cid == f"a:{market}:V10")
        tr = (joined["window"] == "train").to_numpy() & ev.eligible(joined, c)
        y = joined[ev.y_col("a", market)].to_numpy(float)
        x = sc_design(hist, market)
        f = ev.fit_ridge(x[tr], y[tr], ch)
        m = (dd["market_type"] == market).to_numpy()
        sub = dd.loc[m].reset_index(drop=True)
        adj = f.predict(sc_design(sub, market))
        d.loc[m, f"p_f_a_{market}_SC"] = fp.p_home_at(sub, adj)
        d.loc[m, f"mu_f_a_{market}_SC"] = sub["mu"].to_numpy(float) + adj
        meta["candidates"][f"a_{market}_SC"] = {
            "alpha": ch,
            "rows": int(m.sum()),
            "sc_complete_share": float((sc_design(sub, market)[:, -1] == 0).mean()),
        }
    pcols = [c for c in d.columns if c.startswith(("p_f_", "mu_f_")) and c not in base.columns]
    keep = ["pick_id", *pcols]
    lc.assert_outcome_free([c for c in keep if c != "pick_id"])
    out = d[keep].copy()
    out.to_parquet(INPUTS2, index=False)
    man = {
        "inputs2_content_sha256": daily.frame_sha(out),
        "rows": len(out),
        "pit_2027_rows": len(pit),
        "sc_rows": len(sc),
        "pit_2027_sha256": fw.sha_file(PIT_2027),
        "sc_sha256": daily.frame_sha(sc.assign(pick_id=sc["event_id"] + "|" + sc["team_id"])),
        "first_addendum_sha256": daily.add_sha(),
        "outcome_free": True,
        **meta,
    }
    daily.write_json(MANIFEST2, man)
    write_coverage()
    print(json.dumps({k: v for k, v in man.items() if k != "candidates"}, indent=1, default=str))
    print(json.dumps(meta["candidates"], indent=1))
    return 0


def write_coverage() -> dict[str, Any]:
    """Outcome-free coverage from the build manifest and the 2026-27 PIT rows (no outcome)."""
    man = json.loads(MANIFEST2.read_text(encoding="utf-8"))
    pit = fw.read_jsonl(PIT_2027)
    by_market: dict[str, dict] = {m: {} for m in daily.MARKETS}
    for k, v in man["candidates"].items():
        by_market[v.get("market", k.split("_")[1])][k] = v
    cov = {
        "outcome_free": True,
        "by_market": by_market,
        "pit_2027_rows": len(pit),
        "pit_2027_availability_null_reason": {
            str(k): v for k, v in Counter(r.get("availability_null_reason") for r in pit).items()
        },
        "pit_2027_prior_null_reason": {
            str(k): v for k, v in Counter(r.get("prior_null_reason") for r in pit).items()
        },
    }
    lib = pd.read_parquet(FEATS_2027).merge(
        pd.read_parquet(daily.INPUTS).query("role == 'point'")[["pick_id", "market_type"]], on="pick_id"
    )
    cov["miss_share_by_group_and_market"] = {
        g: {m: float(x[f"miss_{g}"].mean()) for m, x in lib.groupby("market_type")}
        for g in (*PHASE1_PLAYER_GROUPS, "N13", "N15")
        if f"miss_{g}" in lib
    }
    daily.write_json(COVERAGE2, cov)
    return cov


def cmd_coverage(_a: argparse.Namespace) -> int:
    print(json.dumps(write_coverage(), indent=1))
    return 0


# ============================================================================================ discovery (prior)
def cmd_discover(_a: argparse.Namespace) -> int:
    """SC on prior seasons only: ridge per alpha fit on train, alpha chosen on validation MAE vs the A1 train
    intercept, holdout PROVISIONAL. Also lists the phase-1 validation results of the player groups."""
    sc = sc_features(fw.SEASON_2027_FIRST_DAY)  # prior seasons only (2026-27 boxes excluded by the bound)
    sc = sc[sc["season"] <= 2026]
    rule, joined = fw.phase1_joined()
    j = attach_sc(
        joined.assign(
            event_id=joined["event_id"].astype(str),
            home_team_id=joined["home_team_id"].astype(str),
            away_team_id=joined["away_team_id"].astype(str),
        ),
        sc,
        "event_id",
        "home_team_id",
        "away_team_id",
    )
    out: dict[str, Any] = {
        "protocol": "prior seasons only; train fit, validation alpha, holdout PROVISIONAL",
        "K_sc": 2 * len(SC_ALPHAS),
    }
    for market in ("spread", "total"):
        c = next(x for x in ev.build_candidates(rule) if x.cid == f"a:{market}:V10")
        el = ev.eligible(j, c)
        y = j[ev.y_col("a", market)].to_numpy(float)
        x = sc_design(j, market)
        w = j["window"].to_numpy()
        dates = j["game_date"].astype(str).to_numpy()
        tr = el & (w == "train")
        k0 = float(y[tr].mean())
        res = {}
        for al in SC_ALPHAS:
            f = ev.fit_ridge(x[tr], y[tr], al)
            pred = f.predict(x)
            gain = np.abs(y - k0) - np.abs(y - pred)
            res[str(al)] = {
                win: daily._boot_day(dates[el & (w == win)], gain[el & (w == win)])
                for win in ("validation", "holdout")
            }
            res[str(al)]["beta"] = np.asarray(f.beta).tolist()
        best = max(SC_ALPHAS, key=lambda al: res[str(al)]["validation"]["point"])
        out[market] = {
            "by_alpha": res,
            "chosen_alpha": best,
            "sc_complete_share_eligible": float((x[el, -1] == 0).mean()),
            "k0": k0,
        }
    screen = json.loads(fw.PHASE1_SCREEN.read_text(encoding="utf-8"))
    out["phase1_player_validation"] = {
        e["id"]: {
            "mae_vs_A1": e["metrics"].get("mae", {}).get("point"),
            "ci95": e["metrics"].get("mae", {}).get("ci95"),
            "holm_p": e.get("holm_p"),
            "grid": e["grid"],
            "alpha": e["alpha"],
        }
        for e in screen["entries"]
        if e["is_screen_test"]
        and e["id"].startswith("a:")
        and e["unit"] in (*PHASE1_PLAYER_GROUPS, "J1", "J2", "N13", "N15")
    }
    # pinned per-market picks: best (by validation MAE vs A1) one or two player-only candidates
    pv = out["phase1_player_validation"]
    picks: dict[str, list[str]] = {}
    for market in ("spread", "total"):
        cand = {
            k: v["mae_vs_A1"]
            for k, v in pv.items()
            if f":{market}:" in k and k.split(":")[2] in PHASE1_PLAYER_GROUPS
        }
        cand[f"a:{market}:SC"] = out[market]["by_alpha"][str(out[market]["chosen_alpha"])]["validation"][
            "point"
        ]
        ranked = sorted(cand, key=lambda k: -cand[k])
        picks[market] = [k for k in ranked[:2] if cand[k] > 0]
    picks["moneyline"] = ["a:moneyline:N7@spread-fit"]  # phase-1's own validation shortlist (player-only)
    out["picks"] = picks
    daily.write_json(DISCOVERY2, out)
    print(
        json.dumps(
            {
                m: {
                    "chosen_alpha": out[m]["chosen_alpha"],
                    "val": out[m]["by_alpha"][str(out[m]["chosen_alpha"])]["validation"],
                    "hold": out[m]["by_alpha"][str(out[m]["chosen_alpha"])]["holdout"],
                }
                for m in ("spread", "total")
            },
            indent=1,
            default=str,
        )
    )
    print("picks", picks)
    return 0


def pick_source(pid: str) -> str:
    """Pinned candidate id -> the inputs column suffix (p_<source>)."""
    if pid.startswith("a:moneyline:"):
        return f"f_a_moneyline_{pid.split(':')[2].split('@')[0]}_sf"
    return "f_" + pid.replace(":", "_")


# ============================================================================================ pin
def build_addendum2() -> dict[str, Any]:
    disc = json.loads(DISCOVERY2.read_text(encoding="utf-8"))
    man = json.loads(MANIFEST2.read_text(encoding="utf-8"))
    picks = disc["picks"]
    members = [p for m in daily.MARKETS for p in picks.get(m, [])]
    return {
        "quick": "261127-daily-ncaab",
        "stage": "addendum-2 (player features); the first addendum is not edited",
        "extends_addendum_sha256": daily.add_sha(),
        "label": "SECOND-LOOK, PROVISIONAL: the same 2026-27 days (dev <= 2026-11-20, test 2026-11-22..26) "
        "already read once under the first addendum",
        "discovery": {
            "phase1_screen_K": 97,
            "phase1_player_and_joint_tests": 36,
            "sc_K": disc["K_sc"],
            "windows": "phase-1 train < 2023-12-18, validation 2023-12-18..2025-02-09, holdout >= 2025-02-09",
        },
        "selection": "per market the best one or two player-only candidates by prior-season VALIDATION MAE gain vs "
        "the A1 intercept (phase-1 screen numbers; SC alpha chosen on validation here), positive point only; "
        "moneyline = phase-1's validation shortlist a:moneyline:N7@spread-fit",
        "picks": picks,
        "sources": {p: pick_source(p) for p in members},
        "fits": "phase-1 TRAIN-window ridge fits with the pinned grid/alpha (refit with the identical code); SC: "
        "train-window ridge at the validation alpha",
        "family": {
            "members": members,
            "K": len(members),
            "tests": {
                "accuracy": "dMAE (spread/total) or dBrier (moneyline) served - candidate, two-sided "
                "day bootstrap, Holm over K",
                "pnl": "fixed rule p - ask - fee >= 0 (one bet per "
                "game-market; moneyline served side), flat and edge-scaled, vs served-as-served, the "
                "control (same rule on the served p) and the first addendum's pinned rules",
            },
            "verdict_rule": f"INSUFFICIENT-N when < {daily.N_MIN_DATES} days",
        },
        "comparisons": {
            "spread": ["served", "a1", "v10", "bc"],
            "total": ["served", "a1", "v10", "bc"],
            "moneyline": ["served", "m6"],
        },
        "not_built": {
            "N13/N15/J1/J2": "CBBD 2026-27 not cached; the CBBD key check was refused by the session "
            "permission guard (skipped as instructed)",
            "coach": "phase-1 DATA-GAP (CBBD /coaches 404; ESPN coach is current-season only)",
            "referee": "no local officials data in the box trees",
            "conference tier": "not attempted (N10 conference-game term exists; tiers not built)",
            "dated injury reports": "no dated local source; availability is box-inferred (N7)",
        },
        "inputs": {
            "players_inputs_sha256": man["inputs2_content_sha256"],
            "first_inputs_sha256": json.loads(daily.INPUTS_MANIFEST.read_text(encoding="utf-8"))[
                "inputs_content_sha256"
            ],
            "discovery_sha256": daily.json_sha(DISCOVERY2),
            "coverage_sha256": daily.json_sha(COVERAGE2),
        },
        "one_read": "one line in outputs/ncaab/daily_261127/read_log.jsonl under this sha",
    }


def add2_sha() -> str:
    return daily.json_sha(ADD2_PATH)


def cmd_pin(_a: argparse.Namespace) -> int:
    daily.write_json(ADD2_PATH, build_addendum2())
    sha = add2_sha()
    ADD2_STAMP.write_text(f"{sha}  addendum_players_261127.json\n", encoding="utf-8", newline="\n")
    print(sha)
    return 0


def cmd_verify_pin(_a: argparse.Namespace) -> int:
    sha = add2_sha()
    ok = sha == ADD2_STAMP.read_text(encoding="utf-8").split()[0]
    print(f"{'OK' if ok else 'MISMATCH'} {sha}")
    return 0 if ok else 1


def guard2(git=daily._git) -> str:
    sha = add2_sha()
    if sha != ADD2_STAMP.read_text(encoding="utf-8").split()[0]:
        fw.refuse("addendum-2 sha differs from its stamp")
    add = json.loads(ADD2_PATH.read_text(encoding="utf-8"))
    if daily.frame_sha(pd.read_parquet(INPUTS2)) != add["inputs"]["players_inputs_sha256"]:
        fw.refuse("player inputs differ from the pinned content sha")
    if add["extends_addendum_sha256"] != daily.add_sha():
        fw.refuse("the first addendum changed")
    for k, p in (("discovery_sha256", DISCOVERY2), ("coverage_sha256", COVERAGE2)):
        if daily.json_sha(p) != add["inputs"][k]:
            fw.refuse(f"{p.name} differs from the pinned sha")
    if git is not None:
        for rel in (
            ADD2_REL,
            ADD2_STAMP_REL,
            "outputs/ncaab/daily_261127/players_discovery.json",
            "outputs/ncaab/daily_261127/players_coverage.json",
            "outputs/ncaab/daily_261127/players_inputs_manifest.json",
        ):
            if not git(["ls-files", "--error-unmatch", rel]) or not git(
                ["diff", "--quiet", "HEAD", "--", rel]
            ):
                fw.refuse(f"{rel} is not committed clean (addendum-2 must be committed before the read)")
    return sha


# ============================================================================================ read
def cmd_read(a: argparse.Namespace) -> int:
    fw.require_opt_in(a.allow_second_look, "the SECOND LOOK at 2026-27 outcomes (players addendum)")
    sha = guard2()
    add = json.loads(ADD2_PATH.read_text(encoding="utf-8"))
    daily.append_read_line(sha)
    base = daily.load_inputs()
    extra = pd.read_parquet(INPUTS2)
    df = base.merge(extra, on="pick_id", how="left")
    j = daily.join_days(df, daily.LAST_DAY, True)
    fr = daily.frames_of(j)
    first = json.loads(daily.ADD_PATH.read_text(encoding="utf-8"))["pinned_picks"]
    wins = {
        "dev": lambda s: s <= daily.DEV_LAST,
        "test": lambda s: s >= daily.TEST_FIRST,
        "all": lambda s: True,
    }
    res: dict[str, Any] = {"addendum2_sha256": sha, "label": add["label"], "by_market": {}}
    for m in daily.MARKETS:
        d = fr[m]
        days_all = sorted(set(d["game_day"]))
        srcs = [add["sources"][p] for p in add["picks"].get(m, [])]
        comp = add["comparisons"][m]
        rec: dict[str, Any] = {}
        for w, f in wins.items():
            dw = daily._win(d, "game_day", f).reset_index(drop=True)
            if not len(dw):
                continue
            dd = [x for x in days_all if f(x)]
            accw = daily.accuracy(dw, m, sorted(set(comp + srcs)))
            pn: dict[str, Any] = {}
            for s in sorted(set(comp + srcs)):
                t = daily.bet_table(dw, daily.rule_sides(dw, daily.feature_rule(m, s)))
                pn[s] = {
                    z: daily._drop_series(daily.summarise(t, daily.size(t, z), dd)) for z in ("flat", "edge")
                }
            # the first addendum's pinned rules for this market
            for name, rid in first.items():
                if rid.split("|")[0] == m:
                    t = daily.bet_table(dw, daily.rule_sides(dw, daily._rule_by_id(rid)))
                    pn[f"first:{name}"] = {
                        z: daily._drop_series(daily.summarise(t, daily.size(t, z), dd))
                        for z in ("flat", "edge")
                    }
            # served as served (every key / point, stored units)
            role = "point" if m == "moneyline" else "key"
            k = daily._win(
                j[(j["role"] == role) & (j["market_type"] == m)].reset_index(drop=True), "game_day", f
            )
            k = k.reset_index(drop=True)
            sel = k["selection"].str.lower().to_numpy()
            side = np.where(np.isin(sel, ["home", "over"]), 1.0, -1.0)
            t = daily.bet_table(
                k,
                {
                    "side": side,
                    "ask": k["ask"].to_numpy(float),
                    "p_side": np.full(len(k), np.nan),
                    "edge": k["edge"].to_numpy(float),
                },
            )
            t["units_stored"] = k.set_index("pick_id").loc[t["pick_id"], "units_stored"].to_numpy(float)
            pn["served_as_served"] = {
                "flat": daily._drop_series(daily.summarise(t, daily.size(t, "flat"), dd)),
                "edge": daily._drop_series(daily.summarise(t, daily.size(t, "edge", "units_stored"), dd)),
            }
            rec[w] = {"accuracy": accw, "pnl": pn}
        rec["paired_vs_control_test"] = {
            s: daily.feature_pnl(
                daily._win(d, "game_day", wins["test"]).reset_index(drop=True),
                m,
                s,
                [x for x in days_all if wins["test"](x)],
            )["diff_daily"]
            for s in srcs
        }
        res["by_market"][m] = rec
    # Holm over the K pinned members on test-day accuracy
    ps, names = [], []
    for m in daily.MARKETS:
        for p in add["picks"].get(m, []):
            s = add["sources"][p]
            a_ = res["by_market"][m].get("test", {}).get("accuracy", {}).get(s, {})
            key = "d_brier" if m == "moneyline" else "d_mae"
            ps.append(a_.get(key, {}).get("p_two_sided"))
            names.append((m, p, s, a_.get(key, {}).get("n_days")))
    hp = core.holm(ps)
    res["family"] = [
        {
            "market": m,
            "pick": p,
            "source": s,
            "p_two_sided": q,
            "holm_p": h,
            "n_days": nd,
            "verdict": "INSUFFICIENT-N"
            if (nd or 0) < daily.N_MIN_DATES
            else ("IMPROVES-ACCURACY" if h is not None and h < 0.05 else "NO-DIFFERENCE"),
        }
        for (m, p, s, nd), q, h in zip(names, ps, hp, strict=True)
    ]
    daily.write_json(RESULT2, res)
    print(json.dumps(res["family"], indent=1))
    return 0


STAGES = {
    "build": cmd_build,
    "coverage": cmd_coverage,
    "discover": cmd_discover,
    "pin": cmd_pin,
    "verify-pin": cmd_verify_pin,
    "read": cmd_read,
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=sorted(STAGES))
    p.add_argument("--ledgers-db", default=str(fw.DEFAULT_LEDGER))
    p.add_argument("--allow-2027-history", action="store_true")
    p.add_argument("--allow-second-look", action="store_true")
    a = p.parse_args(argv)
    return STAGES[a.stage](a)


if __name__ == "__main__":
    raise SystemExit(main())
