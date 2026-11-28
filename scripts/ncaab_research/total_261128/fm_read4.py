"""ONE pre-registered read with the NEW DATA (polls, head coach, previous-game starters, roster), on the same settled
2026-27 games and cohort as reads 1-3: ACCURACY and PnL / win rate (operator request) for production as served,
production every game, every earlier atlas arm, and D3 = atlas engine + the new prior-season-testable data (polls,
prior-season coach change; fitted on <= 2025-26 only, NOT adopted: no feature passed its gate). Research only.

    python fm_read4.py build --allow-2027-history   # outcome-free: new-data columns at each decision, D3, strata
    python fm_read4.py pin                          # addendum + LF content sha (commit before the read)
    python fm_read4.py read --allow-2027-outcomes   # the ONE logged read (own log) + per-game export
    python fm_read4.py render                       # DESCRIPTIVE per-game doc from the saved CSV (no re-join)

2026-27-only data cannot be fitted on prior seasons, and fitting it on 2026-27 outcomes is not allowed, so it enters
only as PRE-REGISTERED STRATA (each model's accuracy and PnL inside fixed groups, no coefficient):
    starters  previous-game starters known for both teams (PIT: that game's tip + 6 h <= decision); "lineup change" =
              either team started 2+ different players in its last game than in the game before
    roster    2026-27 roster mean height difference (home - away; total: sum) terciles: NON-POINT-IN-TIME (snapshot
              taken 2026-11-28, after every cohort decision), labelled sensitivity only
    referees  previous-game crew known (coverage only; any crew effect needs a fitted coefficient)
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
from pathlib import Path
from typing import Any

import fm_common as c
import fm_compare as fcmp
import fm_engine_freeze as fez
import fm_newdata as nd
import fm_pnl as fp
import fm_pnl_export as fx
import fm_read3 as r3
import numpy as np
import pandas as pd

fw = c.fw
FRAME = c.DATA / "read4_frame.parquet"
COVERAGE = c.OUT / "read4_coverage.json"
ADD = c.HERE / "addendum_read4_261128.json"
ADD_STAMP = c.HERE / "addendum_read4_261128.sha256"
ADD_REL = "scripts/ncaab_research/total_261128/addendum_read4_261128.json"
STAMP_REL = "scripts/ncaab_research/total_261128/addendum_read4_261128.sha256"
COV_REL = "outputs/ncaab/total_261128/read4_coverage.json"
READ_LOG = c.OUT / "read4_log.jsonl"
RESULT = c.OUT / "read4_result.json"
PER_GAME = c.OUT / "read4_per_game.csv"
GAMES_DOC = c.REPO / "outputs" / "ncaab" / "ncaab_atlas_newdata_games_261128.md"
ARMS = ("A", "B", "C", "D", "D2", "D3")
ARM_NAME = {"A": "A served", "B": "B prod every game", "C": "C atlas pinned", "D": "D old engine",
            "D2": "D2 fixed engine", "D3": "D3 engine + new data"}  # fmt: skip
MARKETS = ("total", "spread", "moneyline")
FAMILY = tuple((m, k) for k in ("acc", "pnl") for m in MARKETS)
N_MIN_DATES = 10
SWAP_SEEDS = tuple(range(1, 21))


# ============================================================================================ outcome-free build
def d3_predict(x: pd.DataFrame, fit: dict[str, Any]) -> pd.DataFrame:
    g = x.copy()
    g["t_pt_l5_r0.8_h30"], g["m_kf_p16_q0.02"], g["n_min_e"] = g["E_total"], g["E_margin"], g["n_min_atlas"]
    out = pd.DataFrame(index=x.index, data={"d3_mean": np.nan, "d3_sd": np.nan, "d3_p": np.nan})
    for m in MARKETS:
        k = (g["market_type"] == m) & g["E_total"].notna() & g["E_margin"].notna()
        if not k.any():
            continue
        h = g[k]
        comp = fit["markets"]["total" if m == "total" else "spread"]
        mean = fez.ridge_predict(comp["ridge"], h)
        s = np.exp(
            np.clip(
                fez.sd_Z(h, mean, "total" if m == "total" else "spread") @ np.asarray(comp["sd_gamma"]), -5, 5
            )
        )
        if m == "moneyline":
            ml = fit["markets"]["spread"]["moneyline"]
            p = c.ncdf((ml["a"] + mean) / (ml["kappa"] * s))
        else:
            p = c.ncdf((mean - h["price_line"].to_numpy(float)) / s)
        out.loc[k, "d3_mean"], out.loc[k, "d3_sd"], out.loc[k, "d3_p"] = mean, s, p
    return out


def strata(x: pd.DataFrame, home: np.ndarray, away: np.ndarray) -> pd.DataFrame:
    facts = [f for f in nd._rows("game_facts.jsonl") if f.get("source") == "summary"]
    lfacts = [f for f in nd._rows("game_facts.jsonl") if f.get("source") == "local_player_box"]
    by_team: dict[str, list] = {}
    for f in lfacts + facts:
        st = f.get("starters")
        st = ast.literal_eval(st) if isinstance(st, str) else (st or {})
        for t in (str(f.get("home_team_id")), str(f.get("away_team_id"))):
            if st.get(t):
                by_team.setdefault(t, []).append(
                    (nd_pit_time(f["event_start_utc"]), str(f["event_id"]), set(st[t]))
                )
    crews: dict[str, list] = {}
    for f in facts:
        if f.get("officials") and f["officials"] not in ("[]", ""):
            for t in (str(f.get("home_team_id")), str(f.get("away_team_id"))):
                crews.setdefault(t, []).append(nd_pit_time(f["event_start_utc"]))
    heights: dict[str, float] = {}
    for r in nd._rows("rosters.jsonl"):
        if int(r["season_year"]) == 2027:
            hs = [a.get("height_in") for a in nd._lst(r.get("athletes")) if a.get("height_in")]
            if hs:
                heights[str(r["team_id"])] = float(np.mean(hs))
    buf = nd.nd_pit.EVENT_FACT_BUFFER
    rows = []
    for r, h, a in zip(x.itertuples(), home, away, strict=True):
        t = nd.nd_pit.parse_utc(r.created_at_utc)
        rec: dict[str, Any] = {}
        known, change = True, False
        for team in (h, a):
            past = sorted(
                (z for z in by_team.get(team, []) if z[0] + buf <= t and z[1] != str(r.espn_event_id)),
                key=lambda z: z[0],
            )
            if len(past) < 2:  # a lineup change needs the team's last two earlier games
                known = False
                continue
            if len(past) >= 2 and len(past[-1][2] - past[-2][2]) >= 2:
                change = True
        rec["s_starters"] = "unknown" if not known else ("lineup_change" if change else "same_lineup")
        rec["s_crew_known"] = all(any(z + buf <= t for z in crews.get(team, [])) for team in (h, a))
        hh, ha = heights.get(h), heights.get(a)
        rec["roster_ht_diff"] = None if hh is None or ha is None else hh - ha
        rec["roster_ht_sum"] = None if hh is None or ha is None else hh + ha
        rows.append(rec)
    s = pd.DataFrame(rows, index=x.index)
    for m, col in (("spread", "roster_ht_diff"), ("moneyline", "roster_ht_diff"), ("total", "roster_ht_sum")):
        k = (x["market_type"] == m) & s[col].notna()
        s.loc[k, "s_roster_NONPIT"] = pd.qcut(s.loc[k, col], 3, labels=["low", "mid", "high"]).astype(str)
    return s


def nd_pit_time(s: str) -> Any:
    return nd.nd_pit.parse_utc(s)


def cmd_build(a: argparse.Namespace) -> int:
    fw.require_opt_in(a.allow_2027_history, "2026-27 prior-game history and new pre-game data (read-4 build)")
    x = pd.read_parquet(r3.FRAME)
    lib = pd.read_parquet(r3.LIBF)
    fit = c.read_json(nd.D3_FIT)
    need = sorted(
        {k for m in ("spread", "total") for k in fit["markets"][m]["ridge"]["cols"]} - set(x.columns)
    )
    x = x.merge(lib[["pick_id", *[k for k in need if k in lib.columns]]], on="pick_id", how="left")
    rev = x["espn_reversed"].astype("boolean").fillna(False).astype(bool).to_numpy()
    home = np.where(rev, x["espn_away_team_id"].astype(str), x["espn_home_team_id"].astype(str))
    away = np.where(rev, x["espn_home_team_id"].astype(str), x["espn_away_team_id"].astype(str))
    base = pd.DataFrame({"season": 2027, "home_team_id": home, "away_team_id": away, "n_min": x["n_min_atlas"].to_numpy(float),
                         "created_at_utc": x["created_at_utc"].to_numpy()})  # fmt: skip
    newc = nd.add_columns(base, "created_at_utc", nd.load_polls(), nd.load_coaches())
    fcols = [k for k in newc.columns if k.startswith(("f:", "nd_"))]
    x = pd.concat([x, newc[fcols].set_index(x.index)], axis=1)
    for k in need:
        if k not in x.columns:
            x[k] = np.nan
    x = pd.concat([x, d3_predict(x, fit), strata(x, home, away)], axis=1)
    neu = x["espn_neutral"].astype("boolean").fillna(False).astype(bool).to_numpy()
    x.loc[rev & ~neu, ["d3_mean", "d3_sd", "d3_p"]] = np.nan
    x["side_D3"] = fp.side_from(x["d3_p"].to_numpy(float))
    ask = np.where(x["side_D3"] > 0, x["ask_h"], np.where(x["side_D3"] < 0, x["ask_a"], np.nan)).astype(float)
    x["ask_D3"] = ask
    x.loc[~np.isfinite(ask), "side_D3"] = 0.0
    keep = [k for k in x.columns if not k.startswith(("n1_", "n2_", "n3_", "n4_", "n5_", "n6_", "n9_", "n10_", "n11_",
                                                      "v1_", "v2_", "v3_", "v4_", "v5_", "v6t", "v7r", "v8_"))]  # fmt: skip
    x = x[keep]
    x.to_parquet(FRAME, index=False)
    cov: dict[str, Any] = {"outcome_free": True, "frame_content_sha": fcmp.frame_sha(pd.read_parquet(FRAME)),
                           "read3_frame_content_sha": fcmp.frame_sha(pd.read_parquet(r3.FRAME)),
                           "d3_fit_sha256": c.json_sha(nd.D3_FIT), "markets": {}}  # fmt: skip
    for m in MARKETS:
        z = x[x["market_type"] == m]
        both = (z["side_D3"] != 0) & (z["side_B"] != 0)
        cov["markets"][m] = {
            "games": len(z), "d3_called": int(z["d3_p"].notna().sum()),
            "poll_known": float(z["f:ap_pts_diff"].notna().mean()), "coach2_known": float(z["f:coach2_diff"].notna().mean()),
            "starters": z["s_starters"].value_counts().to_dict(), "crew_known": float(z["s_crew_known"].mean()),
            "roster_NONPIT_known": float(z["s_roster_NONPIT"].notna().mean()),
            "opposite_D3_vs_B": float((z.loc[both, "side_D3"] != z.loc[both, "side_B"]).mean()) if both.any() else None,
            "opposite_D3_vs_D2": float((z["side_D3"] != z["side_D2"]).mean()),
            "d3_minus_d2_mean_abs": float((z["d3_mean"] - z["d2_mean"]).abs().mean()),
        }  # fmt: skip
    c.write_json(COVERAGE, cov)
    for m, v in cov["markets"].items():
        print(m, v)
    return 0


# ============================================================================================ pin / guard / log
def build_addendum() -> dict[str, Any]:
    cov = c.read_json(COVERAGE)
    return {
        "id": "ncaab-atlas-newdata-read-261128",
        "spec_line_anchored_sha256": c.json_sha(fez.fmm.SPEC_PATH), "spec_engine_sha256": c.json_sha(fez.SPEC2),
        "d3_fit_sha256": c.json_sha(nd.D3_FIT), "newdata_discovery_sha256": c.json_sha(nd.OUT),
        "frame_content_sha": cov["frame_content_sha"], "coverage_sha256": c.json_sha(COVERAGE),
        "cohort": "same game keys as addenda e29e6632c705 / d1c62d41f4c1 / 54da960d140e",
        "arms": {"A": "served selection", "B": "served side every game", "C": "atlas as pinned (moneyline)",
                 "D": "atlas old engine-only (f8e672e28ce1)", "D2": "atlas fixed engine-only (dc287c08befd)",
                 "D3": "atlas engine + polls + prior-season coach change (fit <= 2025-26; NOT adopted)"},
        "finals": "as read 3: ledger settled score and / or ESPN box, both teams > 0; exclusions reported",
        "pricing_grading": "as fm_pnl.py; flat 1U; real ask, proxy and combined",
        "family": {"K": len(FAMILY), "members": [f"{m}: D3 vs served {k}" for m, k in FAMILY],
                   "correction": "Holm, two-sided; date-clustered bootstrap",
                   "labels": f"INSUFFICIENT-N under {N_MIN_DATES} dates; IMPROVES-ACCURACY / BETTER, WORSE, NO-DIFFERENCE"},
        "strata_preregistered": {"starters": "unknown / same_lineup / lineup_change (2+ different starters, either team)",
                                 "crew_known": "both teams' previous-game crew known (coverage only)",
                                 "roster_NONPIT": "height-difference terciles from the 2026-11-28 snapshot (NOT point-in-time)",
                                 "metrics": "each arm's MAE / log-loss and flat PnL per stratum; descriptive, no Holm"},
        "null_check": {"plumbing": "A-D2 per-game results equal read3_per_game.csv on every game (4-dp precision)",
                       "orientation": "corr(actual, priced line) > 0.3", "false_positive": "per-game swap null, 20 seeds, stop above 10%"},
        "read_log": "outputs/ncaab/total_261128/read4_log.jsonl",
        "days": "all PROVISIONAL; the same games were read by reads 1-3",
        "coverage": cov["markets"],
    }  # fmt: skip


def cmd_pin(_a: argparse.Namespace) -> int:
    c.write_json(ADD, build_addendum())
    sha = c.json_sha(ADD)
    ADD_STAMP.write_text(f"{sha}  addendum_read4_261128.json\n", encoding="utf-8", newline="\n")
    print(sha)
    return 0


def _git(args: list[str]) -> bool:
    return subprocess.run(["git", *args], cwd=c.REPO, capture_output=True, check=False).returncode == 0


def guard(git: Any = _git) -> str:
    sha = c.json_sha(ADD)
    if sha != ADD_STAMP.read_text(encoding="utf-8").split()[0]:
        c.refuse("read-4 addendum differs from its stamp")
    a = c.read_json(ADD)
    if a["coverage_sha256"] != c.json_sha(COVERAGE) or a["frame_content_sha"] != fcmp.frame_sha(
        pd.read_parquet(FRAME)
    ):
        c.refuse("frame or coverage changed after the pin")
    if a["d3_fit_sha256"] != c.json_sha(nd.D3_FIT) or a["spec_engine_sha256"] != c.json_sha(fez.SPEC2):
        c.refuse("a fit or spec changed after the pin")
    if git is not None:
        for rel in (ADD_REL, STAMP_REL, COV_REL):
            if not git(["ls-files", "--error-unmatch", rel]) or not git(
                ["diff", "--quiet", "HEAD", "--", rel]
            ):
                c.refuse(f"{rel} is not committed clean")
    return sha


def read_logged(sha: str, path: Path | None = None) -> bool:
    return any(r.get("addendum_sha256") == sha for r in c.read_jsonl(path or READ_LOG))


def append_read_line(sha: str, path: Path | None = None) -> None:
    p = path or READ_LOG
    if read_logged(sha, p):
        c.refuse("the one read-4 for this addendum is already logged")
    c.append_jsonl(p, [{"addendum_sha256": sha, "read_at_utc": c.utc_now().isoformat(timespec="seconds"),
                        "fm_read4_py_sha256": fw.sha_file(Path(__file__))}])  # fmt: skip


# ============================================================================================ scoring
def acc_arms(y: pd.DataFrame, m: str) -> dict[str, Any]:
    out: dict[str, Any] = {"games": len(y), "dates": int(y["game_day"].nunique())}
    cols = {"served": ("mu", "scale", "p_served"), "atlas_line": ("atlas_point", "atlas_sd", "atlas_prob"),
            "D": ("d_mean", "d_sd", "d_p"), "D2": ("d2_mean", "d2_sd", "d2_p"), "D3": ("d3_mean", "d3_sd", "d3_p")}  # fmt: skip
    if m == "moneyline":
        o = np.where(y["actual_margin"] > 0, 1.0, np.where(y["actual_margin"] < 0, 0.0, np.nan))
        k = ~np.isnan(o)
        for name, (_mu, _sd, pc) in cols.items():
            p = y[pc].to_numpy(float)[k]
            out[name] = {"log_loss": float(c.logloss(p, o[k]).mean()), "brier": float(((p - o[k]) ** 2).mean()),
                         "winner_correct_pct": float(100 * ((p > 0.5) == (o[k] == 1)).mean())}  # fmt: skip
        return out
    act = y["actual_total" if m == "total" else "actual_margin"].to_numpy(float)
    L = y["price_line"].to_numpy(float)
    ol = np.where(act > L, 1.0, np.where(act < L, 0.0, np.nan))
    kl = ~np.isnan(ol)
    for name, (mu, _sd, pc) in cols.items():
        e = act - y[mu].to_numpy(float)
        p = y[pc].to_numpy(float)
        rec = {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e**2).mean())), "bias": float(e.mean())}
        if name != "served":  # served p is at the served row's line, not the priced line
            rec["line_event_brier"] = float(((p[kl] - ol[kl]) ** 2).mean())
        if m == "spread":
            mm = y[mu].to_numpy(float)
            w = (act != 0) & (mm != 0)
            rec["winner_correct_pct"] = float(100 * ((act[w] > 0) == (mm[w] > 0)).mean())
        out[name] = rec
    return out


def family(j: pd.DataFrame, graded: dict, swap: np.random.Generator | None = None) -> list[dict[str, Any]]:
    import core

    rows = []
    for m, kind in FAMILY:
        y = j[(j["market_type"] == m) & j["pts_home"].notna() & j["d3_mean"].notna()].reset_index(drop=True)
        if kind == "acc":
            yy = y.assign(
                d2_mean=y["d3_mean"], d2_p=y["d3_p"]
            )  # r3.acc_diff compares served with the d2 columns
            b = r3.acc_diff(yy, m, swap)
        else:
            b = r3.pnl_diff(y, graded[(m, "D3")], graded[(m, "B")], swap)
        rows.append({"market": m, "kind": kind, "point": b["point"], "ci95": b["ci95"], "p_two_sided": b["p_two_sided"],
                     "n_days": b["n_days"], "n": b["n"]})  # fmt: skip
    for r, h in zip(rows, core.holm([r["p_two_sided"] for r in rows]), strict=True):
        r["holm_p"] = h
        if r["n_days"] < N_MIN_DATES:
            r["label"] = "INSUFFICIENT-N"
        elif h < 0.05:
            good = r["point"] > 0
            r["label"] = (
                ("IMPROVES-ACCURACY" if good else "WORSE")
                if r["kind"] == "acc"
                else ("BETTER" if good else "WORSE")
            )
        else:
            r["label"] = "NO-DIFFERENCE"
    return rows


def per_game_rows(j: pd.DataFrame, graded: dict) -> pd.DataFrame:
    names = fx.short_names()
    rows = []
    for r in j.itertuples():
        m = r.market_type
        rec: dict[str, Any] = {"market": m, "date": r.game_day,
                               "game": f"{names.get(fw.norm_name(r.away_team), r.away_team)} @ {names.get(fw.norm_name(r.home_team), r.home_team)}",
                               "line": None if m == "moneyline" else r.price_line, "price_basis": r.price_basis,
                               "final": None if pd.isna(r.pts_home) else f"{int(r.pts_away)}-{int(r.pts_home)}",
                               "final_source": r.final_source,
                               "actual": None if pd.isna(r.pts_home) else (r.actual_total if m == "total" else r.actual_margin),
                               "served_mean": r.mu if m != "moneyline" else None, "D2_mean": r.d2_mean, "D3_mean": r.d3_mean,
                               "starters": r.s_starters, "roster_NONPIT": r.s_roster_NONPIT}  # fmt: skip
        p_home = {"A": r.p_served, "B": r.p_served, "C": r.atlas_prob if m == "moneyline" else np.nan, "D": r.d_p,
                  "D2": r.d2_p, "D3": r.d3_p}  # fmt: skip
        for arm in ARMS:
            s = getattr(r, f"side_{arm}")
            g = graded[(m, arm)]
            hit = g[g["pick_id"] == r.pick_id]
            ph = p_home[arm]
            rec[f"{arm}_side"] = fx.side_label(m, s)
            rec[f"{arm}_p_side_pct"] = None if s == 0 or pd.isna(ph) else 100 * (ph if s > 0 else 1 - ph)
            rec[f"{arm}_price_pct"] = None if s == 0 else 100 * getattr(r, f"ask_{arm}")
            if len(hit):
                w = hit["won"].iloc[0]
                rec[f"{arm}_result"] = "P" if pd.isna(w) else ("W" if w == 1 else "L")
                rec[f"{arm}_net_u"] = round(float(hit["pnl"].iloc[0]), 4)
            else:
                rec[f"{arm}_result"] = "no bet" if s == 0 else "excluded"
                rec[f"{arm}_net_u"] = None
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(["market", "date", "game"]).reset_index(drop=True)


def plumbing(pg: pd.DataFrame) -> dict[str, Any]:
    old = pd.read_csv(r3.PER_GAME)
    m = pg.merge(old, on=["market", "date", "game"], suffixes=("", "_old"))
    out: dict[str, Any] = {"rows": len(m), "arms": {}}
    for arm in ("A", "B", "C", "D", "D2"):
        r1, r2 = m[f"{arm}_result"].astype(str), m[f"{arm}_result_old"].astype(str)
        du = (m[f"{arm}_net_u"].fillna(0) - m[f"{arm}_net_u_old"].fillna(0)).abs()
        out["arms"][arm] = {
            "result_mismatches": int((r1 != r2).sum()),
            "net_u_mismatches_gt_1e-4": int((du > 1e-4).sum()),
        }
    out["clean"] = all(
        v["result_mismatches"] == 0 and v["net_u_mismatches_gt_1e-4"] == 0 for v in out["arms"].values()
    )
    return out


def strata_tables(j: pd.DataFrame, pg: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for col in ("starters", "roster_NONPIT"):
        out[col] = {}
        for m in MARKETS:
            x = pg[(pg["market"] == m) & pg["final"].notna()]
            out[col][m] = {}
            for g, gg in x.groupby(x[col].fillna("unknown")):
                rec: dict[str, Any] = {"games": len(gg)}
                for arm in ARMS:
                    rec[f"{arm}_net_u"] = float(gg[f"{arm}_net_u"].fillna(0).sum())
                if m != "moneyline":
                    a = gg["actual"].astype(float)
                    rec["served_mae"] = float((a - gg["served_mean"]).abs().mean())
                    rec["D2_mae"] = float((a - gg["D2_mean"]).abs().mean())
                    rec["D3_mae"] = float((a - gg["D3_mean"]).abs().mean())
                    rec["line_mae"] = float((a - gg["line"]).abs().mean())
                out[col][m][str(g)] = rec
    return out


def cmd_read(a: argparse.Namespace) -> int:
    fw.require_opt_in(a.allow_2027_outcomes, "2026-27 target-game outcomes (read 4, new data)")
    sha = guard()
    append_read_line(sha)
    x = pd.read_parquet(FRAME)
    j, rep = r3.validated_join(x, True)
    graded = {(m, arm): fp.grade(j[j["market_type"] == m], arm) for m in MARKETS for arm in ARMS}
    res: dict[str, Any] = {"addendum_sha256": sha, "finals": rep, "accuracy": {}, "pnl": {}}
    for m in MARKETS:
        y = j[(j["market_type"] == m) & j["pts_home"].notna() & j["d3_mean"].notna()].reset_index(drop=True)
        res["accuracy"][m] = acc_arms(y, m)
        res["pnl"][m] = {arm: {b: fp.stats(graded[(m, arm)] if b == "combined" else graded[(m, arm)][graded[(m, arm)]["price_basis"] == b])
                               for b in ("combined", "real_ask", "proxy")} for arm in ARMS}  # fmt: skip
    res["family"] = family(j, graded)
    pg = per_game_rows(j, graded)
    pg.to_csv(PER_GAME, index=False, lineterminator="\n", float_format="%.4f")
    res["strata"] = strata_tables(j, pd.read_csv(PER_GAME))
    pl = plumbing(pd.read_csv(PER_GAME))
    corr = {m: float(np.corrcoef(j.loc[(j["market_type"] == m) & j["pts_home"].notna(), "actual_total" if m == "total" else "actual_margin"],
                                 j.loc[(j["market_type"] == m) & j["pts_home"].notna(), "price_line"])[0, 1]) for m in ("total", "spread")}  # fmt: skip
    swaps = [[f"{r['market']}:{r['kind']}" for r in family(j, graded, np.random.default_rng(4000 + s)) if r["holm_p"] < 0.05]
             for s in SWAP_SEEDS]  # fmt: skip
    share = sum(len(s) for s in swaps) / (len(SWAP_SEEDS) * len(FAMILY))
    res["null_check"] = {"plumbing": pl, "orientation_corr": corr, "swap_share_holm_sig": share,
                         "stop": (not pl["clean"]) or min(corr.values()) <= 0.3 or share > 0.10}  # fmt: skip
    c.write_json(RESULT, res)
    print("read logged", sha[:12], "null STOP" if res["null_check"]["stop"] else "null ok", json.dumps(pl))
    for r in res["family"]:
        print(r)
    return 0


def cmd_render(_a: argparse.Namespace) -> int:
    pg = pd.read_csv(PER_GAME)
    L = ["# ncaab-atlas with the new data vs production: every game, side by side, 2026-11-28", "",
         ("Written for Vincent. DESCRIPTIVE: the games behind the one logged read under the read-4 addendum "
          "(`ncaab_atlas_newdata_261128.md`), from `outputs/ncaab/total_261128/read4_per_game.csv`. Arm cells: side, the "
          "model's probability for that side, price paid in cents, W/L/P, net U (flat 1U of cost at ask + fee). Spread "
          "line = home margin to beat; final = away-home. D3 = atlas engine + polls + prior-season coach change "
          "(fitted on prior seasons, not adopted). Every day PROVISIONAL."), ""]  # fmt: skip
    for m in MARKETS:
        x = pg[pg["market"] == m]
        L += [f"## {m.capitalize()}", ""]
        opp = x[(x["B_side"] != "-") & (x["D3_side"] != "-") & (x["B_side"] != x["D3_side"])]
        g = opp[opp["B_result"].isin(["W", "L", "P"])]
        L += [f"### Atlas with new data (D3) and production (B) on opposite sides: {len(opp)} games", "",
              (f"Production right on **{int((g['B_result'] == 'W').sum())}**, atlas D3 on **{int((g['D3_result'] == 'W').sum())}**. "
               f"Net U here: production {r3._u(g['B_net_u'].sum())}, atlas D3 {r3._u(g['D3_net_u'].sum())}."), "",
              "| Date | Game | Line | Price | Final | Actual | Prod mean | D3 mean | Production (B) | Atlas D3 | Right |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for _i, r in opp.iterrows():
            right = {"W": "production", "L": "atlas", "P": "push"}.get(r["B_result"], "excluded")
            fin = r["final"] if isinstance(r["final"], str) else ""
            L.append(f"| {r['date'][5:]} | {r['game']} | {r3._f(r['line'])} | {r['price_basis']} | {fin} | {r3._f(r['actual'], 0)} | "
                     f"{r3._f(r['served_mean'])} | {r3._f(r['D3_mean'])} | {r3._cell(r, 'B')} | {r3._cell(r, 'D3')} | {right} |")  # fmt: skip
        L += ["", "### Cumulative net U by date (flat 1U)", "", "| Date | Games | " + " | ".join(ARM_NAME[a] for a in ARMS) + " |",
              "|---|---|" + "---|" * len(ARMS)]  # fmt: skip
        cum = dict.fromkeys(ARMS, 0.0)
        for d, gg in x.groupby("date"):
            for arm in ARMS:
                cum[arm] += float(gg[f"{arm}_net_u"].fillna(0).sum())
            cells = " | ".join(
                "no bets" if (x[f"{arm}_side"] == "-").all() else r3._u(cum[arm]) for arm in ARMS
            )
            L.append(f"| {d[5:]} | {len(gg)} | {cells} |")
        L += ["", f"### Every game ({len(x)})", "",
              "| Date | Game | Line | Price | Final | Actual | " + " | ".join(ARM_NAME[a] for a in ARMS) + " |",
              "|---|---|---|---|---|---|" + "---|" * len(ARMS)]  # fmt: skip
        for _i, r in x.iterrows():
            fin = r["final"] if isinstance(r["final"], str) else "no final"
            L.append(f"| {r['date'][5:]} | {r['game']} | {r3._f(r['line'])} | {r['price_basis']} | {fin} | {r3._f(r['actual'], 0)} | "
                     + " | ".join(r3._cell(r, arm) for arm in ARMS) + " |")  # fmt: skip
        L.append("")
    GAMES_DOC.write_text("\n".join(L), encoding="utf-8", newline="\n")
    print(GAMES_DOC, len(pg))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").add_argument("--allow-2027-history", action="store_true")
    sub.add_parser("pin")
    sub.add_parser("read").add_argument("--allow-2027-outcomes", action="store_true")
    sub.add_parser("render")
    a = p.parse_args(argv)
    return {"build": cmd_build, "pin": cmd_pin, "read": cmd_read, "render": cmd_render}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
