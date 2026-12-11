"""NCAAB spread and total round two (quick 261208-n10): pin v9, then six candidates on past seasons.

Rules are in ``.planning/quick/261208-n10-ncaab-v10/261208-n10-PLAN.md``. Development evidence only. No
2026-27 outcome is read: the line-timing stage takes lines from the outcome-free v9 frames and the ledger's
pre-game columns. Run one stage at a time with the single-thread environment prefix.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
for extra in (REPO / "src", REPO / "scripts", REPO / "scripts" / "ncaab_research"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import eval_spread_v9 as sp
import eval_total_v9 as tv
import ncaab_espn_lines as espn

from model_prediction.models import ncaab_spread_v8 as v8mod

SPREAD_OUT = REPO / "outputs" / "ncaab" / "spread_v10"
TOTAL_OUT = REPO / "outputs" / "ncaab" / "total_v10"
ESPN_2027_PATH = SPREAD_OUT / "espn_lines_2027.jsonl"
LEDGER = Path("E:/model-prediction-runtime/ledgers/ledgers.db")

FOLDS = (2023, 2024, 2025, 2026)
MIN_GAIN = 0.02
MIN_NONNEG_FOLDS = 3
BIAS_SLACK = 0.15
EARLY_NMIN = 8
LAMBDA_KILL = 0.6
T3_SLACK = 0.005
PIN_TOL = 0.0005
PIN_ROW_TOL = 1e-6

rmse = sp.rmse


def write_json(path: Path, payload: Any) -> None:
    sp.write_json(path, payload)
    print(json.dumps(payload, indent=1))


# ------------------------------------------------------------------------------------------------ frames
def spread_frame() -> tuple[pd.DataFrame, np.ndarray]:
    """All five seasons (2022 is training only) and the 63-column matrix."""
    df = sp.load_frame()
    return df, sp.matrix(df)


def spread_control(df: pd.DataFrame, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raw = sp.core_oof(df, x, sp.constant_alpha())
    return raw, sp.walk_line(df, raw, "constant")[0]


def total_parts() -> dict[str, Any]:
    df, x, x_alt = tv.load_frame()
    diag = json.loads(tv.DIAG_PATH.read_text(encoding="utf-8"))
    anchor = df["alt_anchor"].to_numpy(float)
    k = tv.tracker_k_by_season(diag["tracker"])
    raw = tv.market_free(df, x, x_alt, prior_anchor=True, hgb=False, k_by_season=k)
    mu = tv.walk_forward_line(df, x_alt, anchor, raw, "constant")[0]
    return {"df": df, "x": x, "x_alt": x_alt, "anchor": anchor, "raw": raw, "mu": mu}


# ------------------------------------------------------------------------------------------------ pass rule
def judge(
    df: pd.DataFrame,
    control: np.ndarray,
    cand: np.ndarray,
    prob_control: np.ndarray,
    prob_cand: np.ndarray,
    hit: np.ndarray,
    *,
    bar: float = MIN_GAIN,
    folds: Sequence[int] = FOLDS,
) -> dict[str, Any]:
    """Plan rules 1-4 (rule 6 when ``folds`` has two seasons). ``hit`` is NaN where the event is undefined."""
    season, y = df["season"].to_numpy(), df["y"].to_numpy(float)
    n_min = df["n_min"].to_numpy(float)
    pool = np.isin(season, folds) & ~np.isnan(control) & ~np.isnan(cand)

    def gain(m: np.ndarray) -> float:
        return rmse((y - control)[m]) - rmse((y - cand)[m])

    by_fold = {str(s): gain(pool & (season == s)) for s in folds}
    boot = sp.paired_gains(df["game_date"].to_numpy(str)[pool], y[pool], control[pool], cand[pool])
    bias_excess = {
        str(s): abs(float(np.mean((cand - y)[pool & (season == s)])))
        - abs(float(np.mean((control - y)[pool & (season == s)])))
        for s in folds
    }
    ll = pool & ~np.isnan(hit) & ~np.isnan(prob_control) & ~np.isnan(prob_cand)

    def log_loss(p: np.ndarray) -> float:
        return float(np.mean(-(hit[ll] * np.log(p[ll]) + (1.0 - hit[ll]) * np.log(1.0 - p[ll]))))

    nonneg = sum(g >= 0 for g in by_fold.values())
    out = {
        "n": int(pool.sum()),
        "control_rmse": rmse((y - control)[pool]),
        "candidate_rmse": rmse((y - cand)[pool]),
        "gain": gain(pool),
        "ci95": boot["rmse_gain"]["ci95"],
        "mae_gain": boot["mae_gain"]["point"],
        "gain_by_fold": by_fold,
        "gain_2025_2026": gain(pool & np.isin(season, (2025, 2026))),
        "gain_early": gain(pool & (n_min < EARLY_NMIN)),
        "bias_excess_by_fold": bias_excess,
        "log_loss_control": log_loss(prob_control),
        "log_loss_candidate": log_loss(prob_cand),
    }
    needed = len(folds) if len(folds) == 2 else MIN_NONNEG_FOLDS
    out["rules"] = {
        "1_gain_at_least_bar": bool(out["gain"] >= bar),
        "2_lower_bound_above_0": bool(out["ci95"][0] > 0),
        "3_folds": bool(nonneg >= needed and out["gain_2025_2026"] >= 0),
        "4_early_bias_logloss": bool(
            out["gain_early"] >= 0
            and max(bias_excess.values()) <= BIAS_SLACK
            and out["log_loss_candidate"] <= out["log_loss_control"]
        ),
    }
    out["bar"] = bar
    out["passed"] = bool(all(out["rules"].values()))
    return out


def spread_probs(df: pd.DataFrame, mean: np.ndarray) -> np.ndarray:
    """Walk-forward win probability: one scale multiplier on the v7 scale, df 18, as round one."""
    scale, dof, _ = sp.walk_scale(df, mean, "single", (sp.V8_DF,), ~np.isnan(mean))
    return sp.win_prob(mean, scale, dof)


def spread_judge(df: pd.DataFrame, control: np.ndarray, cand: np.ndarray, **kw: Any) -> dict[str, Any]:
    won = (df["y"].to_numpy(float) > 0).astype(float)
    return judge(df, control, cand, spread_probs(df, control), spread_probs(df, cand), won, **kw)


def total_probs(df: pd.DataFrame, mean: np.ndarray, line: np.ndarray) -> np.ndarray:
    season, y = df["season"].to_numpy(), df["y"].to_numpy(float)
    has = ~np.isnan(line)
    out = np.full(len(df), np.nan)
    for s in FOLDS:
        train = has & (season < s) & ~np.isnan(mean)
        if not train.any():
            continue
        scale = tv.fit_t_scale((y - mean)[train])
        m = has & (season == s)
        out[m] = tv.ou_probs(mean[m], np.full(int(m.sum()), scale), line[m], tv.STUDENT_T_DF)
    return out


def total_judge(
    df: pd.DataFrame, control: np.ndarray, cand: np.ndarray, line: np.ndarray, **kw: Any
) -> dict[str, Any]:
    y = df["y"].to_numpy(float)
    hit = np.where(np.isnan(line) | (y == line), np.nan, (y > line).astype(float))
    return judge(df, control, cand, total_probs(df, control, line), total_probs(df, cand, line), hit, **kw)


# ------------------------------------------------------------------------------------------------ pin
def cmd_pin(_: argparse.Namespace) -> int:
    df, x = spread_frame()
    raw, lined = spread_control(df, x)
    oof = pd.read_parquet(sp.OOF_PATH)
    mine = pd.DataFrame(
        {"event_id": df["event_id"], "raw": raw, "l": lined, "season": df["season"], "y": df["y"]}
    )
    mine = mine[mine["season"].isin(FOLDS)]
    both = oof[["event_id", "v8_raw", "v9L", "line_spread_home"]].merge(
        mine, on="event_id", validate="one_to_one"
    )
    has = both["line_spread_home"].notna().to_numpy()
    e_raw, e_l = (both["y"] - both["raw"]).to_numpy(), (both["y"] - both["l"]).to_numpy()
    folds = {str(s): rmse(e_raw[both["season"].to_numpy() == s]) for s in FOLDS}
    spread = {
        "n": len(both),
        "n_lined": int(has.sum()),
        "rmse_raw": rmse(e_raw),
        "rmse_line_aware": rmse(e_l[has]),
        "rmse_by_fold": folds,
        "max_row_diff_raw": float((both["raw"] - both["v8_raw"]).abs().max()),
        "max_row_diff_line_aware": float((both["l"] - both["v9L"]).abs().max()),
    }
    targets = {"2023": 11.2604, "2024": 11.2537, "2025": 11.3514, "2026": 11.4477}
    spread["passed"] = bool(
        len(both) == 22952
        and int(has.sum()) == 22947
        and abs(spread["rmse_raw"] - 11.3288) <= PIN_TOL
        and abs(spread["rmse_line_aware"] - 11.1784) <= PIN_TOL
        and all(abs(folds[s] - t) <= PIN_TOL for s, t in targets.items())
        and max(spread["max_row_diff_raw"], spread["max_row_diff_line_aware"]) <= PIN_ROW_TOL
    )

    p = total_parts()
    d = p["df"]
    v7_raw = tv.core_oof(d, p["x"], d["anchor"].to_numpy(float), hgb=False)
    keep = d["season"].isin(FOLDS).to_numpy()
    old = pd.read_parquet(tv.OOF_PATH)
    assert list(old["event_id"].astype(str)) == list(d.loc[keep, "event_id"])
    y = old["y"].to_numpy(float)
    has = old["line_total"].notna().to_numpy()
    total = {
        "n": len(old),
        "n_lined": int(has.sum()),
        "rmse_v9_raw": rmse(y - p["raw"][keep]),
        "rmse_v9": rmse((y - p["mu"][keep])[has]),
        "rmse_v7_raw": rmse(y - v7_raw[keep]),
        "rmse_v7_line": rmse((y - old["v7_mu"].to_numpy(float))[has]),
        "max_row_diff_v9_raw": float(np.max(np.abs(p["raw"][keep] - old["v9_raw"]))),
        "max_row_diff_v9": float(np.max(np.abs(p["mu"][keep] - old["v9_mu"]))),
        "max_row_diff_v7_raw": float(np.max(np.abs(v7_raw[keep] - old["v7_raw"]))),
    }
    total["passed"] = bool(
        len(old) == 22964
        and int(has.sum()) == 22951
        and abs(total["rmse_v9_raw"] - 16.8940) <= PIN_TOL
        and abs(total["rmse_v9"] - 16.5064) <= PIN_TOL
        and abs(total["rmse_v7_raw"] - 16.9796) <= PIN_TOL
        and abs(total["rmse_v7_line"] - 16.5188) <= PIN_TOL
        and max(total["max_row_diff_v9_raw"], total["max_row_diff_v9"], total["max_row_diff_v7_raw"])
        <= PIN_ROW_TOL
    )
    write_json(SPREAD_OUT / "pin.json", spread)
    write_json(TOTAL_OUT / "pin.json", total)
    return 0 if spread["passed"] and total["passed"] else 1


# ------------------------------------------------------------------------------------------------ stage 0: lines
def lines_2027() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Served spread and total lines of 2026-27 games from the outcome-free v9 frames."""
    spread = pd.read_parquet(
        sp.PREDICTIONS_PATH, columns=["event_id", "game_date", "away_team", "home_team", "line"]
    )
    total = pd.read_parquet(
        tv.OUT / "compare_inputs" / "frame_a.parquet", columns=["event_id", "game_date", "line"]
    )
    spread["event_id"], total["event_id"] = spread["event_id"].astype(str), total["event_id"].astype(str)
    return spread, total


def cmd_espn(_: argparse.Namespace) -> int:
    """Open and close lines for those games: reuse the archive, fetch the rest into a new file."""
    spread, total = lines_2027()
    wanted = sorted(set(spread.loc[spread["line"].notna(), "event_id"]) | set(total["event_id"]))
    have = espn.read_lines()
    have.update(espn.read_lines(ESPN_2027_PATH) if ESPN_2027_PATH.exists() else {})
    todo = [e for e in wanted if e not in have or have[e].get("no_line_reason") == "fetch_failed"]
    print(f"[espn] wanted {len(wanted)}, to fetch {len(todo)}", flush=True)
    SPREAD_OUT.mkdir(parents=True, exist_ok=True)
    fetcher = espn.Fetcher(espn.DEFAULT_INTERVAL_S)
    with ESPN_2027_PATH.open("a", encoding="utf-8") as out:
        for i, eid in enumerate(todo, start=1):
            rec = fetcher.fetch_event({"event_id": eid, "season_year": 2027})
            out.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
            out.flush()
            if i % 200 == 0:
                print(f"[espn] {i}/{len(todo)} retries={fetcher.retries}", flush=True)
    print("[espn] done")
    return 0


def served_minutes(market: str, spread: pd.DataFrame) -> dict[str, float]:
    """Minutes from the final pre-tip Flat row to tip, per scoreboard event. Pre-game columns only."""
    if market == "spread":
        rows, _ = sp.load_flat_rows(LEDGER, {})
        rows = [r for r in rows if r["market_type"] == "spread" and r["line"] is not None]
        latest, _ = sp.main_line_rows(rows)
    else:
        import sqlite3

        sql = (
            "SELECT created_at_utc, event_start_utc, json_extract(decision_payload_json,'$.home_team'),"
            " json_extract(decision_payload_json,'$.away_team'), pick_id FROM ledger_records WHERE ledger_tier='flat'"
            " AND sport='ncaab' AND market_type='total' AND model_id='ncaab-total-v6' AND event_start_utc >= '2026-07-01'"
            " AND event_start_utc < '2026-12-09' AND status NOT IN ('removed','archived','void','voided')"
        )
        conn = sqlite3.connect(f"file:{LEDGER.as_posix()}?mode=ro", uri=True)
        try:
            fetched = conn.execute(sql).fetchall()
        finally:
            conn.close()
        rows = [
            {"created": c, "start": s, "tip": s, "home": h, "away": a, "pick_id": p}
            for c, s, h, a, p in fetched
            if c and s and h and a and sp.is_pretip(c, s)
        ]
        latest = sp.latest_by_game(rows)
    keys = {
        sp.pair_key(r.game_date, r.home_team, r.away_team): r.event_id for r in spread.itertuples(index=False)
    }
    return {keys[k]: sp.minutes_to_tip(v) for k, v in latest.items() if k in keys}


def lambda_stats(served: np.ndarray, open_: np.ndarray, close: np.ndarray) -> dict[str, float]:
    a, b = served - close, open_ - close
    var = float(np.var(b))
    return {
        "n": len(a),
        "lambda": float(np.cov(a, b, bias=True)[0, 1] / var) if var > 0 else float("nan"),
        "var_ratio_served_over_open": float(np.var(a) / var) if var > 0 else float("nan"),
        "share_open_equals_close": float(np.mean(np.isclose(b, 0.0))),
        "mean_abs_served_minus_close": float(np.mean(np.abs(a))),
        "corr_served_close": float(np.corrcoef(served, close)[0, 1]),
    }


def cmd_lines(_: argparse.Namespace) -> int:
    spread, total = lines_2027()
    records = espn.read_lines()
    records.update(espn.read_lines(ESPN_2027_PATH))
    result: dict[str, Any] = {}
    for market, frame in (("spread", spread[spread["line"].notna()]), ("total", total)):
        minutes = served_minutes(market, spread)
        rows = []
        for r in frame.itertuples(index=False):
            sel = (records.get(r.event_id) or {}).get("selected") or {}
            if market == "spread":
                o, c = sel.get("open_home_spread_line"), sel.get("home_spread_line")
                o, c = (None if o is None else -float(o)), (None if c is None else -float(c))
            else:
                o, c = sel.get("open_total_line"), sel.get("total_line")
            if o is None or c is None:
                continue
            rows.append((float(r.line), float(o), float(c), minutes.get(r.event_id, np.nan)))
        a = np.array(rows, dtype=float)
        out: dict[str, Any] = {"games_with_served_line": len(frame), "games_with_open_and_close": len(a)}
        out["all"] = lambda_stats(a[:, 0], a[:, 1], a[:, 2])
        mins = a[:, 3]
        out["games_with_timing"] = int(np.sum(~np.isnan(mins)))
        for name, mask in (
            ("under_30_min", mins < 30),
            ("30_to_60_min", (mins >= 30) & (mins < 60)),
            ("60_to_180_min", (mins >= 60) & (mins < 180)),
            ("180_min_or_more", mins >= 180),
        ):
            if mask.sum() >= 30:
                out[name] = lambda_stats(a[mask, 0], a[mask, 1], a[mask, 2])
        out["killed_by_lambda"] = bool(out["all"]["lambda"] < LAMBDA_KILL)
        result[market] = out
    write_json(SPREAD_OUT / "S1_line_timing.json", result["spread"])
    write_json(TOTAL_OUT / "T1_line_timing.json", result["total"])
    return 0


def cmd_s1t1(_: argparse.Namespace) -> int:
    """Only for a market whose stage-0 lambda survived: pseudo served line on 2024-2026, test 2025 and 2026."""
    df, x = spread_frame()
    raw, _ = spread_control(df, x)
    p = total_parts()
    jobs = (
        ("spread", SPREAD_OUT / "S1_line_timing.json", df, raw, "line_spread_home", "open_spread_home"),
        ("total", TOTAL_OUT / "T1_line_timing.json", p["df"], p["raw"], "line_total", "open_total"),
    )
    for market, path, frame, mf, close_col, open_col in jobs:
        timing = json.loads(path.read_text(encoding="utf-8"))
        if timing["killed_by_lambda"]:
            print(f"[s1t1] {market}: rejected at stage 0 (lambda {timing['all']['lambda']:.3f})")
            continue
        lam = timing["all"]["lambda"]
        season, y = frame["season"].to_numpy(), frame["y"].to_numpy(float)
        close, opening = frame[close_col].to_numpy(float), frame[open_col].to_numpy(float)
        pseudo = close + lam * (opening - close)

        def fitted(line: np.ndarray, train: np.ndarray, y: np.ndarray = y, mf: np.ndarray = mf) -> float:
            d, r = (mf - line)[train], (y - line)[train]
            return float(np.clip(np.dot(d, r) / np.dot(d, d), 0.0, 1.0))

        control, cand = np.full(len(frame), np.nan), np.full(len(frame), np.nan)
        weights = {}
        for s in (2025, 2026):
            test = (season == s) & ~np.isnan(pseudo)
            w_close = fitted(close, (season < s) & ~np.isnan(close))
            w_pseudo = fitted(pseudo, (season < s) & ~np.isnan(pseudo))
            control[test] = pseudo[test] + w_close * (mf[test] - pseudo[test])
            cand[test] = pseudo[test] + w_pseudo * (mf[test] - pseudo[test])
            weights[str(s)] = {"close_fitted": w_close, "pseudo_fitted": w_pseudo}
        if market == "spread":
            verdict = spread_judge(frame, control, cand, folds=(2025, 2026))
        else:
            verdict = total_judge(frame, control, cand, pseudo, folds=(2025, 2026))
        verdict.update(lambda_used=lam, weights=weights)
        write_json(path.parent / ("S1_test.json" if market == "spread" else "T1_test.json"), verdict)
    return 0


# ------------------------------------------------------------------------------------------------ T2, T3
def cmd_t2t3(_: argparse.Namespace) -> int:
    import fit_total_v8

    p = total_parts()
    d = p["df"]
    keep = d["season"].isin(FOLDS).to_numpy()
    v8 = fit_total_v8.fit(write=False)
    artifact = json.loads(
        (REPO / "config" / "models" / "research" / "ncaab-total-v8.json").read_text("utf-8")
    )
    weight_diff = max(
        float(np.max(np.abs(np.array(v8["payload"][k]) - np.array(artifact[k]))))
        for k in ("s1_ridge_weights", "s2_ridge_weights")
    )
    v8_mu = np.full(len(d), np.nan)
    v8_mu[keep] = v8["v8_mu"]
    y, line = d["y"].to_numpy(float), d["line_total"].to_numpy(float)
    m = keep & ~np.isnan(line)
    msd = float(np.mean((v8_mu - p["mu"])[m] ** 2))
    r8, r9 = rmse((y - v8_mu)[m]), rmse((y - p["mu"])[m])
    bound = msd / 4.0 / (2.0 * min(r8, r9))
    t2: dict[str, Any] = {
        "v8_artifact_max_weight_diff": weight_diff,
        "v8_pinned": bool(weight_diff <= 1e-8),
        "n": int(m.sum()),
        "v8_rmse_new_figure": r8,
        "v9_rmse": r9,
        "rms_difference": float(np.sqrt(msd)),
        "max_gain_of_5050_blend_over_the_better": bound,
        "market_free_rms_difference_v8stage1_vs_v9raw": float(
            np.sqrt(np.mean((v8["v8_raw"] - p["raw"][keep]) ** 2))
        ),
        "killed_before_scoring": bool(bound < MIN_GAIN),
    }
    if not t2["killed_before_scoring"]:
        season = d["season"].to_numpy()
        blend = np.full(len(d), np.nan)
        weights = {}
        for s in FOLDS:
            train = m & (season < s)
            w = 0.5
            if train.any():
                a, b = (v8_mu - p["mu"])[train], (y - p["mu"])[train]
                w = float(np.clip(np.dot(a, b) / np.dot(a, a), 0.0, 1.0))
            blend[season == s] = p["mu"][season == s] + w * (v8_mu - p["mu"])[season == s]
            weights[str(s)] = w
        t2["weights"] = weights
        t2["against_v9"] = total_judge(d, np.where(m, p["mu"], np.nan), np.where(m, blend, np.nan), line)
        t2["against_v8"] = total_judge(d, np.where(m, v8_mu, np.nan), np.where(m, blend, np.nan), line)
        t2["passed"] = bool(t2["against_v9"]["passed"] and t2["against_v8"]["passed"])
    write_json(TOTAL_OUT / "T2_blend.json", t2)

    core = tv.market_free(d, p["x"], p["x_alt"], prior_anchor=True, hgb=False, k_by_season=None)
    mu_no = tv.walk_forward_line(d, p["x_alt"], p["anchor"], core, "constant")[0]
    season = d["season"].to_numpy()

    def delta(rows: np.ndarray) -> float:
        return rmse((y - mu_no)[rows]) - rmse((y - p["mu"])[rows])

    t3 = {
        "n": int(m.sum()),
        "rmse_with_tracker": r9,
        "rmse_without": rmse((y - mu_no)[m]),
        "rmse_change_without_pooled": delta(m),
        "rmse_change_without_by_fold": {str(s): delta(m & (season == s)) for s in FOLDS},
        "market_free_rmse_change_without": rmse((y - core)[keep]) - rmse((y - p["raw"])[keep]),
    }
    t3["drop_tracker"] = bool(
        t3["rmse_change_without_pooled"] <= T3_SLACK
        and t3["rmse_change_without_by_fold"]["2025"] <= 0
        and t3["rmse_change_without_by_fold"]["2026"] <= 0
    )
    write_json(TOTAL_OUT / "T3_tracker_ablation.json", t3)
    return 0


# ------------------------------------------------------------------------------------------------ S3 kill
def cmd_s3kill(_: argparse.Namespace) -> int:
    df, x = spread_frame()
    raw, _ = spread_control(df, x)
    season, y = df["season"].to_numpy(), df["y"].to_numpy(float)
    line = df["line_spread_home"].to_numpy(float)
    pool = np.isin(season, FOLDS)
    opener = pool & (df["n_min"].to_numpy(float) < 1)
    lined = opener & ~np.isnan(line)
    share = float(opener.sum() / pool.sum())
    total_r, opener_r = rmse((y - raw)[pool]), rmse((y - raw)[opener])
    needed_mse = total_r**2 - (total_r - MIN_GAIN) ** 2
    inside = opener_r**2 - needed_mse / share
    needed = float(opener_r - np.sqrt(inside)) if inside > 0 else float("inf")
    gap = rmse((y - raw)[lined]) - rmse((y - line)[lined])
    out = {
        "openers": int(opener.sum()),
        "share_of_pool": share,
        "v9_raw_rmse_openers": opener_r,
        "v9_raw_rmse_lined_openers": rmse((y - raw)[lined]),
        "line_rmse_lined_openers": rmse((y - line)[lined]),
        "needed_opener_rmse_gain": needed,
        "largest_credible_gain": gap,
        "killed_before_building": bool(needed > gap),
    }
    write_json(SPREAD_OUT / "S3_opener_kill.json", out)
    return 0


# ------------------------------------------------------------------------------------------------ roster, boxes
CBBD_ROOT = REPO / "data" / "research" / "ncaab_external" / "cbbd"
ROSTER_PROBES = REPO / "data" / "research" / "ncaab_market" / "feature_lab_261127" / "probes" / "cbbd_cache"
PLAYER_BOXES = REPO / "data" / "research" / "ncaab_external" / "espn_player_boxes"
RECRUIT_BASE = 0.85
RECRUIT_AUDIT_MIN = 0.90


def cbbd_body(folder: Path, prefix: str) -> list[dict[str, Any]]:
    paths = [p for p in folder.glob(f"{prefix}_*.json") if not p.name.endswith(".meta.json")]
    if len(paths) != 1:
        raise FileNotFoundError(f"expected one cached body for {prefix} in {folder}, found {len(paths)}")
    return json.loads(paths[0].read_text(encoding="utf-8"))


def rosters() -> dict[int, list[dict[str, Any]]]:
    return {
        s: cbbd_body(ROSTER_PROBES / "teams__roster", f"season-{s}") for s in (2019, 2020, *range(2022, 2027))
    }


def box_index() -> dict[str, Any]:
    """Event -> ESPN team ids, team name -> id, and each athlete's first (season, day, team) in a box."""
    events: dict[str, tuple[str, str]] = {}
    names: dict[str, str] = {}
    first: dict[str, tuple[str, str, int]] = {}
    seasons: dict[int, set[str]] = {}
    for path in sorted(PLAYER_BOXES.glob("*/*.json")):
        if path.parent.name >= "2026-07-01":
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        season, day = int(d["season_year"]), str(d["game_date"])
        ids = []
        for side in ("home", "away"):
            team = d[side]
            tid = str(team["team_id"])
            ids.append(tid)
            names[str(team["team_name"])] = tid
            for p in team.get("players") or []:
                aid = str(p.get("athlete_id"))
                if not (p.get("minutes") or 0):
                    continue
                seasons.setdefault(season, set()).add(aid)
                if aid not in first or day < first[aid][0]:
                    first[aid] = (day, tid, season)
        events[str(d["event_id"])] = (ids[0], ids[1])
    return {"events": events, "names": names, "first": first, "seasons": seasons}


# ------------------------------------------------------------------------------------------------ S2 recruiting
def recruit_classes() -> dict[int, list[dict[str, Any]]]:
    return {y: cbbd_body(CBBD_ROOT / "recruiting__players", f"year-{y}") for y in range(2018, 2026)}


def cmd_s2(_: argparse.Namespace) -> int:
    all_rosters = rosters()
    team_source = {t["teamId"]: str(t["teamSourceId"]) for r in all_rosters.values() for t in r}
    athlete_source = {
        p["id"]: str(p["sourceId"])
        for r in all_rosters.values()
        for t in r
        for p in t["players"]
        if p.get("sourceId")
    }
    classes = recruit_classes()
    boxes = box_index()

    audit: dict[str, Any] = {"by_class": {}}
    tot = {"with_athlete_id": 0, "mapped_to_espn": 0, "appeared": 0, "first_for_committed_team": 0}
    for year, recruits in classes.items():
        if year + 1 not in boxes["seasons"]:
            continue
        row = dict.fromkeys(tot, 0)
        for r in recruits:
            if r.get("athleteId") is None or not r.get("committedTo"):
                continue
            row["with_athlete_id"] += 1
            source = athlete_source.get(r["athleteId"])
            if source is None:
                continue
            row["mapped_to_espn"] += 1
            seen = boxes["first"].get(source)
            if seen is None:
                continue
            row["appeared"] += 1
            row["first_for_committed_team"] += int(seen[1] == team_source.get(r["committedTo"]["id"]))
        audit["by_class"][str(year)] = row
        for k in tot:
            tot[k] += row[k]
    audit["total"] = tot
    audit["share_of_all_with_athlete_id"] = tot["first_for_committed_team"] / tot["with_athlete_id"]
    audit["share_of_those_who_appeared"] = tot["first_for_committed_team"] / max(tot["appeared"], 1)
    audit["passed"] = bool(audit["share_of_all_with_athlete_id"] >= RECRUIT_AUDIT_MIN)

    # The test is run either way so the number is on record; a failed audit rejects whatever it shows.
    df, x = spread_frame()
    arc_names = frame_teams()
    talent: dict[tuple[int, str], float] = {}
    for year, recruits in classes.items():
        for r in recruits:
            team = team_source.get((r.get("committedTo") or {}).get("id"))
            if team is None or r.get("rating") is None:
                continue
            key = (year + 1, team)
            talent[key] = talent.get(key, 0.0) + max(0.0, float(r["rating"]) - RECRUIT_BASE)

    ids = []
    for eid in df["event_id"]:
        pair = boxes["events"].get(eid)
        if pair is None:
            home, away = arc_names[eid]
            pair = (boxes["names"].get(home), boxes["names"].get(away))
        ids.append(pair)
    season = df["season"].to_numpy()
    diff = np.zeros(len(df))
    for s in sorted(set(season)):
        m = np.flatnonzero(season == s)
        teams = {t for i in m for t in ids[i] if t is not None}
        spread_of = float(np.std([talent.get((int(s), t), 0.0) for t in teams]))
        for i in m:
            h, a = ids[i]
            if h is not None and a is not None and spread_of > 0:
                diff[i] = (talent.get((int(s), h), 0.0) - talent.get((int(s), a), 0.0)) / spread_of
    early = np.maximum(0.0, 1.0 - df["n_min"].to_numpy(float) / 10.0)
    x2 = np.column_stack([x, diff, early * diff])
    control_raw, control_l = spread_control(df, x)
    cand_raw, cand_l = spread_control(df, x2)
    free = spread_judge(df, control_raw, cand_raw)
    has_line = df["line_spread_home"].notna()
    lined = spread_judge(df, np.where(has_line, control_l, np.nan), np.where(has_line, cand_l, np.nan))
    out = {
        "audit": audit,
        "share_of_games_with_a_nonzero_difference": float(np.mean(diff[np.isin(season, FOLDS)] != 0)),
        "unmapped_games": int(sum(h is None or a is None for h, a in ids)),
        "market_free": free,
        "line_aware": lined,
        "passed": bool(audit["passed"] and free["passed"]),
        "label": "line-aware too" if lined["ci95"][0] > 0 else "market-free only",
    }
    write_json(SPREAD_OUT / "S2_recruiting.json", out)
    return 0


def frame_teams() -> dict[str, tuple[str, str]]:
    games = [*sp.load_archive().games, *sp.v8ev._load_season_2026_raw_games()[0]]
    return {str(g.event_id): (g.home_team, g.away_team) for g in games}


# ------------------------------------------------------------------------------------------------ S3 openers
def extract_openers(ids: set[str]) -> dict[str, np.ndarray]:
    """``eval_spread_v9.extract_pre_lock`` restricted to ``ids``: same caches, overrides and feed state."""
    arc = sp.load_archive()
    fit_seasons = sp.SEASONS[:-1]
    fit_games = [g for g in arc.games if int(g.season_year or 0) in fit_seasons]
    neutral = {eid: bool(s.neutral_site) for eid, s in arc.stats.items()}
    overrides = sp.v8ev._build_v7_overrides_from_lib(fit_seasons)
    model = sp.NCAABSpreadModelV8(
        stats_root=sp.raw_empty(),
        boxscores_roots=[sp.v8ev.EXT_BOXES],
        player_boxes_roots=[sp.v8ev.EXT_PBOXES],
    )
    sp.load_cache_strict(model._feeds, sp.CACHE_FIT)
    targets = [g for g in fit_games if str(g.event_id) in ids]
    feats, _ = sp.v8ev._extract_day_batched(
        model, fit_games, sp._upcoming(targets, neutral), v7_overrides=overrides
    )
    del model

    games_26, stats_26 = sp.v8ev._load_season_2026_raw_games()
    model = sp.NCAABSpreadModelV8.from_artifact(
        sp.load_verified_artifact(sp.V8_ARTIFACT_PATH),
        stats_root=sp.raw_empty(),
        boxscores_roots=[sp.DEFAULT_BOXSCORES_ROOT, sp.v8ev.EXT_BOXES],
        player_boxes_roots=[sp.DEFAULT_PLAYER_BOXES_ROOT, sp.v8ev.EXT_PBOXES],
    )
    sp.inject_stats(model._feeds, model._v7_serving, stats_26)
    sp.load_cache_strict(model._feeds, sp.CACHE_EVAL)
    overrides = sp.v8ev._build_v7_overrides_from_lib((sp.SEASONS[-1],))
    neutral_26 = {eid: bool(s.neutral_site) for eid, s in stats_26.items()}
    targets = [g for g in games_26 if str(g.event_id) in ids]
    feats_26, _ = model.extract_features(games_26, sp._upcoming(targets, neutral_26), v7_overrides=overrides)
    return {str(k): v for k, v in {**feats, **feats_26}.items()}


def roster_metrics_patch(
    roster_by_team: Mapping[tuple[int, str], set[str]], used: set[tuple[int, str]]
) -> Any:
    """A team with no game yet gets v8's returning-production figures from its roster instead of zeros."""
    original = v8mod.SeasonV8State._team_player_metrics

    def patched(state: Any, team: str) -> dict[str, float]:
        out = original(state, team)
        prior = state.prior_pb
        roster = roster_by_team.get((state.season, team))
        if state._pb_hist.get(team) or prior is None or not roster:
            return out

        def eligible(old: str) -> bool:
            return (
                prior.team_games.get(old, 0) >= v8mod.MIN_PRIOR_TEAM_GAMES
                and prior.team_minutes.get(old, 0.0) > 0.0
                and prior.team_gmsc.get(old, 0.0) > 0.0
            )

        if not eligible(team):
            return out
        same_min = same_gmsc = other_min = other_gmsc = same_raw = other_raw = 0.0
        for athlete in roster:
            for old, minutes in prior.athlete_team_minutes.get(athlete, {}).items():
                if not eligible(old):
                    continue
                gmsc = prior.athlete_team_gmsc[athlete][old]
                if old == team:
                    same_min += minutes / prior.team_minutes[old]
                    same_gmsc += gmsc / prior.team_gmsc[old]
                    same_raw += minutes
                else:
                    other_min += minutes / prior.team_minutes[old]
                    other_gmsc += gmsc / prior.team_gmsc[old]
                    other_raw += minutes
        filled = dict(out)
        filled.update(
            # The in-season figure is the share of this season's minutes; before any game, prior minutes stand in.
            continuity_same_team=same_raw / (same_raw + other_raw) if same_raw + other_raw > 0 else 0.0,
            ret_min_share_same=same_min,
            ret_gmsc_share_same=same_gmsc,
            ret_min_share_transfer_in=other_min,
            ret_gmsc_share_transfer_in=other_gmsc,
            has_prior=1.0,
        )
        used.add((state.season, team))
        state._day_pm_cache[team] = filled
        return filled

    return original, patched


def cmd_s3(_: argparse.Namespace) -> int:
    if json.loads((SPREAD_OUT / "S3_opener_kill.json").read_text(encoding="utf-8"))["killed_before_building"]:
        print("[s3] rejected by the opener arithmetic")
        return 0
    df, x = spread_frame()
    opener = df["n_min"].to_numpy(float) < 1
    ids = set(df.loc[opener, "event_id"])
    names = box_index()["names"]
    by_id: dict[str, list[str]] = {}
    for name, tid in names.items():
        by_id.setdefault(tid, []).append(name)
    roster_by_team: dict[tuple[int, str], set[str]] = {}
    for season, teams in rosters().items():
        for t in teams:
            athletes = {str(p["sourceId"]) for p in t["players"] if p.get("sourceId")}
            for name in by_id.get(str(t["teamSourceId"]), []):
                roster_by_team[(season, name)] = athletes

    plain = extract_openers(ids)
    cols = list(sp.V8_FEATURE_NAMES)
    row_of = {eid: i for i, eid in enumerate(df["event_id"])}
    parity = max(float(np.max(np.abs(plain[e] - x[row_of[e]]))) for e in plain)
    used: set[tuple[int, str]] = set()
    original, patched = roster_metrics_patch(roster_by_team, used)
    v8mod.SeasonV8State._team_player_metrics = patched
    try:
        filled = extract_openers(ids)
    finally:
        v8mod.SeasonV8State._team_player_metrics = original

    x3 = x.copy()
    for eid, vec in filled.items():
        x3[row_of[eid]] = vec
    changed = np.flatnonzero(np.any(np.abs(x3 - x) > 1e-12, axis=0))
    control_raw, control_l = spread_control(df, x)
    cand_raw, cand_l = spread_control(df, x3)
    free = spread_judge(df, control_raw, cand_raw)
    has_line = df["line_spread_home"].notna()
    lined = spread_judge(df, np.where(has_line, control_l, np.nan), np.where(has_line, cand_l, np.nan))
    y, season = df["y"].to_numpy(float), df["season"].to_numpy()
    pool = opener & np.isin(season, FOLDS)
    out = {
        "extraction_parity_max_abs_diff_unpatched": parity,
        "openers_extracted": len(plain),
        "openers_in_frame": len(ids),
        "team_seasons_filled": len(used),
        "opener_rows_changed": int(np.sum(np.any(np.abs(x3 - x) > 1e-12, axis=1))),
        "columns_changed": [cols[i] for i in changed],
        "opener_rmse_control": rmse((y - control_raw)[pool]),
        "opener_rmse_candidate": rmse((y - cand_raw)[pool]),
        "market_free": free,
        "line_aware": lined,
        "passed": bool(parity <= 1e-6 and free["passed"]),
        "label": "line-aware too" if lined["ci95"][0] > 0 else "market-free only",
        "point_in_time_caveat": "CBBD roster is the season's final list, not a preseason snapshot",
    }
    write_json(SPREAD_OUT / "S3_opener_roster.json", out)
    return 0


def main(argv: list[str] | None = None) -> int:
    stages = {
        "s2": cmd_s2,
        "s3": cmd_s3,
        "pin": cmd_pin,
        "espn": cmd_espn,
        "lines": cmd_lines,
        "s1t1": cmd_s1t1,
        "t2t3": cmd_t2t3,
        "s3kill": cmd_s3kill,
    }
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=sorted(stages))
    args = ap.parse_args(argv)
    return stages[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
