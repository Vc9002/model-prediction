"""Side-by-side: SERVED vs ncaab-research-model-261127 on the same settled NCAAB games (quick 261127-ncaab-focus).

Stages (blocking order; each commits by pathspec):
    python compare.py dev          # totals bet rule on development days <= 2026-11-20 only (real asks)
    python compare.py pin-rule     # rule_pin_261127.json + LF content-sha stamp (commit before the read)
    python compare.py plumbing     # outcome-free line-centred null (fabricated finals), stop if > 10% pass
    python compare.py read         # the ONE logged read: accuracy + PnL, writes read_result.json, side_by_side.csv

Day windows: development <= 2026-11-20 (totals only), test 2026-11-22..2026-11-26, both PROVISIONAL (earlier phases
read every day <= 2026-11-26); CLEAN = game days >= 2026-11-27 (none complete at pin time). The research TOTAL mean is
the addendum-4 W3 candidate, so on CLEAN days its total accuracy, its bet records and the per-game total rows are
withheld until the W3 read is logged in challenger's read_log.jsonl (the W3 gate being met is not enough: printing
them would itself be the read). The rule pin's ``w3_blinding`` text names the older, weaker gate.
"""

from __future__ import annotations

import argparse
import math
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import focus_common as c
import frame
import gate
import model
import numpy as np
import pandas as pd

fw, fp, core, daily = c.fw, c.fp, c.core, c.daily
DEV_PATH = c.OUT / "dev_selection.json"
PIN_PATH = c.HERE / "rule_pin_261127.json"
PIN_STAMP = c.HERE / "rule_pin_261127.sha256"
PIN_REL = "scripts/ncaab_research/focus_261127/rule_pin_261127.json"
PIN_STAMP_REL = "scripts/ncaab_research/focus_261127/rule_pin_261127.sha256"
PLUMB_PATH = c.OUT / "plumbing.json"
READ_LOG = c.OUT / "read_log.jsonl"
RESULT = c.OUT / "read_result.json"
SIDE_CSV = c.OUT / "side_by_side.csv"
TABLES = c.OUT / "doc_tables.md"
FIXED = {"t": 0.0, "band": "all", "cap": None}
NULL_SEEDS = 50
NULL_SD = {"margin": 11.132965666934266, "total": 16.72023526590158}  # inv_ensemble frozen L-family sigmas
LEAK_SHARE = 0.10
N_MIN_DATES = 10


# ============================================================================================ frames
def load_frame() -> pd.DataFrame:
    g = c.read_json(gate.GATE)
    if not g.get("pass"):
        c.refuse("gate.json did not pass: the frame does not reproduce the frozen inputs")
    df = pd.read_parquet(gate.FRAME_PATH)
    if daily.frame_sha(df) != g["frame_parquet_content_sha256"]:
        c.refuse("frame parquet differs from the gate's content sha")
    return df


def clean_frame(last_day: str) -> pd.DataFrame:
    """Frames for CLEAN game days 2026-11-27 .. last_day (built now, outcome-free); empty if none."""
    if last_day < c.FIRST_CLEAN_DAY:
        return pd.DataFrame()
    return frame.build(frame.day_list(c.FIRST_CLEAN_DAY, last_day))


def quote_ok(d: pd.DataFrame) -> np.ndarray:
    """Fixed a-priori quote filters (not tuned): snapshot age <= 30 min and overround <= 6c (spread/total)."""
    age = pd.to_numeric(d.get("quote_age_min"), errors="coerce").to_numpy(float)
    over = d["ask_home_over"].to_numpy(float) + d["ask_away_under"].to_numpy(float) - 1.0
    return (age <= c.QUOTE_MAX_AGE_MIN) & (over <= c.WIDE_MAX_OVERROUND)


def asks_of(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(ask home/over, ask away/under); moneyline only has the served side's ask."""
    if len(d) and d["market_type"].iloc[0] == "moneyline":
        home = d["selection"].str.lower().eq("home").to_numpy()
        a = d["ask"].to_numpy(float)
        return np.where(home, a, np.nan), np.where(home, np.nan, a)
    ok = quote_ok(d)
    return np.where(ok, d["ask_home_over"].to_numpy(float), np.nan), np.where(
        ok, d["ask_away_under"].to_numpy(float), np.nan
    )


def rule_bets(d: pd.DataFrame, pcol: str, rule: dict[str, Any], coef: float = c.FEE) -> pd.DataFrame:
    ah, aa = asks_of(d)
    s = model.apply_rule(rule, d[pcol].to_numpy(float), ah, aa, d["game_day"].to_numpy(), coef)
    return daily.bet_table(
        d, {"side": s["side"], "ask": s["ask"], "p_side": s["p_side"], "edge": s["edge"]}, coef
    )


def served_bets(d: pd.DataFrame, require_ask: bool) -> pd.DataFrame:
    sel = d["selection"].str.lower().to_numpy()
    side = np.where(np.isin(sel, ["home", "over"]), 1.0, -1.0)
    ask = d["ask"].astype(float).to_numpy()
    if require_ask:
        side = np.where(np.isfinite(ask), side, 0.0)
    t = daily.bet_table(
        d, {"side": side, "ask": ask, "p_side": np.full(len(d), np.nan), "edge": d["edge"].to_numpy(float)}
    )
    t["units_stored"] = d.set_index("pick_id").loc[t["pick_id"], "units_stored"].to_numpy(float)
    return t


# ============================================================================================ dev (totals)
def cmd_dev(_a: argparse.Namespace) -> int:
    df = load_frame()
    pts = df[(df["role"] == "point") & (df["market_type"] == "total") & df["no_call_r"].isna()]
    j = daily.join_days(pts, c.DEV_LAST, True)  # later rows dropped and the finals index stops at DEV_LAST
    if (j["game_day"] > c.DEV_LAST).any():
        raise AssertionError("a test-day row reached the development join")
    days = sorted(set(j["game_day"]))
    res = {}
    for r in model.rule_grid("total"):
        t = rule_bets(j, "p_r", r)
        s = daily.summarise(t, daily.size(t, "flat"), days)
        res[r["id"]] = {
            k: s.get(k) for k in ("bets", "units_net", "mean_daily", "bet_days", "pct_positive_bet_days")
        }
    ok = {
        k: v
        for k, v in res.items()
        if (v["bets"] or 0) >= model.MIN_BETS["dev"] and v.get("mean_daily") is not None
    }
    best = max(ok, key=lambda k: ok[k]["mean_daily"]) if ok else None
    pinned = best if best and ok[best]["mean_daily"] > 0 else None
    out = {
        "outcome_window": f"total development days <= {c.DEV_LAST} (PROVISIONAL: read by earlier phases)",
        "days": days,
        "points": len(j),
        "grid": res,
        "best": best,
        "pinned": pinned,
        "abstain": pinned is None,
        "selection": "best mean daily flat PnL, >= 15 bets, abstain if <= 0",
    }
    c.write_json(DEV_PATH, out)
    print({k: v for k, v in out.items() if k != "grid"})
    for k, v in res.items():
        print(" ", k, v)
    return 0


# ============================================================================================ pin
def build_pin() -> dict[str, Any]:
    spec = model.load_spec()
    dev = c.read_json(DEV_PATH)
    pinned = {m: spec["bet_rule"]["pinned_by_market"][m].get("pinned") for m in ("spread", "moneyline")}
    pinned["total"] = dev["pinned"]
    return {
        "id": "ncaab-focus-261127-rule-pin",
        "date": "2026-11-28",
        "model_spec_sha256": model.spec_sha(),
        "gate_sha256": c.json_sha(gate.GATE),
        "frame_content_sha256": c.read_json(gate.GATE)["frame_parquet_content_sha256"],
        "dev_selection_sha256": c.json_sha(DEV_PATH),
        "pinned_rules": pinned,
        "abstain": {m: v is None for m, v in pinned.items()},
        "fixed_like_for_like_rule": FIXED,
        "K_rule": spec["bet_rule"]["K_rule"],
        "windows": {
            "development": f"<= {c.DEV_LAST}",
            "test": f"{c.TEST_FIRST}..{c.PROVISIONAL_LAST}",
            "clean": f">= {c.FIRST_CLEAN_DAY}",
            "provisional": "every day <= 2026-11-26",
        },
        "family": {
            "members": [f"{m}:{k}" for m in c.MARKETS for k in ("mae", "brier", "pnl_fixed_vs_control_flat")],
            "K": 9,
            "correction": "Holm, two-sided day-clustered bootstrap p",
            "N_min_dates": N_MIN_DATES,
            "verdicts": "DISTINGUISHABLE (Holm p < 0.05 and >= 10 dates) / NOT-DISTINGUISHABLE / INSUFFICIENT-N",
        },
        "w3_blinding": "research total accuracy on CLEAN days withheld until challenger.w3_allowed (>= 700 games, "
        ">= 2026-12-20)",
        "plumbing": f"line-centred null: margin ~ line + N(0, {NULL_SD['margin']:.2f}), total ~ line + "
        f"N(0, {NULL_SD['total']:.2f}), {NULL_SEEDS} seeds, stop if > {LEAK_SHARE:.0%} of rule-seeds have a day-CI > 0",
        "fees": {"taker": c.FEE, "rebated_sensitivity": c.FEE_REBATED},
        "quote_filters": {"max_age_min": c.QUOTE_MAX_AGE_MIN, "max_overround": c.WIDE_MAX_OVERROUND},
    }


def pin_sha() -> str:
    return c.json_sha(PIN_PATH)


def cmd_pin(_a: argparse.Namespace) -> int:
    c.write_json(PIN_PATH, build_pin())
    PIN_STAMP.write_text(f"{pin_sha()}  rule_pin_261127.json\n", encoding="utf-8", newline="\n")
    print(pin_sha())
    return 0


def _git(args: list[str]) -> bool:
    return subprocess.run(["git", *args], cwd=c.REPO, capture_output=True, check=False).returncode == 0


def guard(git: Callable[[list[str]], bool] | None = _git) -> str:
    sha = pin_sha()
    if sha != PIN_STAMP.read_text(encoding="utf-8").split()[0]:
        c.refuse("rule pin differs from its stamp")
    pin = c.read_json(PIN_PATH)
    if pin["model_spec_sha256"] != model.spec_sha():
        c.refuse("model spec changed after the rule pin")
    if pin["dev_selection_sha256"] != c.json_sha(DEV_PATH):
        c.refuse("dev selection changed after the rule pin")
    if git is not None:
        for rel in (PIN_REL, PIN_STAMP_REL, model.SPEC_REL, model.SPEC_STAMP_REL):
            if not git(["ls-files", "--error-unmatch", rel]) or not git(
                ["diff", "--quiet", "HEAD", "--", rel]
            ):
                c.refuse(f"{rel} is not committed clean (pin before the read)")
    return sha


def read_logged(sha: str, path: Path | None = None) -> bool:
    return any(r.get("rule_pin_sha256") == sha for r in c.read_jsonl(path or READ_LOG))


def append_read_line(sha: str, window: str, path: Path | None = None) -> None:
    p = path or READ_LOG
    if read_logged(sha, p):
        c.refuse("the one logged side-by-side read for this pin already exists")
    c.append_jsonl(p, [{"rule_pin_sha256": sha, "read_at_utc": c.utc_now().isoformat(timespec="seconds"),
                        "window": window, "compare_py_sha256": fw.sha_file(Path(__file__))}])  # fmt: skip


# ============================================================================================ scoring
def outcome(d: pd.DataFrame, market: str) -> tuple[np.ndarray, np.ndarray]:
    """(actual, line): spread home margin vs line_home, total vs line, moneyline margin vs 0."""
    if market == "total":
        return d["actual_total"].to_numpy(float), d["line_home"].to_numpy(float)
    act = d["actual_margin"].to_numpy(float)
    return act, (np.zeros(len(d)) if market == "moneyline" else d["line_home"].to_numpy(float))


def binary(act: np.ndarray, line: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(act), np.nan, np.where(act > line, 1.0, np.where(act < line, 0.0, np.nan)))


def calib_bins(p: np.ndarray, o: np.ndarray) -> list[dict[str, Any]]:
    out = []
    for lo in np.arange(0.0, 1.0, 0.1):
        m = (p >= lo) & (p < lo + 0.1) & ~np.isnan(o)
        if m.sum() >= 5:
            out.append({"bin": f"{lo * 100:.0f}-{lo * 100 + 10:.0f}%", "n": int(m.sum()),
                        "pred_pct": float(100 * p[m].mean()), "obs_pct": float(100 * o[m].mean())})  # fmt: skip
    return out


def accuracy(d: pd.DataFrame, market: str) -> dict[str, Any]:
    """Served vs research on identical called games with an outcome. > 0 diff = research more accurate."""
    act, line = outcome(d, market)
    ok = ~np.isnan(act) & d["p_r"].notna().to_numpy() & d["p_served"].notna().to_numpy()
    d, act, line = d[ok].reset_index(drop=True), act[ok], line[ok]
    out: dict[str, Any] = {"games": len(d), "dates": int(d["game_day"].nunique())}
    if not len(d):
        return out
    days = d["game_day"].to_numpy()
    o = binary(act, line)
    mus = {"served": d["mu"].to_numpy(float), "research": d["mu_r"].to_numpy(float)}
    if market != "moneyline":
        mus["research_line_anchored_point"] = d["mu_r_point"].to_numpy(float)
    else:
        mus = {"served": d["mu"].to_numpy(float), "research_m6_point": d["mu_r"].to_numpy(float)}
    out["mean"] = {k: {"mae": float(np.abs(act - v).mean()), "rmse": float(np.sqrt(((act - v) ** 2).mean())),
                       "bias_actual_minus_pred": float((act - v).mean())} for k, v in mus.items()}  # fmt: skip
    ps = {"served": d["p_served"].to_numpy(float), "research": d["p_r"].to_numpy(float)}
    if market != "moneyline":
        ps.update(research_unshrunk=d["p_r_unshrunk"].to_numpy(float), v10=d["p_v10"].to_numpy(float),
                  pm_centre_k=d["p_centre_k"].to_numpy(float))  # fmt: skip
        if market == "total":
            ps["a1_shift"] = d["p_a1"].to_numpy(float)
    ob = ~np.isnan(o)
    out["prob"] = {}
    for k, p in ps.items():
        m = ob & np.isfinite(p)
        out["prob"][k] = {
            "n": int(m.sum()),
            "brier": float(((p[m] - o[m]) ** 2).mean()),
            "logloss": float(model.logloss(p[m], o[m]).mean()),
            "hit_pct": float(100 * ((p[m] > 0.5) == (o[m] == 1)).mean()),
            "calibration_bins": calib_bins(p[m], o[m]),
        }
    pkey = "research_m6_point" if market == "moneyline" else "research"
    out["paired"] = {
        "mae": daily._boot_day(days, np.abs(act - mus["served"]) - np.abs(act - mus[pkey])),
        "brier": daily._boot_day(
            days[ob], (ps["served"][ob] - o[ob]) ** 2 - (ps["research"][ob] - o[ob]) ** 2
        ),
        "logloss": daily._boot_day(
            days[ob], model.logloss(ps["served"][ob], o[ob]) - model.logloss(ps["research"][ob], o[ob])
        ),
    }
    if market != "moneyline":
        out["paired"]["mae_line_anchored_point"] = daily._boot_day(
            days, np.abs(act - mus["served"]) - np.abs(act - mus["research_line_anchored_point"])
        )
    return out


def stats_of(t: pd.DataFrame, sizing: str, days: list[str], units_col: str = "units_rule") -> dict[str, Any]:
    return daily.summarise(t, daily.size(t, sizing, units_col), days)


def daily_pnl(t: pd.DataFrame, sizing: str, days: list[str], units_col: str = "units_rule") -> np.ndarray:
    s = stats_of(t, sizing, days, units_col)
    return np.array([r["pnl"] for r in s["series"]], float)


def paired_daily(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Day-level paired difference a - b (every day in the window counts, zero-bet days included)."""
    x = a - b
    if len(x) < 2:
        return {"n_days": len(x), "mean": float(x.mean()) if len(x) else None}
    rng = np.random.default_rng(c.BOOT["seed"])
    bm = x[rng.integers(0, len(x), size=(c.BOOT["resamples"], len(x)))].mean(axis=1)
    p2 = float(min(1.0, 2 * min((bm <= 0).mean(), (bm >= 0).mean())))
    sd = float(x.std(ddof=1))
    return {"n_days": len(x), "mean": float(x.mean()), "ci95": [float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))],
            "p_two_sided": max(p2, 1 / c.BOOT["resamples"]), "sd_daily": sd,
            "mde_mean_daily_80pct": 2.8 * sd / math.sqrt(len(x))}  # fmt: skip


def pnl_block(
    d: pd.DataFrame, k: pd.DataFrame, market: str, days: list[str], pin: dict[str, Any], coef: float
) -> dict:
    """Every rule for one market on one day window: served as served (legacy and fixed), control, research."""
    rules: dict[str, pd.DataFrame] = {}
    rules["served_as_served_legacy_every_key"] = served_bets(k, require_ask=False)
    rules["served_as_served_one_per_game_market"] = served_bets(d, require_ask=True)
    rules["control_served_prob_fixed_rule"] = rule_bets(d, "p_served", FIXED, coef)
    rules["research_fixed_rule"] = rule_bets(d[d["p_r"].notna()], "p_r", FIXED, coef)
    rules["research_unshrunk_fixed_rule_SENSITIVITY"] = rule_bets(
        d[d["p_r_unshrunk"].notna()], "p_r_unshrunk", FIXED, coef
    )
    pr = pin["pinned_rules"].get(market)
    if pr:
        r = next(x for x in model.rule_grid(market) if x["id"] == pr)
        rules[f"research_pinned_{pr}"] = rule_bets(d[d["p_r"].notna()], "p_r", r, coef)
    out: dict[str, Any] = {"rules": {}, "paired": {}}
    series: dict[str, dict[str, np.ndarray]] = {}
    for name, t in rules.items():
        ucol = "units_stored" if name.startswith("served_as_served") else "units_rule"
        if name == "served_as_served_legacy_every_key":
            noask = int(np.isnan(t["ask"].to_numpy(float)).sum()) if len(t) else 0
        rec = {}
        for sz in ("flat", "edge"):
            s = stats_of(t, sz, days, ucol)
            rec[sz] = s
            series.setdefault(name, {})[sz] = np.array([r["pnl"] for r in s["series"]], float)
        out["rules"][name] = rec
    out["legacy_no_ask_graded_rows"] = noask
    for sz in ("flat", "edge"):
        for a, b in (("research_fixed_rule", "control_served_prob_fixed_rule"),
                     ("research_fixed_rule", "served_as_served_one_per_game_market"),
                     ("control_served_prob_fixed_rule", "served_as_served_one_per_game_market")):  # fmt: skip
            out["paired"][f"{a}-minus-{b}:{sz}"] = paired_daily(series[a][sz], series[b][sz])
    return out


def windows_of(days_all: list[str]) -> dict[str, list[str]]:
    return {
        "development": [d for d in days_all if d <= c.DEV_LAST],
        "test": [d for d in days_all if c.TEST_FIRST <= d <= c.PROVISIONAL_LAST],
        "all_provisional": [d for d in days_all if d <= c.PROVISIONAL_LAST],
        "clean": [d for d in days_all if d >= c.FIRST_CLEAN_DAY],
    }


def drop_research(blk: dict[str, Any]) -> None:
    """Remove every research bet record from a window block."""
    for key in ("rules", "paired"):
        blk["pnl"][key] = {k: v for k, v in blk["pnl"][key].items() if "research" not in k}
    blk["pnl_rebated_fee"] = {k: v for k, v in blk["pnl_rebated_fee"].items() if "research" not in k}


def score(j: pd.DataFrame, pin: dict[str, Any], w3_open: bool) -> dict[str, Any]:
    """All accuracy and PnL tables from a joined frame (also run on fabricated null outcomes)."""
    res: dict[str, Any] = {}
    for m in c.MARKETS:
        mk = j[(j["market_type"] == m) & j["no_call"].isna()]
        pts = mk[mk["role"] == "point"].reset_index(drop=True)
        keys = mk[mk["role"].isin(["point", "key"])].reset_index(drop=True)
        days_all = sorted(set(pts["game_day"]))
        res[m] = {"days": days_all, "windows": {}}
        for wn, wd in windows_of(days_all).items():
            if not wd:
                continue
            dw = pts[pts["game_day"].isin(wd)].reset_index(drop=True)
            kw = keys[keys["game_day"].isin(wd)].reset_index(drop=True)
            blk: dict[str, Any] = {"days": wd}
            sealed = wn == "clean" and m == "total" and not w3_open
            if sealed:
                blk["accuracy"] = (
                    "WITHHELD: research total = addendum-4 W3 candidate (one read >= 2026-12-20, >= 700 games)"
                )
            else:
                blk["accuracy"] = accuracy(dw, m)
            blk["pnl"] = pnl_block(dw, kw, m, wd, pin, c.FEE)
            blk["pnl_rebated_fee"] = {k: {sz: {x: v[sz].get(x) for x in ("bets", "units_net", "roi_pct", "mean_daily")}
                                          for sz in ("flat", "edge")}
                                      for k, v in pnl_block(dw, kw, m, wd, pin, c.FEE_REBATED)["rules"].items()}  # fmt: skip
            if sealed:
                drop_research(blk)
            res[m]["windows"][wn] = blk
    return res


def family(res: dict[str, Any]) -> dict[str, Any]:
    rows, ps = [], []
    for m in c.MARKETS:
        w = res[m]["windows"].get("all_provisional")
        if not w:
            continue
        acc = w["accuracy"] if isinstance(w["accuracy"], dict) else {}
        for k, src in (("mae", acc.get("paired", {}).get("mae")), ("brier", acc.get("paired", {}).get("brier")),
                       ("pnl_fixed_vs_control_flat",
                        w["pnl"]["paired"].get("research_fixed_rule-minus-control_served_prob_fixed_rule:flat"))):  # fmt: skip
            src = src or {}
            p = src.get("p_two_sided")
            n_days = src.get("n_days") or 0
            rows.append({"member": f"{m}:{k}", "point": src.get("point", src.get("mean")), "ci95": src.get("ci95"),
                         "p": p, "n_days": n_days, "n": src.get("n")})  # fmt: skip
            ps.append(p)
    for r, h in zip(rows, core.holm(ps), strict=True):
        r["holm_p"] = h
        if (r["n_days"] or 0) < N_MIN_DATES:
            r["verdict"] = "INSUFFICIENT-N"
        else:
            r["verdict"] = "DISTINGUISHABLE" if (h is not None and h < 0.05) else "NOT-DISTINGUISHABLE"
    return {"K": len(rows), "members": rows}


def join_all(df: pd.DataFrame, last_day: str) -> pd.DataFrame:
    finals = fw.index_final_scores(last_day)
    j, _ = fw.join_outcomes(df[df["game_day"] <= last_day].reset_index(drop=True), finals, True)
    return j


# ============================================================================================ plumbing (null)
def fabricate(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """OUTCOME-FREE null world: per ESPN game, margin ~ spread line + N(0, s_m), total ~ total line + N(0, s_t)."""
    rng = np.random.default_rng(seed)
    lines: dict[str, dict[str, float]] = {}
    for r in df[df["role"] == "point"].itertuples():
        e = lines.setdefault(str(r.espn_event_id), {})
        if r.market_type == "spread" and np.isfinite(r.line_home):
            e.setdefault("m", float(r.line_home))
        elif r.market_type == "total" and np.isfinite(r.line_home):
            e.setdefault("t", float(r.line_home))
        elif r.market_type == "moneyline" and r.L is not None and np.isfinite(r.L):
            e.setdefault("m", float(r.L))
    fab = {}
    for eid in sorted(lines):
        m = lines[eid].get("m", 0.0) + rng.normal(0, NULL_SD["margin"])
        t = lines[eid].get("t", 145.0) + rng.normal(0, NULL_SD["total"])
        fab[eid] = (round((t + m) / 2), round((t - m) / 2))
    j = df.copy()
    j["pts_home"] = [fab.get(str(e), (np.nan, np.nan))[0] for e in j["espn_event_id"]]
    j["pts_away"] = [fab.get(str(e), (np.nan, np.nan))[1] for e in j["espn_event_id"]]
    j["actual_margin"] = j["pts_home"] - j["pts_away"]
    j["actual_total"] = j["pts_home"] + j["pts_away"]
    return j


def cmd_plumbing(_a: argparse.Namespace) -> int:
    pin = c.read_json(PIN_PATH)
    df = load_frame()
    shares, detail = [], {}
    for seed in range(NULL_SEEDS):
        j = fabricate(df, 1000 + seed)
        passed = tested = 0
        for m in c.MARKETS:
            pts = j[(j["market_type"] == m) & (j["role"] == "point") & j["no_call"].isna()].reset_index(
                drop=True
            )
            days = sorted(set(pts["game_day"]))
            names = ["control", "research_fixed"] + (
                ["research_pinned"] if pin["pinned_rules"].get(m) else []
            )
            for name in names:
                if name == "control":
                    t = rule_bets(pts, "p_served", FIXED)
                elif name == "research_fixed":
                    t = rule_bets(pts[pts["p_r"].notna()], "p_r", FIXED)
                else:
                    r = next(x for x in model.rule_grid(m) if x["id"] == pin["pinned_rules"][m])
                    t = rule_bets(pts[pts["p_r"].notna()], "p_r", r)
                s = stats_of(t, "flat", days)
                tested += 1
                lb = (s.get("mean_daily_ci95") or [None])[0]
                ok = lb is not None and lb > 0
                passed += int(ok)
                detail.setdefault(f"{m}:{name}", []).append(s.get("mean_daily"))
        shares.append(passed / max(1, tested))
    out = {
        "outcome_free": True,
        "null": pin["plumbing"],
        "share_rule_seeds_with_day_ci_above_0": float(np.mean(shares)),
        "max_share_one_seed": float(np.max(shares)),
        "mean_daily_u_under_null": {
            k: float(np.nanmean([x for x in v if x is not None])) for k, v in detail.items()
        },
        "stop": float(np.mean(shares)) > LEAK_SHARE,
    }
    c.write_json(PLUMB_PATH, out)
    print(out)
    return 1 if out["stop"] else 0


# ============================================================================================ read
def side_by_side(j: pd.DataFrame, pin: dict[str, Any], w3_open: bool = False) -> pd.DataFrame:
    recs = []
    for m in c.MARKETS:
        pts = j[(j["market_type"] == m) & (j["role"] == "point") & j["no_call"].isna()]
        if m == "total" and not w3_open:
            pts = pts[pts["game_day"] < c.FIRST_CLEAN_DAY]
        pts = pts.reset_index(drop=True)
        if not len(pts):
            continue
        act, line = outcome(pts, m)
        o = binary(act, line)
        ctrl = rule_bets(pts, "p_served", FIXED).set_index("pick_id")
        rs = rule_bets(pts[pts["p_r"].notna()], "p_r", FIXED).set_index("pick_id")
        for i, r in pts.iterrows():
            recs.append({
                "game_day": r["game_day"], "window": ("clean" if r["game_day"] >= c.FIRST_CLEAN_DAY else
                                                      "dev" if r["game_day"] <= c.DEV_LAST else "test"),
                "market": m, "pick_id": r["pick_id"], "espn_event_id": r["espn_event_id"],
                "home_team": r["home_team"], "away_team": r["away_team"], "decision_utc": r["created_at_utc"],
                "tip_utc": r["event_start_utc"], "served_model": c.SERVED_OF[m], "selection": r["selection"],
                "line_home_or_total": r.get("line_home") if m != "moneyline" else r.get("L"),
                "ask_home_over_pct": 100 * r["ask_home_over"] if m != "moneyline" and pd.notna(r["ask_home_over"]) else None,
                "ask_away_under_pct": 100 * r["ask_away_under"] if m != "moneyline" and pd.notna(r["ask_away_under"]) else None,
                "served_side_ask_pct": 100 * r["ask"] if pd.notna(r["ask"]) else None,
                "served_mean": r["mu"], "research_mean": r["mu_r"],
                "research_line_anchored_point": r.get("mu_r_point"),
                "served_p_home_or_over_pct": 100 * r["p_served"], "research_p_home_or_over_pct":
                    None if pd.isna(r["p_r"]) else 100 * r["p_r"],
                "research_no_call": r["no_call_r"], "actual": act[i], "home_or_over_won": o[i],
                "control_bet_side": int(ctrl.loc[r["pick_id"], "side"]) if r["pick_id"] in ctrl.index else 0,
                "control_pnl_flat_u": float(ctrl.loc[r["pick_id"], "pnl_unit"]) if r["pick_id"] in ctrl.index else 0.0,
                "research_bet_side": int(rs.loc[r["pick_id"], "side"]) if r["pick_id"] in rs.index else 0,
                "research_pnl_flat_u": float(rs.loc[r["pick_id"], "pnl_unit"]) if r["pick_id"] in rs.index else 0.0,
            })  # fmt: skip
    _ = pin
    return pd.DataFrame(recs)


def cmd_read(a: argparse.Namespace) -> int:
    import challenger as ch

    sha = guard()
    plumb = c.read_json(PLUMB_PATH)
    if plumb["stop"]:
        c.refuse("plumbing null failed: stop")
    pin = c.read_json(PIN_PATH)
    last = frame.last_complete_day()
    df = load_frame()
    cf = clean_frame(last) if last else pd.DataFrame()
    if len(cf):
        df = pd.concat([df, cf], ignore_index=True)
    window = (
        f"all settled game days <= {last} (clean days >= {c.FIRST_CLEAN_DAY}: {'yes' if len(cf) else 'none'})"
    )
    append_read_line(sha, window)
    j = join_all(df, last)
    w3_open = ch.read_logged(ch.add4_sha(), "W3")  # only after the single W3 read, never merely after its gate
    res = score(j, pin, w3_open)
    out = {"rule_pin_sha256": sha, "window": window, "last_complete_day": last, "w3_open": w3_open,
           "markets": res, "family": family(res), "plumbing": plumb}  # fmt: skip
    c.write_json(RESULT, out)
    sbs = side_by_side(j, pin, w3_open)
    sbs.to_csv(SIDE_CSV, index=False, lineterminator="\n")
    print("read logged; window:", window)
    for r in out["family"]["members"]:
        print(r)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("dev", "pin-rule", "plumbing", "read"):
        sub.add_parser(name)
    a = p.parse_args(argv)
    return {"dev": cmd_dev, "pin-rule": cmd_pin, "plumbing": cmd_plumbing, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
