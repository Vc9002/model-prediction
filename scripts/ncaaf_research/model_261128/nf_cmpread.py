"""The comparison arithmetic, the accuracy read, the addendum text and the rehearsal (quick 261128-64i, T3).

Everything that touches an outcome lives here and sits behind ``nf_common.guard_seasons``: the ledger outcome loader, the
2025/2026 score rows, the ESPN closes and the v5 replay rows of sealed seasons all refuse to run without a valid
``UnlockToken`` (issued by ``nf_compare.issue_token`` after the whole pin holds). ``rehearse`` runs the SAME code on a
synthetic ledger (random results, the real table layout) and 2024 data, with no token.

Rules (pinned, verbatim in the addendum): a bet is flat 1 unit at the logged ask, fee-free, win 1/ask - 1, loss -1, push 0;
ROI = PnL / bets; win rate = W / (W + L). The new model takes the logged side when p >= 0.5 and p - ask >= thr, the other
side only where the other side's executable ask exists in the same archived two-sided snapshot.
"""

from __future__ import annotations

import json
import math
import random
import sqlite3
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nf_common
import numpy as np
from nf_common import (
    OUT,
    REPO,
    SEALED_SEASONS,
    SealedError,
    assert_no_american_odds,
    canonical_sha256,
    et_date,
    file_sha256,
    guard_seasons,
    parse_kickoff,
    read_json,
)

THRESHOLDS: tuple[float, ...] = (0.0, 0.035, 0.05)
N_BOOT = 2000
SEED = 0
LEVEL = 0.90
CHAMPION = "cfb-structural-v5.2"
FAMILY_IDS: tuple[str, ...] = ("cfb-structural-v4", "cfb-structural-v5", "cfb-structural-v5.1")
FAMILY_LABEL = "FAMILY_v4_v5"
MARKETS = ("moneyline", "spread", "total")
TIERS = ("flat", "main")
TAKER_FEE_COEF = 0.07  # fee sensitivity only: cost = ask + 0.07 * ask * (1 - ask)
MIN_WEEKS_FOR_WEEK_BOOT = 6
LEAK_SPREAD_WIN_RATE = 0.55
LEAK_MIN_PICKS = 200
REPLAY = REPO / "data" / "research" / "ncaaf_v7_work" / "v5_replay_rows.jsonl"
SERVED_V52 = REPO / "config" / "models" / "cfb-structural-v5.2.json"
ABLATIONS = OUT / "ablations.json"
WORK = nf_common.CACHE / "compare_work"


# ================================================================================================ returns and decisions
def normalize_result(raw: Any) -> str | None:
    """win / loss / push, else None (counted as other and excluded, never guessed)."""
    v = str(raw).strip().lower() if raw is not None else ""
    return v if v in ("win", "loss", "push") else None


def flat_return(result: str, ask: float) -> float:
    """Flat 1 unit at ``ask``, fee-free: win 1/ask - 1, loss -1, push 0."""
    if result == "win":
        return 1.0 / ask - 1.0
    if result == "loss":
        return -1.0
    return 0.0


def fee_return(result: str, ask: float) -> float:
    """Taker-fee sensitivity: the fee 0.07 * ask * (1 - ask) is added to the cost of a contract."""
    cost = ask + TAKER_FEE_COEF * ask * (1.0 - ask)
    if result == "win":
        return 1.0 / cost - 1.0
    if result == "loss":
        return -1.0
    return 0.0


def complement(result: str) -> str:
    return {"win": "loss", "loss": "win", "push": "push"}[result]


def decide(row: Mapping[str, Any], thr: float, *, secondary: bool = False) -> dict[str, Any]:
    """The new model's decision on one logged pick. ``side``: same / opp / pass / opp_no_price / no_prediction.

    p = raw no-push probability of the logged selection. p >= 0.5: take the logged side iff p - ask >= thr (a tie at 0.5
    goes to the logged side). p < 0.5: the model prefers the other side; it is scored only if the other side's executable
    ask exists in the same snapshot (take iff 1 - p - ask_opp >= thr), else it is ``opp_no_price`` (counted, excluded)."""
    p = row.get("p_nopush")
    if secondary:
        # secondary, labelled: the close-anchored calibrated value, only where the raw probability is inside the calibrator's fit range
        p = row.get("p_nopush_cal_close_anchored")
        if (
            row.get("mapped")
            and row.get("new_no_call") is None
            and (p is None or row.get("cal_in_fitted_range_cal_close_anchored") is not True)
        ):
            return {"side": "cal_out_of_range"}
    if not row.get("mapped") or row.get("new_no_call") is not None or p is None:
        return {"side": "no_prediction"}
    ask = float(row["ask"])
    if p >= 0.5:
        return {"side": "same", "ask": ask} if p - ask >= thr else {"side": "pass"}
    snap = row.get("snapshot") or {}
    if not snap.get("opp_eligible"):
        return {"side": "opp_no_price"}
    ask_opp = float(snap["ask_opp"])
    return {"side": "opp", "ask": ask_opp} if (1.0 - p) - ask_opp >= thr else {"side": "pass"}


def bet_result(row: Mapping[str, Any], dec: Mapping[str, Any]) -> str:
    return row["result"] if dec["side"] == "same" else complement(row["result"])


# ================================================================================================ bootstrap
def boot_ratio(
    clusters: Sequence[Any],
    num: Sequence[float],
    den: Sequence[float],
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    level: float = LEVEL,
) -> dict[str, Any]:
    """Point estimate sum(num)/sum(den) and a percentile interval resampling whole clusters (all rows of a game, or of a
    week, stay together). Deterministic: ``default_rng(seed)``. A single cluster has no interval."""
    num_a, den_a = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    d_all = float(den_a.sum())
    point = float(num_a.sum() / d_all) if d_all > 0 else None
    ids, inv = np.unique(np.asarray([str(c) for c in clusters]), return_inverse=True)
    k = len(ids)
    out: dict[str, Any] = {
        "point": point,
        "lo": None,
        "hi": None,
        "n_clusters": int(k),
        "n_boot": n_boot,
        "seed": seed,
    }
    if k < 2 or point is None:
        return out
    num_c = np.bincount(inv, weights=num_a, minlength=k)
    den_c = np.bincount(inv, weights=den_a, minlength=k)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    nn, dd = num_c[idx].sum(axis=1), den_c[idx].sum(axis=1)
    ok = dd > 0
    if not ok.any():
        return out
    ratio = nn[ok] / dd[ok]
    tail = (1.0 - level) / 2.0 * 100.0
    out["lo"], out["hi"] = (float(x) for x in np.percentile(ratio, [tail, 100.0 - tail]))
    return out


def excludes_zero(ci: Mapping[str, Any]) -> bool:
    return ci.get("lo") is not None and (ci["lo"] > 0 or ci["hi"] < 0)


def iso_week(day: str) -> str:
    y, w, _ = date.fromisoformat(day).isocalendar()
    return f"{y}-W{w:02d}"


# ================================================================================================ cell statistics
def summarize_bets(
    clusters: Sequence[str],
    rets: Sequence[float],
    results: Sequence[str],
    stakes: Sequence[float] | None = None,
    fee_rets: Sequence[float] | None = None,
) -> dict[str, Any]:
    n = len(rets)
    w, l_, p = results.count("win"), results.count("loss"), results.count("push")
    st = [1.0] * n if stakes is None else list(stakes)
    pnl = float(sum(rets))
    staked = float(sum(st))
    out: dict[str, Any] = {
        "bets": n,
        "W": w,
        "L": l_,
        "P": p,
        "win_rate": (w / (w + l_)) if (w + l_) else None,
        "pnl": pnl,
        "staked": staked,
        "roi": (pnl / staked) if staked > 0 else None,
    }
    if n:
        out["roi_ci90_by_game"] = boot_ratio(clusters, rets, st)
        out["win_rate_ci90_by_game"] = boot_ratio(
            clusters,
            [1.0 if r == "win" else 0.0 for r in results],
            [0.0 if r == "push" else 1.0 for r in results],
        )
        out["roi_excludes_zero"] = excludes_zero(out["roi_ci90_by_game"])
    if fee_rets is not None and n:
        out["roi_with_taker_fee"] = float(sum(fee_rets) / staked) if staked > 0 else None
    return out


def production_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The ledger's own record as logged (units and pnl_units) and the same rows under flat-1u-at-logged-ask."""
    if not rows:
        return {"rows": 0}
    cl = [r["event_id"] for r in rows]
    res = [r["result"] for r in rows]
    logged = summarize_bets(cl, [r["pnl_units"] for r in rows], res, [r["units"] for r in rows])
    flat = summarize_bets(cl, [flat_return(r["result"], r["ask"]) for r in rows], res, None,
                          [fee_return(r["result"], r["ask"]) for r in rows])  # fmt: skip
    return {"rows": len(rows), "as_logged_units": logged, "flat_1u_at_logged_ask": flat}


def production_by_logged_edge(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for thr in THRESHOLDS:
        sub = [
            r
            for r in rows
            if r["logged_model_probability"] is not None and r["logged_model_probability"] - r["ask"] >= thr
        ]
        s = production_stats(sub)
        out[f"{thr:.3f}"] = s
    return out


def new_model_stats(
    rows: Sequence[Mapping[str, Any]], thr: float, *, secondary: bool = False
) -> dict[str, Any]:
    """Stats of the new model's bets over ``rows`` at threshold ``thr`` (decision counts included). ``secondary`` uses the
    close-anchored calibrated probability where in range (labelled, outside the pinned family)."""
    cl: list[str] = []
    rets: list[float] = []
    fees: list[float] = []
    res: list[str] = []
    counts: Counter = Counter()
    for r in rows:
        d = decide(r, thr, secondary=secondary)
        counts[d["side"]] += 1
        if d["side"] in ("same", "opp"):
            br = bet_result(r, d)
            cl.append(r["event_id"])
            rets.append(flat_return(br, d["ask"]))
            fees.append(fee_return(br, d["ask"]))
            res.append(br)
    out = summarize_bets(cl, rets, res, None, fees)
    out["decisions"] = dict(sorted(counts.items()))
    return out


def paired_vs_production(rows: Sequence[Mapping[str, Any]], thr: float) -> dict[str, Any]:
    """Per-pick PnL of the new model (0 for a pass) minus the production pick at the logged ask, on the rows the new model
    can score (a prediction exists and it is not an opposite side with no executable price). The week interval is reported
    only when the cell spans at least ``MIN_WEEKS_FOR_WEEK_BOOT`` ISO weeks."""
    cl: list[str] = []
    diffs: list[float] = []
    weeks: list[str] = []
    for r in rows:
        d = decide(r, thr)
        if d["side"] in ("no_prediction", "opp_no_price"):
            continue
        prod = flat_return(r["result"], r["ask"])
        new = flat_return(bet_result(r, d), d["ask"]) if d["side"] in ("same", "opp") else 0.0
        cl.append(r["event_id"])
        diffs.append(new - prod)
        weeks.append(iso_week(et_date(r["event_start_utc"])))
    out: dict[str, Any] = {"pairs": len(diffs)}
    if not diffs:
        return out
    out["mean_diff_pnl_per_pick"] = float(np.mean(diffs))
    out["ci90_by_game"] = boot_ratio(cl, diffs, [1.0] * len(diffs))
    out["distinguishable"] = excludes_zero(out["ci90_by_game"])
    n_weeks = len(set(weeks))
    if n_weeks >= MIN_WEEKS_FOR_WEEK_BOOT:
        out["ci90_by_week"] = boot_ratio(weeks, diffs, [1.0] * len(diffs))
    else:
        out["ci90_by_week"] = f"not assessable by week ({n_weeks} weeks)"
    return out


def baseline_contract(name: str, market: str, sel: str, ask: float, line: float | None) -> bool:
    if name == "home_spread":
        return market == "spread" and sel == "home"
    if name == "over":
        return market == "total" and sel == "over"
    if name == "away_dog":
        if sel != "away":
            return False
        return (market == "moneyline" and ask < 0.5) or (market == "spread" and line is not None and line > 0)
    if name == "favourite":
        if market == "moneyline":
            return ask >= 0.5
        return market == "spread" and line is not None and line < 0
    if name == "production_logged_side":
        return True
    raise KeyError(name)


BASELINES = ("home_spread", "over", "away_dog", "favourite", "production_logged_side")


def baseline_stats(rows: Sequence[Mapping[str, Any]], name: str) -> dict[str, Any]:
    """The named side of each mapped pick at its executable price: the logged side at the logged ask, else the other side at
    its snapshot ask where eligible, else excluded (counted)."""
    cl: list[str] = []
    rets: list[float] = []
    res: list[str] = []
    excluded = not_applicable = 0
    for r in rows:
        if not r.get("mapped"):
            continue
        market, sel, ask = r["market"], r["frame_selection"], float(r["ask"])
        line = None if r["line"] is None else float(r["line"])
        if baseline_contract(name, market, sel, ask, line):
            br, price = r["result"], ask
        else:
            snap = r.get("snapshot") or {}
            if not snap.get("opp_eligible"):
                # whether the other side would qualify is unknowable without its price: counted as excluded only when the
                # pick market can host the baseline at all
                if _market_can_host(name, market):
                    excluded += 1
                else:
                    not_applicable += 1
                continue
            osel, oline, oask = snap["opp_selection"], snap.get("opp_line"), float(snap["ask_opp"])
            if not baseline_contract(name, market, osel, oask, None if oline is None else float(oline)):
                not_applicable += 1
                continue
            br, price = complement(r["result"]), oask
        cl.append(r["event_id"])
        rets.append(flat_return(br, price))
        res.append(br)
    out = summarize_bets(cl, rets, res)
    out["excluded_no_executable_price"] = excluded
    out["not_applicable"] = not_applicable
    return out


def _market_can_host(name: str, market: str) -> bool:
    return {
        "home_spread": market == "spread",
        "over": market == "total",
        "away_dog": market in ("moneyline", "spread"),
        "favourite": market in ("moneyline", "spread"),
        "production_logged_side": True,
    }[name]


def row_accuracy(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Brier and log loss on the rows the new model scored (pushes excluded): the logged model probability, the new model's
    RAW no-push probability of the same selection, and the price (the logged ask)."""
    ys, plog, pnew, pask = [], [], [], []
    for r in rows:
        if not r.get("mapped") or r.get("p_nopush") is None or r.get("new_no_call") is not None:
            continue
        if r["result"] == "push" or r["logged_model_probability"] is None:
            continue
        ys.append(1.0 if r["result"] == "win" else 0.0)
        plog.append(float(r["logged_model_probability"]))
        pnew.append(float(r["p_nopush"]))
        pask.append(float(r["ask"]))
    if not ys:
        return {"n": 0}
    y = np.array(ys)

    def one(p: Sequence[float]) -> dict[str, float]:
        a = np.clip(np.array(p), 1e-6, 1 - 1e-6)
        return {
            "brier": float(((a - y) ** 2).mean()),
            "log_loss": float(-(y * np.log(a) + (1 - y) * np.log(1 - a)).mean()),
        }

    return {
        "n": len(ys),
        "win_rate": float(y.mean()),
        "logged_model": one(plog),
        "new_model": one(pnew),
        "price": one(pask),
    }


# ================================================================================================ cell grid
def attach_dedup(rows: list[dict[str, Any]]) -> None:
    """Mark the earliest row (created_at_utc, then key) of each (tier, event, market): the 'one decision per game-market' set."""
    best: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in rows:
        k = (r["ledger_tier"], r["event_id"], r["market"])
        cur = best.get(k)
        if cur is None or (r["created_at_utc"], r["key"]) < (cur["created_at_utc"], cur["key"]):
            best[k] = r
    for r in rows:
        r["dedup_first"] = best[(r["ledger_tier"], r["event_id"], r["market"])] is r


def model_views(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    out: dict[str, list[Mapping[str, Any]]] = {}
    ids = sorted({r["model_id"] for r in rows})
    for m in ids:
        out[m] = [r for r in rows if r["model_id"] == m]
    out[FAMILY_LABEL] = [r for r in rows if r["model_id"] in FAMILY_IDS]
    out["ALL"] = list(rows)
    out["ALL_dedup"] = [r for r in rows if r["dedup_first"]]
    return out


def headline_family(tier: str, model: str, market: str, prov: str) -> bool:
    """The pinned multiplicity family: new minus the champion and new minus the v4/v5 family, per market and pooled over
    markets, per tier, pooled over price provenance (each at the three thresholds). Everything else is exploratory."""
    return model in (CHAMPION, FAMILY_LABEL) and prov == "ALL" and market in (*MARKETS, "ALL")


def one_cell(
    crows: Sequence[Mapping[str, Any]], tier: str, model: str, market: str, prov: str, head: bool
) -> tuple[dict[str, Any], int]:
    """All blocks of one cell and the number of paired tests it holds."""
    cell: dict[str, Any] = {
        "tier": tier, "model": model, "market": market, "provenance": prov, "headline_family": head,
        "production": production_stats(crows),
        "production_by_logged_edge": production_by_logged_edge(crows),
        "row_accuracy": row_accuracy(crows),
        "new_model": {},
        "new_model_secondary_cal_close_anchored": {
            "label": "SECONDARY, labelled: close-anchored calibrated probability, only where in range; identical to the raw value on spread and moneyline (calibrators none); never in the pinned family",
            "by_threshold": {},
        },
        "paired_new_minus_production": {},
        "baselines": {n: baseline_stats(crows, n) for n in BASELINES},
    }  # fmt: skip
    cell["new_model_coverage_at_thr0"] = dict(sorted(Counter(decide(r, 0.0)["side"] for r in crows).items()))
    tests = 0
    for thr in THRESHOLDS:
        cell["new_model"][f"{thr:.3f}"] = new_model_stats(crows, thr)
        cell["new_model_secondary_cal_close_anchored"]["by_threshold"][f"{thr:.3f}"] = new_model_stats(
            crows, thr, secondary=True
        )
        pr = paired_vs_production(crows, thr)
        cell["paired_new_minus_production"][f"{thr:.3f}"] = pr
        tests += int(bool(pr.get("pairs")))
    return cell, tests


def error_cell(
    crows: Sequence[Mapping[str, Any]], tier: str, model: str, market: str, prov: str, head: bool, error: str
) -> dict[str, Any]:
    """A cell that failed: kept in the result with its error so no downstream block misses a key."""
    return {
        "tier": tier, "model": model, "market": market, "provenance": prov, "headline_family": head, "error": error,
        "production": {"rows": len(crows)}, "production_by_logged_edge": {}, "row_accuracy": {"n": 0}, "new_model": {},
        "new_model_secondary_cal_close_anchored": {"by_threshold": {}}, "paired_new_minus_production": {}, "baselines": {},
        "new_model_coverage_at_thr0": {},
    }  # fmt: skip


def build_cells(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Every cell: tier x model view x market x price provenance (rule label), each with production, new-model, paired,
    baseline and row-accuracy blocks. Cells with no rows are not emitted."""
    attach_dedup(rows)
    cells: dict[str, Any] = {}
    n_tests = n_headline = 0
    for tier in TIERS:
        in_tier = [r for r in rows if r["ledger_tier"] == tier]
        views = model_views(in_tier)
        for model, vrows in views.items():
            for market in (*MARKETS, "ALL"):
                mrows = vrows if market == "ALL" else [r for r in vrows if r["market"] == market]
                provs = sorted({r["provenance_rule_label"] for r in mrows})
                for prov in (*provs, "ALL"):
                    crows = (
                        mrows if prov == "ALL" else [r for r in mrows if r["provenance_rule_label"] == prov]
                    )
                    if not crows:
                        continue
                    key = f"{tier}|{model}|{market}|{prov}"
                    head = headline_family(tier, model, market, prov)
                    try:
                        cell, tests = one_cell(crows, tier, model, market, prov, head)
                        n_tests += tests
                        n_headline += tests * int(head)
                    except Exception as exc:  # noqa: BLE001 - one bad cell must not cost the whole read
                        cell = error_cell(
                            crows, tier, model, market, prov, head, f"{type(exc).__name__}: {exc}"
                        )
                    cells[key] = cell
    return {"cells": cells, "multiplicity": {"cells": len(cells), "cells_with_error": sum(1 for c in cells.values() if "error" in c), "paired_tests": n_tests, "paired_tests_in_headline_family": n_headline,
                                             "expected_false_positives_at_10pct": round(0.10 * n_tests, 1)}}  # fmt: skip


def label_cells(cells: dict[str, Any]) -> dict[str, Any]:
    """Distinguishable only when the 90% interval of the paired difference excludes zero; exploratory unless the cell is in the
    pinned family AND the family size is respected (the headline family is small by construction)."""
    out = {"distinguishable_cells": [], "headline_family_cells": []}
    for key, c in cells.items():
        for thr, p in (c.get("paired_new_minus_production") or {}).items():
            if p.get("distinguishable"):
                out["distinguishable_cells"].append({"cell": key, "thr": thr, "exploratory": not c.get("headline_family"),
                                                     "mean_diff": p.get("mean_diff_pnl_per_pick"), "ci90": [p["ci90_by_game"]["lo"], p["ci90_by_game"]["hi"]]})  # fmt: skip
            if c.get("headline_family") and p.get("pairs"):
                out["headline_family_cells"].append(key + f"|thr{thr}")
    return out


def verdicts(cells: Mapping[str, Any]) -> dict[str, Any]:
    """Per market and tier: new model vs the champion and vs the v4/v5 family, at each threshold, never headline-picked:
    distinguishable means the 90% game interval of the paired per-pick PnL difference excludes zero."""
    out: dict[str, Any] = {}
    for tier in TIERS:
        for market in (*MARKETS, "ALL"):
            for vs in (CHAMPION, FAMILY_LABEL):
                c = cells.get(f"{tier}|{vs}|{market}|ALL")
                if c is None:
                    continue
                per: dict[str, Any] = {}
                for thr, p in (c.get("paired_new_minus_production") or {}).items():
                    per[thr] = {
                        "pairs": p.get("pairs", 0),
                        "mean_diff": p.get("mean_diff_pnl_per_pick"),
                        "n_clusters": (p.get("ci90_by_game") or {}).get("n_clusters"),
                        "ci90_by_game": None
                        if "ci90_by_game" not in p
                        else [p["ci90_by_game"]["lo"], p["ci90_by_game"]["hi"]],
                        "verdict": "distinguishable" if p.get("distinguishable") else "not distinguishable",
                    }
                out[f"{tier}|{market}|new_minus_{vs}"] = per
    return out


# ================================================================================================ ledger outcomes (ONE function)
def _chunks(seq: Sequence[Any], n: int) -> Any:
    for i in range(0, len(seq), n):
        yield list(seq[i : i + n])


def load_ledger_outcomes(
    db: Path, keys: Sequence[str], *, token: object | None, synthetic: bool = False
) -> dict[str, dict[str, Any]]:
    """THE function that reads ledger outcomes: result, pnl_units (and the outcome-free fields again, for the drift check) of
    the pinned (tier, pick_id) keys. The real ledger needs a valid UnlockToken; a synthetic ledger (rehearsal) is refused
    when it resolves to the real runtime ledger."""
    if synthetic:
        from model_prediction.runtime_paths import RuntimePaths

        try:
            real = RuntimePaths.resolve(require_external_runtime=True).ledgers_db
        except Exception:  # noqa: BLE001 - no runtime root (CI): there is no real ledger this path could be
            real = None
        if real is not None and Path(db).resolve() == Path(real).resolve():
            raise SealedError("synthetic mode refused: the path is the real ledger")
    else:
        guard_seasons([2026], token)
    con = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    out: dict[str, dict[str, Any]] = {}
    try:
        for chunk in _chunks(list(keys), 400):
            marks = ",".join("?" * len(chunk))
            cur = con.execute(
                "SELECT ledger_tier, pick_id, status, result, pnl_units, units, market_probability, line, model_probability "
                f"FROM ledger_records WHERE sport = 'ncaaf' AND (ledger_tier || '|' || pick_id) IN ({marks})",
                chunk,
            )
            for tier, pid, status, result, pnl, units, ask, line, mp in cur.fetchall():
                out[f"{tier}|{pid}"] = {
                    "status": status,
                    "result": result,
                    "pnl_units": pnl,
                    "units": units,
                    "ask": ask,
                    "line": line,
                    "model_probability": mp,
                }
    finally:
        con.close()
    return out


def join_outcomes(
    rows: Sequence[dict[str, Any]], outcomes: Mapping[str, Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Attach result and pnl to the pinned rows. A row that drifted since the pin (status not settled any more, ask, line or
    units changed, row gone) or carries a result outside win/loss/push is excluded and counted, never crashes the read."""
    kept: list[dict[str, Any]] = []
    audit: Counter = Counter()
    for r in rows:
        o = outcomes.get(r["key"])
        if o is None:
            audit["row_gone"] += 1
            continue
        res = normalize_result(o["result"])
        if o["status"] != "settled":
            audit["status_changed"] += 1
        elif o["ask"] is None or abs(float(o["ask"]) - float(r["ask"])) > 1e-9:
            audit["ask_changed"] += 1
        elif (o["line"] is None) != (r["line"] is None) or (
            o["line"] is not None and abs(float(o["line"]) - float(r["line"])) > 1e-9
        ):
            audit["line_changed"] += 1
        elif o["units"] is None or abs(float(o["units"]) - float(r["units"])) > 1e-9:
            audit["units_changed"] += 1
        elif res is None or o["pnl_units"] is None:
            audit["other_result"] += 1
        else:
            kept.append({**r, "result": res, "pnl_units": float(o["pnl_units"])})
            audit["joined"] += 1
    return kept, dict(sorted(audit.items()))


def grade_consistency(
    rows: Sequence[Mapping[str, Any]], frame: Any, *, token: object | None
) -> dict[str, Any]:
    """Diagnostic: the ledger result against the result recomputed from the ESPN score of the mapped game (frame snapshot)."""
    import forward_core as fc

    guard_seasons(
        [g.season for g in (frame.by_id[r["event_id"]] for r in rows if r["event_id"] in frame.by_id)], token
    )
    agree = disagree = unknown = 0
    for r in rows:
        g = frame.by_id.get(r["event_id"])
        if g is None or not g.final or g.home_score is None or g.away_score is None or not r.get("mapped"):
            unknown += 1
            continue
        score = {"margin": g.home_score - g.away_score, "total": g.home_score + g.away_score}
        won = fc.grade(
            {"market_type": r["market"], "selection": r["frame_selection"], "line": r["line"]}, score
        )
        got = "push" if won is None else ("win" if won else "loss")
        if got == r["result"]:
            agree += 1
        else:
            disagree += 1
    return {"agree": agree, "disagree": disagree, "unknown": unknown}


# ================================================================================================ accuracy
def _ndtr(x: np.ndarray) -> np.ndarray:
    from scipy.special import ndtr

    return ndtr(x)


def eval_rows(
    preds: Sequence[Mapping[str, Any]],
    frame: Any,
    seasons: Sequence[int],
    *,
    token: object | None,
    source: str = "new",
    lined: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Rows for ``nf_eval.score_rows``: a prediction row joined to the final score of its game. ``source`` picks the
    projection columns (new, v2, elo). Sealed seasons need the token (refused before any score is read)."""
    guard_seasons(list(seasons), token)
    cols = {
        "new": ("mu_margin", "mu_total", "p_home_win"),
        "v2": ("v2_mu_margin", "v2_mu_total", "v2_p_home_win"),
        "elo": ("elo_mu_margin", "elo_mu_total", "elo_p_home_win"),
    }[source]
    out = []
    for p in preds:
        if p["season"] not in seasons or p.get("no_call") is not None or p.get(cols[0]) is None:
            continue
        g = frame.by_id.get(str(p["event_id"]))
        if g is None or not g.final or g.home_score is None or g.away_score is None:
            continue
        out.append(
            {
                "season": p["season"], "event_id": str(p["event_id"]), "game_class": p["game_class"], "min_gp": p["min_gp"],
                "week": p.get("week"), "postseason": bool(p.get("postseason")), "lined": lined is not None and str(p["event_id"]) in lined,
                "margin": float(g.home_score - g.away_score), "total": float(g.home_score + g.away_score),
                "proj_margin": float(p[cols[0]]), "proj_total": None if p.get(cols[1]) is None else float(p[cols[1]]),
                "p_home": float(p[cols[2]]), "et_date": p["et_date"],
            }
        )  # fmt: skip
    return out


def v52_reference_rows(
    preds: Sequence[Mapping[str, Any]],
    frame: Any,
    season: int,
    *,
    token: object | None,
    replay: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """v5.2 walk-forward replay reconstruction: linear maps raw -> margin / total fitted on replay seasons before ``season``
    (outcomes from the frame), applied to the replay's raw values of ``season``. Labelled a reconstruction: the served
    artifact was fit on data that includes later seasons."""
    fit_seasons = sorted({r["season"] for r in replay.values() if r["season"] < season})
    guard_seasons([season, *fit_seasons], token)
    fit = [
        (r["raw_margin"], r["raw_total"], frame.by_id[e])
        for e, r in replay.items()
        if r["season"] < season and e in frame.by_id and frame.by_id[e].final
    ]
    xm = np.array([a for a, _, _ in fit])
    ym = np.array([g.home_score - g.away_score for _, _, g in fit], dtype=float)
    xt = np.array([b for _, b, _ in fit])
    yt = np.array([g.home_score + g.away_score for _, _, g in fit], dtype=float)
    bm, bt = np.polyfit(xm, ym, 1), np.polyfit(xt, yt, 1)
    sigma = float(np.sqrt(np.mean((ym - np.polyval(bm, xm)) ** 2)))
    out = []
    for p in preds:
        if p["season"] != season or p.get("no_call") is not None:
            continue
        r = replay.get(str(p["event_id"]))
        g = frame.by_id.get(str(p["event_id"]))
        if r is None or g is None or not g.final or r["season"] != season:
            continue
        pm = float(np.polyval(bm, r["raw_margin"]))
        out.append(
            {
                "season": season, "event_id": str(p["event_id"]), "game_class": p["game_class"], "min_gp": p["min_gp"], "week": p.get("week"),
                "postseason": bool(p.get("postseason")), "lined": False, "margin": float(g.home_score - g.away_score),
                "total": float(g.home_score + g.away_score), "proj_margin": pm, "proj_total": float(np.polyval(bt, r["raw_total"])),
                "p_home": float(_ndtr(np.array([pm / sigma]))[0]), "et_date": p["et_date"],
            }
        )  # fmt: skip
    return out


def load_replay(
    seasons: Sequence[int], *, token: object | None
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """v5 replay rows of the requested seasons (and every earlier season, for the walk-forward fit), and the audit of rows
    skipped because a field did not parse. Sealed seasons need the token."""
    guard_seasons(list(seasons), token)
    out: dict[str, dict[str, Any]] = {}
    audit = {"rows_kept": 0, "rows_unparseable_skipped": 0}
    with REPLAY.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
                s = r.get("season")
                if isinstance(s, bool) or not isinstance(s, int) or s > max(seasons):
                    continue
                row = {"season": s, "raw_margin": float(r["raw_margin"]), "raw_total": float(r["raw_total"])}
                if not (math.isfinite(row["raw_margin"]) and math.isfinite(row["raw_total"])):
                    raise ValueError("non-finite raw value")
                out[str(r["event_id"])] = row
                audit["rows_kept"] += 1
            except (ValueError, TypeError, KeyError):
                audit["rows_unparseable_skipped"] += 1
    return out, audit


def load_closes(
    event_ids: Mapping[str, str], seasons: Sequence[int], *, token: object | None
) -> dict[str, dict[str, Any]]:
    """ESPN consensus closes (fetched at or after kickoff + 5 h) for ``event_id -> kickoff iso`` of the given seasons."""
    guard_seasons(list(seasons), token)
    import forward_core as fc

    closes, _audit = fc.forward_closes({e: {"start_utc": k} for e, k in event_ids.items()})
    return closes


def close_rows(
    base: Sequence[Mapping[str, Any]], closes: Mapping[str, Mapping[str, Any]], sigma: float
) -> list[dict[str, Any]]:
    out = []
    for r in base:
        c = closes.get(r["event_id"])
        if c is None or c.get("hsl") is None:
            continue
        pm = -float(c["hsl"])
        out.append(
            {
                **r,
                "proj_margin": pm,
                "proj_total": c.get("total"),
                "p_home": float(_ndtr(np.array([pm / sigma]))[0]),
                "lined": True,
            }
        )
    return out


def iso_kick(moment: Any) -> str:
    return nf_common.iso_utc(moment)


def over_lean_share(
    new_rows: Sequence[Mapping[str, Any]], closes: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    n = over = 0
    for r in new_rows:
        c = closes.get(r["event_id"])
        if c is None or c.get("total") is None or r.get("proj_total") is None:
            continue
        n += 1
        over += int(r["proj_total"] > float(c["total"]))
    return {"n": n, "share_proj_total_above_close": (over / n) if n else None}


def paired_abs_error(
    a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]], key: str
) -> dict[str, Any]:
    """Mean of |err_a| - |err_b| on the common games (negative: a is more accurate), 90% interval by ET date."""
    by_b = {r["event_id"]: r for r in b}
    cl, diffs = [], []
    for r in a:
        o = by_b.get(r["event_id"])
        if o is None or r.get("proj_" + key) is None or o.get("proj_" + key) is None:
            continue
        ea = abs(r[key] - r["proj_" + key])
        eb = abs(o[key] - o["proj_" + key])
        cl.append(r["et_date"])
        diffs.append(ea - eb)
    if not diffs:
        return {"pairs": 0}
    ci = boot_ratio(cl, diffs, [1.0] * len(diffs))
    return {
        "pairs": len(diffs),
        "mean_abs_error_diff": float(np.mean(diffs)),
        "ci90_by_et_date": ci,
        "excludes_zero": excludes_zero(ci),
    }


def _safe(block: dict[str, Any], name: str, fn: Any, default: Any = None) -> Any:
    """Run one piece of the accuracy read; a failure is recorded in ``block['errors']`` and the rest still runs."""
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - recorded, never swallowed silently
        block.setdefault("errors", {})[name] = f"{type(exc).__name__}: {exc}"
        return default


def _season_block(
    sp: Sequence[Mapping[str, Any]],
    frame: Any,
    season: int,
    *,
    token: object | None,
    sigma_close: float,
    replay: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    from nf_eval import score_rows

    block: dict[str, Any] = {"n_predicted_rows": len(sp)}
    kick = {str(p["event_id"]): p["kickoff_utc"] for p in sp}
    closes = _safe(block, "closes", lambda: load_closes(kick, [season], token=token), {})
    lined = {e for e, c in closes.items() if c.get("hsl") is not None}
    block["closes_with_spread"] = len(lined)
    sets: dict[str, list[dict[str, Any]]] = {}
    for name in ("new", "v2", "elo"):
        sets[name] = _safe(
            block,
            name,
            lambda name=name: eval_rows(sp, frame, [season], token=token, source=name, lined=lined),
            [],
        )
    sets["v52_reconstruction"] = _safe(
        block,
        "v52_reconstruction",
        lambda: [
            {**r, "lined": r["event_id"] in lined}
            for r in v52_reference_rows(sp, frame, season, token=token, replay=replay)
        ],
        [],
    )
    sets["espn_close"] = _safe(block, "espn_close", lambda: close_rows(sets["new"], closes, sigma_close), [])
    block["metrics"] = {
        k: _safe(block, f"metrics_{k}", lambda v=v: score_rows(v, token=token)) for k, v in sets.items() if v
    }
    nonempty = [v for v in sets.values() if v]
    common = (
        set.intersection(*({r["event_id"] for r in v} for v in nonempty))
        if nonempty and all(sets.values())
        else set()
    )
    block["common_game_set_size"] = len(common)
    if common:
        block["metrics_common"] = {
            k: _safe(
                block,
                f"metrics_common_{k}",
                lambda v=v: score_rows([r for r in v if r["event_id"] in common], token=token),
            )
            for k, v in sets.items()
        }
    new = sets["new"]
    block["paired_new_minus"] = {
        name: _safe(
            block,
            f"paired_{name}",
            lambda rows=rows: {
                "margin": paired_abs_error(new, rows, "margin"),
                "total": paired_abs_error(new, rows, "total"),
            },
            {},
        )
        for name, rows in (
            ("elo", sets["elo"]),
            ("v52_reconstruction", sets["v52_reconstruction"]),
            ("espn_close", sets["espn_close"]),
        )
    }
    block["over_lean"] = {
        "new_primary": _safe(
            block, "over_lean_new", lambda: over_lean_share([r for r in new if r["lined"]], closes), {}
        ),
        "v52_reconstruction": _safe(
            block, "over_lean_v52", lambda: over_lean_share(sets["v52_reconstruction"], closes), {}
        ),
    }
    lined_close = {r["event_id"]: r for r in sets["espn_close"]}
    new_lined = [r for r in new if r["event_id"] in lined_close]
    if new_lined:
        mae_new = float(np.mean([abs(r["margin"] - r["proj_margin"]) for r in new_lined]))
        mae_close = float(
            np.mean([abs(r["margin"] - lined_close[r["event_id"]]["proj_margin"]) for r in new_lined])
        )
        block["tripwire_margin_mae_vs_close"] = {
            "n_lined": len(new_lined),
            "new": mae_new,
            "close": mae_close,
            "hit": mae_new < mae_close,
        }
    return block


def accuracy_block(
    preds: Sequence[Mapping[str, Any]],
    frame: Any,
    seasons: Sequence[int],
    *,
    token: object | None,
    sigma_close: float,
    label: str,
) -> dict[str, Any]:
    """New (primary, V2) vs Elo, the v5.2 reconstruction and the ESPN close, per season and on the common game set.
    Each season and each reference runs on its own: one unparseable row or a failed loader costs that piece only."""
    out: dict[str, Any] = {"label": label, "seasons": list(seasons)}
    replay, replay_audit = _safe(
        out, "load_replay", lambda: load_replay(list(seasons), token=token), ({}, {})
    )
    out["replay_audit"] = replay_audit
    for season in seasons:
        sp = [p for p in preds if p["season"] == season]
        try:
            out[str(season)] = _season_block(
                sp, frame, season, token=token, sigma_close=sigma_close, replay=replay
            )
        except Exception as exc:  # noqa: BLE001 - one season must not cost the other
            out[str(season)] = {
                "n_predicted_rows": len(sp),
                "errors": {"season": f"{type(exc).__name__}: {exc}"},
            }
    return out


def sigma_from_2024(frame: Any) -> float:
    """Spread of the ESPN close margin errors on 2024 lined games (no sealed season involved): the Normal link of the close reference."""
    kick = {g.event_id: iso_kick(g.kickoff) for g in frame.games if g.season == 2024 and g.in_universe}
    closes = load_closes(kick, [2024], token=None)
    errs = []
    for e, c in closes.items():
        g = frame.by_id.get(e)
        if g is not None and g.final and c.get("hsl") is not None:
            errs.append((g.home_score - g.away_score) - (-float(c["hsl"])))
    return float(np.sqrt(np.mean(np.square(errs)))) if errs else 13.0


def spread_win_rate_tripwire(cells: Mapping[str, Any]) -> dict[str, Any]:
    """New-model spread bets at thr 0, pooled over models and tiers (rows as logged and the one-per-game set)."""
    out = {}
    for model in ("ALL", "ALL_dedup"):
        w = l_ = 0
        for tier in TIERS:
            c = cells.get(f"{tier}|{model}|spread|ALL")
            s = ((c or {}).get("new_model") or {}).get("0.000")
            if (
                s
            ):  # an error cell has no new_model block: it contributes nothing and is visible as an error cell
                w, l_ = w + s.get("W", 0), l_ + s.get("L", 0)
        n = w + l_
        out[model] = {
            "decided_bets": n,
            "win_rate": (w / n) if n else None,
            "hit": bool(n >= LEAK_MIN_PICKS and w / n > LEAK_SPREAD_WIN_RATE),
        }
    return out


# ================================================================================================ the read
def load_pick_rows(path: Path | None = None) -> list[dict[str, Any]]:
    import nf_compare as cmp

    p = path or cmp.PICK_PRED
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows:
        snap = r.get("snapshot") or {}
        r["snapshot"] = snap
    return rows


def selection_2024_from_ablations() -> dict[str, Any]:
    """The 2024 selection-set rows (selection-biased by construction), cited from the pinned ablation file: nothing recomputed."""
    a = read_json(ABLATIONS)
    arm = a["arms"][a["selected"]["arm_id"]]
    return {
        "label": "2024 selection set: the arm was chosen on these games (selection-biased)",
        "arm_id": a["selected"]["arm_id"],
        "new_model": arm["metrics"],
        "elo": a["references"]["elo"]["metrics_2024"],
        "v52_walk_forward": a["references"]["v5.2_walk_forward"]["metrics_2024"],
    }


def run_read(
    *,
    token: object | None,
    rows: list[dict[str, Any]] | None = None,
    db: Path | None = None,
    synthetic: bool = False,
    frame: Any = None,
    accuracy_args: Mapping[str, Any] | Callable[[], Mapping[str, Any]] | None = None,
    label: str = "READ",
    checkpoint: Callable[[dict[str, Any]], None] | None = None,
    preflight_facts: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The comparison and accuracy read. The LEDGER comparison (win rate, ROI, PnL: the primary question) runs first; the heavy
    accuracy inputs (frame, 2025/2026 predictions, close sigma) are built lazily inside the accuracy block, so a crash there
    (a MemoryError while loading the frame) is recorded in ``errors`` and costs the accuracy block only. ``checkpoint`` receives
    the result after each block (the caller writes it atomically), so a crash keeps what completed. Every sub-step has its own
    try: a failure is recorded and never retried (the claim is already logged)."""
    from model_prediction.runtime_paths import RuntimePaths

    res: dict[str, Any] = {"label": label, "errors": {}}
    if preflight_facts is not None:
        res["preflight"] = dict(preflight_facts)

    def done() -> None:
        res["leak_suspect"] = leak_suspect(res)
        if checkpoint is not None:
            checkpoint(res)

    def step(name: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 - MemoryError included; recorded, never swallowed silently
            res["errors"][name] = f"{type(exc).__name__}: {exc}"
            return None

    prows = step("pick_rows", lambda: rows if rows is not None else load_pick_rows()) or []
    joined: list[dict[str, Any]] = []

    def load_join() -> None:
        nonlocal joined
        ledger = db or RuntimePaths.resolve(require_external_runtime=True).ledgers_db
        outcomes = load_ledger_outcomes(ledger, [r["key"] for r in prows], token=token, synthetic=synthetic)
        joined, audit = join_outcomes(prows, outcomes)
        res["join_audit"] = audit
        res["pinned_pick_rows"] = len(prows)
        res["joined_rows"] = len(joined)
        unmapped = Counter(r["map_status"] for r in prows if not r.get("mapped"))
        res["coverage_counts"] = {
            "mapped": sum(1 for r in prows if r.get("mapped")),
            "unmapped_or_excluded": dict(sorted(unmapped.items())),
        }

    step("ledger_join", load_join)
    built: dict[str, Any] = {}

    def cells_block() -> None:
        built.update(build_cells(joined))
        res["cells"] = built["cells"]
        res["multiplicity"] = built["multiplicity"]

    step("comparison", cells_block)
    if built:
        res["labels"] = step("labels", lambda: label_cells(built["cells"]))
        res["verdicts"] = step("verdicts", lambda: verdicts(built["cells"]))
        res["tripwire_spread_win_rate"] = step(
            "tripwire_spread", lambda: spread_win_rate_tripwire(built["cells"])
        )
    done()  # the ledger comparison is on disk before any heavy accuracy input is built

    if accuracy_args is not None:

        def accuracy() -> None:
            args = accuracy_args() if callable(accuracy_args) else dict(accuracy_args)
            acc_frame = args.get("frame", frame)
            if (
                acc_frame is not None and joined and token is not None
            ):  # rehearsal has no token and no sealed rows
                res["grade_consistency_with_frame_scores"] = step(
                    "grade_consistency",
                    lambda: grade_consistency([r for r in joined if r.get("mapped")], acc_frame, token=token),
                )
            res["accuracy"] = accuracy_block(
                args["preds"],
                acc_frame,
                args["seasons"],
                token=token,
                sigma_close=args["sigma"],
                label=args["label"],
            )
            res["accuracy_2024_selection_set"] = selection_2024_from_ablations()
            res["tripwire_margin_mae_vs_close"] = {
                s: res["accuracy"][str(s)]["tripwire_margin_mae_vs_close"]
                for s in args["seasons"]
                if "tripwire_margin_mae_vs_close" in res["accuracy"].get(str(s), {})
            }

        step("accuracy", accuracy)
    done()
    return res


def leak_suspect(res: Mapping[str, Any]) -> dict[str, Any]:
    """Tripwire hits, and whether each tripwire could be evaluated at all (a failed block is NOT 'no hit')."""
    hits = []
    close_t = res.get("tripwire_margin_mae_vs_close")
    for season, t in (close_t or {}).items():
        if t.get("hit"):
            hits.append(
                f"margin MAE below the ESPN close on lined games, season {season}: {t['new']:.4f} < {t['close']:.4f}"
            )
    spread_t = res.get("tripwire_spread_win_rate")
    for view, t in (spread_t or {}).items():
        if t.get("hit"):
            hits.append(
                f"spread win rate {t['win_rate']:.4f} above {LEAK_SPREAD_WIN_RATE} on {t['decided_bets']} decided bets ({view})"
            )
    return {
        "leak_suspect": bool(hits),
        "hits": hits,
        "close_tripwire_evaluated": bool(close_t),
        "spread_tripwire_evaluated": spread_t is not None,
    }


def full_read(
    *,
    token: object,
    checkpoint: Callable[[dict[str, Any]], None] | None = None,
    preflight_facts: Mapping[str, Any] | None = None,
    rows: list[dict[str, Any]] | None = None,
    db: Path | None = None,
    synthetic: bool = False,
) -> dict[str, Any]:
    """The real read: the pinned-picks comparison first, then the sealed accuracy rows (2025 and 2026 together). The frame, the
    stored predictions and the close sigma are built only inside the accuracy block."""
    import nf_compare as cmp
    import nf_predict
    from nf_frame import load_frame

    def build() -> dict[str, Any]:
        frame = load_frame()
        preds = nf_predict.read_rows(cmp.PRED_2025_26)
        return {
            "preds": preds,
            "frame": frame,
            "seasons": list(SEALED_SEASONS),
            "sigma": sigma_from_2024(frame),
            "label": "2025 locked holdout and 2026 sealed set",
        }

    return run_read(
        token=token,
        rows=rows,
        db=db,
        synthetic=synthetic,
        label="READ",
        accuracy_args=build,
        checkpoint=checkpoint,
        preflight_facts=preflight_facts,
    )


def addendum_document(
    *,
    spec_sha: str,
    spec: Mapping[str, Any],
    code_sha: str,
    predictions_2025_2026_sha: str,
    pick_predictions_sha: str,
    coverage_sha: str,
    pick_keys_sha: str,
    cutoff: str,
    harness: Mapping[str, str],
    input_files: Mapping[str, str],
    head: str,
    coverage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    from nf_addendum_text import (
        DISCLOSURES,
        INTERPRETATIONS,
        OLD_COVERAGE_NEUTRAL,
        ORCHESTRATOR_RULES,
        PRE_READ_REVIEW_SUPERSESSION,
    )

    new_counts: dict[str, Any] = {}
    if coverage is not None:
        status = coverage.get("new_model_status_by_tier_market", {})
        for tier in TIERS:
            new_counts[tier] = {
                "predicted": sum(v for k, v in status.items() if k.startswith(f"{tier}|") and k.endswith("|predicted")),
                "no_call_neutral_unknown": sum(v for k, v in status.items() if k.startswith(f"{tier}|") and k.endswith("NO_CALL_NEUTRAL_UNKNOWN")),
            }  # fmt: skip
        new_counts["by_tier_market"] = dict(sorted(status.items()))
        new_counts["neutral_source_by_tier"] = coverage.get("neutral_source_by_tier")

    return {
        "id": "ncaaf-compare-addendum-261128",
        "rules_verbatim": ORCHESTRATOR_RULES,
        "rules_text_sha256": canonical_sha256(ORCHESTRATOR_RULES),
        "interpretations": INTERPRETATIONS,
        "disclosures": DISCLOSURES,
        "supersedes": {
            "what": "neutral-flag source switch (operator decision 2026-11-28): games table first, else the ledger row's own decision-time features.is_neutral_site",
            "reason": "the first coverage declared 900 of 2,360 mapped picks NO_CALL_NEUTRAL_UNKNOWN (flat 665 of 1,217) although the production system logged a pre-game flag on every one of them, agreeing with the games table on 1,201 of 1,201 rows that have both",
            "old": OLD_COVERAGE_NEUTRAL,
            "new_counts": new_counts,
        },
        "supersedes_pre_read_review": PRE_READ_REVIEW_SUPERSESSION,
        "spec_disclosures_verbatim": list(spec.get("disclosures", [])),
        "constants": {
            "thresholds": list(THRESHOLDS),
            "n_boot": N_BOOT,
            "seed": SEED,
            "ci_level": LEVEL,
            "champion": CHAMPION,
            "family_ids": list(FAMILY_IDS),
            "min_weeks_for_week_bootstrap": MIN_WEEKS_FOR_WEEK_BOOT,
            "taker_fee_coefficient_sensitivity_only": TAKER_FEE_COEF,
            "markets": list(MARKETS),
            "tiers": list(TIERS),
            "baselines": list(BASELINES),
            "tripwires": {
                "margin_mae_below_close": True,
                "spread_win_rate_above": LEAK_SPREAD_WIN_RATE,
                "min_picks": LEAK_MIN_PICKS,
            },
        },
        "pins": {
            "spec_sha256": spec_sha,
            "spec_code_sha": code_sha,
            "spec_fit_with_calibrators_sha": spec.get("fit_with_calibrators_sha"),
            "pick_keys_sha256": pick_keys_sha,
            "pick_predictions_content_sha256": pick_predictions_sha,
            "predictions_2025_2026_content_sha256": predictions_2025_2026_sha,
            "coverage_sha256": coverage_sha,
            "cutoff_final_2026_kickoff": cutoff,
            "harness_shas": dict(harness),
            "input_file_shas": dict(input_files),
            "head_at_pin": head,
        },
        "reads": {
            "season_set": "sealed_2025_2026",
            "one_read": "read_log.jsonl keyed on the season-set; a second claim is refused whatever the addendum sha",
            "what_the_read_loads": [
                "ledger result and pnl_units of the pinned (tier, pick_id) keys, through load_ledger_outcomes only",
                "2025 and 2026 final scores of the frozen frame",
                "ESPN closes (fetched >= kickoff + 5 h) and v5 replay rows of 2025 and 2026",
            ],
        },
    }


# ================================================================================================ preflight (outcome-free)
def ledger_status_facts(keys: set[str], status: Mapping[str, str]) -> dict[str, Any]:
    """Outcome-free facts from the ledger's status column only: pinned keys present / no longer settled, and the number of rows
    settled AFTER the pin (not in the pinned key list: out of scope, reported)."""
    have = set(status)
    gone = sorted(k for k in keys & have if status[k] != "settled")
    return {
        "pinned_keys": len(keys),
        "pinned_keys_present_in_ledger": len(keys & have),
        "pinned_keys_no_longer_settled_count": len(gone),
        "pinned_keys_no_longer_settled": gone[:20],
        "settled_after_pin_out_of_scope": sum(
            1 for k, st in status.items() if k not in keys and st == "settled"
        ),
    }


def preflight() -> dict[str, Any]:
    """Outcome-free checks before the claim: files, config keys, season-key counts of the sealed loaders (counts only)."""
    import nf_compare as cmp

    fails: list[str] = []
    facts: dict[str, Any] = {}
    for p in (
        cmp.COVERAGE,
        cmp.PICK_PRED,
        cmp.PRED_2025_26,
        REPLAY,
        SERVED_V52,
        nf_common.SNAPSHOT,
        ABLATIONS,
    ):
        if not Path(p).exists():
            fails.append(f"missing file {p}")
    try:
        from model_prediction.runtime_paths import RuntimePaths

        ledger = RuntimePaths.resolve(require_external_runtime=True).ledgers_db
        keys = {r["key"] for r in load_pick_rows()}
        con = cmp.connect_ledger_outcome_free(ledger)
        status = {
            f"{t}|{p}": st
            for t, p, st in con.execute(
                "SELECT ledger_tier, pick_id, status FROM ledger_records WHERE sport = 'ncaaf'"
            )
        }
        con.close()
        have = set(status)
        facts.update(ledger_status_facts(keys, status))
        if len(keys & have) != len(keys):
            fails.append(f"{len(keys - have)} pinned keys are gone from the ledger")
    except Exception as exc:  # noqa: BLE001
        fails.append(f"ledger preflight failed: {exc}")
    try:
        served = read_json(SERVED_V52)
        for k in ("margin_calibration", "total_calibration"):
            if not {"intercept", "slope"} <= set(served[k]):
                fails.append(f"served v5.2 config lacks {k}.intercept/slope")
    except Exception as exc:  # noqa: BLE001
        fails.append(f"served v5.2 config unreadable: {exc}")
    seasons: Counter = Counter()
    try:
        with REPLAY.open(encoding="utf-8") as fh:
            for line in fh:
                s = json.loads(line).get("season")
                seasons[s] += 1
        facts["v5_replay_rows_by_season_2024_2026"] = {str(s): seasons[s] for s in (2024, 2025, 2026)}
        if not seasons[2025] or not seasons[2026]:
            fails.append("v5 replay has no 2025 or 2026 rows")
    except Exception as exc:  # noqa: BLE001
        fails.append(f"replay unreadable: {exc}")
    import forward_core as fc

    for path in fc.ESPN_LINES:
        n: Counter = Counter()
        try:
            with Path(path).open(encoding="utf-8") as fh:
                for line in fh:
                    n[json.loads(line).get("season_year")] += 1
            facts[f"espn_lines_{Path(path).name}"] = {str(s): n[s] for s in (2025, 2026)}
        except Exception as exc:  # noqa: BLE001
            fails.append(f"ESPN lines {path} unreadable: {exc}")
    return {"ok": not fails, "failures": fails, "facts": facts}


# ================================================================================================ rehearsal
SCHEMA_SQL = (
    "CREATE TABLE ledger_records (pick_id TEXT NOT NULL, operation_id TEXT NOT NULL DEFAULT '', ledger_tier TEXT NOT NULL, "
    "sport TEXT NOT NULL, event_id TEXT, canonical_event_id TEXT, event_start_utc TEXT, market_type TEXT, selection TEXT, line REAL, "
    "model_id TEXT, model_artifact_hash TEXT, market_snapshot_hash TEXT, market_snapshot_archive_path TEXT, market_snapshot_record_id TEXT, "
    "feature_schema_version TEXT, model_probability REAL, market_probability REAL, edge REAL, confidence REAL, units REAL, decision TEXT, "
    "reason_code TEXT, status TEXT NOT NULL DEFAULT 'open', result TEXT, pnl_units REAL, created_at_utc TEXT NOT NULL, settled_at_utc TEXT, "
    "decision_payload_json TEXT, feature_payload_json TEXT, PRIMARY KEY (pick_id, ledger_tier))"
)


def synthetic_ledger(path: Path, rows: Sequence[Mapping[str, Any]], *, seed: int = 261128) -> None:
    """A ledger with the real table layout and RANDOM results (win / loss / push), keyed like the pinned rows. Rehearsal only."""
    rng = random.Random(seed)
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.execute(SCHEMA_SQL)
    for r in rows:
        draw = rng.random()
        result = "push" if draw < 0.02 else ("win" if draw < 0.52 else "loss")
        ask = float(r["ask"])
        units = float(r["units"])
        pnl = 0.0 if result == "push" else (units * (1.0 / ask - 1.0) if result == "win" else -units)
        con.execute(
            "INSERT INTO ledger_records (pick_id, ledger_tier, sport, event_id, event_start_utc, market_type, selection, line, model_id, "
            "model_probability, market_probability, units, status, result, pnl_units, created_at_utc) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (r["pick_id"], r["ledger_tier"], "ncaaf", r["event_id"], r["event_start_utc"], r["market"], r["selection"], r["line"], r["model_id"],
             r["logged_model_probability"], ask, units, "settled", result, pnl, r["created_at_utc"]),
        )  # fmt: skip
    con.commit()
    con.close()


def ablation_agreement(acc: Mapping[str, Any]) -> dict[str, Any]:
    """Full-2024 rehearsal against the numbers T2 recorded in ablations.json (selected arm, plain Elo, v5.2 walk-forward, close).
    A difference is a sign, join or loader bug in the accuracy path."""
    a = read_json(ABLATIONS)
    arm = a["arms"][a["selected"]["arm_id"]]
    block = acc["2024"]
    out: dict[str, Any] = {}
    for mine, theirs in (
        ("new", arm["metrics"]),
        ("elo", a["references"]["elo"]["metrics_2024"]),
        ("v52_reconstruction", a["references"]["v5.2_walk_forward"]["metrics_2024"]),
    ):
        got = (block["metrics"].get(mine) or {}).get("all") or {}
        want = theirs["all"]
        diffs = {
            k: abs(got[k] - want[k])
            for k in want
            if isinstance(want[k], int | float) and k in got and got[k] is not None
        }
        out[mine] = {
            "n": [got.get("n"), want["n"]],
            "max_abs_diff": max(diffs.values()) if diffs else None,
            "worst_key": max(diffs, key=diffs.get) if diffs else None,
        }
    tw = block.get("tripwire_margin_mae_vs_close") or {}
    vs = arm["vs_close"]["lined_margin"]
    out["close_margin"] = {"mine": tw, "ablations": vs}
    out["over_lean"] = {
        "mine": block["over_lean"]["new_primary"],
        "ablations": arm["vs_close"]["lined_total"]["model_over_lean_share"],
    }
    return out


def rehearse(*, out_dir: Path | None = None, n_games: int = 150) -> dict[str, Any]:
    """Run the READ path with no token on a synthetic ledger and 2024 data. Proves the code runs end to end and that the sealed
    seasons stay sealed (each sealed entry point is called without a token and must refuse)."""
    import nf_predict
    from nf_frame import load_frame
    from nf_model import universe_queries

    out_dir = out_dir or (WORK / "rehearsal")
    out_dir.mkdir(parents=True, exist_ok=True)
    rep: dict[str, Any] = {
        "ok": False,
        "label": "REHEARSAL (synthetic random results, 2024 accuracy rows): not evidence of anything",
    }
    rows = load_pick_rows()
    synth = out_dir / "synthetic_ledger.db"
    synthetic_ledger(synth, rows)
    refusals = {}
    for name, fn in (
        ("ledger_outcomes", lambda: load_ledger_outcomes(synth, ["flat|x"], token=None, synthetic=False)),
        ("replay_2025", lambda: load_replay([2025], token=None)),
        ("closes_2026", lambda: load_closes({"1": "2026-10-01T00:00Z"}, [2026], token=None)),
    ):
        try:
            fn()
            refusals[name] = "NOT REFUSED"
        except SealedError:
            refusals[name] = "refused"
    rep["sealed_refusals_without_token"] = refusals
    frame = load_frame()
    pr = nf_predict.load_predictor()
    qs = list(universe_queries(frame, [2024]))
    rnd = random.Random(261128)
    rnd.shuffle(qs)
    preds = [pr.game_row(q) for q in sorted(qs[:n_games], key=lambda q: q.event_id)]
    rep["n_games_rehearsed"] = len(preds)
    sigma = sigma_from_2024(frame)
    res = run_read(
        token=None, rows=rows, db=synth, synthetic=True, frame=None, label="REHEARSAL",
        accuracy_args={"preds": preds, "frame": frame, "seasons": [2024], "sigma": sigma, "label": "REHEARSAL on 2024"},
    )  # fmt: skip
    acc = res.get("accuracy") or {"2024": {"metrics": {"new": {"all": None}}}}
    acc_errors = {k: v["errors"] for k, v in acc.items() if isinstance(v, dict) and v.get("errors")}
    acc_errors.update({"top": acc["errors"]} if acc.get("errors") else {})
    res["errors"] = dict(res["errors"])
    nf_common.write_json(out_dir / "rehearsal_result.json", res)
    assert_no_american_odds(json.dumps(res))
    rep.update(
        {
            "ok": not res["errors"]
            and not acc_errors
            and all(v == "refused" for v in refusals.values())
            and res.get("joined_rows", 0) > 0
            and res["multiplicity"]["cells_with_error"] == 0,
            "accuracy_block_errors": acc_errors,
            "errors": res["errors"], "join_audit": res.get("join_audit"), "cells": res.get("multiplicity"),
            "accuracy_2024_new_all": acc["2024"]["metrics"]["new"]["all"], "out_dir": str(out_dir),
            "result_sha256": canonical_sha256(res),
        }
    )  # fmt: skip
    if len(preds) == len(qs) and res.get("accuracy"):
        rep["agreement_with_ablations_json"] = ablation_agreement(res["accuracy"])
    return rep


_ = (math, defaultdict, file_sha256, parse_kickoff, SEALED_SEASONS)
