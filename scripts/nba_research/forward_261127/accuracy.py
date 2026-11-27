"""NBA forward ACCURACY read under addendum-3 (quick-261127-fwd). RESEARCH ONLY.

Operator 2026-11-27: "we are not trying to beat the market, we are trying to be more accurate with predicting
result". This read measures accuracy only: no PnL, no market asks, no fees, no S2. The rows are every settled
2026-27 NBA game with a served prediction, taking the earliest pre-game ledger row per (game, model, market)
whatever its quote provenance. The flat ledger is read-only. Scores come through
forward.join_forward_outcomes with the explicit opt-in.

    python accuracy.py fit                               # prior-season bias intercepts -> accuracy_fits.json
    python accuracy.py verify-pin
    python accuracy.py counts                            # outcome-free n, MDE, fabricated-null plumbing
    python accuracy.py read --allow-2026-27-outcomes     # the ONE logged accuracy read
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import forward as fw
import numpy as np
import pandas as pd
from scipy.stats import norm

lc, ev, inventory = fw.lc, fw.ev, fw.inventory
parse_utc, EASTERN = fw.parse_utc, fw.EASTERN

HERE = Path(__file__).resolve().parent
ADDENDUM3 = HERE / "rule_forward_accuracy_addendum3_261127.json"
ADDENDUM3_SHA = HERE / "rule_forward_accuracy_addendum3_261127.sha256"
OUT = fw.REPO / "outputs" / "nba" / "forward_261127" / "accuracy"
FITS = OUT / "accuracy_fits.json"
COUNTS = OUT / "accuracy_counts.json"
READ_LOG = OUT / "read_log.jsonl"
RESULTS = OUT / "accuracy_results.json"
ROWS = OUT / "accuracy_rows.jsonl"
PROD_REPLAY = fw.REPO / "data" / "research" / "nba_lab_261127" / "base" / "served_prod_rows.parquet"

V9S, V9T, V92T, LR5, ANCHOR = (
    "nba-spread-margin-v9",
    "nba-total-margin-v9",
    "nba-total-margin-v9.2",
    "nba-elo-trend-lr-v5",
    "nba-anchor-v10",
)
K = 4
FAMILY = ("v10_cover_brier", "line_margin_mae", "bias_total_mae", "anchor_cover_brier")
ALPHA = 0.05
Z_MDE = float(norm.ppf(1 - ALPHA / (2 * K)) + norm.ppf(0.80))
REFERENCE = {  # phase-1 prior-season effects (pinned; the bias reference is computed outcome-free in counts)
    "v10_cover_brier": 0.0155,  # holdout.json a|cover|V10
    "line_margin_mae": 0.50,  # baseline_card deep-history all: v9 spread MAE 10.75 vs close 10.25
    "anchor_cover_brier": 0.0155,  # same scale as V10: v9 cover Brier vs a calibrated ~50% forecast
}
FAB_SEEDS = 50
FAB_DRAWS = 500
PROB_TOL = fw.PROB_TOL
N_BINS = 10


# ------------------------------------------------------------------ served rows (outcome-free)


def _mi(row: Mapping[str, Any]) -> dict[str, Any]:
    mi = row.get("model_input")
    try:
        return json.loads(mi) if isinstance(mi, str) else (mi or {})
    except json.JSONDecodeError:
        return {}


def parse_total(row: Mapping[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """v9 / v9.2 total: served mean, line, sd and served P(over), oriented and checked against the row."""
    inp = _mi(row).get("inference_inputs") or {}
    try:
        mean, line, sd = float(inp["mean"]), float(inp["line"]), float(inp["sd"])
        served = float(row["model_probability"])
        ledger_line = float(row["line"])
    except (KeyError, TypeError, ValueError):
        return None, "NO_CALL_INPUT_MISSING"
    sel = str(row.get("selection") or "").lower()
    if sel not in ("over", "under") or abs(ledger_line - line) > 1e-9:
        return None, "NO_CALL_LINE_MISMATCH"
    return {"mean": mean, "line": line, "sd": sd, "p_over": served if sel == "over" else 1.0 - served}, "ok"


def parse_moneyline(row: Mapping[str, Any]) -> tuple[dict[str, Any] | None, str]:
    sel = str(row.get("selection") or "").lower()
    try:
        p = float(row["model_probability"])
    except (KeyError, TypeError, ValueError):
        return None, "NO_CALL_INPUT_MISSING"
    if sel not in ("home", "away") or not 0 < p < 1:
        return None, "NO_CALL_SELECTION"
    return {"p_home": p if sel == "home" else 1.0 - p}, "ok"


def parse_anchor(row: Mapping[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """anchor-v10: anchor_mean, contract_line, sigma; selected side must reproduce model_probability."""
    feat = _mi(row).get("features") or {}
    try:
        mean, line, sigma = float(feat["anchor_mean"]), float(feat["contract_line"]), float(feat["sigma"])
        served, ledger_line = float(row["model_probability"]), float(row["line"])
    except (KeyError, TypeError, ValueError):
        return None, "NO_CALL_INPUT_MISSING"
    sel, market = str(row.get("selection") or "").lower(), str(row.get("market_type")).lower()
    p_up = float(norm.cdf((mean - line) / sigma))  # P(home margin > line) / P(total > line)
    if market == "spread":
        expected, p_sel = {"home": (-line, p_up), "away": (line, 1 - p_up)}.get(sel, (None, None))
    else:
        expected, p_sel = {"over": (line, p_up), "under": (line, 1 - p_up)}.get(sel, (None, None))
    if expected is None or abs(ledger_line - expected) > 1e-9:
        return None, "NO_CALL_SIGN_MISMATCH"
    if abs(p_sel - served) > PROB_TOL:
        return None, "NO_CALL_PROB_MISMATCH"
    return {"mean": mean, "line": line, "sigma": sigma, "p_up": p_up}, "ok"


PARSERS: dict[tuple[str, str], Callable[[Mapping[str, Any]], tuple[dict[str, Any] | None, str]]] = {
    (V9S, "spread"): fw.v10_input,
    (V9T, "total"): parse_total,
    (V92T, "total"): parse_total,
    (LR5, "moneyline"): parse_moneyline,
    (ANCHOR, "spread"): parse_anchor,
    (ANCHOR, "total"): parse_anchor,
}


def earliest_per_game(
    ledger: Sequence[Mapping[str, Any]], history: Mapping[str, Any]
) -> tuple[dict[tuple[str, str], dict[str, dict[str, Any]]], dict[str, Any]]:
    """(model, market) -> event_id -> parsed earliest pre-game row (any quote provenance). A failing
    earliest row is NO_CALL for that game (never replaced by a later row)."""
    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in ledger:
        key = (str(r["model_id"]), str(r["market_type"]).lower())
        if key not in PARSERS or str(r["event_id"]) not in history:
            continue
        if parse_utc(str(r["created_at_utc"])) >= parse_utc(str(r["event_start_utc"])):
            continue
        groups[(*key, str(r["event_id"]))].append(r)
    out: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    causes: dict[str, Counter] = defaultdict(Counter)
    for (model, market, eid), rows in sorted(groups.items()):
        rows.sort(key=lambda r: (str(r["created_at_utc"]), str(r["pick_id"])))
        first = rows[0]
        parsed, why = PARSERS[(model, market)](first)
        causes[f"{model}|{market}"][why] += 1
        if parsed is None:
            continue
        out[(model, market)][eid] = parsed | {
            "event_id": eid,
            "event_start_utc": str(first["event_start_utc"]),
            "created_at_utc": str(first["created_at_utc"]),
            "et_date": lc.et_date_of(first["event_start_utc"]),
            "quoted": bool(inventory.is_qualifying(first)),
        }
    return out, {k: dict(v) for k, v in causes.items()}


def served_total(rows: Mapping[tuple[str, str], Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The total champion as served: v9.2 where it has a row for the game (from 2026-11-23 ET), else v9."""
    out = {eid: r | {"model": V9T} for eid, r in rows.get((V9T, "total"), {}).items()}
    out.update({eid: r | {"model": V92T} for eid, r in rows.get((V92T, "total"), {}).items()})
    return out


# ------------------------------------------------------------------ frozen bias intercepts (prior seasons)


def prior_bias_intercepts() -> dict[str, Any]:
    """Mean residual (actual - replayed served mean) on the phase-1 prod-root replay rows <= 2025-26."""
    p = pd.read_parquet(PROD_REPLAY)
    p = p[p["in_cohort"].astype(bool) & (p["season_type"] == "regular-season")]
    joined, audit = lc.join_outcomes(
        p[["event_id", "season_year", "event_start_utc"]].to_dict("records"), lc.load_jsonl(ev.ft.SCOREBOARD)
    )
    sc = pd.DataFrame(joined)[["event_id", "home_score", "away_score"]]
    d = p.merge(sc, on="event_id", how="inner")
    y_margin = (d["home_score"] - d["away_score"]).to_numpy(float)
    y_total = (d["home_score"] + d["away_score"]).to_numpy(float)
    out: dict[str, Any] = {"source": str(PROD_REPLAY.relative_to(fw.REPO)).replace("\\", "/"), "audit": audit}
    for name, col, y in (
        ("v9_margin", "v9_model_margin", y_margin),
        ("v9_total", "v9_model_total", y_total),
        ("v92_total", "v91t_model_total", y_total),
    ):
        pred = d[col].to_numpy(float)
        ok = np.isfinite(pred)
        resid = y[ok] - pred[ok]
        out[name] = {
            "intercept": float(np.mean(resid)),
            "resid_sd": float(np.std(resid, ddof=1)),
            "n": int(ok.sum()),
            "window": [str(d["et_date"].min()), str(d["et_date"].max())],
        }
    return out


# ------------------------------------------------------------------ predictions per game


def game_frame(
    rows: Mapping[tuple[str, str], Mapping[str, Any]], fits: Mapping[str, Any], acc: Mapping[str, Any]
):
    """Per-game predictions that need no 2026-27 outcome (everything except ARM B)."""
    v9 = rows.get((V9S, "spread"), {})
    tot = served_total(rows)
    lr5 = rows.get((LR5, "moneyline"), {})
    an_s = rows.get((ANCHOR, "spread"), {})
    an_t = rows.get((ANCHOR, "total"), {})
    spread = []
    for eid, r in sorted(v9.items()):
        L, p = r["home_line"], r["p_home_cover"]
        a = fits["margin_on_line_a"]
        rec = {
            "event_id": eid,
            "et_date": r["et_date"],
            "created_at_utc": r["created_at_utc"],
            "event_start_utc": r["event_start_utc"],
            "quoted": r["quoted"],
            "line": L,
            "served_margin": r["mean"],
            "served_p_cover": p,
            "v10a_p_cover": float(fw.apply_logit_slope(fits["v10_arm_a"], np.asarray([p]))[0]),
            "line_a_margin": a["a"] + a["b"] * L,
            "line_a_p_cover": float(fw.margin_line_cover(a, np.asarray([L]))[0]),
            "bias_margin": r["mean"] + acc["v9_margin"]["intercept"],
        }
        if eid in an_s:
            s = an_s[eid]
            rec["anchor_margin"] = s["mean"]
            rec["anchor_p_cover_at_v9_line"] = float(norm.cdf((s["mean"] - L) / s["sigma"]))
        spread.append(rec)
    total = []
    for eid, r in sorted(tot.items()):
        key = "v92_total" if r["model"] == V92T else "v9_total"
        rec = {
            "event_id": eid,
            "et_date": r["et_date"],
            "quoted": r["quoted"],
            "model": r["model"],
            "line": r["line"],
            "served_total": r["mean"],
            "served_p_over": r["p_over"],
            "bias_total": r["mean"] + acc[key]["intercept"],
        }
        if eid in an_t:
            s = an_t[eid]
            rec["anchor_total"] = s["mean"]
            rec["anchor_p_over_at_served_line"] = float(norm.cdf((s["mean"] - r["line"]) / s["sigma"]))
        total.append(rec)
    ml = [
        {"event_id": eid, "et_date": r["et_date"], "quoted": r["quoted"], "served_p_home": r["p_home"]}
        for eid, r in sorted(lr5.items())
    ]
    return spread, total, ml


def arm_b(
    spread: Sequence[dict[str, Any]],
    scores: Mapping[str, Mapping[str, Any]],
    prior: Mapping[str, np.ndarray],
    settled: Callable[[Any, datetime], bool] = fw.settled_before,
) -> list[dict[str, Any]]:
    """Weekly walk-forward refits of V10 and the line baseline; per game the latest cutoff at/before its
    decision. In-season training = games settled strictly before the cutoff (never a game it scores)."""
    decisions = [parse_utc(r["created_at_utc"]) for r in spread]
    days = sorted(d.astimezone(EASTERN).date().isoformat() for d in decisions)
    cutoffs = fw.refit_cutoffs(days[0], days[-1])
    log = []
    fits: dict[datetime, tuple[Mapping[str, float], Mapping[str, float]]] = {}
    for c in cutoffs:
        scored = {
            r["event_id"] for r, d in zip(spread, decisions, strict=True) if fw.cutoff_for(d, cutoffs) == c
        }
        usable = [r for r in spread if r["event_id"] in scores and settled(r["event_start_utc"], c)]
        leaked = {r["event_id"] for r in usable} & scored
        if leaked:
            raise fw.ForwardGuardError(f"refit would train on a scored game: {sorted(leaked)[:3]}")
        m = np.asarray(
            [scores[r["event_id"]]["home_score"] - scores[r["event_id"]]["away_score"] for r in usable], float
        )
        L = np.asarray([r["line"] for r in usable], float)
        keep = m != L
        p_in = np.asarray([r["served_p_cover"] for r in usable], float)[keep]
        o_in = (m > L).astype(int)[keep]
        v10 = fw.fit_logit_slope(np.concatenate([prior["p"], p_in]), np.concatenate([prior["o"], o_in]))
        line = fw.fit_margin_on_line(np.concatenate([prior["line"], L]), np.concatenate([prior["margin"], m]))
        fits[c] = (v10, line)
        log.append(
            {"cutoff_utc": c.isoformat(), "in_season_games": len(usable), "v10_fit": v10, "line_fit": line}
        )
    for r, d in zip(spread, decisions, strict=True):
        v10, line = fits[fw.cutoff_for(d, cutoffs)]
        r["v10b_p_cover"] = float(fw.apply_logit_slope(v10, np.asarray([r["served_p_cover"]]))[0])
        r["line_b_margin"] = line["a"] + line["b"] * r["line"]
        r["line_b_p_cover"] = float(fw.margin_line_cover(line, np.asarray([r["line"]]))[0])
    return log


# ------------------------------------------------------------------ metrics


def brier(p: np.ndarray, o: np.ndarray) -> np.ndarray:
    return (np.asarray(p, float) - np.asarray(o, float)) ** 2


def paired(
    loss_ref: np.ndarray, loss_cand: np.ndarray, dates: Sequence[str], draws: int = fw.DRAWS
) -> dict[str, Any]:
    """Improvement = loss(reference) - loss(candidate) per game (> 0: candidate more accurate)."""
    d = np.asarray(loss_ref, float) - np.asarray(loss_cand, float)
    s = fw.stat_mean(d, dates, draws)
    unique = {x: i for i, x in enumerate(sorted(set(dates)))}
    codes = np.array([unique[x] for x in dates])
    per = np.bincount(codes, weights=d, minlength=len(unique))
    cnt = np.bincount(codes, minlength=len(unique)).astype(float)
    rng = np.random.default_rng(fw.SEED)
    vals = []
    for _ in range(draws):
        w = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
        vals.append(float(w @ per) / float(w @ cnt))
    lo_k, hi_k = np.percentile(vals, [100 * ALPHA / (2 * K), 100 * (1 - ALPHA / (2 * K))])
    p2 = min(1.0, 2 * min(s["p_gt0"], s["p_lt0"]))
    return {
        "n_games": len(d),
        "n_dates": len(unique),
        "point": s["point"],
        "ci95": [s["lo95"], s["hi95"]],
        "ci_k": [float(lo_k), float(hi_k)],
        "p_two_sided": p2,
        "se": s["se"],
    }


def calibration_bins(p: np.ndarray, o: np.ndarray) -> list[dict[str, Any]]:
    edges = np.linspace(0, 1, N_BINS + 1)
    out = []
    for lo, hi in itertools.pairwise(edges):
        m = (p >= lo) & ((p < hi) | (hi == 1.0))
        if m.any():
            out.append(
                {
                    "bin": [round(lo, 2), round(hi, 2)],
                    "n": int(m.sum()),
                    "mean_pred": float(p[m].mean()),
                    "observed": float(o[m].mean()),
                }
            )
    return out


def prob_block(p: np.ndarray, o: np.ndarray, dates: Sequence[str]) -> dict[str, Any]:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return {
        "n": len(o),
        "brier": float(brier(p, o).mean()),
        "logloss": ev.logloss(p, o),
        "accuracy": float(np.mean((p > 0.5) == (o == 1))),
        "mean_pred": float(p.mean()),
        "observed_rate": float(np.mean(o)),
        "calibration": calibration_bins(p, o),
    }


def point_block(pred: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    e = np.asarray(y, float) - np.asarray(pred, float)
    return {
        "n": len(e),
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "bias_actual_minus_pred": float(np.mean(e)),
    }


def outcomes(spread, total, ml, scores):
    for r in spread:
        s = scores[r["event_id"]]
        r["y_margin"] = s["home_score"] - s["away_score"]
    for r in total:
        s = scores[r["event_id"]]
        r["y_total"] = s["home_score"] + s["away_score"]
    for r in ml:
        s = scores[r["event_id"]]
        r["y_home_win"] = int(s["home_score"] > s["away_score"])


def family(spread, total, draws: int = fw.DRAWS) -> dict[str, Any]:
    out: dict[str, Any] = {}
    cov = [r for r in spread if r["y_margin"] != r["line"]]
    o = np.asarray([int(r["y_margin"] > r["line"]) for r in cov])
    dates = [r["et_date"] for r in cov]
    ps = np.asarray([r["served_p_cover"] for r in cov])
    out["v10_cover_brier"] = paired(brier(ps, o), brier([r["v10a_p_cover"] for r in cov], o), dates, draws)
    y = np.asarray([r["y_margin"] for r in spread], float)
    out["line_margin_mae"] = paired(
        np.abs(y - [r["served_margin"] for r in spread]),
        np.abs(y - [r["line_a_margin"] for r in spread]),
        [r["et_date"] for r in spread],
        draws,
    )
    yt = np.asarray([r["y_total"] for r in total], float)
    out["bias_total_mae"] = paired(
        np.abs(yt - [r["served_total"] for r in total]),
        np.abs(yt - [r["bias_total"] for r in total]),
        [r["et_date"] for r in total],
        draws,
    )
    an = [r for r in cov if "anchor_p_cover_at_v9_line" in r]
    oa = np.asarray([int(r["y_margin"] > r["line"]) for r in an])
    out["anchor_cover_brier"] = (
        paired(
            brier([r["served_p_cover"] for r in an], oa),
            brier([r["anchor_p_cover_at_v9_line"] for r in an], oa),
            [r["et_date"] for r in an],
            draws,
        )
        if an
        else {"n_games": 0}
    )
    return out


def label(stat: Mapping[str, Any], holm_p: float, insufficient: bool) -> str:
    if insufficient:
        return "INSUFFICIENT-N"
    if holm_p < ALPHA and stat["ci_k"][0] > 0:
        return "IMPROVES-ACCURACY"
    if holm_p < ALPHA and stat["ci_k"][1] < 0:
        return "WORSE"
    return "NO-DIFFERENCE"


def fabricated(spread, total, ml, seed: int) -> dict[str, dict[str, int]]:
    """DRY RUN ONLY: a null scoreboard centred on the served lines (margin sd 13, total sd 18)."""
    rng = np.random.default_rng(seed)
    centre: dict[str, list[float]] = defaultdict(lambda: [0.0, 224.0])
    for r in spread:
        centre[r["event_id"]][0] = r["line"]
    for r in total:
        centre[r["event_id"]][1] = r["line"]
    for r in ml:
        centre[r["event_id"]]
    out = {}
    for eid, (cm, ct) in sorted(centre.items()):
        m, t = cm + rng.normal(0, 13), ct + rng.normal(0, 18)
        h, a = round((t + m) / 2), round((t - m) / 2)
        if h == a:
            h += 1
        out[eid] = {"home_score": h, "away_score": a}
    return out


def bias_reference(total: Sequence[Mapping[str, Any]], acc: Mapping[str, Any]) -> float:
    """Expected MAE gain of removing the frozen bias b under Normal(b, sd) errors, averaged over the games."""
    gains = []
    for r in total:
        f = acc["v92_total" if r["model"] == V92T else "v9_total"]
        b, s = f["intercept"], f["resid_sd"]
        biased = s * math.sqrt(2 / math.pi) * math.exp(-(b**2) / (2 * s * s)) + b * (1 - 2 * norm.cdf(-b / s))
        gains.append(biased - s * math.sqrt(2 / math.pi))
    return float(np.mean(gains)) if gains else 0.0


# ------------------------------------------------------------------ commands


def assert_one_read(read_log: Path) -> None:
    """Addendum-3 allows exactly one read: refuse while its read log has an entry."""
    if read_log.is_file() and read_log.read_text(encoding="utf-8").strip():
        raise fw.ForwardGuardError("addendum-3 read_log already has an entry: this read is one-shot")


def verify_addendum3() -> dict[str, str]:
    try:
        return lc.verify_pin(ADDENDUM3, ADDENDUM3_SHA)
    except lc.PinError as exc:
        raise fw.ForwardGuardError(f"addendum-3 pin refused: {exc}") from None


def _load(root: Path) -> dict[str, Any]:
    ledger = fw.load_forward_ledger(root / "ledgers" / "ledgers.db")
    history = fw.load_history_outcome_free()
    rows, causes = earliest_per_game(ledger, history)
    fits = json.loads(fw.FROZEN_FITS.read_text(encoding="utf-8"))
    if fw._fits_hash(fits) != fits["fit_hash"]:
        raise fw.ForwardGuardError("frozen_fits.json hash mismatch")
    acc = json.loads(FITS.read_text(encoding="utf-8"))
    spread, total, ml = game_frame(rows, fits, acc)
    return {
        "rows": rows,
        "causes": causes,
        "fits": fits,
        "acc": acc,
        "spread": spread,
        "total": total,
        "ml": ml,
    }


def cmd_fit(_args: argparse.Namespace) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    acc = prior_bias_intercepts()
    acc["generated_utc"] = datetime.now(UTC).isoformat()
    acc["fit_hash"] = lc.canonical_sha256({k: acc[k] for k in ("v9_margin", "v9_total", "v92_total")})
    ev.write_json(FITS, acc)
    print(json.dumps({k: acc[k] for k in ("v9_margin", "v9_total", "v92_total", "fit_hash")}, indent=1))
    return 0


def cmd_counts(args: argparse.Namespace) -> int:
    pin = verify_addendum3()
    data = _load(lc.runtime_root(args.runtime_root))
    sp, tot, ml = data["spread"], data["total"], data["ml"]
    seeds = range(2000, 2000 + FAB_SEEDS)
    ses: dict[str, list[float]] = defaultdict(list)
    passes: Counter = Counter()
    prior = _prior()
    for seed in seeds:
        sc = fabricated(sp, tot, ml, seed)
        s2 = [dict(r) for r in sp]
        t2 = [dict(r) for r in tot]
        m2 = [dict(r) for r in ml]
        outcomes(s2, t2, m2, sc)
        arm_b(s2, sc, prior)
        fam = family(s2, t2, FAB_DRAWS)
        for m in FAMILY:
            if fam[m].get("n_games"):
                ses[m].append(fam[m]["se"])
                passes[m] += fam[m]["ci_k"][0] > 0 or fam[m]["ci_k"][1] < 0
    ref = dict(REFERENCE) | {"bias_total_mae": bias_reference(tot, data["acc"])}
    n_games = {
        "v10_cover_brier": len(sp),
        "line_margin_mae": len(sp),
        "bias_total_mae": len(tot),
        "anchor_cover_brier": sum(1 for r in sp if "anchor_p_cover_at_v9_line" in r),
    }
    mde = {m: (Z_MDE * float(np.median(ses[m])) if ses[m] else None) for m in FAMILY}
    insufficient = {m: (mde[m] is None or mde[m] > ref[m]) for m in FAMILY}
    payload = {
        "label": "OUTCOME-FREE: n, MDE and fabricated-null plumbing before the addendum-3 accuracy read",
        "generated_utc": datetime.now(UTC).isoformat(),
        "addendum3_sha256": pin["rule_sha256"],
        "parse_causes": data["causes"],
        "games": {
            "v9 spread": len(sp),
            "served total": len(tot),
            "served total by model": dict(Counter(r["model"] for r in tot)),
            "lr-v5 moneyline": len(ml),
            "anchor spread": len(data["rows"].get((ANCHOR, "spread"), {})),
            "anchor total": len(data["rows"].get((ANCHOR, "total"), {})),
            "v9 spread games with an executable-quote earliest row": sum(r["quoted"] for r in sp),
        },
        "dates": {"v9 spread": [min(r["et_date"] for r in sp), max(r["et_date"] for r in sp)]},
        "family_n_games": n_games,
        "reference_effect": ref,
        "mde": mde,
        "mde_method": f"median over {FAB_SEEDS} fabricated null scoreboards of the date-clustered bootstrap SE "
        f"({FAB_DRAWS} draws) of the paired difference, x (z(1 - 0.05/(2K)) + z(0.80)), K = {K}",
        "insufficient_n_pre_read": insufficient,
        "plumbing_k_bound_excludes_0": {m: f"{passes[m]}/{FAB_SEEDS}" for m in FAMILY},
    }
    ev.write_json(COUNTS, payload)
    print(
        json.dumps(
            {
                k: payload[k]
                for k in (
                    "games",
                    "family_n_games",
                    "reference_effect",
                    "mde",
                    "insufficient_n_pre_read",
                    "plumbing_k_bound_excludes_0",
                )
            },
            indent=1,
        )
    )
    return 0


def _prior() -> dict[str, np.ndarray]:
    sets = fw.prior_training_sets()
    d_all, p_all, o_all = sets["all_prior"]
    return {
        "p": p_all,
        "o": o_all,
        "line": d_all["line_margin"].to_numpy(float),
        "margin": d_all["y_margin"].to_numpy(float),
    }


def descriptives(sp, tot, ml) -> dict[str, Any]:
    out: dict[str, Any] = {}
    y = np.asarray([r["y_margin"] for r in sp], float)
    out["margin"] = {
        name: point_block([r[col] for r in sp], y)
        for name, col in (
            ("served v9", "served_margin"),
            ("bias-shifted v9", "bias_margin"),
            ("line baseline A", "line_a_margin"),
            ("line baseline B", "line_b_margin"),
            ("served line itself", "line"),
        )
    }
    an = [r for r in sp if "anchor_margin" in r]
    if an:
        ya = np.asarray([r["y_margin"] for r in an], float)
        out["margin_anchor_games"] = {
            name: point_block([r[col] for r in an], ya)
            for name, col in (
                ("served v9", "served_margin"),
                ("anchor-v10", "anchor_margin"),
                ("served line", "line"),
            )
        }
    cov = [r for r in sp if r["y_margin"] != r["line"]]
    o = np.asarray([int(r["y_margin"] > r["line"]) for r in cov])
    dates = [r["et_date"] for r in cov]
    out["cover_at_v9_line"] = {
        name: prob_block(np.asarray([r[col] for r in cov]), o, dates)
        for name, col in (
            ("served v9", "served_p_cover"),
            ("V10 ARM A", "v10a_p_cover"),
            ("V10 ARM B", "v10b_p_cover"),
            ("line baseline A", "line_a_p_cover"),
            ("line baseline B", "line_b_p_cover"),
        )
    }
    out["cover_at_v9_line"]["coin flip 50%"] = prob_block(np.full(len(o), 0.5), o, dates)
    if an:
        ca = [r for r in an if r["y_margin"] != r["line"]]
        oa = np.asarray([int(r["y_margin"] > r["line"]) for r in ca])
        out["cover_anchor_games"] = {
            name: prob_block(np.asarray([r[col] for r in ca]), oa, [])
            for name, col in (("served v9", "served_p_cover"), ("anchor-v10", "anchor_p_cover_at_v9_line"))
        }
    arm = {
        "V10 B - A (cover Brier)": ("v10a_p_cover", "v10b_p_cover"),
        "line B - A (cover Brier)": ("line_a_p_cover", "line_b_p_cover"),
    }
    out["arm_b_vs_a"] = {
        k: paired(brier([r[a] for r in cov], o), brier([r[b] for r in cov], o), dates)
        for k, (a, b) in arm.items()
    }
    out["arm_b_vs_a"]["line B - A (margin MAE)"] = paired(
        np.abs(y - [r["line_a_margin"] for r in sp]),
        np.abs(y - [r["line_b_margin"] for r in sp]),
        [r["et_date"] for r in sp],
    )
    yt = np.asarray([r["y_total"] for r in tot], float)
    out["total"] = {
        name: point_block([r[col] for r in tot], yt)
        for name, col in (
            ("served total", "served_total"),
            ("bias-shifted served total", "bias_total"),
            ("served line", "line"),
        )
    }
    for model in (V9T, V92T):
        sub = [r for r in tot if r["model"] == model]
        if sub:
            ys = np.asarray([r["y_total"] for r in sub], float)
            out["total"][f"{model} only"] = point_block([r["served_total"] for r in sub], ys)
    ov = [r for r in tot if r["y_total"] != r["line"]]
    oo = np.asarray([int(r["y_total"] > r["line"]) for r in ov])
    out["over_at_served_line"] = {
        "served": prob_block(np.asarray([r["served_p_over"] for r in ov]), oo, []),
        "coin flip 50%": prob_block(np.full(len(oo), 0.5), oo, []),
    }
    ant = [r for r in ov if "anchor_p_over_at_served_line" in r]
    if ant:
        oa = np.asarray([int(r["y_total"] > r["line"]) for r in ant])
        yat = np.asarray([r["y_total"] for r in ant], float)
        out["total_anchor_games"] = {
            "over: served": prob_block(np.asarray([r["served_p_over"] for r in ant]), oa, []),
            "over: anchor-v10": prob_block(
                np.asarray([r["anchor_p_over_at_served_line"] for r in ant]), oa, []
            ),
            "points: served": point_block([r["served_total"] for r in ant], yat),
            "points: anchor-v10": point_block([r["anchor_total"] for r in ant], yat),
        }
    oml = np.asarray([r["y_home_win"] for r in ml])
    out["moneyline"] = {
        "served lr-v5": prob_block(np.asarray([r["served_p_home"] for r in ml]), oml, []),
        "always home 50%+": {"accuracy": float(np.mean(oml))},
    }
    return out


def cmd_read(args: argparse.Namespace) -> int:
    if not args.allow_2026_27_outcomes:
        print(f"REFUSED: the addendum-3 read needs {fw.OPT_IN_FLAG}")
        return 2
    pin = verify_addendum3()
    for path in (COUNTS, FITS):
        if lc._git("ls-files", "--error-unmatch", str(path.relative_to(fw.REPO))).returncode != 0:
            raise fw.ForwardGuardError(f"{path.name} must be committed before the read")
    assert_one_read(READ_LOG)
    counts = json.loads(COUNTS.read_text(encoding="utf-8"))
    t0 = time.time()
    data = _load(lc.runtime_root(args.runtime_root))
    sp, tot, ml = data["spread"], data["total"], data["ml"]
    meta = {
        "addendum3_sha256": pin["rule_sha256"],
        "addendum3_commit": pin["rule_commit"],
        "mode": "real",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "kind": "accuracy read",
    }
    with READ_LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(meta, sort_keys=True) + "\n")
    ids = sorted({r["event_id"] for r in sp + tot + ml})
    hist = fw.load_history_outcome_free()
    join_rows = [
        {"event_id": e, "event_start_utc": hist[e]["event_start_utc"], "season_year": 2027} for e in ids
    ]
    joined, audit = fw.join_forward_outcomes(join_rows, lc.load_jsonl(fw.HISTORY), allow_current_season=True)
    scores = {r["event_id"]: r for r in joined}
    if len(scores) != len(ids):
        raise fw.ForwardGuardError("a settled game has no score")
    outcomes(sp, tot, ml, scores)
    refits = arm_b(sp, scores, _prior())
    fam = family(sp, tot)
    adj = ev.holm({m: fam[m]["p_two_sided"] for m in FAMILY if fam[m].get("n_games")})
    verdicts = {m: label(fam[m], adj.get(m, 1.0), counts["insufficient_n_pre_read"][m]) for m in FAMILY}
    payload = {
        **meta,
        "label": "PROVISIONAL: reads 1 and 2 already joined outcomes for essentially the same games",
        "outcome_join_audit": audit,
        "family": fam,
        "holm_p": adj,
        "verdicts": verdicts,
        "arm_b_refits": refits,
        "descriptive": descriptives(sp, tot, ml),
        "seconds": round(time.time() - t0, 1),
    }
    ev.write_json(RESULTS, payload)
    with ROWS.open("w", encoding="utf-8") as handle:
        for kind, rows in (("spread", sp), ("total", tot), ("moneyline", ml)):
            for r in rows:
                handle.write(json.dumps({"kind": kind, **r}, sort_keys=True) + "\n")
    print(json.dumps({"verdicts": verdicts, "holm": adj}, indent=1))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fit")
    sub.add_parser("verify-pin")
    for name in ("counts", "read"):
        p = sub.add_parser(name)
        p.add_argument("--runtime-root")
        if name == "read":
            p.add_argument("--allow-2026-27-outcomes", dest="allow_2026_27_outcomes", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "verify-pin":
            print(verify_addendum3())
            return 0
        return {"fit": cmd_fit, "counts": cmd_counts, "read": cmd_read}[args.cmd](args)
    except (fw.ForwardGuardError, lc.CurrentSeasonOutcomeError, lc.PinError) as exc:
        print(f"REFUSED: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
