"""Historical-season baseline of the current NBA implementation (quick-261127-3kr T1). RESEARCH ONLY.

Descriptive baseline, no verdict tests. v9 spread, v9.2 total and lr-v5 moneyline are scored on
completed seasons 2017-18 .. 2025-26 against the archived closing lines (benchmark only: the close
carries no capture time). Order of operations, each a hard stop:

1. ``verify_pin`` on rule_baseline_261127.json (hash, committed copy, git ancestry); else exit 2.
2. served_rows.parquet must match the sha in base_manifest.json; else exit 2.
3. ``lab_common.join_outcomes`` is the only score path (operator hard rule 2026-11-27).
4. G1 reproduction gate on the 762 cached harness validation games; a miss publishes no baseline (exit 3).

    python baseline.py      # writes outputs/nba/lab_261127/baseline.json and baseline_card.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab_common as lc

from model_prediction.domain import EASTERN

REPO = lc.REPO
HERE = Path(__file__).resolve().parent
RULE = HERE / "rule_baseline_261127.json"
RULE_SHA = HERE / "rule_baseline_261127.sha256"
OUT = REPO / "outputs" / "nba" / "lab_261127"
BASE = REPO / "data" / "research" / "nba_lab_261127" / "base"
HARNESS = REPO / "data" / "research" / "nba_v10" / "harness"
SCOREBOARD = REPO / "data" / "research" / "nba_v10" / "games" / "scoreboard_index.jsonl"

CACHED_KEEP = (
    "event_id",
    "season_year",
    "season_type",
    "line_margin",
    "line_total",
    "model_margin",
    "model_total",
    "p_away_cover",
    "p_over",
)


def load_cached_rows(path: Path) -> list[dict[str, Any]]:
    """Cached harness rows by column whitelist; their embedded scores are never read."""
    out = []
    for row in lc.load_jsonl(path):
        rec = {k: row.get(k) for k in CACHED_KEEP}
        rec["et_date"] = row["date"]
        out.append(rec)
    return out


# ------------------------------------------------------------------ metrics


def _bootstrap(
    stats: Mapping[str, np.ndarray],
    dates: Sequence[str],
    fn: Callable[[Mapping[str, float]], float],
    rule: Mapping[str, Any],
) -> dict[str, Any]:
    boot = rule["bootstrap"]
    res = lc.cluster_bootstrap(stats, dates, fn, draws=boot["draws"], seed=boot["seed"], alphas=(0.05,))
    lo, hi = res["bounds"]["0.05"]
    return {"point": res["point"], "ci95": [lo, hi]}


def _mean(key: str) -> Callable[[Mapping[str, float]], float]:
    return lambda s: s[key] / s["n"] if s["n"] else float("nan")


def _corr(s: Mapping[str, float]) -> float:
    n = s["n"]
    cov = s["xy"] / n - (s["x"] / n) * (s["y"] / n)
    vx, vy = s["xx"] / n - (s["x"] / n) ** 2, s["yy"] / n - (s["y"] / n) ** 2
    return cov / math.sqrt(vx * vy) if vx > 0 and vy > 0 else float("nan")


def _lam(s: Mapping[str, float]) -> float:
    return s["xy"] / s["xx"] if s["xx"] > 0 else float("nan")


def _rmse(key: str) -> Callable[[Mapping[str, float]], float]:
    return lambda s: math.sqrt(s[key] / s["n"]) if s["n"] else float("nan")


def point_metrics(
    pred: np.ndarray, line: np.ndarray, actual: np.ndarray, dates: Sequence[str], rule: Mapping[str, Any]
) -> dict[str, Any]:
    """MAE / RMSE / bias of the model and of the close, MAE delta (model - close), corr and lambda."""
    one = np.ones_like(actual)
    em, el = actual - pred, actual - line
    x, y = pred - line, actual - line
    stats = {
        "n": one,
        "am": np.abs(em),
        "al": np.abs(el),
        "sm": em * em,
        "sl": el * el,
        "bm": em,
        "bl": el,
        "x": x,
        "y": y,
        "xx": x * x,
        "yy": y * y,
        "xy": x * y,
        "d": np.abs(em) - np.abs(el),
    }
    return {
        "n": len(actual),
        "mae_model": float(np.mean(np.abs(em))),
        "mae_close": float(np.mean(np.abs(el))),
        "rmse_model": float(np.sqrt(np.mean(em * em))),
        "rmse_close": float(np.sqrt(np.mean(el * el))),
        "bias_model": float(np.mean(em)),
        "bias_close": float(np.mean(el)),
        "mae_delta_model_minus_close": _bootstrap(stats, dates, _mean("d"), rule),
        "rmse_model_ci": _bootstrap(stats, dates, _rmse("sm"), rule)["ci95"],
        "corr_vs_close": _bootstrap(stats, dates, _corr, rule),
        "lambda_vs_close": _bootstrap(stats, dates, _lam, rule),
    }


def prob_metrics(
    p: np.ndarray, hit: np.ndarray, dates: Sequence[str], rule: Mapping[str, Any]
) -> dict[str, Any]:
    eps = 1e-9
    pc = np.clip(p, eps, 1 - eps)
    one = np.ones_like(p)
    stats = {"n": one, "b": (p - hit) ** 2, "ll": -(hit * np.log(pc) + (1 - hit) * np.log(1 - pc))}
    return {
        "n": len(p),
        "brier": _bootstrap(stats, dates, _mean("b"), rule),
        "log_loss": float(np.mean(stats["ll"])),
    }


def roi_block(
    p_side: np.ndarray,
    won: np.ndarray,
    cost_taker: np.ndarray,
    cost_maker: np.ndarray,
    cost_sens: np.ndarray,
    dates: Sequence[str],
    rule: Mapping[str, Any],
) -> dict[str, Any]:
    """Flat-stake proxy ROI of the model's side at the close, per fee-netted edge threshold (pushes removed)."""
    out = {}
    edge = p_side - cost_taker
    for threshold in rule["roi"]["edge_thresholds"]:
        sel = edge >= threshold
        n = int(sel.sum())
        key = f"edge>={threshold * 100:.0f}%"
        if n == 0:
            out[key] = {"n": 0}
            continue
        sel_dates = [d for d, s in zip(dates, sel, strict=True) if s]
        res = {}
        for label, cost in (("taker", cost_taker), ("maker_ref", cost_maker), ("sens_0.06", cost_sens)):
            r = np.where(won[sel], (1 - cost[sel]) / cost[sel], -1.0)
            stats = {"n": np.ones(n), "r": r}
            res[label] = (
                _bootstrap(stats, sel_dates, _mean("r"), rule)
                if label == "taker"
                else {"point": float(r.mean())}
            )
        out[key] = {"n": n, "hit_rate": float(won[sel].mean()), **res}
    return out


def taker_cost_at(price: np.ndarray) -> np.ndarray:
    from model_prediction.portfolio.auto_buyer_ledger import taker_fee_per_share

    return price + np.array([taker_fee_per_share(float(q)) for q in price])


def score_window(rows: Sequence[Mapping[str, Any]], rule: Mapping[str, Any]) -> dict[str, Any]:
    price = rule["price_pin"]
    out: dict[str, Any] = {"n_games": len(rows)}
    dates = [r["et_date"] for r in rows]
    home = np.array([r["home_score"] for r in rows], float)
    away = np.array([r["away_score"] for r in rows], float)
    margin, total = home - away, home + away
    # v9 spread
    ok = [i for i, r in enumerate(rows) if r.get("v9_model_margin") is not None]
    if ok:
        d = [dates[i] for i in ok]
        line = np.array([rows[i]["line_margin"] for i in ok], float)
        pred = np.array([rows[i]["v9_model_margin"] for i in ok], float)
        act = margin[ok]
        p_away = np.array([rows[i]["v9_p_away_cover"] for i in ok], float)
        keep = act != line
        away_cov = (act < line).astype(float)
        dk = [x for x, k in zip(d, keep, strict=True) if k]
        side_away = p_away[keep] >= 0.5
        p_side = np.where(side_away, p_away[keep], 1 - p_away[keep])
        won = np.where(side_away, away_cov[keep] == 1, away_cov[keep] == 0)
        n = int(keep.sum())
        out["v9_spread"] = {
            "point": point_metrics(pred, line, act, d, rule),
            "cover": prob_metrics(p_away[keep], away_cov[keep], dk, rule),
            "pushes": int((~keep).sum()),
            "roi": roi_block(
                p_side,
                won,
                np.full(n, price["taker_cost"]),
                np.full(n, price["maker_cost"]),
                np.full(n, price["sensitivity_cost"]),
                dk,
                rule,
            ),
        }
    # v9.2 total (v9.1 total mean, shrunk P(over))
    ok = [
        i
        for i, r in enumerate(rows)
        if r.get("v91t_model_total") is not None and r.get("v92_p_over") is not None
    ]
    if ok:
        d = [dates[i] for i in ok]
        line = np.array([rows[i]["line_total"] for i in ok], float)
        pred = np.array([rows[i]["v91t_model_total"] for i in ok], float)
        act = total[ok]
        p_over = np.array([rows[i]["v92_p_over"] for i in ok], float)
        keep = act != line
        over = (act > line).astype(float)
        dk = [x for x, k in zip(d, keep, strict=True) if k]
        side_over = p_over[keep] >= 0.5
        p_side = np.where(side_over, p_over[keep], 1 - p_over[keep])
        won = np.where(side_over, over[keep] == 1, over[keep] == 0)
        n = int(keep.sum())
        out["v92_total"] = {
            "point": point_metrics(pred, line, act, d, rule),
            "over": prob_metrics(p_over[keep], over[keep], dk, rule),
            "pushes": int((~keep).sum()),
            "roi": roi_block(
                p_side,
                won,
                np.full(n, price["taker_cost"]),
                np.full(n, price["maker_cost"]),
                np.full(n, price["sensitivity_cost"]),
                dk,
                rule,
            ),
        }
    # lr-v5 moneyline vs the close devig on identical rows
    ok = [
        i
        for i, r in enumerate(rows)
        if r.get("lr5_p_home") is not None and r.get("ml_close_devig_home") is not None
    ]
    if ok:
        d = [dates[i] for i in ok]
        p = np.array([rows[i]["lr5_p_home"] for i in ok], float)
        c = np.array([rows[i]["ml_close_devig_home"] for i in ok], float)
        hw = (margin[ok] > 0).astype(float)
        stats = {"n": np.ones(len(ok)), "db": (p - hw) ** 2 - (c - hw) ** 2}
        side_home = p >= c
        side_price = np.where(side_home, c, 1 - c) + rule["roi"]["ml_half_spread"]
        p_side = np.where(side_home, p, 1 - p)
        won = np.where(side_home, hw == 1, hw == 0)
        taker = taker_cost_at(side_price)
        sens = side_price + price["sensitivity_coefficient"] * side_price * (1 - side_price)
        out["lr5_moneyline"] = {
            "model": prob_metrics(p, hw, d, rule),
            "close_devig": prob_metrics(c, hw, d, rule),
            "brier_delta_model_minus_close": _bootstrap(stats, d, _mean("db"), rule),
            "roi": roi_block(p_side, won, taker, side_price - 0.01, sens, d, rule),
        }
    out["anchor_v10_proxy"] = rule["models"]["anchor_v10_proxy"]["status"]
    return out


def in_sample_share(rows: Sequence[Mapping[str, Any]], window: Sequence[str]) -> float:
    if not rows:
        return 0.0
    return sum(window[0] <= r["et_date"] <= window[1] for r in rows) / len(rows)


def g1_gate(
    rule: Mapping[str, Any], scoreboard: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    from model_prediction.nba_replay_harness import score_market

    gate = rule["g1_reproduction_gate"]
    rows = [r for r in load_cached_rows(HARNESS / "v9.jsonl") if gate["start"] <= r["et_date"] <= gate["end"]]
    joined, audit = lc.join_outcomes(rows, scoreboard)
    joined = [{**r, "date": r["et_date"]} for r in joined]  # the harness scorer keys on "date"
    spread = score_market(joined, "spread")
    total = score_market(joined, "total")
    if spread is None or total is None:  # the harness scorer needs 30+ rows; too few rows is a gate miss
        nan = float("nan")
        got = {"close_rmse_spread": nan, "close_rmse_total": nan, "v9_rmse_spread": nan}
    else:
        got = {
            "close_rmse_spread": spread.rmse_line,
            "close_rmse_total": total.rmse_line,
            "v9_rmse_spread": spread.rmse_model,
        }
    checks = {k: abs(got[k] - gate["targets"][k]) <= gate["tolerance"] for k in gate["targets"]}
    result = {
        "n_joined": audit["n_joined"],
        "expected_n": gate["expected_n"],
        "got": got,
        "targets": gate["targets"],
        "tolerance": gate["tolerance"],
        "checks": checks,
    }
    result["pass"] = all(checks.values()) and audit["n_joined"] == gate["expected_n"]
    return result, audit


def windows(rows: Sequence[Mapping[str, Any]], rule: Mapping[str, Any]) -> dict[str, list[Mapping[str, Any]]]:
    split = rule["split"]
    out: dict[str, list[Mapping[str, Any]]] = {}
    for season in sorted({int(r["score_season_year"]) for r in rows}):
        out[f"season {season - 1}-{str(season)[2:]}"] = [
            r for r in rows if int(r["score_season_year"]) == season
        ]
    out["train"] = [r for r in rows if r["et_date"] < split["validation_start"]]
    out["validation"] = [
        r for r in rows if split["validation_start"] <= r["et_date"] < split["holdout_start"]
    ]
    out["holdout"] = [r for r in rows if r["et_date"] >= split["holdout_start"]]
    out["all"] = list(rows)
    return out


# ------------------------------------------------------------------ card


def _pct(x: float | None, digits: int = 1) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{digits}f}%"


def _ci_pct(block: Mapping[str, Any]) -> str:
    lo, hi = block["ci95"]
    return f"{_pct(block['point'])} [{_pct(lo)}, {_pct(hi)}]"


def _ci(block: Mapping[str, Any], digits: int = 2) -> str:
    lo, hi = block["ci95"]
    return f"{block['point']:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def render_card(results: Mapping[str, Any], inventory: Mapping[str, Any]) -> str:
    lines = ["# NBA lab 261127 - baseline card (quick-261127-3kr T1)", ""]
    lines += [
        f"Rule `{results['rule_id']}` sha256 `{results['rule_sha256'][:16]}`; descriptive baseline, no verdict tests.",
        (
            f"Outcome join audit: n {results['outcome_join_audit']['n_joined']}, ET dates "
            f"{results['outcome_join_audit']['min_et_date']} to {results['outcome_join_audit']['max_et_date']}, "
            f"seasons {results['outcome_join_audit']['seasons']} (2026-27 refused by the guard)."
        ),
        "",
        "## Outcome-free ledger inventory (flat tier, 2026-27, no result / pnl / score field read)",
        "",
        (
            "| model | market | rows | keys | qualifying first sightings | rows per key | side flips | "
            "bucket changes | first-sighting buckets (<0 / 0-5 / 5-8 / 8-12 / 12+) | stored-vs-ask gap median / p95 |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model, markets in inventory.get("ledger", {}).get("per_model", {}).items():
        for market, v in markets.items():
            b = v["first_sighting_edge_buckets"]
            g = v["stored_vs_recovered_ask_cents"]
            lines.append(
                f"| {model} | {market} | {v['raw_rows']} | {v['distinct_keys']} | {v['qualifying_first_sighting_keys']} | "
                f"{v['reprice_inflation_rows_per_key']} | {v['side_flips_first_vs_last']['flipped_event_markets']} of "
                f"{v['side_flips_first_vs_last']['event_markets']} | {v['first_to_last_bucket_changes']} | "
                f"{b.get('below 0%', 0)} / {b.get('0-5%', 0)} / {b.get('5-8%', 0)} / {b.get('8-12%', 0)} / {b.get('12%+', 0)} | "
                f"{g['median_abs']:.2f} / {g['p95_abs']:.2f} cents |"
            )
    lines += [
        "",
        "## Baseline of the current implementation on prior seasons (close = benchmark, no capture time)",
        "",
    ]
    lines += [
        (
            "| window | n | v9 spread MAE (close) | MAE delta vs close [95%] | v9 RMSE (close) | cover Brier [95%] | "
            "corr vs close [95%] | lambda [95%] | v9.2 total MAE (close) | MAE delta [95%] | over Brier [95%] | "
            "lr-v5 Brier (close devig) | Brier delta [95%] | flags |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, w in results["windows"].items():
        s, t, m = w.get("v9_spread"), w.get("v92_total"), w.get("lr5_moneyline")
        cells = [name, str(w["n_games"])]
        if s:
            p = s["point"]
            cells += [
                f"{p['mae_model']:.2f} ({p['mae_close']:.2f})",
                _ci(p["mae_delta_model_minus_close"]),
                f"{p['rmse_model']:.2f} ({p['rmse_close']:.2f})",
                _ci(s["cover"]["brier"], 4),
                _ci(p["corr_vs_close"], 3),
                _ci(p["lambda_vs_close"], 3),
            ]
        else:
            cells += ["-"] * 6
        if t:
            p = t["point"]
            cells += [
                f"{p['mae_model']:.2f} ({p['mae_close']:.2f})",
                _ci(p["mae_delta_model_minus_close"]),
                _ci(t["over"]["brier"], 4),
            ]
        else:
            cells += ["-"] * 3
        if m:
            cells += [
                f"{m['model']['brier']['point']:.4f} ({m['close_devig']['brier']['point']:.4f}) n {m['model']['n']}",
                _ci(m["brier_delta_model_minus_close"], 4),
            ]
        else:
            cells += ["-", "-"]
        cells.append(", ".join(w.get("flags", [])) or "-")
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Flat-stake proxy ROI of the model's side at the close (pushes excluded)",
        "",
        (
            "Taker cost pinned at 52.25 cents per $1 (ask 50.5 cents + fee); maker reference 49.5 cents "
            "(UNVERIFIED-MAKER-PREMISE); 0.06 fee sensitivity 52.0 cents. Moneyline is priced at the close devig "
            "probability + 0.5 cents + fee. A PROXY: the close has no capture time."
        ),
        "",
        "| window | market | edge filter | bets | hit rate | taker ROI [95%] | maker ref ROI | 0.06 ROI |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in ("train", "validation", "holdout", "all"):
        w = results["windows"].get(name, {})
        for market in ("v9_spread", "v92_total", "lr5_moneyline"):
            for key, r in (w.get(market) or {}).get("roi", {}).items():
                if not r.get("n"):
                    continue
                lines.append(
                    f"| {name} | {market} | {key} | {r['n']} | {_pct(r['hit_rate'])} | {_ci_pct(r['taker'])} | "
                    f"{_pct(r['maker_ref']['point'])} | {_pct(r['sens_0.06']['point'])} |"
                )
    g = results["g1_reproduction"]
    lines += [
        "",
        "## G1 reproduction gate",
        "",
        (
            f"n {g['n_joined']} (expected {g['expected_n']}); close RMSE spread {g['got']['close_rmse_spread']:.3f} "
            f"(target {g['targets']['close_rmse_spread']}), total {g['got']['close_rmse_total']:.3f} "
            f"(target {g['targets']['close_rmse_total']}), v9 spread {g['got']['v9_rmse_spread']:.3f} "
            f"(target {g['targets']['v9_rmse_spread']}); pass = {g['pass']}."
        ),
        "",
        "## Notes",
        "",
        f"- Branch for target (a): `{results['target_a_branch']}` (history-depth parity, base_manifest.json). "
        + (
            "The season, train, validation, holdout and all windows come from the deep-history replay, "
            "labelled parity-FAIL: it does not reproduce production-root numbers within tolerance. The "
            "prod-root windows are the production-history view (2024-01-29 on)."
            if results["target_a_branch"] == "fallback"
            else ""
        ),
        f"- anchor-v10 proxy: {results['anchor_v10_proxy']}",
        (
            "- In-sample flags: lr-v5 coefficients were fit on 2024-01-08 to 2025-06-22; the v9.2 shrink on "
            "2025-11-03 to 2026-02-22; v9 hand-set constants (HCA, b2b) come from undocumented history."
        ),
        "- The served v9 availability term (live ESPN injuries) is not replayable and is absent here.",
        "",
        "## What this replaces",
        "",
        (
            "The brief asked for a first-sighting fee-netted ROI baseline on settled 2026-27 ledger rows. The operator "
            "hard rule of 2026-11-27 forbids any test on settled current-season games, so it is replaced by the "
            "outcome-free ledger inventory above and this prior-season replay. No 2026-27 result, margin, total or "
            "settled status reached any number on this card."
        ),
    ]
    return "\n".join(lines) + "\n"


def build(joined: Sequence[Mapping[str, Any]], rule: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, rows in windows(joined, rule).items():
        res = score_window(rows, rule)
        flags = []
        for label, window in rule["in_sample_windows"].items():
            share = in_sample_share(rows, window)
            if share > 0:
                flags.append(f"{label} in-sample {share * 100:.0f}%")
        res["flags"] = flags
        out[name] = res
    return out


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    try:
        pin = lc.verify_pin(RULE, RULE_SHA)
    except lc.PinError as exc:
        print(f"PIN REFUSED: {exc}")
        return 2
    rule = json.loads(RULE.read_text(encoding="utf-8"))
    manifest = json.loads((OUT / "base_manifest.json").read_text(encoding="utf-8"))
    served_path = BASE / "served_rows.parquet"
    if lc.file_sha256(served_path) != manifest["table_sha256"]["served_rows.parquet"]:
        print("REFUSED: served_rows.parquet differs from base_manifest.json")
        return 2
    import pyarrow.parquet as pq

    served = pq.read_table(served_path).to_pylist()
    bad = set(served[0]) & {"home_score", "away_score", "actual_margin", "actual_total", "result"}
    if bad:
        print(f"REFUSED: served rows carry outcome columns {bad}")
        return 2
    scoreboard = lc.load_jsonl(SCOREBOARD)
    gate, gate_audit = g1_gate(rule, scoreboard)
    results: dict[str, Any] = {
        "task": "quick-261127-3kr T1",
        "generated_at_et": datetime.now(EASTERN).isoformat(timespec="seconds"),
        "rule_id": rule["id"],
        **pin,
        "statement": rule["statement"],
        "g1_reproduction": gate,
        "target_a_branch": manifest["target_a_branch"],
    }
    if not gate["pass"]:
        results["outcome_join_audit"] = gate_audit
        results["baseline"] = "NOT PUBLISHED: G1 reproduction gate missed (join or sign error)"
        (OUT / "baseline.json").write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(gate, indent=2))
        return 3
    joined, audit = lc.join_outcomes(served, scoreboard)
    results["outcome_join_audit"] = lc.merge_audits([audit, gate_audit])
    results["served_join_audit"] = audit
    results["anchor_v10_proxy"] = rule["models"]["anchor_v10_proxy"]["status"]
    results["windows"] = build(joined, rule)
    # Fallback-branch view: production-root rows (cached harness + 2026 tail replay), cohort games only.
    prod_path = BASE / "served_prod_rows.parquet"
    if lc.file_sha256(prod_path) != manifest["table_sha256"]["served_prod_rows.parquet"]:
        print("REFUSED: served_prod_rows.parquet differs from base_manifest.json")
        return 2
    prod = [r for r in pq.read_table(prod_path).to_pylist() if r.get("in_cohort")]
    prod_joined, prod_audit = lc.join_outcomes(prod, scoreboard)
    results["prod_root_join_audit"] = prod_audit
    results["outcome_join_audit"] = lc.merge_audits([audit, gate_audit, prod_audit])
    split = rule["split"]
    prod_windows = {
        "prod-root all (2024-01-29 on)": prod_joined,
        "prod-root validation part": [r for r in prod_joined if r["et_date"] < split["holdout_start"]],
        "prod-root holdout part": [r for r in prod_joined if r["et_date"] >= split["holdout_start"]],
    }
    for name, rows in prod_windows.items():
        res = score_window(rows, rule)
        res["flags"] = [
            f"{label} in-sample {in_sample_share(rows, w) * 100:.0f}%"
            for label, w in rule["in_sample_windows"].items()
            if in_sample_share(rows, w) > 0
        ]
        results["windows"][name] = res
    (OUT / "baseline.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    inventory = json.loads((OUT / "inventory.json").read_text(encoding="utf-8"))
    (OUT / "baseline_card.md").write_text(render_card(results, inventory), encoding="utf-8")
    print("baseline written", audit["n_joined"], audit["max_et_date"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
