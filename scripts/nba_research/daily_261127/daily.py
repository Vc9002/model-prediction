"""NBA daily-profit and accuracy rerun (quick-261127-daily-nba, operator 2026-11-27). RESEARCH ONLY.

Goal (operator): accuracy against actual results and profit DAY BY DAY, at 1 U flat and at the live
edge-scaled sizing. Overfitting guard: the 2026-27 settled days are split chronologically into development days
(2026-11-08 .. 11-18, the earliest 11 of 18) and test days (11-19 .. 11-25). The rule grid and K are pinned
before any outcome is joined; rules are chosen on development days only; the selection is committed; test days
are read ONCE through a logged, one-shot read. Everything on these games is PROVISIONAL: earlier phases already
read every one of them.

    python daily.py universe                          # outcome-free universe, candidate probs, feature fits
    python daily.py pin                               # writes rule_daily_261127.json + .sha256 (commit it)
    python daily.py verify-pin
    python daily.py dev --allow-2026-27-outcomes      # development days only -> dev_selection.json (commit it)
    python daily.py read --allow-2026-27-outcomes     # the ONE logged test-day read -> results.json
    python daily.py render                            # tables.md from results.json (no outcome access)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import common as c
import features_fwd as ff
import numpy as np

fw, lc = c.fw, c.lc
HERE = c.HERE
OUT = c.OUT
RULE = HERE / "rule_daily_261127.json"
RULE_SHA = HERE / "rule_daily_261127.sha256"
UNIVERSE = OUT / "universe.json"
UNIVERSE_ROWS = OUT / "universe_rows.jsonl"
FEATURE_FITS = OUT / "feature_fits.json"
DEV_SELECTION = OUT / "dev_selection.json"
DEV_RESULTS = OUT / "dev_results.json"
DEV_LOG = OUT / "read_log_dev.jsonl"
READ_LOG = OUT / "read_log.jsonl"
RESULTS = OUT / "results.json"
BET_ROWS = OUT / "bet_rows.jsonl"
TABLES = OUT / "tables.md"
OPT_IN = fw.OPT_IN_FLAG

THRESHOLDS = [0.0, 0.02, 0.04, 0.06]
ML_BANDS = {"all": None, "30-70c": (0.30, 0.70)}
CORE_MODELS = {
    "spread": ["v9", "V10", "lineA"],
    "total": ["served", "bias_shift"],
    "moneyline": ["lr5", "lineML", "avg_lr5_lineML"],
}
AGREE = {
    "spread": {"v9": "lineA", "V10": "lineA", "lineA": "v9"},
    "total": {"served": "bias_shift", "bias_shift": "served"},
    "moneyline": {"lr5": "lineML", "lineML": "lr5"},
}
RISK_CAPS = [None, 4, 2]  # max bets a day, largest net edge first
MIN_ACTIVE_DEV_DAYS, MIN_DEV_BETS = 5, 15
WF_MIN_PRIOR_DAYS, WF_MIN_ACTIVE, WF_MIN_BETS = 4, 3, 8
SHUFFLE_SEEDS = 20
PLUMB_MAX_SHARE = 0.10


def study_days(start: str = c.STUDY_START, end: str = c.STUDY_END) -> list[str]:
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    return [(d0 + timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1)]


DEV_DAYS = study_days(c.STUDY_START, c.DEV_END)
TEST_DAYS = study_days(c.TEST_START, c.STUDY_END)


# ------------------------------------------------------------------ inputs (outcome-free except library state)


def decision_lines(u: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for o in u["spread"]:
        out[o["event_id"]]["line_margin"] = o["line_a"]
    for o in u["total"]:
        out[o["event_id"]]["line_total"] = o["line_a"]
    return out


def load_inputs(root: Path, score_cutoff: str | None) -> dict[str, Any]:
    u = c.build_universe(root)
    fits = json.loads(c.FROZEN_FITS.read_text(encoding="utf-8"))
    if fw._fits_hash(fits) != fits["fit_hash"]:
        raise fw.ForwardGuardError("frozen fits hash mismatch")
    acc_fits = json.loads(c.ACCURACY_FITS.read_text(encoding="utf-8"))
    cp = c.candidate_probs(u, fits, acc_fits)
    lines = decision_lines(u)
    libr = ff.build_extended_library(score_cutoff, lines)
    lib = libr["library_2027"].copy()
    lib["line_margin"] = lib["event_id"].map(lambda e: lines.get(e, {}).get("line_margin"))
    lib["line_total"] = lib["event_id"].map(lambda e: lines.get(e, {}).get("line_total"))
    lib = lib[lib["line_margin"].notna() | lib["line_total"].notna()].reset_index(drop=True)
    lib[["line_margin", "line_total"]] = lib[["line_margin", "line_total"]].astype(float)
    preds, fitlog, meta = ff.predict_forward(lib)
    pidx = preds.set_index("event_id")
    feature_ids = {"spread": [], "total": []}
    points: dict[str, dict[str, dict[str, float]]] = {"spread": {}, "total": {}}
    for f in fitlog:
        m, fid = f["market"], f["id"]
        feature_ids[m].append(fid)
        pa, pt = pidx[f"{fid}::p_a"], pidx[f"{fid}::point"]
        cp["probs"][m][fid] = [
            (
                None
                if o["event_id"] not in pa.index or not np.isfinite(pa[o["event_id"]])
                else float(pa[o["event_id"]])
            )
            for o in u[m]
        ]
        points[m][fid] = {e: float(v) for e, v in pt.items() if np.isfinite(v)}
    la = fits["margin_on_line_a"]
    points["spread"]["v9"] = {
        o["event_id"]: float(o["served_mean"]) for o in u["spread"] if o["served_mean"] is not None
    }
    points["spread"]["lineA"] = {o["event_id"]: la["a"] + la["b"] * o["line_a"] for o in u["spread"]}
    points["spread"]["line itself"] = {o["event_id"]: o["line_a"] for o in u["spread"]}
    points["total"]["served"] = {
        o["event_id"]: float(o["served_mean"]) for o in u["total"] if o["served_mean"] is not None
    }
    points["total"]["bias_shift"] = {
        o["event_id"]: float(o["served_mean"])
        + acc_fits["v92_total" if o["model_id"] == c.V92_TOTAL else "v9_total"]["intercept"]
        for o in u["total"]
        if o["served_mean"] is not None
    }
    points["total"]["line itself"] = {o["event_id"]: o["line_a"] for o in u["total"]}
    return {
        "u": u,
        "probs": cp["probs"],
        "repro": cp["repro"],
        "feature_ids": feature_ids,
        "fitlog": fitlog,
        "feature_meta": meta,
        "library": {k: v for k, v in libr.items() if k != "library_2027"},
        "points": points,
        "preds": preds,
        "fits_hash": fits["fit_hash"],
    }


# ------------------------------------------------------------------ the pinned grid


def grid(feature_ids: Mapping[str, Sequence[str]]) -> list[dict[str, Any]]:
    rules = []
    for m, models in CORE_MODELS.items():
        for model in models:
            for thr in THRESHOLDS:
                for agree in [None, AGREE[m][model]] if model in AGREE[m] else [None]:
                    for band in ML_BANDS if m == "moneyline" else ["all"]:
                        rules.append(
                            {"market": m, "model": model, "threshold": thr, "agree": agree, "band": band}
                        )
    for m in ("spread", "total"):
        for fid in feature_ids[m]:
            rules.append({"market": m, "model": fid, "threshold": 0.0, "agree": None, "band": "all"})
    for r in rules:
        r["id"] = rule_id(r)
    return rules


def rule_id(r: Mapping[str, Any]) -> str:
    return f"{r['market']}|{r['model']}|t{r['threshold']:.2f}|{('agree:' + r['agree']) if r['agree'] else 'any'}|{r['band']}"


def bets_for(rule: Mapping[str, Any], data: Mapping[str, Any]) -> list[dict[str, Any]]:
    m = rule["market"]
    probs = data["probs"][m]
    return c.apply_rule(
        data["u"][m],
        probs[rule["model"]],
        threshold=rule["threshold"],
        band=ML_BANDS[rule["band"]] if m == "moneyline" else None,
        agree=probs[rule["agree"]] if rule["agree"] else None,
        label=rule["id"],
    )


def cap_per_day(bets: Sequence[Mapping[str, Any]], cap: int | None) -> list[dict[str, Any]]:
    if cap is None:
        return list(bets)
    by: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for b in bets:
        by[b["et_date"]].append(b)
    out = []
    for d in sorted(by):
        out += sorted(by[d], key=lambda b: -b["edge_net"])[:cap]
    return out


def anchor_rules(data: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """A-priori anchor-v10 rules (no development day exists for anchor: it starts 2026-11-21)."""
    u = data["u"]
    served = []
    for r in u["anchor_first_pnl_unit"]:
        served.append(
            {
                "rule": "A1 anchor-v10 first sighting per game (spread + total, served side)",
                "event_id": r["event_id"],
                "et_date": r["et_date"],
                "event_start_utc": r["event_start_utc"],
                "decision_utc": r["event_start_utc"],
                "market": r["market_type"],
                "selection": r["selection"],
                "line": r["line"],
                "ask": float(r["ask"]),
                "p": float(r["ask"]) + float(r["edge"]),
                "edge_net": float(r["ask"]) + float(r["edge"]) - c.cost_of(float(r["ask"])),
                "ledger_units": None,
            }
        )
    a2 = []
    for m in ("spread", "total"):
        opps = u[f"anchor_{m}"]
        a2 += c.apply_rule(
            opps,
            [o["p_served_a"] for o in opps],
            threshold=0.0,
            label="A2 anchor-v10 net edge >= 0 (spread + total)",
        )
    return {"A1": served, "A2": a2}


def served_rules(data: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    out = {}
    keys = data["u"]["served_keys"]
    for m in ("spread", "total", "moneyline"):
        ks = [k for k in keys if k["market_type"] == m]
        out[f"S-{m}-all-keys"] = c.served_key_bets(
            ks, False, f"served {m} as served (all first-sighting keys)"
        )
        out[f"S-{m}-one-per-game"] = c.served_key_bets(ks, True, f"served {m} as served, one per game")
    out["S-all-one-per-game"] = (
        out["S-spread-one-per-game"] + out["S-total-one-per-game"] + out["S-moneyline-one-per-game"]
    )
    return out


# ------------------------------------------------------------------ evaluation helpers


def evaluate(
    bets: Sequence[Mapping[str, Any]], days: Sequence[str], *, ledger_units: bool = False
) -> dict[str, Any]:
    flat = c.daily_series(bets, days, "pnl_flat")
    es_bets = c.settle_es(bets, use_ledger_units=ledger_units)
    es = c.daily_series(es_bets, days, "pnl_es")
    reb = c.daily_series(bets, days, "pnl_flat_rebate")
    return {
        "flat": c.day_stats(flat),
        "edge_scaled": c.day_stats(es),
        "flat_rebated_fee_units": float(sum(r["pnl"] for r in reb)),
        "series_flat": flat,
        "series_es": es,
        "mean_cost": float(np.mean([c.cost_of(b["ask"]) for b in bets])) if bets else None,
    }


def criterion(bets: Sequence[Mapping[str, Any]], days: Sequence[str]) -> tuple[float, int, int]:
    """(flat units per slate day, active days, bets) over ``days``."""
    sel = [b for b in bets if b["et_date"] in set(days)]
    active = len({b["et_date"] for b in sel})
    return (float(sum(b["pnl_flat"] for b in sel)) / max(1, len(days)), active, len(sel))


def eligible(crit: tuple[float, int, int], min_days: int, min_bets: int) -> bool:
    return crit[1] >= min_days and crit[2] >= min_bets


def select(
    rules_bets: Mapping[str, Sequence[Mapping[str, Any]]],
    days: Sequence[str],
    min_days: int,
    min_bets: int,
    market: str | None = None,
) -> str | None:
    best = None
    for rid, bets in sorted(rules_bets.items()):
        if market and not rid.startswith(market + "|"):
            continue
        cr = criterion(bets, days)
        if not eligible(cr, min_days, min_bets):
            continue
        key = (cr[0], -cr[2])
        if best is None or key > best[0]:
            best = (key, rid)
    return best[1] if best else None


def graded_scores(events: Sequence[str], data: Mapping[str, Any], max_date: str | None) -> tuple[dict, dict]:
    hist = fw.load_history_outcome_free()
    rows = []
    for eid in sorted(set(events)):
        h = hist.get(eid)
        if h is None:
            continue
        if max_date is not None and lc.et_date_of(h["event_start_utc"]) > max_date:
            continue
        rows.append(
            {"event_id": eid, "event_start_utc": h["event_start_utc"], "season_year": fw.FORWARD_SEASON_YEAR}
        )
    joined, audit = fw.join_forward_outcomes(rows, lc.load_jsonl(fw.HISTORY), allow_current_season=True)
    return {r["event_id"]: r for r in joined}, audit


def all_event_ids(data: Mapping[str, Any]) -> list[str]:
    u = data["u"]
    return [
        o["event_id"] for k in ("spread", "total", "moneyline", "anchor_spread", "anchor_total") for o in u[k]
    ]


def restrict(bets: Sequence[Mapping[str, Any]], days: Sequence[str]) -> list[dict[str, Any]]:
    s = set(days)
    return [b for b in bets if b["et_date"] in s]


# ------------------------------------------------------------------ accuracy


def accuracy(
    data: Mapping[str, Any], scores: Mapping[str, Mapping[str, Any]], days: Sequence[str]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    dset = set(days)
    for m in ("spread", "total"):
        opps = [o for o in data["u"][m] if o["et_date"] in dset and o["event_id"] in scores]
        y = {
            o["event_id"]: (scores[o["event_id"]]["home_score"] - scores[o["event_id"]]["away_score"])
            if m == "spread"
            else (scores[o["event_id"]]["home_score"] + scores[o["event_id"]]["away_score"])
            for o in opps
        }
        line = {o["event_id"]: o["line_a"] for o in opps}
        date_of = {o["event_id"]: o["et_date"] for o in opps}
        ref_model = "v9" if m == "spread" else "served"
        res = {}
        models = sorted(set(data["probs"][m]) | set(data["points"][m]))
        for model in models:
            pts = data["points"][m].get(model, {})
            probs = data["probs"][m].get(model)
            r: dict[str, Any] = {}
            ids = [o["event_id"] for o in opps if o["event_id"] in pts]
            if ids:
                err = np.asarray([abs(y[e] - pts[e]) for e in ids])
                r["mae"] = float(err.mean())
                r["bias"] = float(np.mean([y[e] - pts[e] for e in ids]))
                r["n_point"] = len(ids)
                ref = data["points"][m][ref_model if model != ref_model else "line itself"]
                both = [e for e in ids if e in ref]
                if both:
                    diff = np.asarray([abs(y[e] - ref[e]) - abs(y[e] - pts[e]) for e in both])
                    r["mae_improvement_vs_" + (ref_model if model != ref_model else "line")] = fw.stat_mean(
                        diff, [date_of[e] for e in both]
                    )
            if probs is not None:
                pmap = {o["event_id"]: probs[i] for i, o in enumerate(data["u"][m])}
                ids = [
                    o["event_id"]
                    for o in opps
                    if pmap.get(o["event_id"]) is not None and y[o["event_id"]] != line[o["event_id"]]
                ]
                if ids:
                    oc = np.asarray([int(y[e] > line[e]) for e in ids])
                    p = np.asarray([pmap[e] for e in ids])
                    r["brier"] = float(np.mean((p - oc) ** 2))
                    r["n_prob"] = len(ids)
                    r["side_accuracy"] = float(np.mean((p > 0.5) == (oc == 1)))
                    refp = {o["event_id"]: data["probs"][m][ref_model][i] for i, o in enumerate(data["u"][m])}
                    if model != ref_model:
                        diff = np.asarray(
                            [(refp[e] - o_) ** 2 - (pmap[e] - o_) ** 2 for e, o_ in zip(ids, oc, strict=True)]
                        )
                        r["brier_improvement_vs_" + ref_model] = fw.stat_mean(diff, [date_of[e] for e in ids])
            res[model] = r
        out[m] = res
    opps = [o for o in data["u"]["moneyline"] if o["et_date"] in dset and o["event_id"] in scores]
    res = {}
    for model, probs in data["probs"]["moneyline"].items():
        pmap = {o["event_id"]: probs[i] for i, o in enumerate(data["u"]["moneyline"])}
        ids = [o["event_id"] for o in opps if pmap.get(o["event_id"]) is not None]
        oc = np.asarray([int(scores[e]["home_score"] > scores[e]["away_score"]) for e in ids])
        p = np.asarray([pmap[e] for e in ids])
        refp = {o["event_id"]: o["p_served_a"] for o in data["u"]["moneyline"]}
        r = {
            "n": len(ids),
            "brier": float(np.mean((p - oc) ** 2)),
            "logloss": float(
                -np.mean(oc * np.log(np.clip(p, 1e-6, 1)) + (1 - oc) * np.log(np.clip(1 - p, 1e-6, 1)))
            ),
            "winner_accuracy": float(np.mean((p > 0.5) == (oc == 1))),
        }
        if model != "lr5":
            diff = np.asarray(
                [(refp[e] - o_) ** 2 - (pmap[e] - o_) ** 2 for e, o_ in zip(ids, oc, strict=True)]
            )
            r["brier_improvement_vs_lr5"] = fw.stat_mean(
                diff, [o["et_date"] for o in opps if pmap.get(o["event_id"]) is not None]
            )
        res[model] = r
    out["moneyline"] = res
    return out


def holm_table(acc: Mapping[str, Any]) -> dict[str, float]:
    pv = {}
    for m, res in acc.items():
        for model, r in res.items():
            for k, v in r.items():
                if (
                    isinstance(v, dict)
                    and "p_gt0" in v
                    and ("vs_v9" in k or "vs_served" in k or "vs_lr5" in k)
                ):
                    pv[f"{m}|{model}|{k}"] = v["p_gt0"]
    return fw.holm(pv) if pv else {}


# ------------------------------------------------------------------ commands


def _root(args) -> Path:
    return lc.runtime_root(getattr(args, "runtime_root", None))


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(obj), indent=1, sort_keys=True) + "\n", encoding="utf-8")


def universe_rows(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for m in ("spread", "total", "moneyline"):
        for i, o in enumerate(data["u"][m]):
            core = {k: data["probs"][m][k][i] for k in CORE_MODELS[m]}
            rows.append(
                {
                    k: o[k]
                    for k in (
                        "event_id",
                        "market",
                        "model_id",
                        "pick_id",
                        "et_date",
                        "decision_utc",
                        "line_a",
                        "ask_a",
                        "ask_b",
                        "p_served_a",
                    )
                }
                | {"core_probs": core}
            )
    for m in ("anchor_spread", "anchor_total"):
        for o in data["u"][m]:
            rows.append(
                {
                    k: o[k]
                    for k in (
                        "event_id",
                        "market",
                        "model_id",
                        "pick_id",
                        "et_date",
                        "decision_utc",
                        "line_a",
                        "ask_a",
                        "ask_b",
                        "p_served_a",
                    )
                }
                | {"universe": m}
            )
    return rows


def rows_sha(rows: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(_jsonable(list(rows)), sort_keys=True).encode()).hexdigest()


def cmd_universe(args) -> int:
    t0 = time.time()
    data = load_inputs(_root(args), c.TEST_START)
    rows = universe_rows(data)
    OUT.mkdir(parents=True, exist_ok=True)
    with UNIVERSE_ROWS.open("w", encoding="utf-8") as h:
        for r in rows:
            h.write(json.dumps(_jsonable(r), sort_keys=True) + "\n")
    u = data["u"]
    par = parity_units(u)
    by_day = {
        m: dict(sorted(Counter(o["et_date"] for o in u[m]).items()))
        for m in ("spread", "total", "moneyline", "anchor_spread", "anchor_total")
    }
    repro = ff.reproduce_validation()
    payload = {
        "label": "OUTCOME-FREE: decisions, real asks, candidate probabilities, feature fits (no 2026-27 score is graded)",
        "generated_utc": datetime.now(UTC).isoformat(),
        "dev_days": DEV_DAYS,
        "test_days": TEST_DAYS,
        "n": {
            m: len(u[m])
            for m in (
                "spread",
                "total",
                "moneyline",
                "anchor_spread",
                "anchor_total",
                "served_keys",
                "anchor_first_pnl_unit",
            )
        },
        "decisions_by_day": by_day,
        "causes": u["causes"],
        "candidate_reproduction": data["repro"],
        "sizing_parity_ledger_units": par,
        "feature_library": data["library"],
        "feature_meta": data["feature_meta"],
        "feature_validation_reproduction": repro,
        "universe_rows_sha256": rows_sha(rows),
        "frozen_fits_hash": data["fits_hash"],
        "seconds": round(time.time() - t0, 1),
    }
    write_json(UNIVERSE, payload)
    write_json(FEATURE_FITS, {"fits": data["fitlog"], "dropped": data["feature_meta"]["dropped"]})
    print(
        json.dumps(
            {
                "n": payload["n"],
                "parity": par["match_rate"],
                "repro": repro["ok"],
                "lib": data["library"]["parity"]["ok"],
            }
        )
    )
    return 0


def parity_units(u: Mapping[str, Any]) -> dict[str, Any]:
    n = bad = 0
    mism: Counter = Counter()
    for m in ("spread", "total", "moneyline"):
        for o in u[m]:
            if o["ledger_units"] is None or o["stored_market_probability"] is None:
                continue
            ps = o["p_served_a"] if o["served_selection"] == c.SIDE_A[m] else 1 - o["p_served_a"]
            f = c.ledger_rule_units(ps, float(o["stored_market_probability"]))
            n += 1
            if abs(f - o["ledger_units"]) > 1e-6:
                bad += 1
                mism[f"{o['model_id']}: rule {f:.2f} vs ledger {o['ledger_units']:.2f}"] += 1
    return {
        "n": n,
        "match": n - bad,
        "match_rate": (n - bad) / n if n else None,
        "top_mismatches": dict(mism.most_common(8)),
        "use": "served-as-served rules use the STORED ledger units; candidate rules use the ledger rule on the real ask",
    }


def build_rule(data: Mapping[str, Any]) -> dict[str, Any]:
    g = grid(data["feature_ids"])
    k_core = sum(1 for r in g if r["model"] in CORE_MODELS[r["market"]])
    k_feat = len(g) - k_core
    return {
        "id": "nba-daily-profit-rule-1",
        "task": "quick-261127-daily-nba",
        "created_utc": datetime.now(UTC).isoformat(),
        "label": "PINNED BEFORE ANY 2026-27 OUTCOME IS JOINED by this rerun (PROVISIONAL: earlier phases read these games)",
        "split": {
            "dev_days": DEV_DAYS,
            "test_days": TEST_DAYS,
            "rule": "chronological, earliest 11 of 18 settled days with real quotes = development",
        },
        "unit": "one decision per game and market: the earliest qualifying pre-tip ledger row (first sighting), both sides' real asks recovered from the archived snapshot; the rule picks the side with the larger net edge",
        "fee": {
            "primary": "0.07 x p x (1 - p) taker fee (portfolio.auto_buyer_ledger.taker_fee_per_share)",
            "sensitivity": f"rebated {c.REBATE_FEE_COEF:.5f} x p x (1 - p)",
        },
        "net_edge": "candidate probability of the side minus its all-in cost (ask + fee)",
        "sizing": {
            "flat": "1 U all-in per bet",
            "edge_scaled": {
                "buyer": c.BUYER,
                "ledger_units": c.LEDGER_UNITS,
                "settle_lag_hours_for_loss_stop": 3,
            },
        },
        "grid": {
            "thresholds": THRESHOLDS,
            "core_models": CORE_MODELS,
            "agree_partners": AGREE,
            "ml_price_bands": {k: v for k, v in ML_BANDS.items()},
            "feature_candidates": data["feature_ids"],
            "feature_rule": "net edge >= 0, no filter (one rule per feature candidate)",
            "rule_ids": [r["id"] for r in g],
        },
        "risk_caps": RISK_CAPS,
        "K": {
            "core_rules": k_core,
            "feature_rules": k_feat,
            "risk_cap_variants": len(RISK_CAPS) - 1,
            "portfolio": 1,
            "total": k_core + k_feat + len(RISK_CAPS) - 1 + 1,
            "accuracy_tests": "one per non-served model per market (Holm across all)",
        },
        "selection": {
            "criterion": "flat net units per development slate day (days with no bet count as 0); tie -> fewer bets",
            "eligibility": f">= {MIN_ACTIVE_DEV_DAYS} development days with a bet and >= {MIN_DEV_BETS} development bets",
            "pinned_outputs": {
                "P-best": "best eligible rule over the whole grid",
                "P-spread / P-total / P-moneyline": "best eligible rule within each market",
                "P-portfolio": "union of P-spread, P-total and P-moneyline (one bet per game and market each)",
                "P-risk": "P-best with the max-bets-a-day cap in risk_caps that maximises the same criterion on development days",
            },
            "a_priori": {
                "A1": "anchor-v10 first sighting per game and market, the served side (no development day exists: anchor starts 11-21)",
                "A2": "anchor-v10 first sighting, net edge >= 0",
                "S-*": "served models as served: all first-sighting keys, and one per game and market",
            },
        },
        "walk_forward": {
            "rule": "for each study day d with >= 4 earlier study days: the grid rule with the best flat units per earlier slate day (>= 3 active earlier days, >= 8 earlier bets) bets day d"
        },
        "verdict_bars": "profitable only if the test-day mean daily PnL 95% CI (bootstrap by day) is above 0; losing if below 0; else not distinguishable from zero. Fewer than 10 test days: every CI is labelled UNRELIABLE.",
        "plumbing": f"shuffled outcomes across development games, {SHUFFLE_SEEDS} seeds: stop if more than {int(PLUMB_MAX_SHARE * 100)}% of grid rules show a development mean-day CI above 0",
        "frozen_fits_hash": data["fits_hash"],
        "feature_fit_sha256": {f["id"]: f["fit_sha256"] for f in data["fitlog"]},
        "feature_library_parity": data["library"]["parity"],
        "universe_rows_sha256": rows_sha(universe_rows(data)),
        "prior_exposure": (
            "Before this pin the executor read outputs/nba/nba_forward_pnl_261127.md, nba_forward_accuracy_261127.md and "
            "nba_challenger_261127.md, which report FULL-WINDOW (dev + test days) results for served v9 / v9.2 / lr-v5, "
            "V10, the line baseline A (+8.4 U), the availability candidate and anchor-v10 (first sighting 31-37, last "
            "pre-tip 46-22), and the cumulative units by date. Test-day outcomes of those rules are therefore not new "
            "to the executor; the grid was fixed mechanically (cross-product of pre-declared levels) to limit the damage."
        ),
        "model_note": "Commit trailer per brief: Co-Authored-By: Claude Sonnet 5.5",
    }


def cmd_pin(args) -> int:
    if RULE.exists():
        print("REFUSED: the rule is already written; a second pin needs a new rule id")
        return 2
    data = load_inputs(_root(args), c.TEST_START)
    rule = build_rule(data)
    write_json(RULE, rule)
    sha = lc.canonical_sha256(json.loads(RULE.read_text(encoding="utf-8")))
    RULE_SHA.write_text(sha + "  rule_daily_261127.json\n", encoding="utf-8")
    print(sha, rule["K"])
    return 0


def verify_pin() -> dict[str, str]:
    try:
        return lc.verify_pin(RULE, RULE_SHA)
    except lc.PinError as exc:
        raise fw.ForwardGuardError(f"daily rule pin refused: {exc}") from None


def assert_committed(path: Path) -> None:
    rel = str(path.resolve().relative_to(c.REPO.resolve())).replace("\\", "/")
    if (
        lc._git("ls-files", "--error-unmatch", rel).returncode != 0
        or lc._git("diff", "--quiet", "HEAD", "--", rel).returncode != 0
    ):
        raise fw.ForwardGuardError(f"{rel} must be committed unchanged before this step")


def assert_one_read(read_log: Path) -> None:
    """The test-day read is one-shot: refuse while its read log has an entry."""
    if read_log.is_file() and read_log.read_text(encoding="utf-8").strip():
        raise fw.ForwardGuardError(f"{read_log.name} already has an entry: the test-day read is one-shot")


def log_read(path: Path, meta: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as h:
        h.write(json.dumps(_jsonable(dict(meta)), sort_keys=True) + "\n")


def grade_all(
    rule_bets: Mapping[str, Sequence[Mapping[str, Any]]], scores, days
) -> dict[str, list[dict[str, Any]]]:
    ds = set(days)
    return {k: c.grade_bets([b for b in v if b["et_date"] in ds], scores) for k, v in rule_bets.items()}


def pinned_from_selection(
    sel: Mapping[str, Any], graded: Mapping[str, Sequence[Mapping[str, Any]]]
) -> dict[str, list[dict[str, Any]]]:
    out = {}
    for name in ("P-best", "P-spread", "P-total", "P-moneyline"):
        rid = sel.get(name)
        out[name] = [b | {"rule": name + " " + rid} for b in graded[rid]] if rid else []
    out["P-portfolio"] = [
        b | {"rule": "P-portfolio"} for n in ("P-spread", "P-total", "P-moneyline") for b in out[n]
    ]
    if sel.get("P-best"):
        out["P-risk"] = cap_per_day(out["P-best"], sel.get("P-risk-cap"))
    return out


AMENDMENT = HERE / "rule_daily_261127_amendment1.json"
AMENDMENT_SHA = HERE / "rule_daily_261127_amendment1.sha256"
PLUMB_FAB = OUT / "plumbing_fabricated.json"
FAB_SD = {"margin": 13.1, "total": 18.0}


def fabricated_scores(data: Mapping[str, Any], seed: int) -> dict[str, dict[str, int]]:
    """OUTCOME-FREE null world: margin ~ decision line + N(0, 13.1), total ~ line + N(0, 18), per game."""
    rng = np.random.default_rng(seed)
    lines: dict[str, dict[str, float]] = defaultdict(dict)
    u = data["u"]
    for o in u["spread"] + u["anchor_spread"]:
        lines[o["event_id"]].setdefault("m", o["line_a"])
    for o in u["total"] + u["anchor_total"]:
        lines[o["event_id"]].setdefault("t", o["line_a"])
    for o in u["moneyline"]:
        lines[o["event_id"]].setdefault("m", o.get("pit_spread_line") or 0.0)
    out = {}
    for eid in sorted(lines):
        m = lines[eid].get("m", 0.0) + rng.normal(0, FAB_SD["margin"])
        t = lines[eid].get("t", 225.0) + rng.normal(0, FAB_SD["total"])
        h, a = int(round((t + m) / 2)), int(round((t - m) / 2))  # noqa: RUF046 (numpy float)
        out[eid] = {"home_score": h, "away_score": a}
    return out


def fabricated_plumbing(rule_bets, data, days) -> dict[str, Any]:
    shares, best = [], []
    for seed in range(SHUFFLE_SEEDS):
        g = grade_all(rule_bets, fabricated_scores(data, 1000 + seed), days)
        passed = 0
        for v in g.values():
            st = c.day_stats(c.daily_series(v, days, "pnl_flat"), draws=500)
            if st.get("active_days", 0) >= 2 and st["mean_day_ci95"][0] > 0:
                passed += 1
        shares.append(passed / max(1, len(g)))
        sel = select(g, days, MIN_ACTIVE_DEV_DAYS, MIN_DEV_BETS)
        best.append(criterion(g[sel], days)[0] if sel else None)
    return {
        "null": "fabricated scores centred on the decision line (margin sd 13.1, total sd 18); no real outcome",
        "seeds": SHUFFLE_SEEDS,
        "mean_share_passing": float(np.mean(shares)),
        "max_share_passing": float(np.max(shares)),
        "stop_if_above": PLUMB_MAX_SHARE,
        "selected_rule_dev_units_per_day_under_null": best,
        "ok": float(np.mean(shares)) <= PLUMB_MAX_SHARE,
    }


def cmd_plumb(args) -> int:
    data = load_inputs(_root(args), c.TEST_START)
    g = grid(data["feature_ids"])
    rb = {r["id"]: bets_for(r, data) for r in g}
    res = {"dev": fabricated_plumbing(rb, data, DEV_DAYS), "test": fabricated_plumbing(rb, data, TEST_DAYS)}
    write_json(PLUMB_FAB, res)
    print(
        json.dumps(
            {
                k: {kk: v[kk] for kk in ("mean_share_passing", "max_share_passing", "ok")}
                for k, v in res.items()
            }
        )
    )
    return 0 if res["dev"]["ok"] and res["test"]["ok"] else 4


def shuffled_plumbing(rule_bets, scores, days) -> dict[str, Any]:
    ids = sorted(scores)
    rng = np.random.default_rng(171)
    shares = []
    for _ in range(SHUFFLE_SEEDS):
        perm = rng.permutation(len(ids))
        fake = {ids[i]: scores[ids[j]] for i, j in enumerate(perm)}
        g = grade_all(rule_bets, fake, days)
        passed = 0
        for v in g.values():
            st = c.day_stats(c.daily_series(v, days, "pnl_flat"), draws=500)
            if st.get("active_days", 0) >= 2 and st["mean_day_ci95"][0] > 0:
                passed += 1
        shares.append(passed / max(1, len(g)))
    return {
        "seeds": SHUFFLE_SEEDS,
        "mean_share_passing": float(np.mean(shares)),
        "max_share_passing": float(np.max(shares)),
        "stop_if_above": PLUMB_MAX_SHARE,
    }


def cmd_dev(args) -> int:
    if not args.allow_2026_27_outcomes:
        print(f"REFUSED: the development read needs {OPT_IN}")
        return 2
    pin = verify_pin()
    if DEV_SELECTION.exists():
        print("REFUSED: dev_selection.json already exists (the selection is made once)")
        return 2
    rule = json.loads(RULE.read_text(encoding="utf-8"))
    data = load_inputs(_root(args), c.TEST_START)
    if rows_sha(universe_rows(data)) != rule["universe_rows_sha256"]:
        raise fw.ForwardGuardError("universe changed since the pin")
    log_read(
        DEV_LOG,
        {
            "kind": "development-day read (et_date <= " + c.DEV_END + ")",
            "rule_sha256": pin["rule_sha256"],
            "timestamp_utc": datetime.now(UTC).isoformat(),
        },
    )
    scores, audit = graded_scores(all_event_ids(data), data, c.DEV_END)
    g = grid(data["feature_ids"])
    rb = {r["id"]: bets_for(r, data) for r in g}
    graded = grade_all(rb, scores, DEV_DAYS)
    plumb = shuffled_plumbing(rb, scores, DEV_DAYS)
    sel: dict[str, Any] = {"P-best": select(graded, DEV_DAYS, MIN_ACTIVE_DEV_DAYS, MIN_DEV_BETS)}
    for m in ("spread", "total", "moneyline"):
        sel[f"P-{m}"] = select(graded, DEV_DAYS, MIN_ACTIVE_DEV_DAYS, MIN_DEV_BETS, market=m)
    best_cap, best_val = None, None
    if sel["P-best"]:
        for cap in RISK_CAPS:
            v = criterion(cap_per_day(graded[sel["P-best"]], cap), DEV_DAYS)[0]
            if best_val is None or v > best_val + 1e-12:
                best_cap, best_val = cap, v
    sel["P-risk-cap"] = best_cap
    table = {}
    for rid, v in graded.items():
        cr = criterion(v, DEV_DAYS)
        table[rid] = {
            "units_per_slate_day": cr[0],
            "active_days": cr[1],
            "bets": cr[2],
            "eligible": eligible(cr, MIN_ACTIVE_DEV_DAYS, MIN_DEV_BETS),
            "stats_flat": c.day_stats(c.daily_series(v, DEV_DAYS, "pnl_flat"), draws=1000),
        }
    acc = accuracy(data, scores, DEV_DAYS)
    write_json(
        DEV_RESULTS,
        {
            "label": "DEVELOPMENT DAYS ONLY (PROVISIONAL)",
            "rule_sha256": pin["rule_sha256"],
            "outcome_join_audit": audit,
            "plumbing": plumb,
            "grid_dev": table,
            "accuracy_dev": acc,
            "n_eligible": sum(1 for t in table.values() if t["eligible"]),
        },
    )
    write_json(
        DEV_SELECTION,
        {
            "rule_sha256": pin["rule_sha256"],
            "selection": sel,
            "generated_utc": datetime.now(UTC).isoformat(),
            "dev_criterion": {
                k: table[v]["units_per_slate_day"] for k, v in sel.items() if isinstance(v, str)
            },
        },
    )
    print(json.dumps({"selection": sel, "plumbing": plumb}, indent=1))
    if plumb["mean_share_passing"] > PLUMB_MAX_SHARE:
        print("STOP: plumbing check failed")
        return 4
    return 0


def walk_forward(
    graded_all: Mapping[str, Sequence[Mapping[str, Any]]], days: Sequence[str]
) -> dict[str, Any]:
    picks, bets = [], []
    for i, d in enumerate(days):
        prior = days[:i]
        if len(prior) < WF_MIN_PRIOR_DAYS:
            picks.append({"date": d, "rule": None, "why": "warm-up"})
            continue
        rid = select(graded_all, prior, WF_MIN_ACTIVE, WF_MIN_BETS)
        picks.append({"date": d, "rule": rid})
        if rid:
            bets += [b | {"rule": "walk-forward"} for b in graded_all[rid] if b["et_date"] == d]
    return {"picks": picks, "bets": bets}


def cmd_read(args) -> int:
    if not args.allow_2026_27_outcomes:
        print(f"REFUSED: the test-day read needs {OPT_IN}")
        return 2
    pin = verify_pin()
    try:
        amend = lc.verify_pin(AMENDMENT, AMENDMENT_SHA)
    except lc.PinError as exc:
        raise fw.ForwardGuardError(f"amendment-1 pin refused: {exc}") from None
    assert_committed(DEV_SELECTION)
    assert_committed(PLUMB_FAB)
    fab = json.loads(PLUMB_FAB.read_text(encoding="utf-8"))
    if not (fab["dev"]["ok"] and fab["test"]["ok"]):
        raise fw.ForwardGuardError("fabricated-null plumbing check failed: no read")
    assert_one_read(READ_LOG)
    rule = json.loads(RULE.read_text(encoding="utf-8"))
    sel = json.loads(DEV_SELECTION.read_text(encoding="utf-8"))
    if sel["rule_sha256"] != pin["rule_sha256"]:
        raise fw.ForwardGuardError("dev_selection.json was made under another rule")
    t0 = time.time()
    log_read(
        READ_LOG,
        {
            "kind": "ONE test-day read",
            "rule_sha256": pin["rule_sha256"],
            "rule_commit": pin["rule_commit"],
            "amendment1_sha256": amend["rule_sha256"],
            "selection": sel["selection"],
            "timestamp_utc": datetime.now(UTC).isoformat(),
        },
    )
    pre = load_inputs(_root(args), c.TEST_START)
    data = load_inputs(_root(args), None)
    if rows_sha(universe_rows(pre)) != rule["universe_rows_sha256"]:
        raise fw.ForwardGuardError("universe changed since the pin")
    # PIT check: development-day feature predictions must not move when test-day scores enter the state
    dev_ids = {o["event_id"] for m in ("spread", "total") for o in data["u"][m] if o["et_date"] <= c.DEV_END}
    a = pre["preds"].set_index("event_id").loc[sorted(dev_ids & set(pre["preds"]["event_id"]))]
    b = data["preds"].set_index("event_id").loc[a.index]
    pit_dev = float(np.nanmax(np.abs(a.to_numpy(float) - b.to_numpy(float)))) if len(a) else 0.0
    if pit_dev > 1e-9:
        raise fw.ForwardGuardError(f"development-day features moved with test-day scores: {pit_dev}")
    days = DEV_DAYS + TEST_DAYS
    scores, audit = graded_scores(all_event_ids(data), data, c.STUDY_END)
    g = grid(data["feature_ids"])
    rb = {r["id"]: bets_for(r, data) for r in g}
    graded = grade_all(rb, scores, days)
    named = pinned_from_selection(sel["selection"], graded)
    named |= {k: c.grade_bets(v, scores) for k, v in served_rules(data).items()}
    named |= {k: c.grade_bets(v, scores) for k, v in anchor_rules(data).items()}
    wf = walk_forward(graded, days)
    named["walk-forward"] = wf["bets"]
    results: dict[str, Any] = {}
    for name, v in named.items():
        led = name.startswith("S-")
        results[name] = {
            "rule": (v[0]["rule"] if v else name),
            "dev": evaluate(restrict(v, DEV_DAYS), DEV_DAYS, ledger_units=led),
            "test": evaluate(restrict(v, TEST_DAYS), TEST_DAYS, ledger_units=led),
            "all": evaluate(v, days, ledger_units=led),
        }
    grid_test = {}
    for rid, v in graded.items():
        t = restrict(v, TEST_DAYS)
        st = c.day_stats(c.daily_series(t, TEST_DAYS, "pnl_flat"), draws=1000)
        grid_test[rid] = {
            "test_flat": st,
            "dev_units_per_day": criterion(v, DEV_DAYS)[0],
            "test_units_per_day": criterion(v, TEST_DAYS)[0],
        }
    acc = {
        "dev": accuracy(data, scores, DEV_DAYS),
        "test": accuracy(data, scores, TEST_DAYS),
        "all": accuracy(data, scores, days),
    }
    acc["holm_test"] = holm_table(acc["test"])
    acc["holm_all"] = holm_table(acc["all"])
    payload = {
        "label": "ONE logged test-day read (PROVISIONAL: earlier phases read these games)",
        "rule_sha256": pin["rule_sha256"],
        "rule_commit": pin["rule_commit"],
        "selection": sel["selection"],
        "outcome_join_audit": audit,
        "pit_dev_feature_max_dev": pit_dev,
        "named": results,
        "grid_test": grid_test,
        "walk_forward_picks": wf["picks"],
        "accuracy": acc,
        "feature_fits": data["fitlog"],
        "seconds": round(time.time() - t0, 1),
    }
    write_json(RESULTS, payload)
    with BET_ROWS.open("w", encoding="utf-8") as h:
        for name, v in named.items():
            for b in v:
                h.write(json.dumps(_jsonable(b | {"named_rule": name}), sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                k: {
                    "test_flat_units": r["test"]["flat"].get("units"),
                    "test_es_units": r["test"]["edge_scaled"].get("units"),
                }
                for k, r in results.items()
            },
            indent=1,
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("universe", "pin", "dev", "read", "plumb"):
        p = sub.add_parser(name)
        p.add_argument("--runtime-root")
        if name in ("dev", "read"):
            p.add_argument("--allow-2026-27-outcomes", dest="allow_2026_27_outcomes", action="store_true")
    sub.add_parser("verify-pin")
    sub.add_parser("render")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "verify-pin":
            print(verify_pin())
            return 0
        if args.cmd == "render":
            import render

            return render.main()
        return {
            "universe": cmd_universe,
            "pin": cmd_pin,
            "dev": cmd_dev,
            "read": cmd_read,
            "plumb": cmd_plumb,
        }[args.cmd](args)
    except (fw.ForwardGuardError, lc.CurrentSeasonOutcomeError, lc.PinError) as exc:
        print(f"REFUSED: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
