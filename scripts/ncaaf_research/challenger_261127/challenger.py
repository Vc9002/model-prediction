"""quick-261127-fwd-ncaaf-forward-read, addendum-4: the research challenger "v7.2-candidate" vs the served model.

RESEARCH ONLY. Not a promotion, not served, not wired into any job; no src/ or config edit; nothing written to a
ledger, state file or the runtime root. The name is ``ncaaf-research-v71-v6-v7-candidate-261127`` ("v7.2-candidate"
in prose); it is NOT ``cfb-structural-v7.2`` (that src model is v7.1 plus a total shrink).

Candidate = frozen v7.1 (cfb_v71_spec.json, stage 2 fit <= 2022-11-11) for the margin and P(home win); the phase-1
V7 head (pace x points per drive, ridge alpha 1, fit on the phase-1 train window) added to v7.1's total, and the
same adjustment shifts v7.1's P(over) (phase-1 D8 normal shift); the phase-1 V6 beta calibrator (train window)
applied to v7.1's P(home cover).

``build``      OUTCOME-FREE: candidate spec + sha, and the W3 rows: every 2026 game with kickoff after
               2026-11-21T01:00Z and before 2026-11-27T12:00Z, priced by the production v7.1 serving path
               (price_v7_slate, read-only, fit at each game's research decision time) from the runtime crawl;
               the served champion's as-served projection and moneyline probability from the ledger; the last
               ESPN pre-kickoff capture line. Writes outputs/ncaaf/challenger_261127/*.
``coverage``   OUTCOME-FREE n and MDE per window and metric.
``rule``       addendum-4 rule JSON + sha256 (before any new read).
``verify-pin`` recompute it.
``run``        --window W1|W2|W3 [--opt-in token for W2/W3]: one logged read per window.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forward_261127"))

import accuracy as acc

pnl = acc.pnl
fw = pnl.fw
fc = fw.fc
nc = fc.nc
REPO = fw.REPO
OUT = REPO / "outputs" / "ncaaf" / "challenger_261127"
SPEC = OUT / "candidate_spec.json"
W3_ROWS = OUT / "w3_rows.jsonl"
W3_MANIFEST = OUT / "w3_manifest.json"
COVERAGE = OUT / "coverage.json"
READ_LOG = OUT / "read_log.jsonl"
RULE_PATH = HERE / "rule_challenger_261127.json"
RULE_SHA_PATH = HERE / "rule_challenger_261127.sha256"
CANDIDATE_ID = "ncaaf-research-v71-v6-v7-candidate-261127"
W3_FROM, W3_TO = "2026-11-21T01:00:00Z", "2026-11-27T12:00:00Z"
V52_PROMOTED = "2026-11-23T00:00:00Z"  # served champion: cfb-structural-v5 before, cfb-structural-v5.2 after
ALPHA, POWER_Z, MIN_N = 0.05, 0.8416212335729143, 100
W3_FAMILY = ("margin_abs", "total_abs", "ml_brier")
SMALLEST = {
    "margin_abs": 0.25,
    "total_abs": 0.25,
    "ml_brier": 0.0043,
    "cover_brier": 0.0043,
    "over_brier": 0.0043,
}
SCHEDULE_FIELDS = ("event_id", "home_id", "away_id", "kickoff_utc", "neutral_site", "season", "game_class")


# ================================================================================================ candidate
def candidate_spec() -> dict[str, Any]:
    heads = json.loads(pnl.HEADS.read_text(encoding="utf-8"))["heads"]
    rule = json.loads(fw.RULE_PATH.read_text(encoding="utf-8"))
    cal = rule["frozen_fits"]["v6_beta_calibrator"]
    v71 = fw._b().V71_SPEC
    return {
        "id": CANDIDATE_ID,
        "prose_name": "v7.2-candidate (research; NOT cfb-structural-v7.2)",
        "status": "research only: not served, not promoted, not wired",
        "v71": {
            "spec": v71.relative_to(REPO).as_posix(),
            "sha256": nc.file_sha256(v71),
            "artifact": "config/models/cfb-structural-v7.1.json",
            "artifact_sha256": nc.file_sha256(REPO / "config" / "models" / "cfb-structural-v7.1.json"),
        },
        "margin": "v7.1 mu (unchanged)",
        "moneyline": "v7.1 P(home win) (unchanged)",
        "total": {
            "rule": "v7.1 total + V7 head adjustment",
            "head": heads["a_total:V7"]["head"],
            "source": "outputs/ncaaf/forward_261127/frozen_heads.json a_total:V7 (phase-1 train window, "
            "ridge alpha 1.0, reproduces validation_screen exactly)",
        },
        "over": "Phi(Phi^-1(v7.1 P(over | line)) + V7 adjustment / v7.1 total SD)",
        "cover": {
            "rule": "beta calibration of v7.1 P(home cover | line)",
            "coefs": [cal["coef_log_p"], cal["coef_neg_log_1mp"], cal["intercept"]],
            "fit_hash": cal["fit_hash"],
        },
        "frozen": "every fit <= 2025 (v7.1 stage 2 <= 2022-11-11; V6 and V7 on the phase-1 train window); no 2026 fit",
    }


def candidate_preds(rows: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]) -> dict[str, Any]:
    """Candidate predictions on walk-like rows (home_e / away_e / games / is_fcs / neutral): mu, total, P(home
    win), and the per-row pmfs and total adjustment for any line."""
    fit = fc.arm_a()
    pr = fc.arm_probs(list(rows), fit)
    head = spec["total"]["head"]
    adj = (
        pnl.head_predict(head, pnl.feature_matrix("V7", rows, pr["mu"], head["cols"]))
        if rows
        else np.zeros(0)
    )
    return {
        "pr": pr,
        "mu": pr["mu"],
        "tot": pr["tot"] + adj,
        "adj": adj,
        "p_home": pr["p_home"],
        "cal": tuple(spec["cover"]["coefs"]),
    }


def cand_cover(c: Mapping[str, Any], i: int, home_margin_line: float) -> float:
    p = fc.cover_prob(c["pr"]["pmf"][i], home_margin_line)
    return float(fc.apply_beta(c["cal"], np.array([p]))[0]) if math.isfinite(p) else math.nan


def cand_over(c: Mapping[str, Any], i: int, line: float) -> float:
    p = fc.over_prob(c["pr"]["tpmf"][i], line)
    return pnl.shift(p, float(c["adj"][i]), float(c["pr"]["tsd"][i])) if math.isfinite(p) else math.nan


def cand_contract_prob(c: Mapping[str, Any], i: int, market: str, sel: str, line: float | None) -> float:
    if market == "moneyline":
        ph = float(c["p_home"][i])
        return ph if sel == "home" else 1 - ph
    if market == "spread":
        ph = cand_cover(c, i, -line if sel == "home" else line)
        return ph if sel == "home" else 1 - ph
    po = cand_over(c, i, line)
    return po if sel == "over" else 1 - po


# ================================================================================================ W3 build
def schedule_window(root: Path) -> list[dict[str, Any]]:
    out = {}
    for r in fc._jsonl(root / "research" / "ncaaf_v7" / "schedule.jsonl"):
        k = str(r.get("kickoff_utc") or "")
        kk = nc.parse_kickoff(k)
        if kk is None or not (fc._kick(W3_FROM) < kk < fc._kick(W3_TO)):
            continue
        out[str(r["event_id"])] = {f: r.get(f) for f in SCHEDULE_FIELDS}  # scores / status never kept
    return sorted(out.values(), key=lambda g: (g["kickoff_utc"], g["event_id"]))


def served_rows(ledgers_db: Path, events: set[str]) -> dict[str, dict[str, Any]]:
    """Served champion per event (v5 before 2026-11-23, v5.2 after): earliest row's projections, the moneyline
    P(home win), and every as-served (market, selection, line) probability. No outcome field is selected."""
    import sqlite3

    conn = sqlite3.connect(f"{Path(ledgers_db).resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    try:
        rows = conn.execute(
            "SELECT model_id, event_id, event_start_utc, market_type, selection, line, model_probability, "
            "created_at_utc, pick_id, ledger_tier, json_extract(feature_payload_json, '$.features.projected_margin_home'), "
            "json_extract(feature_payload_json, '$.features.projected_total') FROM ledger_records WHERE sport = 'ncaaf' "
            "AND model_id IN ('cfb-structural-v5', 'cfb-structural-v5.2')"
        ).fetchall()
    finally:
        conn.close()
    out: dict[str, dict[str, Any]] = {}
    for m, e, start, mt, sel, line, p, ts, pid, tier, pm, pt in sorted(rows, key=lambda x: (x[7], x[8])):
        e = str(e)
        if e not in events:
            continue
        champ = "cfb-structural-v5" if str(start) < V52_PROMOTED[:16] else "cfb-structural-v5.2"
        if m != champ:
            continue
        rec = out.setdefault(e, {"model": m, "probs": {}, "tiers": set()})
        rec["tiers"].add(tier)
        if pm is not None and "mu" not in rec:
            rec["mu"], rec["tot"] = float(pm), float(pt)
        if p is None:
            continue
        key = (str(mt).lower(), str(sel).lower(), None if line is None or mt == "moneyline" else float(line))
        rec["probs"].setdefault(key, float(p))
        if str(mt).lower() == "moneyline" and "p_home" not in rec and str(sel).lower() in ("home", "away"):
            rec["p_home"] = float(p) if str(sel).lower() == "home" else 1 - float(p)
    for rec in out.values():
        rec["tiers"] = sorted(rec["tiers"])
        rec["probs"] = [[k[0], k[1], k[2], v] for k, v in rec["probs"].items()]
    return out


def capture_lines(root: Path, kick: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """Last ESPN core-odds pre-kickoff capture per event (current line, first provider)."""
    best: dict[str, dict[str, Any]] = {}
    for r in fc._jsonl(root / "ncaaf_pregame_capture" / "espn_pregame_snapshots.jsonl"):
        e = str(r.get("event_id"))
        if e not in kick:
            continue
        obs = str(r.get("observed_at_utc") or "")
        if nc.parse_kickoff(obs) is None or nc.parse_kickoff(obs) >= fc._kick(kick[e]):
            continue
        prov = ((r.get("core_odds") or {}).get("providers") or [None])[0]
        if not prov or prov.get("is_live"):
            continue
        if e not in best or obs > best[e]["observed_at_utc"]:
            best[e] = {
                "observed_at_utc": obs,
                "hsl": prov.get("home_spread_current"),
                "total": prov.get("total_current"),
                "provider": prov.get("provider_name"),
            }
    return best


def cmd_build(_: argparse.Namespace) -> int:
    from model_prediction.models import cfb_structural_v7 as m7

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    spec = candidate_spec()
    nc.write_json(SPEC, spec)
    rp = fc.runtime_paths()
    root = Path(rp.runtime_root)
    games = schedule_window(root)
    slate = [
        {
            "event_id": g["event_id"],
            "home_team_id": g["home_id"],
            "away_team_id": g["away_id"],
            "is_neutral_site": bool(g["neutral_site"]),
            "event_start_utc": g["kickoff_utc"],
        }
        for g in games
    ]
    run = datetime.now(UTC)
    res, summary = m7.price_v7_slate(root, run, slate, model=m7.cfb_structural_v71_model())
    kick = {g["event_id"]: g["kickoff_utc"] for g in games}
    served = served_rows(rp.ledgers_db, set(kick))
    lines = capture_lines(root, kick)
    rows, repro = [], []
    for g, r in zip(games, res, strict=True):
        rec: dict[str, Any] = {
            "event_id": g["event_id"],
            "start_utc": g["kickoff_utc"],
            "status": r["status"],
            "reason": r.get("reason"),
            "game_class": g.get("game_class"),
        }
        if r["status"] == "ok":
            inp = r["inputs"]
            rec.update(
                home_e=inp["home_expected"],
                away_e=inp["away_expected"],
                home_games=inp["home_games"],
                away_games=inp["away_games"],
                is_fcs=bool(r["is_fbs_vs_fcs"]),
                neutral=bool(inp["neutral_site"]),
                serving_mu=r["mu_margin"],
                serving_total=r["mu_total"],
                fit_decision_utc=r["fit_decision_utc"],
                week=0,
                season=2026,
            )
        rec["served"] = served.get(g["event_id"])
        rec["line"] = lines.get(g["event_id"])
        rows.append(rec)
    ok = [x for x in rows if x["status"] == "ok"]
    c = candidate_preds(ok, spec)
    for i, x in enumerate(ok):  # the research projection from the captured inputs reproduces the serving path
        repro.append(abs(float(c["mu"][i]) - x["serving_mu"]))
        x["cand_mu"], x["cand_tot"], x["cand_p_home"] = (
            float(c["mu"][i]),
            float(c["tot"][i]),
            float(c["p_home"][i]),
        )
    max_dev = max(repro) if repro else None
    if max_dev is not None and max_dev > 1e-4:
        print(f"STOP: research projection differs from the serving path by {max_dev}", file=sys.stderr)
        return 2
    nc.write_jsonl(W3_ROWS, rows)
    man = {
        "id": "ncaaf-challenger-w3-rows-261127",
        "as_of_utc": fw.now_iso(),
        "outcome_free": True,
        "run_decision_utc": run.isoformat(),
        "window": [W3_FROM, W3_TO],
        "games": len(rows),
        "priced": len(ok),
        "no_call": dict(Counter(x["reason"] for x in rows if x["status"] != "ok")),
        "served_events": sum(1 for x in rows if x["served"]),
        "served_with_projection": sum(1 for x in rows if x["served"] and "mu" in x["served"]),
        "with_capture_line": sum(1 for x in rows if x["line"]),
        "repro_max_abs_mu_dev": max_dev,
        "slate_summary": {k: v for k, v in summary.items() if k != "data"},
        "rows_sha256": nc.file_sha256(W3_ROWS),
        "spec_sha256": nc.file_sha256(SPEC),
        "seconds": round(time.time() - t0, 1),
        "pit": "price_v7_slate fits each game's ratings at its research decision time (min(kickoff, 08:00 ET)) "
        "and admits only games with kickoff + 5 h <= that time; the run clock is the build time",
    }
    nc.write_json(W3_MANIFEST, man)
    print(json.dumps({k: v for k, v in man.items() if k != "slate_summary"}, indent=1))
    return 0


# ================================================================================================ windows
def w1_frame() -> dict[str, Any]:
    """W1: phase-1 holdout (prior seasons, read before): candidate and v5.2 (v5 engine replay) predictions."""
    ev = pnl._ev()
    fr = ev.load_frame()
    spec = candidate_spec()
    base = fr.base
    ho = fr.window == "holdout"
    head = spec["total"]["head"]
    adj = pnl.head_predict(head, fr.x[head["cols"]].to_numpy(float))
    pc = base["v71_p_home_cover"].to_numpy(float)
    po = base["v71_p_over"].to_numpy(float)
    parquet = __import__("pandas").read_parquet(fw._b().PARQUET).set_index("event_id")
    v5 = parquet.reindex(fr.event_id)
    tsd = base["v71_total_sd"].to_numpy(float)
    cand = {
        "mu": base["v71_mu"].to_numpy(float),
        "tot": base["v71_tot"].to_numpy(float) + adj,
        "p_home": base["v71_p_home_win"].to_numpy(float),
        "p_cover": np.where(
            np.isfinite(pc), fc.apply_beta(spec["cover"]["coefs"], np.nan_to_num(pc, nan=0.5)), np.nan
        ),
        "p_over": np.array(
            [pnl.shift(p, a, s) if np.isfinite(p) else np.nan for p, a, s in zip(po, adj, tsd, strict=True)]
        ),
    }
    served = {
        "mu": v5["v5_mu"].to_numpy(float),
        "tot": v5["v5_tot"].to_numpy(float),
        "p_home": v5["v5_p_home_win"].to_numpy(float),
        "p_cover": v5["v5_p_home_cover_cond"].to_numpy(float),
        "p_over": v5["v52_p_over"].to_numpy(float),
    }
    weeks = np.array([f"{s}-{w:02d}" for s, w in zip(fr.season, fr.week, strict=True)])
    return {
        "ids": fr.event_id,
        "mask": ho,
        "cand": cand,
        "served": served,
        "weeks": weeks,
        "dates": fr.date,
        "hsl": -base["close_home_margin"].to_numpy(float),
        "tcl": base["close_total"].to_numpy(float),
    }


def w2_frame(prep: fw.Prep) -> dict[str, Any]:
    spec = candidate_spec()
    rows = prep.called
    c = candidate_preds(rows, spec)
    n = len(rows)
    hsl = np.array([(prep.closes.get(r["event_id"]) or {}).get("hsl") for r in rows], dtype=float)
    tcl = np.array([(prep.closes.get(r["event_id"]) or {}).get("total") for r in rows], dtype=float)
    cand = {
        "mu": c["mu"],
        "tot": c["tot"],
        "p_home": c["p_home"],
        "p_cover": np.array([cand_cover(c, i, -hsl[i]) if np.isfinite(hsl[i]) else np.nan for i in range(n)]),
        "p_over": np.array([cand_over(c, i, tcl[i]) if np.isfinite(tcl[i]) else np.nan for i in range(n)]),
    }
    served = acc.v52_block(rows, acc.v5_close_cache(prep))
    return {
        "ids": np.array([r["event_id"] for r in rows]),
        "mask": np.ones(n, bool),
        "cand": cand,
        "served": served,
        "weeks": np.array([prep.week(r) for r in rows]),
        "dates": np.array([nc.eastern_date(r["start_utc"]) for r in rows]),
        "hsl": hsl,
        "tcl": tcl,
        "c": c,
        "rows": rows,
    }


def w3_frame() -> dict[str, Any]:
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    rows = [r for r in fc._jsonl(W3_ROWS) if r["status"] == "ok" and r.get("served") and "mu" in r["served"]]
    c = candidate_preds(rows, spec)
    n = len(rows)
    hsl = np.array([(r.get("line") or {}).get("hsl") for r in rows], dtype=float)
    tcl = np.array([(r.get("line") or {}).get("total") for r in rows], dtype=float)
    cand = {
        "mu": c["mu"],
        "tot": c["tot"],
        "p_home": c["p_home"],
        "p_cover": np.array([cand_cover(c, i, -hsl[i]) if np.isfinite(hsl[i]) else np.nan for i in range(n)]),
        "p_over": np.array([cand_over(c, i, tcl[i]) if np.isfinite(tcl[i]) else np.nan for i in range(n)]),
    }
    served = {
        "mu": np.array([r["served"]["mu"] for r in rows]),
        "tot": np.array([r["served"]["tot"] for r in rows]),
        "p_home": np.array([r["served"].get("p_home", np.nan) for r in rows], dtype=float),
    }
    dates = np.array([nc.eastern_date(r["start_utc"]) for r in rows])
    weeks = np.array([pnl.iso_week(d) for d in dates])
    return {
        "ids": np.array([r["event_id"] for r in rows]),
        "mask": np.ones(n, bool),
        "cand": cand,
        "served": served,
        "weeks": weeks,
        "dates": dates,
        "hsl": hsl,
        "tcl": tcl,
        "c": c,
        "rows": rows,
    }


# ================================================================================================ scoring
def compare(
    f: Mapping[str, Any],
    outcomes: Mapping[str, Mapping[str, float]],
    *,
    confirm: Sequence[str],
    mdes: Mapping[str, float],
) -> dict[str, Any]:
    m = f["mask"] & np.array([e in outcomes for e in f["ids"]])
    ids = f["ids"][m]
    ym = np.array([outcomes[e]["margin"] for e in ids], dtype=float)
    yt = np.array([outcomes[e]["total"] for e in ids], dtype=float)
    sub = lambda d: {k: np.asarray(v)[m] for k, v in d.items()}
    lc = acc.losses(sub(f["cand"]), ym, yt, f["hsl"][m], f["tcl"][m])
    ls = acc.losses(sub(f["served"]), ym, yt, f["hsl"][m], f["tcl"][m])
    tab = acc.metric_table({"served": ls, "candidate": lc})
    weeks, dates = f["weeks"][m], f["dates"][m]
    rows = {}
    for k in (
        "margin_abs",
        "margin_sq",
        "total_abs",
        "total_sq",
        "ml_brier",
        "ml_logloss",
        "ml_wrong",
        "cover_brier",
        "over_brier",
    ):
        if k not in lc or k not in ls:
            continue
        s = acc.paired_stats(ls[k] - lc[k], weeks, dates, ids)
        if s.get("n", 0) < 2:
            rows[k] = {"n": s.get("n", 0)}
            continue
        rows[k] = {x: s.get(x) for x in ("n", "estimate", "ci95", "ci95_date", "p", "n_clusters")}
    fam = [k for k in confirm if k in rows and rows[k].get("p") is not None]
    adj = fc.holm([rows[k]["p"] for k in fam]) if fam else []
    for k, a in zip(fam, adj, strict=True):
        rows[k]["holm_p"] = a
    for k, r in rows.items():
        if r.get("estimate") is None:
            r["verdict"] = "INSUFFICIENT-N"
            continue
        p = r.get("holm_p", r.get("p"))
        mde = mdes.get(k, math.inf)
        r["mde"] = mde
        r["verdict"] = acc.label(
            r["estimate"],
            p,
            r["n"],
            mde,
            SMALLEST.get(
                k.replace("_sq", "_abs").replace("_logloss", "_brier").replace("_wrong", "_brier"), 0.0043
            ),
        )
    # shuffled-outcome plumbing: derange the candidate's margin and total within week
    trials = []
    for key, loss in (("mu", "margin_abs"), ("tot", "total_abs")):
        for seed in (101, 102, 103, 104, 105):
            perm = fw.within_week_derangement(weeks, np.ones(len(ids), bool), np.random.default_rng(seed))
            pc = {key: np.asarray(f["cand"][key])[m][perm]}
            l2 = acc.losses(pc, ym, yt, f["hsl"][m], f["tcl"][m])
            d = ls[loss] - l2[loss]
            ok = np.isfinite(d)
            if ok.sum() < 2:
                continue
            s = fc.summarise(d[ok], weeks[ok], two_sided=False, alpha=0.025)
            trials.append(
                {
                    "metric": loss,
                    "seed": seed,
                    "estimate": s["estimate"],
                    "pass": s["lower_bound_at_alpha"] > 0,
                }
            )
    share = sum(t["pass"] for t in trials) / max(len(trials), 1)
    return {
        "n_games": int(m.sum()),
        "metrics": tab,
        "paired": rows,
        "shuffle": {
            "trials": trials,
            "pass_share": share,
            "status": "LEAK_SUSPECT" if share > 0.10 else "OK",
        },
    }


def pnl_block(
    f: Mapping[str, Any],
    prep: fw.Prep,
    outcomes: Mapping[str, Mapping[str, float]],
    served_probs: Mapping[str, Mapping[tuple, float]],
) -> dict[str, Any]:
    """Same bet rule (prob - ask - fee >= 0) for candidate and served on first-sighting verified-quote keys of the
    window's events, plus the served model's own as-served bets."""
    pos = {e: i for i, e in enumerate(f["ids"])}
    keys = [
        k
        for k in pnl.key_rows(prep, per_model=False)
        if str(k["event_id"]) in pos and str(k["event_id"]) in outcomes
    ]
    bets: dict[str, list] = defaultdict(list)
    for k in keys:
        e = str(k["event_id"])
        g = pnl.graded(k, outcomes)
        if g is None:
            continue
        ask = float(k["ask"])
        hurdle = ask + float(fc.taker_fee(ask))
        pcand = cand_contract_prob(f["c"], pos[e], k["market"], k["sel"], k["cline"])
        if math.isfinite(pcand) and pcand >= hurdle:
            bets[f"candidate {k['market']}"].append(g)
        sp = served_probs.get(e, {})
        ps = sp.get((k["market"], k["sel"], k["cline"] if k["market"] != "moneyline" else None))
        if ps is None and k["market"] != "moneyline":  # the opposite contract at the same line
            other = {"home": "away", "away": "home", "over": "under", "under": "over"}[k["sel"]]
            line2 = -k["cline"] if k["market"] == "spread" else k["cline"]
            q = sp.get((k["market"], other, line2))
            ps = None if q is None else 1 - q
        if ps is None and k["market"] == "moneyline":
            other = {"home": "away", "away": "home"}[k["sel"]]
            q = sp.get(("moneyline", other, None))
            ps = None if q is None else 1 - q
        if ps is not None and ps >= hurdle:
            bets[f"served (same rule) {k['market']}"].append(g)
    own = defaultdict(list)
    for k in pnl.key_rows(prep, per_model=True):
        e = str(k["event_id"])
        if e in pos and e in outcomes and k["model_id"] in ("cfb-structural-v5", "cfb-structural-v5.2"):
            g = pnl.graded(k, outcomes)
            if g is not None:
                own[f"served as served {k['ledger_tier']} {k['model_id']} {k['market']}"].append(g)
    out = {name: pnl.summary(v) for name, v in sorted(bets.items())}
    out.update({name: pnl.summary(v) for name, v in sorted(own.items())})
    return {"keys": len(keys), "rules": out}


def served_probs_w2(prep: fw.Prep) -> dict[str, dict[tuple, float]]:
    """W2 'served (same rule)': the v5 engine replay is not priced at Polymarket lines, so the served champion's
    own ledger probabilities at the key's line are used where the champion priced that contract."""
    import sqlite3

    conn = sqlite3.connect(f"{Path(fc.runtime_paths().ledgers_db).resolve().as_uri()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT event_id, market_type, selection, line, model_probability, created_at_utc FROM ledger_records "
            "WHERE sport = 'ncaaf' AND ledger_tier = 'main' AND model_probability IS NOT NULL ORDER BY created_at_utc"
        ).fetchall()
    finally:
        conn.close()
    out: dict[str, dict[tuple, float]] = defaultdict(dict)
    for e, mt, sel, line, p, _ in rows:
        mt = str(mt).lower()
        out[str(e)].setdefault(
            (mt, str(sel).lower(), None if mt == "moneyline" or line is None else float(line)), float(p)
        )
    return dict(out)


# ================================================================================================ coverage
def mdes_from_w1() -> dict[str, dict[str, float]]:
    """Per-game SD and week design effect of each served-minus-candidate paired loss on W1 (prior seasons)."""
    f = w1_frame()
    ids = f["ids"][f["mask"]]
    outcomes, _ = nc.join_outcomes(list(ids))
    m = f["mask"]
    ym = np.array([outcomes[e]["margin"] for e in ids], dtype=float)
    yt = np.array([outcomes[e]["total"] for e in ids], dtype=float)
    sub = lambda d: {k: np.asarray(v)[m] for k, v in d.items()}
    lc = acc.losses(sub(f["cand"]), ym, yt, f["hsl"][m], f["tcl"][m])
    ls = acc.losses(sub(f["served"]), ym, yt, f["hsl"][m], f["tcl"][m])
    out = {}
    for k in ("margin_abs", "total_abs", "ml_brier", "cover_brier", "over_brier"):
        d = ls[k] - lc[k]
        ok = np.isfinite(d)
        sd = float(np.std(d[ok], ddof=1))
        se = sd / math.sqrt(ok.sum())
        out[k] = {"sd": sd, "deff_week": float(np.std(fc.boot_dist(d[ok], f["weeks"][m][ok]))) / se}
    return out


def mde(n: int, p: Mapping[str, float], k: int) -> float:
    return (
        math.inf
        if n <= 0
        else (fc.z(1 - ALPHA / (2 * k)) + POWER_Z) * p["sd"] * p["deff_week"] / math.sqrt(n)
    )


def cmd_coverage(_: argparse.Namespace) -> int:
    proxy = mdes_from_w1()
    rows = [r for r in fc._jsonl(W3_ROWS)]
    ok = [r for r in rows if r["status"] == "ok" and r.get("served") and "mu" in r["served"]]
    n3 = {
        "margin_abs": len(ok),
        "total_abs": len(ok),
        "ml_brier": sum(1 for r in ok if r["served"].get("p_home") is not None),
        "cover_brier": sum(1 for r in ok if (r.get("line") or {}).get("hsl") is not None),
        "over_brier": sum(1 for r in ok if (r.get("line") or {}).get("total") is not None),
    }
    w3 = {
        k: {
            "n_games_max": n,
            "mde": mde(n, proxy[k], len(W3_FAMILY)),
            "smallest": SMALLEST[k],
            "confirmatory": k in W3_FAMILY,
            "label_if_not_significant": "INSUFFICIENT-N"
            if (n < MIN_N or mde(n, proxy[k], len(W3_FAMILY)) > SMALLEST[k])
            else "NO-DIFFERENCE",
        }
        for k, n in n3.items()
    }
    man = json.loads(W3_MANIFEST.read_text(encoding="utf-8"))
    out = {
        "id": "ncaaf-challenger-coverage-261127",
        "as_of_utc": fw.now_iso(),
        "outcome_free_for_W3": True,
        "proxy_from_W1_prior_seasons": proxy,
        "W3": w3,
        "W3_manifest": {
            k: man[k]
            for k in (
                "games",
                "priced",
                "no_call",
                "served_events",
                "served_with_projection",
                "with_capture_line",
            )
        },
        "W3_games_by_date": dict(Counter(nc.eastern_date(r["start_utc"]) for r in ok)),
        "note": "W3 settles only when local finals exist; the scored n is at most n_games_max",
    }
    nc.write_json(COVERAGE, out)
    print(json.dumps(out, indent=1))
    return 0


# ================================================================================================ addendum-4
def build_rule() -> dict[str, Any]:
    return {
        "id": "ncaaf-forward-addendum-4-challenger",
        "operator": "2026-11-27: 'build and test, and then compare with current model PnL and accuracy'",
        "extends": {
            "addendum_3_sha256": acc.rule_sha()[1],
            "addendum_2_sha256": pnl.rule_sha()[1],
            "addendum_sha256": fw.rule_sha()[1],
        },
        "candidate": {
            "file": SPEC.relative_to(REPO).as_posix(),
            "sha256": nc.file_sha256(SPEC),
            "id": CANDIDATE_ID,
        },
        "research_only": "not served, not promoted, not wired; no src/ or config edit; no ledger / state write",
        "served_comparator": "W1 / W2: v5.2 as the v5 engine replay (mean, P(home win), cover at the close, v5.2's "
        "over shrink). W3: the served champion as served (cfb-structural-v5 before 2026-11-23, v5.2 after): earliest "
        "ledger row's projected margin / total and its moneyline P(home win)",
        "windows": {
            "W1": "phase-1 holdout 2024-09-08..2026-01-20 (prior seasons, read before): PROVISIONAL; no Polymarket "
            "quotes exist, so no PnL",
            "W2": "2026 games to kickoff 2026-11-21T01:00Z (read three times before): PROVISIONAL, head-to-head only",
            "W3": f"FRESH: 2026 games with kickoff in ({W3_FROM}, {W3_TO}) that are final in the local finals file and "
            "priced by both the candidate (production v7.1 serving path, read-only, from the runtime crawl, fit at "
            "each game's research decision time) and the served champion; the ONLY confirmatory window. Lines for "
            "cover / over: the last ESPN core-odds pre-kickoff capture (not a post-final close)",
        },
        "w3_rows": {
            "file": W3_ROWS.relative_to(REPO).as_posix(),
            "sha256": nc.file_sha256(W3_ROWS),
            "manifest_sha256": nc.file_sha256(W3_MANIFEST),
        },
        "coverage": {"file": COVERAGE.relative_to(REPO).as_posix(), "sha256": nc.file_sha256(COVERAGE)},
        "metrics": "margin MAE / RMSE, total MAE / RMSE, ML winner accuracy / Brier / log-loss, cover / over Brier; "
        "paired per game served loss minus candidate loss (positive = candidate more accurate); bootstrap 4000 seed "
        "17 clustered by week (primary) and Eastern date",
        "W3_family": {
            "members": list(W3_FAMILY),
            "holm": True,
            "verdict": "IMPROVES-ACCURACY / WORSE if n >= 100 "
            "and Holm p < 0.05; else INSUFFICIENT-N if n < 100 or MDE > smallest effect (MAE 0.25 points, "
            "Brier 0.0043); else NO-DIFFERENCE",
        },
        "other_labels": "every other metric and every W1 / W2 number: same labels from its own p (no Holm), "
        "DESCRIPTIVE / PROVISIONAL",
        "pnl": "1 unit flat per first-sighting key (earliest over every model and tier), verified Polymarket quote, "
        "recovered ask, fee 0.07 p (1 - p); bet when prob - ask - fee >= 0, same rule for the candidate and for the "
        "served champion's own as-served probability at that contract (W2: Main-tier champion rows; W3: v5 / v5.2 "
        "rows); plus the served model's own first-sighting bets as served; ROI MDE reported; descriptive",
        "shuffle": "within-week derangement of the candidate's margin and total (5 seeds each); LEAK_SUSPECT if more "
        "than 10% of trials show a plain 95% lower bound above 0",
        "reads": "one logged read per (rule sha, window) in outputs/ncaaf/challenger_261127/read_log.jsonl",
    }


def rule_sha() -> tuple[bool, str]:
    sha = nc.canonical_sha256(json.loads(RULE_PATH.read_text(encoding="utf-8")))
    stamp = RULE_SHA_PATH.read_text(encoding="utf-8").split()[0] if RULE_SHA_PATH.exists() else ""
    return sha == stamp, sha


def cmd_rule(_: argparse.Namespace) -> int:
    r = build_rule()
    nc.write_json(RULE_PATH, r)
    sha = nc.canonical_sha256(r)
    RULE_SHA_PATH.write_text(f"{sha}  {RULE_PATH.name}" + chr(10), encoding="utf-8", newline=chr(10))
    print(sha)
    return 0


def cmd_verify_pin(_: argparse.Namespace) -> int:
    ok, sha = rule_sha()
    r = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    ok = (
        ok
        and nc.file_sha256(SPEC) == r["candidate"]["sha256"]
        and nc.file_sha256(W3_ROWS) == r["w3_rows"]["sha256"]
        and nc.file_sha256(COVERAGE) == r["coverage"]["sha256"]
    )
    print(("OK " if ok else "MISMATCH ") + sha)
    return 0 if ok else 2


def claim(sha: str, window: str, log: Path = READ_LOG) -> dict[str, Any]:
    tag = f"{sha}:{window}"
    if fw.read_log_has(tag, log):
        raise SystemExit(f"window {window} already read under this addendum-4 sha; a second read is refused")
    entry = {
        "rule_sha256": tag,
        "read_at_utc": fw.now_iso(),
        "head": fw._git("rev-parse", "HEAD"),
        "what": f"addendum-4 challenger read, window {window}",
    }
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def cmd_run(args: argparse.Namespace) -> int:
    w = args.window
    if w != "W1":
        fc.require_opt_in(args.opt_in)
    if cmd_verify_pin(args) != 0:
        return 2
    sha = rule_sha()[1]
    rel = [
        p.relative_to(REPO).as_posix()
        for p in (RULE_PATH, RULE_SHA_PATH, SPEC, W3_ROWS, W3_MANIFEST, COVERAGE)
    ]
    if not all(fw._git("log", "-1", "--format=%H", "--", p) for p in rel) or fw._git(
        "status", "--porcelain", "--", *rel
    ):
        print("addendum-4 inputs not committed", file=sys.stderr)
        return 2
    proxy = json.loads(COVERAGE.read_text(encoding="utf-8"))["proxy_from_W1_prior_seasons"]
    if w == "W1":
        entry = claim(sha, w)
        f = w1_frame()
        outcomes, audit = nc.join_outcomes(list(f["ids"][f["mask"]]))
        n = int(f["mask"].sum())
        res = compare(f, outcomes, confirm=(), mdes={k: mde(n, proxy[k], 1) for k in proxy})
        res.update(pnl="not available: no Polymarket quotes exist for prior seasons", outcome_audit=audit)
    elif w == "W2":
        prep = fw.Prep()
        entry = claim(sha, w)
        f = w2_frame(prep)
        outcomes, audit = fc.forward_outcomes(list(f["ids"]), opt_in=args.opt_in)
        n = len(f["ids"])
        res = compare(f, outcomes, confirm=(), mdes={k: mde(n, proxy[k], 1) for k in proxy})
        res["pnl"] = pnl_block(f, prep, outcomes, served_probs_w2(prep))
        res["outcome_audit"] = audit
    else:
        prep = fw.Prep()
        entry = claim(sha, w)
        f = w3_frame()
        scores, audit = fc.forward_scores(opt_in=args.opt_in)
        outcomes = {
            e: {"margin": s["margin"], "total": s["total"]} for e, s in scores.items() if e in set(f["ids"])
        }
        n = len(outcomes)
        res = compare(
            f, outcomes, confirm=W3_FAMILY, mdes={k: mde(n, proxy[k], len(W3_FAMILY)) for k in proxy}
        )
        sp = {r["event_id"]: {(a, b, c): p for a, b, c, p in r["served"]["probs"]} for r in f["rows"]}
        res["pnl"] = pnl_block(f, prep, outcomes, sp)
        res["outcome_audit"] = audit
        res["not_final"] = len(f["ids"]) - n
    res.update(window=w, rule_sha256=sha, read=entry)
    nc.write_json(OUT / f"result_{w}.json", res)
    print(
        json.dumps(
            {
                "window": w,
                "n": res["n_games"],
                "shuffle": res["shuffle"]["status"],
                "verdicts": {k: v.get("verdict") for k, v in res["paired"].items()},
            },
            indent=1,
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").set_defaults(fn=cmd_build)
    sub.add_parser("coverage").set_defaults(fn=cmd_coverage)
    sub.add_parser("rule").set_defaults(fn=cmd_rule)
    sub.add_parser("verify-pin").set_defaults(fn=cmd_verify_pin)
    r = sub.add_parser("run")
    r.add_argument("--window", choices=("W1", "W2", "W3"), required=True)
    r.add_argument("--opt-in", default=None)
    r.set_defaults(fn=cmd_run)
    a = ap.parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    raise SystemExit(main())
