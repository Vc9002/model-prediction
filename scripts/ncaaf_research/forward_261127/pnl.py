"""quick-261127-fwd-ncaaf-forward-read, addendum-2: a DESCRIPTIVE PnL read of settled 2026 games.

Operator request (2026-11-27, verbatim): "the pnl when test new and improved feature, and the comparison of training
of using today's years games vs previous season".

``freeze-heads`` prior-season only: refit the phase-1 feature-lab heads that can be built point-in-time for 2026 from
                 local data (V5, V7 and the V6 calibrators) with the identical evaluate.py code and the
                 validation-chosen configs, check each reproduces its validation_screen.json estimate, pin them.
``rule``         addendum-2 rule_forward_pnl_261127.json + sha256 stamp (before the read).
``verify-pin``   recompute the addendum-2 sha256.
``coverage``     outcome-free: keys, arm-A bet counts per rule, ROI MDE.
``dryrun``       the whole PnL pipeline on synthetic outcomes into a scratch dir (no read log).
``run``          --opt-in <token>: ONE logged read under addendum-2 (its own read_log entry), PnL tables, card.

Prices are probabilities or cents only. PnL is 1 unit flat per first-sighting key at the recovered Polymarket ask,
net of the taker fee 0.07 x p x (1 - p); pushes return 0.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import forward as fw

fc = fw.fc
nc = fc.nc
REPO = fw.REPO
OUT = fw.OUT
HEADS = OUT / "frozen_heads.json"
PNL_COVERAGE = OUT / "pnl_coverage.json"
PNL_RESULT = OUT / "pnl_result.json"
PNL_CARD = OUT / "pnl_card.md"
PNL_DOC = REPO / "outputs" / "ncaaf" / "ncaaf_forward_pnl_261127.md"
READ_LOG = fw.READ_LOG
RULE_PATH = HERE / "rule_forward_pnl_261127.json"
RULE_SHA_PATH = HERE / "rule_forward_pnl_261127.sha256"
SCREEN = REPO / "outputs" / "ncaaf" / "feature_lab_261127" / "validation_screen.json"
FL_RULE = HERE.parent / "feature_lab_261127" / "rule_feature_lab_261127.json"
N_BOOT, SEED = 4000, 17
ARM_B_WORKERS = 2  # R1: the first claim died with MemoryError in a 7-process pool (host had about 5 GB free)
R1_PATH = HERE / "rule_forward_pnl_261127_R1.json"
R1_SHA_PATH = HERE / "rule_forward_pnl_261127_R1.sha256"
Z_MDE = 1.959963984540054 + 0.8416212335729143  # two-sided 95%, 80% power

# the phase-1 heads buildable point-in-time for 2026 from local data (cell, candidate)
BUILT = (("a_spread", "V5"), ("a_moneyline", "V5"), ("a_total", "V7"), ("b_spread", "V5"), ("b_total", "V7"))
CALIBRATORS = (("a_spread", "V6"), ("a_total", "V6"), ("a_moneyline", "V6"))
NOT_BUILT = {
    "V1": "needs a re-walk of v7.1 at half-lives 15/30/90 through 2026 (the phase-1 alternate walks hold prior "
    "seasons only)",
    "V2": "needs transformed play-by-play inputs (capped / garbage-filtered points) and a re-walk through 2026",
    "V3": "needs the phase-1 library state machine (per-team home residuals accumulated over every cohort game "
    "2016-2026) re-run with 2026 admitted",
    "V4": "needs 2026 CFBD FCS conference / prior-rating context (no 2026 CFBD games file held)",
    "N1-N6": "need 2026 play-by-play extras (pbp_extra was never run on 2026 summaries) and the library state",
    "N7": "needs 2026 venues and schedule context from the CFBD games file (not held for 2026)",
    "N8": "DROPPED in phase 1 (coverage rule)",
    "N9": "needs 2026 SP+ / preseason poll context built by the library builder (not run for 2026)",
    "N10": "needs 2026 CFBD coaches (not held)",
    "N11": "needs 2026 CFBD games / series context (not held)",
    "N12": "needs the library state machine (form, SOS) re-run with 2026 admitted",
    "J1/J2": "joint models need every group above",
}
EDGE_RULE = "bet a key's contract when the rule's probability for it minus (ask + taker fee) is >= 0"


def _ev():
    import evaluate as ev

    return ev


def screen_rows() -> dict[tuple[str, str], dict[str, Any]]:
    d = json.loads(SCREEN.read_text(encoding="utf-8"))
    return {(r["cell"], r["candidate"]): r for r in d["rows"]}


# ================================================================================================ heads (prior only)
def fitted_to_json(m: Any, cols: Sequence[str]) -> dict[str, Any]:
    return {
        "kind": m.kind,
        "cols": list(cols),
        "mean": [float(x) for x in m.prep.mean],
        "sd": [float(x) for x in m.prep.sd],
        "ind": [int(x) for x in m.prep.ind],
        "beta": [float(x) for x in m.beta],
        "icpt": float(m.icpt),
    }


def head_predict(h: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    """``evaluate.Fitted.predict`` (ridge) from the pinned parameters."""
    mean, sd = np.array(h["mean"]), np.array(h["sd"])
    miss = ~np.isfinite(x)
    z = (np.where(miss, mean, x) - mean) / sd
    if h["ind"]:
        z = np.column_stack([z, miss[:, h["ind"]].astype(float)])
    return z @ np.array(h["beta"]) + h["icpt"]


def fit_head(x: np.ndarray, y: np.ndarray, alpha: float, cols: Sequence[str]) -> dict[str, Any]:
    m = _ev().fit_model(x, y, "ridge", alpha)
    return fitted_to_json(m, cols)


def iso_fit(p: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    from sklearn.isotonic import IsotonicRegression

    q = np.clip(p, 1e-6, 1 - 1e-6)
    iso = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(q, y)
    return {"x": [float(v) for v in iso.X_thresholds_], "y": [float(v) for v in iso.y_thresholds_]}


def iso_apply(cal: Mapping[str, Any], p: np.ndarray) -> np.ndarray:
    return np.interp(np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6), cal["x"], cal["y"])


def cmd_freeze_heads(_: argparse.Namespace) -> int:
    ev = _ev()
    t0 = time.time()
    rule = json.loads(FL_RULE.read_text(encoding="utf-8"))
    fr = ev.load_frame()
    outcomes, join_audit = nc.join_outcomes(fr.event_id.tolist())
    margin = np.array([outcomes[e]["margin"] for e in fr.event_id], dtype=float)
    total = np.array([outcomes[e]["total"] for e in fr.event_id], dtype=float)
    d = ev.Data(fr, margin, total)
    cands = {(c.cell, c.name): c for c in ev.build_candidates(list(fr.x.columns), rule["coverage_decisions"])}
    scr = screen_rows()
    val = fr.window == "validation"
    heads: dict[str, Any] = {}
    for cell, name in BUILT + CALIBRATORS:
        cand = cands[(cell, name)]
        chosen = scr[(cell, name)]["chosen"]
        cfg = next(
            c
            for c in cand.configs
            if all(
                c.get(k) == v for k, v in chosen.items() if k in ("alpha", "model", "variant", "calibrator")
            )
        )
        model, adj, pc = ev.fit_config(d, cand, cfg, None)
        if cell.startswith("b_"):
            imp = ev.b_improvement(d, cell, adj, ev.line_only(d, cell))
        else:
            imp = ev.primary_improvement(d, cell, name, adj, pc)
        m = val & np.isfinite(imp)
        est = float(imp[m].mean())
        target = float(scr[(cell, name)]["primary"]["estimate"])
        rec: dict[str, Any] = {
            "cell": cell,
            "candidate": name,
            "chosen": chosen,
            "validation_reproduced": est,
            "validation_screen": target,
            "abs_diff": abs(est - target),
            "threshold_points": scr[(cell, name)].get("threshold", chosen.get("threshold")),
        }
        if name == "V6":
            col = {"a_spread": "v71_p_home_cover", "a_total": "v71_p_over", "a_moneyline": "v71_p_home_win"}[
                cell
            ]
            p0 = d.col(col)
            y, ok = ev.v6_outcome(d, cell)
            tr = ok & np.isfinite(p0) & (fr.window == "train")
            if cfg["calibrator"] == "beta":
                rec["beta"] = list(fc.fit_beta(p0[tr], y[tr]))
                mine = fc.apply_beta(rec["beta"], np.nan_to_num(p0, nan=0.5))
            else:
                rec["isotonic"] = iso_fit(p0[tr], y[tr])
                mine = iso_apply(rec["isotonic"], np.nan_to_num(p0, nan=0.5))
            fin = np.isfinite(pc)
            rec["max_abs_dev_vs_evaluate"] = float(np.max(np.abs(mine[fin] - pc[fin])))
        else:
            rec["head"] = fitted_to_json(model, cfg["cols"])
            rec["alpha"] = cfg["alpha"]
            x = d.xmat(cfg["cols"])
            if cell.startswith("b_"):
                _, _, gap = ev.target_b(d, cell)
                x = np.column_stack([gap, x])
            mine = head_predict(rec["head"], x)
            fin = np.isfinite(adj)
            rec["max_abs_dev_vs_evaluate"] = float(np.max(np.abs(mine[fin] - adj[fin])))
        if rec["abs_diff"] > 1e-9 or rec["max_abs_dev_vs_evaluate"] > 1e-9:
            print(json.dumps(rec, indent=1)[:2000], file=sys.stderr)
            print(f"STOP: {cell} {name} does not reproduce the phase-1 validation screen", file=sys.stderr)
            return 2
        heads[f"{cell}:{name}"] = rec
        print(cell, name, "reproduced", est)
    for r in scr.values():  # the (b) thresholds pinned in phase 1 (validation-chosen)
        key = f"{r['cell']}:{r['candidate']}"
        if key in heads and r["cell"].startswith("b_"):
            heads[key]["threshold_points"] = r["chosen"].get("threshold", r.get("threshold"))
    payload = {
        "id": "ncaaf-forward-pnl-frozen-heads-261127",
        "as_of_utc": fw.now_iso(),
        "screen_sha256": nc.file_sha256(SCREEN),
        "heads": heads,
        "seconds": round(time.time() - t0, 1),
        "prior_season_audit": nc.prior_season_audit({}, join_audit),
    }
    nc.write_result_json(HEADS, payload)
    return 0


# ================================================================================================ addendum-2
def build_rule() -> dict[str, Any]:
    ok, sha1 = fw.rule_sha()
    ok1, sha_a1 = fw.a1_sha()
    ok2, sha_a2 = fw.a2_sha()
    if not (ok and ok1 and ok2):
        raise SystemExit("addendum / A1 / A2 sha mismatch")
    hz = json.loads(HEADS.read_text(encoding="utf-8"))
    return {
        "id": "ncaaf-forward-addendum-2-pnl",
        "operator": "verbatim 2026-11-27: 'the pnl when test new and improved feature, and the comparison of training "
        "of using today's years games vs previous season'",
        "extends": {
            "addendum_sha256": sha1,
            "a1_sha256": sha_a1,
            "a2_sha256": sha_a2,
            "feature_lab_rule_sha256": json.loads(fw.RULE_PATH.read_text(encoding="utf-8"))["extends"][
                "feature_lab"
            ]["sha256"],
        },
        "status": "DESCRIPTIVE only: no confirmation family, no verdict label; one logged read under this sha",
        "unit": "1 unit flat per first-sighting key at the recovered Polymarket ask (verified "
        "decision_time_executable_quote, identity match, full-game family; A2 contract), cost ask + 0.07 ask (1 - "
        "ask); win pays 1 / cost - 1, loss -1, push 0 (counted). Gross = the same without the fee",
        "keys": "earliest sighting per (event, market, contract selection) across every model and tier; served-"
        "baseline rules use each model's own first sightings per tier instead (what that model actually bet)",
        "outcomes": "cohort games: pinned v5 replay rows; other settled games (served baseline only): local finals "
        "data/processed/ncaaf/games.jsonl (completed, both scores)",
        "rules": {
            "served": "per tier and model_id, every own first-sighting key (as actually bet)",
            "v71_raw": f"spread / total / moneyline: v7.1's probability for the key's contract; {EDGE_RULE}",
            "V6": f"spread (beta, the PROVISIONAL phase-1 passer and F1 CONFIRMED-FORWARD), total (isotonic), "
            f"moneyline (beta): the frozen calibrator applied to v7.1's contract probability; {EDGE_RULE}",
            "a_cells": "V5 a_spread (ridge 1.0), V5 a_moneyline (ridge 1.0), V7 a_total (ridge 1.0): the head's mean "
            "adjustment shifts v7.1's contract probability Phi(Phi^-1(p) + adj / sd) (phase-1 D8); "
            + EDGE_RULE,
            "b_cells": "V5 b_spread (ridge 100, threshold 1 point), V7 b_total (ridge 1, threshold 1 point), the "
            "phase-1 validation-chosen thresholds: predicted actual-minus-close residual on [v7.1 - close gap, "
            "features]; bet the contract whose side the candidate has covering its line by >= the threshold "
            "(candidate margin = ESPN close + prediction); keys without an ESPN close are not bet",
            "structural": "the 16 phase-1 rules with the card's frozen sides / C1 fit / 0.5 cut, betting the key "
            "on the rule's side (R1 favourite / underdog / over / under from the ESPN close; R2 v7.1's side when "
            "|v7.1 - close| >= 3; C1 the moneyline side the spread says is underpriced), whatever the key's line; "
            "reported where n > 0; R1 and C1 are model-free (one arm)",
            "not_built": NOT_BUILT,
        },
        "frozen_heads": {
            "file": HEADS.relative_to(REPO).as_posix(),
            "sha256": nc.file_sha256(HEADS),
            "reproduced": {k: v["validation_reproduced"] for k, v in hz["heads"].items()},
        },
        "arms": {
            "A": "frozen through 2025 (v7.1 spec; heads and calibrators fit on the phase-1 train window)",
            "B": "weekly walk-forward: v7.1 stage 2, total SDs and every head / calibrator refit before each 2026 "
            "ESPN week on all seasons <= 2025 plus the 2026 games settled >= 5 h before the week's first decision "
            "(forward_core.assert_settled_before). The margin pmf (SD model and key multipliers) is HELD at ARM "
            "A's fit. Heads in B fit on ARM A's v7.1 base features (prior and 2026 rows) and are applied on ARM "
            "B's base; calibrators in B fit on ARM B's own probabilities",
            "paired": "keys both arms bet (paired unit difference), keys only one arm bets, and the per-key "
            "difference with no-bet = 0",
        },
        "statistics": {
            "ci": "bootstrap 4000, seed 17, of the mean return per bet, clustered by ISO week of the Eastern date "
            "(primary) and by game (event) alongside",
            "mde": "iid ROI MDE = (1.96 + 0.84) x sd(per-bet return) / sqrt(n); with tens of bets it is tens of ROI "
            "points: a descriptive read, not a test",
            "by_week": "cumulative units by ISO week",
        },
        "read": "one logged read per this sha in outputs/ncaaf/forward_261127/read_log.jsonl; a second is refused",
    }


def rule_sha() -> tuple[bool, str]:
    sha = nc.canonical_sha256(json.loads(RULE_PATH.read_text(encoding="utf-8")))
    stamp = RULE_SHA_PATH.read_text(encoding="utf-8").split()[0] if RULE_SHA_PATH.exists() else ""
    return sha == stamp, sha


def cmd_rule(_: argparse.Namespace) -> int:
    r = build_rule()
    nc.write_json(RULE_PATH, r)
    sha = nc.canonical_sha256(r)
    RULE_SHA_PATH.write_text(f"{sha}  {RULE_PATH.name}\n", encoding="utf-8", newline="\n")
    print(sha)
    return 0


def cmd_verify_pin(_: argparse.Namespace) -> int:
    ok, sha = rule_sha()
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    ok = ok and nc.file_sha256(HEADS) == rule["frozen_heads"]["sha256"]
    print(("OK " if ok else "MISMATCH ") + sha)
    return 0 if ok else 2


def pin_guard() -> str:
    ok, sha = rule_sha()
    rel = [p.relative_to(REPO).as_posix() for p in (RULE_PATH, RULE_SHA_PATH, HEADS, PNL_COVERAGE)]
    committed = all(fw._git("log", "-1", "--format=%H", "--", p) for p in rel)
    dirty = fw._git("status", "--porcelain", "--", *rel)
    heads_ok = (
        nc.file_sha256(HEADS) == json.loads(RULE_PATH.read_text(encoding="utf-8"))["frozen_heads"]["sha256"]
    )
    if not (ok and committed and not dirty and heads_ok):
        print(
            json.dumps({"sha_ok": ok, "committed": committed, "dirty": dirty, "heads_ok": heads_ok}),
            file=sys.stderr,
        )
        raise SystemExit(2)
    return sha


def claim_read(sha: str, log: Path = READ_LOG) -> dict[str, Any]:
    """Append this addendum's single read entry; refuse a second read for the same sha."""
    if fw.read_log_has(sha, log):
        raise SystemExit("the PnL read for this addendum-2 sha is already logged; a second read is refused")
    entry = {
        "rule_sha256": sha,
        "read_at_utc": fw.now_iso(),
        "head": fw._git("rev-parse", "HEAD"),
        "what": "addendum-2 descriptive PnL read: 2026 cohort outcomes and local finals",
    }
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


# ================================================================================================ PnL arithmetic
def bet_return(won: bool | None, ask: float, *, fee: bool = True) -> float:
    """Units for 1 unit staked at ``ask`` (+ taker fee when ``fee``): win 1/cost - 1, loss -1, push 0."""
    if won is None:
        return 0.0
    cost = ask + (float(fc.taker_fee(ask)) if fee else 0.0)
    return (1.0 / cost - 1.0) if won else -1.0


def summary(bets: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """W-L-P, units, ROI net and gross, week- and game-clustered CI of the mean net return, iid ROI MDE."""
    n = len(bets)
    if n == 0:
        return {"n": 0}
    net = np.array([b["net"] for b in bets])
    gross = np.array([b["gross"] for b in bets])
    w = sum(1 for b in bets if b["won"] is True)
    lo = sum(1 for b in bets if b["won"] is False)
    out: dict[str, Any] = {
        "n": n,
        "w_l_p": [w, lo, n - w - lo],
        "units_net": float(net.sum()),
        "units_gross": float(gross.sum()),
        "roi_net_pct": 100 * float(net.mean()),
        "roi_gross_pct": 100 * float(gross.mean()),
        "mean_ask_cents": 100 * float(np.mean([b["ask"] for b in bets])),
        "iid_roi_mde_pts": 100 * Z_MDE * float(np.std(net, ddof=1)) / math.sqrt(n) if n > 1 else None,
    }
    for lab, key in (("week", "week"), ("game", "event_id")):
        labels = np.array([str(b[key]) for b in bets])
        k = len(np.unique(labels))
        out[f"n_{lab}s"] = k
        if k >= 2:
            dist = fc.boot_dist(net, labels, fc.boot(labels, N_BOOT, SEED))
            out[f"ci95_{lab}_pct"] = [
                100 * float(np.quantile(dist, 0.025)),
                100 * float(np.quantile(dist, 0.975)),
            ]
    cum, run = {}, 0.0
    for wk in sorted({b["week"] for b in bets}):
        run += sum(b["net"] for b in bets if b["week"] == wk)
        cum[wk] = round(run, 3)
    out["cumulative_units_by_week"] = cum
    return out


def paired(bets_a: Sequence[Mapping[str, Any]], bets_b: Sequence[Mapping[str, Any]], keys: Sequence[Mapping]):
    a = {b["key"]: b for b in bets_a}
    b = {x["key"]: x for x in bets_b}
    both = sorted(set(a) & set(b))
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    out: dict[str, Any] = {
        "both": {
            "n": len(both),
            "units_A": sum(a[k]["net"] for k in both),
            "units_B": sum(b[k]["net"] for k in both),
        },
        "only_A": {"n": len(only_a), "units": sum(a[k]["net"] for k in only_a)},
        "only_B": {"n": len(only_b), "units": sum(b[k]["net"] for k in only_b)},
    }
    out["both"]["units_B_minus_A"] = out["both"]["units_B"] - out["both"]["units_A"]
    diff = np.array(
        [
            (b[k["key"]]["net"] if k["key"] in b else 0.0) - (a[k["key"]]["net"] if k["key"] in a else 0.0)
            for k in keys
        ]
    )
    if len(diff) and (only_a or only_b or both):
        labels = np.array([k["week"] for k in keys])
        if len(np.unique(labels)) >= 2:
            dist = fc.boot_dist(diff, labels, fc.boot(labels, N_BOOT, SEED))
            out["per_key_B_minus_A"] = {
                "units_total": float(diff.sum()),
                "mean": float(diff.mean()),
                "ci95_week": [float(np.quantile(dist, 0.025)), float(np.quantile(dist, 0.975))],
                "n_keys": len(diff),
            }
    return out


# ================================================================================================ keys and models
def iso_week(date_iso: str) -> str:
    from datetime import date

    y, w, _ = date.fromisoformat(date_iso).isocalendar()
    return f"{y}-W{w:02d}"


def key_rows(prep: fw.Prep, *, per_model: bool) -> list[dict[str, Any]]:
    """First-sighting keys with a usable quote. per_model -> earliest per (tier, model, event, market, contract
    selection); else earliest per (event, market, contract selection) across every model and tier."""
    best: dict[tuple, dict[str, Any]] = {}
    for r in prep.ledger:
        if "ask" not in r or r.get("identity") != "match" or r.get("contract") is None:
            continue
        if not str(r.get("family", "")).endswith(":full"):
            continue
        mt = str(r["market_type"]).lower()
        k = (str(r["event_id"]), mt, r["contract"][0])
        if per_model:
            k = (r["ledger_tier"], r["model_id"], *k)
        if k not in best or str(r["created_at_utc"]) < str(best[k]["created_at_utc"]):
            best[k] = r
    out = []
    for k, r in sorted(best.items()):
        start = str(r.get("event_start_utc") or "")
        out.append(
            {
                **r,
                "key": "|".join(map(str, k)),
                "market": str(r["market_type"]).lower(),
                "sel": r["contract"][0],
                "cline": r["contract"][1],
                "start": start,
                "date": nc.eastern_date(start) if start else "",
                "week": iso_week(nc.eastern_date(start)) if start else "",
            }
        )
    return out


def v5_cols(mu: np.ndarray, week: np.ndarray) -> np.ndarray:
    """V5__mu_{w0_4,w5_9,w10p,post}__s (build_library order); no 2026 postseason game is in the cohort."""
    b = np.where(week <= 4, 0, np.where(week <= 9, 1, 2))
    return np.column_stack([mu * (b == i) for i in range(3)] + [np.zeros_like(mu)])


def v7_cols(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    out = []
    for r in rows:
        he, ae = r.get("home_e"), r.get("away_e")
        if he and ae:
            plays = float(he["plays"]) + float(ae["plays"])
            out.append(
                [
                    float(he["ppd"]) * plays,
                    float(ae["ppd"]) * plays,
                    (float(he["ppd"]) + float(ae["ppd"])) * plays,
                ]
            )
        else:
            out.append([math.nan] * 3)
    return np.array(out, dtype=float).reshape(-1, 3)


def feature_matrix(
    name: str, rows: Sequence[Mapping[str, Any]], mu: np.ndarray, cols: Sequence[str]
) -> np.ndarray:
    week = np.array([int(r["week"]) for r in rows])
    if name == "V5":
        x = v5_cols(mu, week)
        names = ["V5__mu_w0_4__s", "V5__mu_w5_9__s", "V5__mu_w10p__s", "V5__mu_post__s"]
    else:
        x = v7_cols(rows)
        names = ["V7__ppd_h_x_plays__t", "V7__ppd_a_x_plays__t", "V7__ppd_sum_x_plays__t"]
    return x[:, [names.index(c) for c in cols]]


def shift(p: float, adj: float, sd: float) -> float:
    from scipy.stats import norm

    q = min(max(p, 1e-9), 1 - 1e-9)
    return float(norm.cdf(norm.ppf(q) + adj / max(sd, 1e-6)))


class ArmState:
    """Per-arm, per-week models for the cohort rows: v7.1 pieces, V6 calibrators and the heads."""

    def __init__(self, fit: Any, v6: Mapping[str, Any], heads: Mapping[str, Any]) -> None:
        self.fit, self.v6, self.heads = fit, v6, heads


def contract_prob(pr: Mapping[str, Any], i: int, market: str, sel: str, line: float | None) -> float:
    if market == "moneyline":
        ph = float(pr["p_home"][i])
        return ph if sel == "home" else 1.0 - ph
    if market == "spread":
        hm = -line if sel == "home" else line
        ph = fc.cover_prob(pr["pmf"][i], hm, "home")
        return ph if sel == "home" else 1.0 - ph
    return fc.over_prob(pr["tpmf"][i], line, sel)


def apply_v6(v6: Mapping[str, Any], market: str, p_home_or_over: float) -> float:
    c = v6[market]
    if "beta" in c:
        return float(fc.apply_beta(c["beta"], np.array([p_home_or_over]))[0])
    return float(iso_apply(c["isotonic"], np.array([p_home_or_over]))[0])


def decide(
    rule: str,
    st: ArmState,
    pr: Mapping[str, Any],
    i: int,
    row: Mapping[str, Any],
    key: Mapping[str, Any],
    close: Mapping[str, Any],
) -> bool:
    """Does ``rule`` bet this key's contract for this arm? (outcome-free given the arm's fitted models)."""
    market, sel, line, ask = key["market"], key["sel"], key["cline"], float(key["ask"])
    hurdle = ask + float(fc.taker_fee(ask))
    fam, _, mk = rule.partition(":")
    if mk and mk != market:
        return False
    p = contract_prob(pr, i, market, sel, line)
    if not math.isfinite(p):
        return False
    if fam == "v71_raw":
        return p >= hurdle
    if fam == "V6":
        if market == "total":
            po = fc.over_prob(pr["tpmf"][i], line, "over")
            pc = apply_v6(st.v6, market, po)
            pc = pc if sel == "over" else 1.0 - pc
        elif market == "spread":
            ph = fc.cover_prob(pr["pmf"][i], -line if sel == "home" else line, "home")
            pc = apply_v6(st.v6, market, ph)
            pc = pc if sel == "home" else 1.0 - pc
        else:
            ph = float(pr["p_home"][i])
            pc = apply_v6(st.v6, market, ph)
            pc = pc if sel == "home" else 1.0 - pc
        return pc >= hurdle
    if fam in ("V5_a", "V7_a"):
        cell = {"V5_a:spread": "a_spread", "V5_a:moneyline": "a_moneyline", "V7_a:total": "a_total"}[rule]
        h = st.heads[cell]
        x = feature_matrix("V5" if fam == "V5_a" else "V7", [row], np.array([pr["mu"][i]]), h["cols"])
        adj = float(head_predict(h, x)[0])
        if market == "total":
            po = shift(fc.over_prob(pr["tpmf"][i], line, "over"), adj, float(pr["tsd"][i]))
            pc = po if sel == "over" else 1.0 - po
        elif market == "spread":
            ph = shift(
                fc.cover_prob(pr["pmf"][i], -line if sel == "home" else line, "home"), adj, float(pr["sd"][i])
            )
            pc = ph if sel == "home" else 1.0 - ph
        else:
            ph = shift(float(pr["p_home"][i]), adj, float(pr["sd"][i]))
            pc = ph if sel == "home" else 1.0 - ph
        return pc >= hurdle
    if fam in ("V5_b", "V7_b"):
        cell = "b_spread" if fam == "V5_b" else "b_total"
        h = st.heads[cell]
        if market == "spread":
            if close.get("hsl") is None:
                return False
            cm = -float(close["hsl"])
            x = np.column_stack(
                [[pr["mu"][i] - cm], feature_matrix("V5", [row], np.array([pr["mu"][i]]), h["cols"])]
            )
            cand = cm + float(head_predict(h, x)[0])
            return ((cand if sel == "home" else -cand) + line) >= h["threshold_points"]
        if close.get("total") is None:
            return False
        ct = float(close["total"])
        x = np.column_stack(
            [[pr["tot"][i] - ct], feature_matrix("V7", [row], np.array([pr["mu"][i]]), h["cols"])]
        )
        cand = ct + float(head_predict(h, x)[0])
        return ((cand - line) if sel == "over" else (line - cand)) >= h["threshold_points"]
    raise ValueError(rule)


MODEL_RULES = (
    "v71_raw:spread",
    "v71_raw:total",
    "v71_raw:moneyline",
    "V6:spread",
    "V6:total",
    "V6:moneyline",
    "V5_a:spread",
    "V5_a:moneyline",
    "V7_a:total",
    "V5_b:spread",
    "V7_b:total",
)
RULE_LABELS = {
    "v71_raw:spread": "v7.1 raw, spread",
    "v71_raw:total": "v7.1 raw, total",
    "v71_raw:moneyline": "v7.1 raw, ML",
    "V6:spread": "V6 beta, spread (PROVISIONAL passer; F1 CONFIRMED-FORWARD)",
    "V6:total": "V6 isotonic, total",
    "V6:moneyline": "V6 beta, ML",
    "V5_a:spread": "V5 week-calibrated margin, spread (improved)",
    "V5_a:moneyline": "V5 week-calibrated margin, ML (improved)",
    "V7_a:total": "V7 pace x ppd, total (improved)",
    "V5_b:spread": "V5 vs close, spread, 1 point (improved)",
    "V7_b:total": "V7 vs close, total, 1 point (improved)",
}


# ================================================================================================ the arms
def frozen_states(prep: fw.Prep) -> dict[str, Any]:
    hz = json.loads(HEADS.read_text(encoding="utf-8"))["heads"]
    v6 = {
        "spread": {"beta": list(prep.cal_a)},
        "total": {"isotonic": hz["a_total:V6"]["isotonic"]},
        "moneyline": {"beta": hz["a_moneyline:V6"]["beta"]},
    }
    heads = {}
    for k, v in hz.items():
        cell, name = k.split(":")
        if name != "V6":
            heads[cell] = {**v["head"], "threshold_points": v.get("threshold_points"), "alpha": v["alpha"]}
    return {"v6": v6, "heads": heads, "raw": hz}


def prior_head_data() -> dict[str, Any]:
    """Prior-season head training data (every window, <= 2025): library features, A base, outcomes, ESPN close."""
    ev = _ev()
    fr = ev.load_frame()
    outcomes, _ = nc.join_outcomes(fr.event_id.tolist())
    return {
        "fr": fr,
        "margin": np.array([outcomes[e]["margin"] for e in fr.event_id], dtype=float),
        "total": np.array([outcomes[e]["total"] for e in fr.event_id], dtype=float),
    }


def b_week_models(
    prep: fw.Prep,
    fits: Mapping[str, Any],
    cur: list[dict[str, Any]],
    prior: Mapping[str, Any],
    frozen: Mapping[str, Any],
) -> dict[str, ArmState]:
    """ARM B per week: v7.1 week fit (forward.arm_b), V6 calibrators on B's own probabilities, heads refit on
    prior seasons + 2026 games settled before the week's decision (A-base features)."""
    fr = prior["fr"]
    base = fr.base
    pa_all = fc.arm_probs(prep.called, prep.fit_a)
    pos = {r["event_id"]: i for i, r in enumerate(prep.called)}
    walk_prior = fw.prior_walk()
    prior_called = [r for r in walk_prior if "no_call" not in r]
    closes_all = {**fw._b().espn_close(), **prep.closes}
    states: dict[str, ArmState] = {}
    for wk, fit in sorted(fits.items()):
        dec = fc._kick(fit.info["decision_utc"])
        settled = fc.select_fit_rows(cur, dec)
        fc.assert_settled_before(
            [fc._kick(r["start_utc"]) for r in settled],
            dec,
            [r["event_id"] for r in cur if prep.week(r) == wk],
            [r["event_id"] for r in settled],
        )
        rows = prior_called + settled
        pr = fc.arm_probs(rows, fit)
        ym = np.array([float(r["margin"]) for r in rows])
        yt = np.array([float(r["total"]) for r in rows])
        np.array([(closes_all.get(str(r["event_id"])) or {}).get("hsl") for r in rows], dtype=float)
        tcl = np.array([(closes_all.get(str(r["event_id"])) or {}).get("total") for r in rows], dtype=float)
        po = np.array(
            [
                fc.over_prob(pr["tpmf"][j], tcl[j], "over") if np.isfinite(tcl[j]) else np.nan
                for j in range(len(rows))
            ]
        )
        rt = yt - tcl
        okt = np.isfinite(po) & np.isfinite(rt) & (rt != 0)
        v6 = {
            "spread": {"beta": list(fit.cal)},
            "total": {"isotonic": iso_fit(po[okt], (rt[okt] > 0).astype(float))},
            "moneyline": {"beta": list(fc.fit_beta(pr["p_home"][ym != 0], (ym[ym != 0] > 0).astype(float)))},
        }
        heads = {}
        for cell, h in frozen["heads"].items():
            name = "V5" if cell in ("a_spread", "a_moneyline", "b_spread") else "V7"
            xp = fr.x[h["cols"]].to_numpy(float)
            mu_p, tot_p = base["v71_mu"].to_numpy(float), base["v71_tot"].to_numpy(float)
            idx = [pos[r["event_id"]] for r in settled]
            mu_c, tot_c = pa_all["mu"][idx], pa_all["tot"][idx]
            xc = feature_matrix(name, settled, mu_c, h["cols"])
            ymc = np.array([float(r["margin"]) for r in settled])
            ytc = np.array([float(r["total"]) for r in settled])
            if cell.startswith("a_"):
                if cell == "a_total":
                    y = np.concatenate([prior["total"] - tot_p, ytc - tot_c])
                else:
                    y = np.concatenate([prior["margin"] - mu_p, ymc - mu_c])
                x = np.vstack([xp, xc]) if len(xc) else xp
            else:
                if cell == "b_spread":
                    cp = base["close_home_margin"].to_numpy(float)
                    cc = np.array(
                        [
                            -(prep.closes.get(r["event_id"]) or {}).get("hsl", np.nan)
                            if (prep.closes.get(r["event_id"]) or {}).get("hsl") is not None
                            else np.nan
                            for r in settled
                        ],
                        dtype=float,
                    )
                    yp, gp = prior["margin"] - cp, mu_p - cp
                    yc, gc = ymc - cc, mu_c - cc
                else:
                    cp = base["close_total"].to_numpy(float)
                    cc = np.array(
                        [(prep.closes.get(r["event_id"]) or {}).get("total") for r in settled], dtype=float
                    )
                    yp, gp = prior["total"] - cp, tot_p - cp
                    yc, gc = ytc - cc, tot_c - cc
                x = (
                    np.vstack([np.column_stack([gp, xp]), np.column_stack([gc, xc])])
                    if len(xc)
                    else np.column_stack([gp, xp])
                )
                y = np.concatenate([yp, yc])
            ok = np.isfinite(y) & np.isfinite(x[:, 0]) if cell.startswith("b_") else np.isfinite(y)
            heads[cell] = {
                **fit_head(x[ok], y[ok], h["alpha"], h["cols"]),
                "threshold_points": h["threshold_points"],
                "alpha": h["alpha"],
            }
        states[wk] = ArmState(fit, v6, heads)
    return states


# ================================================================================================ pipeline
def structural_bets(
    prep: fw.Prep,
    keys: Sequence[Mapping[str, Any]],
    mu_by_event: Mapping[str, float],
    outcomes_all: Mapping[str, Mapping[str, float]],
    sides: Mapping[str, Any],
) -> dict[str, list]:
    """Structural rules on the keys: the key on the rule's side is bet (R1 / R2 / C1)."""
    import structural as st

    meta = prep.meta
    disp = {e: (prep.cfbd.get(e) or {}).get("dispersion", np.nan) for e in meta}
    c1 = fw.c1_inputs(prep)
    c1_side = {}
    for j, r in enumerate(prep.walk):
        if c1["triggered"][j]:
            gap = c1["p_spread"][j] - c1["ml"][j]
            fair = c1["ml"][j] if gap > 0 else 1 - c1["ml"][j]
            if fair + nc.VERDICT_PREMIUM < st.C1_PRICE_CAP:
                c1_side[r["event_id"]] = "home" if gap > 0 else "away"
    out: dict[str, list] = defaultdict(list)
    for k in keys:
        e = str(k["event_id"])
        if e not in meta or e not in outcomes_all:
            continue
        c = prep.closes.get(e) or {}
        m = meta[e]
        segs = {
            "fbs_vs_fcs": bool(m.get("is_fcs")),
            "weeks_0_4": int(m.get("week", 99)) <= 4,
            "postseason": False,
            "low_liquidity": bool(disp.get(e, np.nan) > prep.cut),
        }
        for seg, inside in segs.items():
            if not inside:
                continue
            if k["market"] == "spread" and c.get("hsl") not in (None, 0.0):
                fav = "home" if float(c["hsl"]) < 0 else "away"
                side = (
                    fav
                    if sides[seg]["spread"]["side"] == "favourite"
                    else ("away" if fav == "home" else "home")
                )
                if k["sel"] == side:
                    out[f"R1_spread_{seg}"].append(k)
                mu = mu_by_event.get(e)
                gap = None if mu is None else mu + float(c["hsl"])  # v7.1 mu minus the close home margin
                if gap is not None and abs(gap) >= 3.0 and k["sel"] == ("home" if gap > 0 else "away"):
                    out[f"R2_spread_{seg}"].append(k)
            if (
                k["market"] == "total"
                and c.get("total") is not None
                and k["sel"] == sides[seg]["total"]["side"]
            ):
                out[f"R1_total_{seg}"].append(k)
        if k["market"] == "moneyline" and c1_side.get(e) == k["sel"]:
            out["C1_ml_vs_spread"].append(k)
    return out


def graded(k: Mapping[str, Any], outcomes: Mapping[str, Mapping[str, float]]) -> dict[str, Any] | None:
    sc = outcomes.get(str(k["event_id"]))
    if sc is None:
        return None
    won = fc.grade_contract((k["sel"], k["cline"]), k["market"], sc)
    ask = float(k["ask"])
    return {
        "key": k["key"],
        "event_id": str(k["event_id"]),
        "week": k["week"],
        "ask": ask,
        "won": won,
        "net": bet_return(won, ask),
        "gross": bet_return(won, ask, fee=False),
    }


def pipeline(
    prep: fw.Prep,
    cohort_out: Mapping[str, Mapping[str, float]],
    scores: Mapping[str, Mapping[str, Any]],
    *,
    synthetic: bool,
) -> dict[str, Any]:
    t0 = time.time()
    outcomes_all: dict[str, dict[str, float]] = {
        e: {"margin": v["margin"], "total": v["total"]} for e, v in scores.items()
    }
    outcomes_all.update({e: dict(v) for e, v in cohort_out.items()})  # cohort games: pinned v5 replay rows
    frozen = frozen_states(prep)
    res: dict[str, Any] = {"synthetic": synthetic, "not_built": NOT_BUILT}
    # served baseline
    served = defaultdict(list)
    for k in key_rows(prep, per_model=True):
        g = graded(k, outcomes_all)
        if g is not None:
            served[f"{k['ledger_tier']}|{k['model_id']}|{k['market']}"].append(g)
    res["served"] = {s: summary(v) for s, v in sorted(served.items())}
    # model rules on cohort keys
    keys = [
        k
        for k in key_rows(prep, per_model=False)
        if str(k["event_id"]) in {r["event_id"] for r in prep.called}
    ]
    keys = [k for k in keys if str(k["event_id"]) in outcomes_all]
    cur = [
        {**r, "margin": cohort_out[r["event_id"]]["margin"], "total": cohort_out[r["event_id"]]["total"]}
        for r in prep.called
    ]
    fits, _b0 = fw.arm_b(prep, cur, workers=ARM_B_WORKERS)
    prior = prior_head_data()
    b_states = b_week_models(prep, fits, cur, prior, frozen)
    a_state = ArmState(prep.fit_a, frozen["v6"], frozen["heads"])
    pos = {r["event_id"]: i for i, r in enumerate(prep.called)}
    pr_a = fc.arm_probs(prep.called, prep.fit_a)
    pr_b: dict[str, Any] = {}
    idx_b: dict[str, tuple[str, int]] = {}
    by_week: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(prep.called):
        by_week[prep.week(r)].append(i)
    for wk, ix in by_week.items():
        pr_b[wk] = fc.arm_probs([prep.called[i] for i in ix], fits[wk])
        for j, i in enumerate(ix):
            idx_b[prep.called[i]["event_id"]] = (wk, j)
    rules_out: dict[str, Any] = {}
    for rule in MODEL_RULES:
        bets = {"A": [], "B": []}
        for k in keys:
            e = str(k["event_id"])
            i = pos[e]
            row = prep.called[i]
            close = prep.closes.get(e) or {}
            g = graded(k, outcomes_all)
            if g is None:
                continue
            if decide(rule, a_state, pr_a, i, row, k, close):
                bets["A"].append(g)
            wk, j = idx_b[e]
            if decide(rule, b_states[wk], pr_b[wk], j, row, k, close):
                bets["B"].append(g)
        mk = rule.split(":")[1]
        opp = [k for k in keys if k["market"] == mk]
        rules_out[rule] = {
            "label": RULE_LABELS[rule],
            "opportunities": len(opp),
            "A": summary(bets["A"]),
            "B": summary(bets["B"]),
            "paired": paired(bets["A"], bets["B"], opp),
        }
    res["model_rules"] = rules_out
    mu_a = {r["event_id"]: float(pr_a["mu"][i]) for i, r in enumerate(prep.called)}
    mu_b = {e: float(pr_b[wk]["mu"][j]) for e, (wk, j) in idx_b.items()}
    st_a = structural_bets(prep, keys, mu_a, outcomes_all, prep.sides)
    st_b = structural_bets(prep, keys, mu_b, outcomes_all, prep.sides)
    struct = {}
    for name in sorted(set(st_a) | set(st_b)):
        ga = [g for k in st_a.get(name, []) if (g := graded(k, outcomes_all)) is not None]
        gb = [g for k in st_b.get(name, []) if (g := graded(k, outcomes_all)) is not None]
        if name.startswith("R2"):
            struct[name] = {
                "A": summary(ga),
                "B": summary(gb),
                "paired": paired(ga, gb, [k for k in keys if k["market"] == "spread"]),
            }
        else:
            struct[name] = {"model_free": summary(ga)}
    res["structural"] = struct
    res["keys"] = {"cohort_keys_graded": len(keys), "by_market": dict(Counter(k["market"] for k in keys))}
    res["arm_b_note"] = (
        "ARM B margin pmf held at ARM A's fit; stage 2, total SDs, heads and calibrators refit weekly"
    )
    res["seconds"] = round(time.time() - t0, 1)
    res["status"] = "OK"
    return res


# ================================================================================================ coverage (outcome-free)
def quote_gap_counts(ledgers_db: Path) -> dict[str, Any]:
    """How many 2026 first-sighting keys (tier, model, event, market, selection) carry no verified quote."""
    import sqlite3

    conn = sqlite3.connect(f"{Path(ledgers_db).resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    try:
        rows = conn.execute(
            "SELECT ledger_tier, model_id, event_id, market_type, selection, "
            "json_extract(decision_payload_json, '$.market_quote_provenance'), "
            "json_extract(decision_payload_json, '$.market_quote_timestamp_valid'), "
            "json_extract(decision_payload_json, '$.market_quote_reconstructed') "
            "FROM ledger_records WHERE sport = 'ncaaf' AND created_at_utc >= '2026-08-01'"
        ).fetchall()
    finally:
        conn.close()
    keys: dict[tuple, bool] = {}
    for t, m, e, mt, s, prov, tv, rc in rows:
        k = (t, m, e, str(mt).lower(), str(s).lower())
        ok = (
            prov == "decision_time_executable_quote"
            and str(tv).lower() in ("true", "1")
            and str(rc).lower() not in ("true", "1")
        )
        keys[k] = keys.get(k, False) or ok
    by = Counter((k[0], k[1], v) for k, v in keys.items())
    return {
        "keys": len(keys),
        "with_verified_quote": sum(keys.values()),
        "without_verified_quote": len(keys) - sum(keys.values()),
        "by_tier_model": [
            {"tier": t, "model": m, "verified": v, "keys": n} for (t, m, v), n in sorted(by.items())
        ],
    }


def cmd_coverage(_: argparse.Namespace) -> int:
    ok, sha = rule_sha()
    if not ok:
        return 2
    prep = fw.Prep()
    frozen = frozen_states(prep)
    a_state = ArmState(prep.fit_a, frozen["v6"], frozen["heads"])
    pr_a = fc.arm_probs(prep.called, prep.fit_a)
    pos = {r["event_id"]: i for i, r in enumerate(prep.called)}
    keys = [k for k in key_rows(prep, per_model=False) if str(k["event_id"]) in pos]
    counts = {}
    for rule in MODEL_RULES:
        n = 0
        asks = []
        for k in keys:
            i = pos[str(k["event_id"])]
            if decide(rule, a_state, pr_a, i, prep.called[i], k, prep.closes.get(str(k["event_id"])) or {}):
                n += 1
                asks.append(float(k["ask"]) + float(fc.taker_fee(float(k["ask"]))))
        a = float(np.mean(asks)) if asks else 0.5275
        counts[rule] = {
            "label": RULE_LABELS[rule],
            "arm_A_bets_on_cohort_keys": n,
            "iid_roi_mde_pts": None
            if n < 2
            else round(100 * Z_MDE * math.sqrt(a * (1 - a)) / a / math.sqrt(n), 1),
        }
    served = Counter(
        f"{k['ledger_tier']}|{k['model_id']}|{k['market']}" for k in key_rows(prep, per_model=True)
    )
    out = {
        "id": "ncaaf-forward-pnl-coverage-261127",
        "as_of_utc": fw.now_iso(),
        "outcome_free": True,
        "rule_sha256": sha,
        "cohort_keys": len(keys),
        "cohort_keys_by_market": dict(Counter(k["market"] for k in keys)),
        "arm_A_bets": counts,
        "served_keys_usable": dict(sorted(served.items())),
        "quote_gap": quote_gap_counts(fc.runtime_paths().ledgers_db),
        "note": "ARM B bet counts need 2026 outcomes (its refits use settled games) and are not shown here",
    }
    nc.write_json(PNL_COVERAGE, out)
    print(json.dumps({k: out[k] for k in ("cohort_keys", "cohort_keys_by_market", "arm_A_bets")}, indent=1))
    print(json.dumps({k: v for k, v in out["quote_gap"].items() if k != "by_tier_model"}))
    return 0


# ================================================================================================ read / dryrun / card
def write(out_dir: Path, res: Mapping[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    nc.write_json(out_dir / PNL_RESULT.name, res)
    text = render(res)
    nc.assert_no_american_odds(text)
    (out_dir / PNL_CARD.name).write_text(text, encoding="utf-8", newline="\n")


def cmd_dryrun(args: argparse.Namespace) -> int:
    out = Path(args.out).resolve()
    if str(out).lower().startswith(str((REPO / "outputs").resolve()).lower()):
        return 2
    prep = fw.Prep()
    oc = fw.synthetic_outcomes(prep, args.seed)
    rng = np.random.default_rng(args.seed + 1000)
    scores = {e: {**v, "start_utc": prep.meta[e]["start_utc"]} for e, v in oc.items()}
    for r in prep.ledger:
        e = str(r["event_id"])
        if e not in scores and r.get("event_start_utc"):
            scores[e] = {
                "margin": float(round(rng.normal(3, 15))),
                "total": float(max(3, round(rng.normal(52, 14)))),
                "start_utc": r["event_start_utc"],
            }
    res = pipeline(prep, oc, scores, synthetic=True)
    write(out, res)
    print(json.dumps({"status": res["status"], "seconds": res["seconds"]}))
    return 0


def build_r1() -> dict[str, Any]:
    ok, sha = rule_sha()
    if not ok:
        raise SystemExit("addendum-2 sha mismatch")
    return {
        "id": "ncaaf-forward-addendum-2-retry-R1",
        "amends": {"addendum_2_sha256": sha},
        "failed_claim": {
            "read_log_entry_read_at_utc": "2026-11-27T20:28:07Z",
            "what_happened": "numpy ArrayMemoryError (17.4 MiB, shape 8719 x 262) inside the ARM B process pool "
            "(7 workers) while refitting the weekly v7.1 arms, before any PnL, bet decision or outcome statistic was "
            "computed or printed; only the traceback was seen",
        },
        "change": "ARM B process pool 7 -> 2 workers (pnl.ARM_B_WORKERS); nothing else",
        "read": "one read under this R1 sha (its own read_log entry); the addendum-2 entry stays as the failed claim",
    }


def r1_sha() -> tuple[bool, str]:
    r1 = json.loads(R1_PATH.read_text(encoding="utf-8"))
    sha = nc.canonical_sha256(r1)
    stamp = R1_SHA_PATH.read_text(encoding="utf-8").split()[0] if R1_SHA_PATH.exists() else ""
    return sha == stamp and r1["amends"]["addendum_2_sha256"] == rule_sha()[1], sha


def cmd_r1(_: argparse.Namespace) -> int:
    r = build_r1()
    nc.write_json(R1_PATH, r)
    sha = nc.canonical_sha256(r)
    R1_SHA_PATH.write_text(f"{sha}  {R1_PATH.name}" + chr(10), encoding="utf-8", newline=chr(10))
    print(sha)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    fc.require_opt_in(args.opt_in)
    sha = pin_guard()
    if R1_PATH.exists():  # the retry authorised by R1 claims its own single read
        ok_r1, sha_r1 = r1_sha()
        committed = fw._git("log", "-1", "--format=%H", "--", R1_PATH.relative_to(REPO).as_posix())
        dirty = fw._git(
            "status",
            "--porcelain",
            "--",
            R1_PATH.relative_to(REPO).as_posix(),
            R1_SHA_PATH.relative_to(REPO).as_posix(),
        )
        if not (ok_r1 and committed and not dirty):
            raise SystemExit("R1 not pinned / committed")
        sha = sha_r1
    prep = fw.Prep()
    entry = claim_read(sha)
    oc, o_audit = fc.forward_outcomes([r["event_id"] for r in prep.walk], opt_in=args.opt_in)
    scores, s_audit = fc.forward_scores(opt_in=args.opt_in)
    res = pipeline(prep, oc, scores, synthetic=False)
    res.update(rule_sha256=sha, read=entry, outcome_audit=o_audit, score_audit=s_audit)
    write(OUT, res)
    print(json.dumps({"status": res["status"], "seconds": res["seconds"]}))
    return 0


def _f(x: Any, nd: int = 1) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def _ci(s: Mapping[str, Any], key: str) -> str:
    c = s.get(key)
    return "n/a" if not c else f"[{c[0]:.1f}, {c[1]:.1f}]"


def row_of(label: str, arm: str, s: Mapping[str, Any]) -> str:
    if not s or s.get("n", 0) == 0:
        return f"| {label} | {arm} | 0 | | | | | | | |"
    w, lo, p = s["w_l_p"]
    return (
        f"| {label} | {arm} | {s['n']} | {w}-{lo}-{p} | {_f(s['units_net'], 2)} | {_f(s['roi_net_pct'])} | "
        f"{_f(s['roi_gross_pct'])} | {_ci(s, 'ci95_week_pct')} ({s.get('n_weeks')} wk) | "
        f"{_ci(s, 'ci95_game_pct')} | {_f(s.get('iid_roi_mde_pts'))} |"
    )


HEADER = (
    "| Rule | Arm | n bets | W-L-P | Units net | ROI net % | ROI gross % | 95% CI week | 95% CI game | "
    "ROI MDE pts |\n|---|---|---|---|---|---|---|---|---|---|"
)


def render(r: Mapping[str, Any]) -> str:
    L = [
        "# NCAAF 2026 PnL (descriptive, addendum-2)",
        "",
        (
            f"Synthetic: {r['synthetic']}. 1 unit flat per first-sighting key at the recovered Polymarket ask, net of "
            "the 0.07 p (1 - p) taker fee. Prices in percent or cents."
        ),
        "",
        (
            "## Model and feature rules on cohort keys (ARM A frozen through 2025 vs ARM B weekly refit; margin pmf "
            "held at ARM A in B)"
        ),
        "",
        HEADER,
    ]
    for v in r["model_rules"].values():
        L.append(row_of(v["label"], "A", v["A"]))
        L.append(row_of(v["label"], "B", v["B"]))
    L += [
        "",
        "## Paired A vs B (units)",
        "",
        (
            "| Rule | Both bet: n, A, B, B - A | Only A: n, units | Only B: n, units | Per key B - A total [95% CI "
            "week, per key] |"
        ),
        "|---|---|---|---|---|",
    ]
    for v in r["model_rules"].values():
        p = v["paired"]
        pk = p.get("per_key_B_minus_A") or {}
        ci = pk.get("ci95_week")
        L.append(
            f"| {v['label']} | {p['both']['n']}, {p['both']['units_A']:.2f}, {p['both']['units_B']:.2f}, "
            f"{p['both']['units_B_minus_A']:+.2f} | {p['only_A']['n']}, {p['only_A']['units']:.2f} | "
            f"{p['only_B']['n']}, {p['only_B']['units']:.2f} | {_f(pk.get('units_total'), 2)} "
            f"{'' if not ci else f'[{ci[0]:.3f}, {ci[1]:.3f}]'} |"
        )
    L += ["", "## Served baseline (each model's own first sightings, as actually bet)", "", HEADER]
    for s, v in r["served"].items():
        L.append(row_of(s.replace("|", " "), "served", v))
    L += ["", "## Structural rules (n > 0)", "", HEADER]
    for name, v in r["structural"].items():
        for arm, s in v.items():
            if arm == "paired" or not s or s.get("n", 0) == 0:
                continue
            L.append(row_of(name, arm, s))
    L += ["", "## Cumulative units by ISO week (net)", ""]
    for v in r["model_rules"].values():
        for arm in ("A", "B"):
            cu = v[arm].get("cumulative_units_by_week") or {}
            if cu:
                L.append(f"- {v['label']} {arm}: " + ", ".join(f"{k} {x:+.2f}" for k, x in cu.items()))
    for s, v in r["served"].items():
        cu = v.get("cumulative_units_by_week") or {}
        if cu and v["n"] >= 20:
            L.append(f"- served {s.replace('|', ' ')}: " + ", ".join(f"{k} {x:+.2f}" for k, x in cu.items()))
    L += ["", "## Not built for 2026 (no PnL)", ""] + [f"- {k}: {v}" for k, v in r["not_built"].items()]
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze-heads").set_defaults(fn=cmd_freeze_heads)
    sub.add_parser("rule").set_defaults(fn=cmd_rule)
    sub.add_parser("verify-pin").set_defaults(fn=cmd_verify_pin)
    sub.add_parser("r1").set_defaults(fn=cmd_r1)
    sub.add_parser("coverage").set_defaults(fn=cmd_coverage)
    d = sub.add_parser("dryrun")
    d.add_argument("--out", required=True)
    d.add_argument("--seed", type=int, default=7)
    d.set_defaults(fn=cmd_dryrun)
    r = sub.add_parser("run")
    r.add_argument("--opt-in", default=None)
    r.set_defaults(fn=cmd_run)
    a = ap.parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    raise SystemExit(main())
