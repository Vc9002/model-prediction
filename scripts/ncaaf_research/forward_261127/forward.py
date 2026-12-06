"""quick-261127-fwd-ncaaf-forward-read: forward read of the NCAAF phase-1 family on settled 2026-season games.

``freeze``      prior-season only: reproduce the phase-1 a_spread V6 beta calibrator (must match holdout.json), pin
                its coefficients, and run one ARM-B-style refit on <= 2024 scored on 2025 (timing + the per-row SDs
                that size the outcome-free A-vs-B MDE). Writes outputs/ncaaf/forward_261127/frozen_fit.json.
``rule``        writes the addendum rule_forward_261127.json and its canonical sha256 stamp (before any 2026 join).
``verify-pin``  recomputes the addendum sha256 and compares it with the stamp (exit 2 on mismatch).
``coverage``    OUTCOME-FREE coverage and MDE report for every family member and descriptive item.
``dryrun``      the whole read pipeline on SYNTHETIC 2026 outcomes into a scratch directory (no read log).
``run``         needs --opt-in <token>: pin guard -> ONE logged read -> shuffle gate -> family -> descriptives.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import forward_core as fc

nc = fc.nc
REPO = fc.REPO
OUT = REPO / "outputs" / "ncaaf" / "forward_261127"
DATA = nc.LAB_DIR / "forward"
FROZEN = OUT / "frozen_fit.json"
COVERAGE_JSON = OUT / "coverage.json"
COVERAGE_MD = OUT / "coverage.md"
RESULT_JSON = OUT / "forward_result.json"
CARD_MD = OUT / "forward_card.md"
READ_LOG = OUT / "read_log.jsonl"
RULE_PATH = HERE / "rule_forward_261127.json"
RULE_SHA_PATH = HERE / "rule_forward_261127.sha256"
A1_PATH = HERE / "rule_forward_261127_A1.json"
A1_SHA_PATH = HERE / "rule_forward_261127_A1.sha256"
A2_PATH = HERE / "rule_forward_261127_A2.json"
A2_SHA_PATH = HERE / "rule_forward_261127_A2.sha256"
PRECHECK = OUT / "precheck.json"
V5_2026_CACHE = DATA / "v5_2026.jsonl"
PHASE1_RULES = {
    "baseline": HERE.parent / "baseline_261127" / "rule_baseline_261127.json",
    "feature_lab": HERE.parent / "feature_lab_261127" / "rule_feature_lab_261127.json",
    "structural": HERE.parent / "structural_261127" / "rule_structural_261127.json",
}
PHASE1_V6_HOLDOUT = {"estimate": 0.008637484367749726, "n": 1642}
FEATURE_LAB_HOLDOUT = REPO / "outputs" / "ncaaf" / "feature_lab_261127" / "holdout.json"
STRUCTURAL_CARD = REPO / "outputs" / "ncaaf" / "structural_261127" / "structural_card.json"

ALPHA = 0.05
K = 2  # F1 V6-A confirmation + F2 ARM B vs ARM A on V6 cover Brier
PMF_MAXITER = 40
SHUFFLE_SEEDS = (101, 102, 103, 104, 105)
LEAK_SHARE = 0.10
MIN_N = 100
POWER_Z = 0.8416212335729143
SMALLEST_EFFECT = {"v6_brier": 0.0043, "mae_points": 0.25}


def _b():
    import baseline as b

    return b


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=False
    ).stdout.strip()


def now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def brier(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (np.asarray(p, float) - y) ** 2


# ================================================================================================ prior-season data
def prior_frame() -> tuple[Any, dict[str, dict[str, float]], dict[str, Any]]:
    """Phase-1 baseline export (prior seasons, outcome-free) + window + prior outcomes via join_outcomes."""
    import pandas as pd

    b = _b()
    df = pd.read_parquet(b.PARQUET)
    b.assert_outcome_free(df.columns)
    bounds = json.loads(PHASE1_RULES["baseline"].read_text(encoding="utf-8"))["split"]
    df["event_id"] = df["event_id"].astype(str)
    df["window"] = [nc.window_of(d, bounds) for d in df["eastern_date"]]
    outcomes, audit = nc.join_outcomes(df["event_id"].tolist())
    return df, outcomes, audit


def prior_walk() -> list[dict[str, Any]]:
    """Prior-season v7.1 walk rows (guarded copies; outcomes kept: all <= 2025) with kickoff and week label."""
    b = _b()
    kick = {str(r["event_id"]): r["start_utc"] for r in b.load_copy("v5_replay_rows")}
    rows = []
    for name in ("v71_walk", "v71_walk_holdout"):
        for r in b.load_copy(name):
            eid = str(r["event_id"])
            if eid in kick:
                rows.append({**r, "event_id": eid, "start_utc": kick[eid]})
    return rows


def a_x0() -> np.ndarray:
    pmf = fc.spec()["margin_pmf"]
    return np.array(list(pmf["sd_coef"]) + list(pmf["theta"]), dtype=float)


# ================================================================================================ freeze
def cmd_freeze(args: argparse.Namespace) -> int:
    import evaluate as ev

    t0 = time.time()
    b = _b()
    df, outcomes, join_audit = prior_frame()
    ym = np.array([outcomes[e]["margin"] for e in df["event_id"]], dtype=float)
    p0 = df["v71_p_home_cover"].to_numpy(float)
    res = ym - df["close_home_margin"].to_numpy(float)
    y = (res > 0).astype(float)
    ok = np.isfinite(res) & (res != 0) & np.isfinite(p0)
    tr = ok & (df["window"].to_numpy() == "train")
    ho = ok & (df["window"].to_numpy() == "holdout")
    cal = fc.fit_beta(p0[tr], y[tr])
    ev_cal = ev.fit_calibrator(p0[tr], y[tr], "beta")
    p1 = fc.apply_beta(cal, p0)
    max_dev = float(np.max(np.abs(ev_cal(p0[ok]) - p1[ok])))
    imp = brier(p0, y) - brier(p1, y)
    est, n_ho = float(imp[ho].mean()), int(ho.sum())
    repro = {
        "phase1_holdout_estimate": PHASE1_V6_HOLDOUT["estimate"],
        "phase1_holdout_n": PHASE1_V6_HOLDOUT["n"],
        "reproduced_estimate": est,
        "reproduced_n": n_ho,
        "abs_diff": abs(est - PHASE1_V6_HOLDOUT["estimate"]),
        "max_abs_dev_vs_evaluate_fit_calibrator": max_dev,
    }
    if n_ho != PHASE1_V6_HOLDOUT["n"] or abs(est - PHASE1_V6_HOLDOUT["estimate"]) > 1e-9 or max_dev > 1e-9:
        print(json.dumps(repro, indent=1), file=sys.stderr)
        print("STOP: the refit does not reproduce the phase-1 V6 holdout", file=sys.stderr)
        return 2
    # design effect of the phase-1 holdout: date-clustered bootstrap SE over the outcome-free iid formula
    d = p0[ho] - p1[ho]
    se_iid = float(np.sqrt(np.sum(d * d)) / n_ho)
    dist = fc.boot_dist(imp[ho], df["eastern_date"].to_numpy()[ho])
    deff_v6 = float(np.std(dist) / se_iid)

    # ARM B proxy: one refit on <= 2024 (all prior seasons then), scored on 2025 vs ARM A
    closes = b.espn_close()
    walk = prior_walk()
    fit_rows = [r for r in walk if int(r["season"]) <= 2024 and "no_call" not in r]
    score_rows = [r for r in walk if int(r["season"]) == 2025 and "no_call" not in r]
    tb = time.time()
    fit_b = fc.refit_arm(fit_rows, closes)
    secs_b = round(time.time() - tb, 1)
    fit_a = fc.arm_a()
    fit_a.cal = cal
    pa, pb = fc.arm_probs(score_rows, fit_a), fc.arm_probs(score_rows, fit_b)
    yms = np.array([float(r["margin"]) for r in score_rows])
    yts = np.array([float(r["total"]) for r in score_rows])
    weeks = np.array([f"{r['season']}-{r['week']}" for r in score_rows])
    dm = np.abs(yms - pa["mu"]) - np.abs(yms - pb["mu"])
    dt = np.abs(yts - pa["tot"]) - np.abs(yts - pb["tot"])
    ca = fc.home_cover_at_close(score_rows, pa, closes)
    cb = fc.home_cover_at_close(score_rows, pb, closes)
    hsl = np.array([(closes.get(r["event_id"]) or {}).get("hsl") for r in score_rows], dtype=float)
    rs = yms + hsl
    okv = np.isfinite(ca) & np.isfinite(cb) & np.isfinite(rs) & (rs != 0)
    yv = (rs > 0).astype(float)
    dv = brier(fc.apply_beta(cal, ca), yv) - brier(fc.apply_beta(fit_b.cal, cb), yv)

    def sd_deff(v: np.ndarray, lab: np.ndarray) -> dict[str, float]:
        sd = float(np.std(v, ddof=1))
        dist_w = fc.boot_dist(v, lab)
        return {
            "n": len(v),
            "mean": float(v.mean()),
            "sd_per_row": sd,
            "se_iid": sd / math.sqrt(len(v)),
            "se_week_cluster": float(np.std(dist_w)),
            "deff_week": float(np.std(dist_w)) / (sd / math.sqrt(len(v))),
            "n_week_clusters": len(np.unique(lab)),
        }

    proxy = {
        "fit": "ARM-B-style refit (stage 2, total SDs, V6 calibrator; margin pmf held at ARM A's) on every called "
        "walk row of seasons <= 2024; scored on the 2025 season (read before; prior-season)",
        "pmf_refit_timing_run": {
            "maxiter": 40,
            "x0": "ARM A fitted",
            "seconds": 318.0,
            "nit": 0,
            "note": "first freeze run 2026-11-27: the warm-started pmf MLE ended at its start "
            "point; so ARM B holds the pmf at ARM A's fit",
        },
        "fit_seconds": secs_b,
        "fit_info": fit_b.info,
        "fit_hash": fc.arm_fit_hash(fit_b),
        "margin_abs_err_A_minus_B": sd_deff(dm, weeks),
        "total_abs_err_A_minus_B": sd_deff(dt, weeks),
        "v6_brier_A_minus_B": sd_deff(dv[okv], weeks[okv]),
    }
    payload = {
        "id": "ncaaf-forward-frozen-fit-261127",
        "as_of_utc": now_iso(),
        "head": _git("rev-parse", "HEAD"),
        "v6_frozen_calibrator": {
            "method": "beta: logistic on [log p, -log(1-p)] (evaluate.fit_calibrator 'beta', LogisticRegression "
            "C=1e6 max_iter 500) of v7.1's push-excluded P(home cover) at the ESPN close; fit on the phase-1 train "
            "window (<= 2022-09-17) only",
            "coef_log_p": cal[0],
            "coef_neg_log_1mp": cal[1],
            "intercept": cal[2],
            "n_train": int(tr.sum()),
            "train_base_rate": float(y[tr].mean()),
            "fit_hash": nc.canonical_sha256(list(cal)),
            "reproduction": repro,
        },
        "phase1_holdout_design_effect": {
            "se_iid_outcome_free_formula": se_iid,
            "se_date_cluster_bootstrap": float(np.std(dist)),
            "deff": deff_v6,
            "formula": "per-row Brier improvement d = (p0^2 - p1^2) - 2y(p0 - p1); var at P(y)=0.5 is (p0 - p1)^2",
        },
        "arm_b_proxy_2025": proxy,
        "arm_a": {"spec": "outputs/ncaaf/cfb_v71_spec.json", "spec_sha256": nc.file_sha256(_b().V71_SPEC)},
        "seconds": round(time.time() - t0, 1),
        "prior_season_audit": nc.prior_season_audit({}, join_audit),
    }
    nc.write_result_json(FROZEN, payload)
    print(
        json.dumps(
            {k: payload[k] for k in ("v6_frozen_calibrator", "phase1_holdout_design_effect")}, indent=1
        )
    )
    print(json.dumps(proxy, indent=1))
    return 0


# ================================================================================================ addendum rule
def frozen() -> dict[str, Any]:
    return json.loads(FROZEN.read_text(encoding="utf-8"))


def mde_f1(p0: np.ndarray, p1: np.ndarray, deff: float) -> float:
    """Outcome-free MDE of the V6-A mean Brier improvement: per-row var at P(y)=0.5 is (p0 - p1)^2, scaled by the
    phase-1 holdout date-cluster design effect, one-sided at the Holm first step alpha / K, 80% power."""
    d = np.asarray(p0, float) - np.asarray(p1, float)
    if len(d) == 0:
        return math.inf
    return (fc.z(1 - ALPHA / K) + POWER_Z) * deff * float(np.sqrt(np.sum(d * d)) / len(d))


def mde_paired(n: int, proxy: Mapping[str, Any]) -> float:
    """Outcome-free MDE of an A-vs-B paired mean difference: the 2025 proxy's per-row SD and week-cluster design
    effect, two-sided at the Holm first step alpha / K, 80% power."""
    if n <= 0:
        return math.inf
    return (fc.z(1 - ALPHA / (2 * K)) + POWER_Z) * proxy["sd_per_row"] * proxy["deff_week"] / math.sqrt(n)


def build_rule() -> dict[str, Any]:
    fz = frozen()
    p1 = {
        k: {
            "path": str(p.relative_to(REPO).as_posix()),
            "sha256": p.with_suffix(".sha256").read_text(encoding="utf-8").split()[0],
        }
        for k, p in PHASE1_RULES.items()
    }
    cal = fz["v6_frozen_calibrator"]
    return {
        "id": "ncaaf-forward-addendum-rule-1",
        "plan": "quick-261127-fwd-ncaaf-forward-read (brief .planning/quick/261127-fwd-forward-read-2026-27/BRIEF.md)",
        "extends": p1,
        "operator": "verbatim 2026-11-27: 'NO IM TELLING U TO TEST ON 26-27 SETTLED GAMES' (the settled 2026 games "
        "are the intended forward test); ARM B added by the operator before any 2026 outcome join",
        "phase1_guard": "unchanged: ncaaf_common_261127 CURRENT_SEASON / KICKOFF_CUTOFF / join_outcomes / guard_path "
        "still refuse 2026; 2026 outcomes are read only by forward_core.forward_outcomes / forward_scores, which "
        f"raise ForwardOptInError without the token {fc.OPT_IN_TOKEN!r}",
        "cohort": {
            "season": fc.FORWARD_SEASON,
            "kickoff_from_utc": fc.COHORT_KICKOFF_FROM,
            "kickoff_to_utc_exclusive": fc.COHORT_KICKOFF_TO,
            "games": "2026 v5 replay rows (the v7.1 walk's cohort) in the kickoff window; v7.1 no-calls never scored",
            "close": "ESPN core-odds espn-lines-rule-1 'selected' line (phase-1 source) from espn_lines.jsonl, else "
            "espn_lines_20261114.jsonl, and only when fetched at or after kickoff + "
            f"{fc.CLOSE_FINAL_BUFFER_HOURS} h (a close, game final); no other line is substituted",
            "outcome_source": f"v5 replay rows ({fc.V5_REPLAY.relative_to(REPO).as_posix()}, sha256 prefix "
            f"{fc.V5_REPLAY_SHA_PREFIX}); cross-check and ledger grading from data/processed/ncaaf/games.jsonl "
            "(status completed, both scores present; a missing score is never 0)",
        },
        "frozen_fits": {
            "arm_a_v71": {
                "spec": fz["arm_a"]["spec"],
                "spec_sha256": fz["arm_a"]["spec_sha256"],
                "note": "stage 2 fit <= 2022-11-11, grid selected 2022-11-12..2024-11-14; not refit",
            },
            "v6_beta_calibrator": {
                k: cal[k]
                for k in (
                    "coef_log_p",
                    "coef_neg_log_1mp",
                    "intercept",
                    "n_train",
                    "train_base_rate",
                    "fit_hash",
                    "method",
                )
            },
            "v6_reproduction": cal["reproduction"],
            "frozen_fit_json_sha256": nc.file_sha256(FROZEN),
        },
        "K": K,
        "family": {
            "F1_v6_confirm": {
                "metric": "mean per-game cover Brier improvement of the frozen V6 beta calibration over raw v7.1 "
                "(ARM A) P(home cover) at the ESPN close; pushes excluded",
                "test": "one-sided, date-clustered bootstrap (4000, seed 17); p = (1 + #(boot <= 0)) / 4001",
                "verdict": "CONFIRMED-FORWARD if n >= 100 and Holm-adjusted p < 0.05; else INSUFFICIENT-N if n < 100 "
                "or the realised outcome-free MDE exceeds the phase-1 holdout estimate 0.0086375; else NOT-CONFIRMED",
                "label": "PROVISIONAL in every case (phase-1 holdout and the v7.1 holdout read already looked at "
                "these windows; the v7.1 holdout read of 2026-11-22 scored the same 2026 games' v7.1 margins)",
            },
            "F2_arm_b_vs_a": {
                "metric": "paired difference Brier(V6_A(p_A)) - Brier(V6_B(p_B)) at the ESPN close on the F1 rows "
                "(positive = ARM B better)",
                "test": "two-sided, week-clustered bootstrap (4000, seed 17) as the operator asked; a "
                "date-clustered interval is reported alongside",
                "verdict": "B-BETTER / A-BETTER if Holm-adjusted p < 0.05 (sign of the estimate); else INSUFFICIENT-N "
                f"if n < 100 or the outcome-free MDE exceeds {SMALLEST_EFFECT['v6_brier']} (half the phase-1 V6 "
                "effect, the smallest effect of interest); else NO-DIFFERENCE",
            },
            "holm": "Holm over the K = 2 p-values at alpha 0.05; a pre-pinned m = 4 sensitivity column adds the "
            "A-vs-B margin-MAE and total-MAE p-values (descriptive in the primary family)",
        },
        "arm_b": {
            "definition": "same v7.1 code (cfb_v71_fit.fit_stage2, cfb_v7_fit margin pmf objective and "
            "fit_total_sds), same combo cfbd_portal_m0.5_hl45, same walk features, same V6 beta calibrator code; "
            "refit once per 2026 ESPN week before that week's games on every called walk row of seasons <= 2025 "
            f"PLUS every 2026 called game whose kickoff + {fc.ARM_B_SETTLE_BUFFER_HOURS} h <= the week's decision "
            "time (the earliest decision_utc of the week); never on a game being scored",
            "margin_pmf": "held at ARM A's fitted SD model and key multipliers (deviation, pinned before the read): "
            f"a warm-started L-BFGS-B refit (maxiter {PMF_MAXITER}) of the 33-parameter MLE took 318 s on <= 2024 "
            "and ended at its start point (nit 0) in the timing run; ARM B therefore refits stage 2 (the margin and "
            "total means), the total bucket SDs and the V6 calibrator, not the pmf shape",
            "calibrator": "the refit's own P(home cover) at the ESPN close on every fit row with a close, pushes "
            "excluded",
            "cutoff_assertion": "forward_core.assert_settled_before raises ForwardLeakError when any fit game is not "
            "settled before the decision or a scored game is in the fit set",
            "confound": "ARM A's fits stop in 2022 (stage 2) / 2022-09-17 (V6). B - A mixes three extra prior "
            "seasons with the in-season refit; B0 (ARM B's pre-season refit on <= 2025 only, held fixed all season) "
            "is reported descriptively to split the two",
            "no_tuning": "no hyperparameter, threshold or grid choice on 2026 in either arm",
        },
        "descriptive": {
            "D1_mae": "v7.1 ARM A, ARM B, B0 and v5.2 (v5 engine mean; v5.2 changes only total probabilities) "
            "margin and total MAE vs the ESPN close on identical 2026 rows; paired differences, date-clustered 95% "
            "CI; A-vs-B MAE week-clustered with the F2 label rule at smallest effect "
            f"{SMALLEST_EFFECT['mae_points']} points (descriptive)",
            "D2_structural": "the 16 phase-1 structural rules with the card's frozen sides, c1_pmf_fit and the 0.5 "
            "dispersion cut; 52.75 cents all-in (C1: no-vig + 1 cent + fee); g5_vs_g5 is DATA-GAP (no 2026 CFBD "
            "games file, no conference proxy); postseason n is 0; n and iid MDE at alpha 0.05/16 reported",
            "D3_maker_taker": "phase-1 note carried unchanged",
            "D4_served_baseline": "first-sighting ledger rows (earliest per tier, model, event, market, selection) "
            "with a verified decision_time_executable_quote (polymarket_us, timestamp_valid 'True', reconstructed "
            "not 'True'); ask recovered from the snapshot record (digest match, within 0.6 cents of the stored "
            "price); full-game family only; graded from local scores; fee-netted ROI at ask + 0.07 p (1 - p); "
            "reported per tier and model_id, never pooled; clv_exclusions is NCAAB-only (a no-op here) and no CLV "
            "is used",
            "D5_arm_roi": "on first-sighting verified-quote spread and total keys in the cohort (earliest per "
            "event, market, selection over every model and tier): each arm's v7.1 probability for the selection at "
            "the row's line; bet when it exceeds ask + fee (raw), and for spreads also its V6 calibration (V6); "
            "paired per-opportunity return difference, week-clustered",
        },
        "shuffled_plumbing": {
            "definition": "phase-1 V6 shuffle: permute each arm's P(home cover) within Eastern date, apply that "
            "arm's calibrator, score against the frozen train base rate",
            "seeds": list(SHUFFLE_SEEDS),
            "stop": f"LEAK_SUSPECT (no family verdict) if more than {LEAK_SHARE:.0%} of the 10 (arm, seed) trials "
            "show a plain 95% lower bound above 0",
        },
        "read": "one logged read of 2026 outcomes (outputs/ncaaf/forward_261127/read_log.jsonl) per rule sha; a "
        "second read is refused",
        "price": "taker fee 0.07 x p x (1 - p); 51 cents + fee = 52.75 cents all-in break-even for spreads and totals "
        "(phase-1 verdict price); no rebate assumed; prices in percent or cents only",
        "smallest_effects": SMALLEST_EFFECT,
        "power": 0.8,
        "min_n": MIN_N,
    }


def build_a1() -> dict[str, Any]:
    ok, sha = rule_sha()
    if not ok:
        raise SystemExit("addendum sha mismatch")
    return {
        "id": "ncaaf-forward-addendum-rule-1-amendment-A1",
        "amends": {"path": RULE_PATH.relative_to(REPO).as_posix(), "sha256": sha},
        "pinned_before_any_2026_outcome_join": True,
        "change": {
            "shuffled_plumbing.definition": "derange each arm's P(home cover) within ESPN week (a random cyclic "
            "derangement: no row keeps its own value), apply that arm's calibrator, and score against a constant "
            "equal to the trial's own mean calibrated probability over the scored rows (outcome-free); ARM B's "
            "trials use their own seeds (201-205; ARM A keeps 101-105) so the 10 trials are independent; the stop "
            "rule (more than 10% of the 10 trials with a plain 95% lower bound above 0 -> LEAK_SUSPECT) is "
            "unchanged",
        },
        "dry_runs_behind_the_change": "synthetic outcomes only (v7.1 plus noise, so v7.1 IS informative there); "
        "no 2026 outcome was joined for any of them",
        "reason": "the synthetic-outcome dry run (no leak possible: outcomes drawn from v7.1 plus noise, then the "
        "probabilities permuted within date) passed 6 of 10 trials against the frozen train base rate (0.4926): "
        "when the scored cover share differs from the train base rate, any near-50% calibrated forecast beats "
        "that constant without any outcome information. Against the trial's own mean the statistic is "
        "2 cov(c, y) - var(c), which is negative in expectation when c carries no outcome information. With one "
        "shared permutation per seed the A and B trials are near-duplicates (their calibrators are similar "
        "monotone maps), so one chance pass counts twice (false-stop risk about 12% instead of about 3% for 2 of "
        "10 independent trials at 2.5% each); the second dry run showed exactly that (seed 101 passed in both "
        "arms, every other trial failed). A within-date permutation also leaves the 8 single-game dates and "
        "chance fixed points (about 53 of 764 rows) unshuffled, and those rows carry the real signal into the "
        "null (third set of dry runs: synthetic seeds 7, 8, 9 gave 1, 1 and 4 passes of 10); a within-week "
        "cyclic derangement has no fixed point",
        "verdict_clarification": {
            "F1": "NOT-CONFIRMED (not INSUFFICIENT-N) when n >= 100 and the plain 95% CI upper bound is below 0: a "
            "frozen V6 that significantly worsens the cover Brier is a read, not a lack of power"
        },
        "everything_else": "unchanged (family, K, alphas, other verdict rules, frozen fits, cohort, descriptive "
        "items)",
    }


def cmd_amend(args: argparse.Namespace) -> int:
    which = getattr(args, "which", "A1")
    obj, path, spath = (
        (build_a1(), A1_PATH, A1_SHA_PATH) if which == "A1" else (build_a2(), A2_PATH, A2_SHA_PATH)
    )
    nc.write_json(path, obj)
    sha = nc.canonical_sha256(obj)
    spath.write_text(f"{sha}  {path.name}\n", encoding="utf-8", newline="\n")
    print(sha)
    return 0


def build_a2() -> dict[str, Any]:
    ok, sha = rule_sha()
    ok_a1, sha_a1 = a1_sha()
    if not (ok and ok_a1):
        raise SystemExit("addendum or A1 sha mismatch")
    return {
        "id": "ncaaf-forward-addendum-rule-1-amendment-A2",
        "amends": {"addendum_sha256": sha, "a1_sha256": sha_a1},
        "pinned_before_any_2026_outcome_join": True,
        "change": {
            "D4_D5_contract": "grade each first-sighting row on the contract its recovered ask actually pays "
            "(snapshot side: spread long = team covers line, short = the other team covers -line; moneyline long = "
            "team wins; total = the Over / Under side at line), with home / away from the snapshot title 'Away vs. "
            "Home' checked against the ESPN canonical names (forward_core.name_match: qualifiers state / tech / "
            "A&M / compass / central / atlantic must agree, then a distinctive token, prefix or initialism). Rows "
            "whose snapshot event is not the ledger event (identity mismatch or unresolved) are excluded and "
            "counted; rows whose contract differs from the ledger selection / line (orientation disagree) are "
            "graded on the snapshot contract and counted. D5 keys opportunities on that contract",
            "D4_ci": "the 95% CI is shown only with at least 5 Eastern-date clusters",
            "B0_v6_brier": "descriptive: Brier(V6_A) - Brier(V6_B0) and Brier(V6_B0) - Brier(V6_B) on the F1 rows, "
            "week-clustered (splits the extra prior seasons from the in-season refit)",
            "robustness": "the family result is written to forward_result.partial.json before any descriptive "
            "block; a failing descriptive block records its error instead of aborting the read",
        },
        "outcome_free_precheck": {
            "file": PRECHECK.relative_to(REPO).as_posix(),
            "sha256": nc.file_sha256(PRECHECK),
            "summary": "no null outcome field in the 765 cohort rows (presence only); quote identity on 1,113 "
            "first sightings: 1,056 match and agree, 4 match with the contract on the other team (v2 2026-10-21; "
            "v5 / v6.2 / v7 on the 2026-11-22 Arizona at Kansas State spread), 25 wrong-event quotes (v3, "
            "2026-10-24 slate), 28 without a snapshot record; v7.1-vs-close alignment 2026 corr 0.941, mean "
            "|mu - close| 4.78 points vs phase-1 holdout 0.955 and 3.38",
        },
        "everything_else": "unchanged",
    }


def a2_sha() -> tuple[bool, str]:
    a2 = json.loads(A2_PATH.read_text(encoding="utf-8"))
    sha = nc.canonical_sha256(a2)
    stamp = A2_SHA_PATH.read_text(encoding="utf-8").split()[0] if A2_SHA_PATH.exists() else ""
    ok = (
        sha == stamp
        and a2["amends"]["addendum_sha256"] == rule_sha()[1]
        and a2["amends"]["a1_sha256"] == a1_sha()[1]
        and nc.file_sha256(PRECHECK) == a2["outcome_free_precheck"]["sha256"]
    )
    return ok, sha


def a1_sha() -> tuple[bool, str]:
    a1 = json.loads(A1_PATH.read_text(encoding="utf-8"))
    sha = nc.canonical_sha256(a1)
    stamp = A1_SHA_PATH.read_text(encoding="utf-8").split()[0] if A1_SHA_PATH.exists() else ""
    return sha == stamp and a1["amends"]["sha256"] == rule_sha()[1], sha


def rule_sha() -> tuple[bool, str]:
    sha = nc.canonical_sha256(json.loads(RULE_PATH.read_text(encoding="utf-8")))
    stamp = RULE_SHA_PATH.read_text(encoding="utf-8").split()[0] if RULE_SHA_PATH.exists() else ""
    return sha == stamp, sha


def cmd_rule(_: argparse.Namespace) -> int:
    rule = build_rule()
    nc.write_json(RULE_PATH, rule)
    sha = nc.canonical_sha256(rule)
    RULE_SHA_PATH.write_text(f"{sha}  {RULE_PATH.name}\n", encoding="utf-8", newline="\n")
    print(sha)
    return 0


def cmd_verify_pin(_: argparse.Namespace) -> int:
    ok, sha = rule_sha()
    print(("OK " if ok else "MISMATCH ") + sha)
    if A1_PATH.exists():
        ok_a1, sha_a1 = a1_sha()
        print(("OK A1 " if ok_a1 else "MISMATCH A1 ") + sha_a1)
        ok = ok and ok_a1
    if A2_PATH.exists():
        ok_a2, sha_a2 = a2_sha()
        print(("OK A2 " if ok_a2 else "MISMATCH A2 ") + sha_a2)
        ok = ok and ok_a2
    return 0 if ok else 2


def pin_guard() -> str:
    ok, sha = rule_sha()
    rel = RULE_PATH.relative_to(REPO).as_posix()
    commit = _git("log", "-1", "--format=%H", "--", rel)
    dirty = _git(
        "status",
        "--porcelain",
        "--",
        rel,
        RULE_SHA_PATH.relative_to(REPO).as_posix(),
        FROZEN.relative_to(REPO).as_posix(),
        COVERAGE_JSON.relative_to(REPO).as_posix(),
    )
    fz_ok = (
        nc.file_sha256(FROZEN)
        == json.loads(RULE_PATH.read_text(encoding="utf-8"))["frozen_fits"]["frozen_fit_json_sha256"]
    )
    cov_commit = _git("log", "-1", "--format=%H", "--", COVERAGE_JSON.relative_to(REPO).as_posix())
    ok_a1, _ = a1_sha()
    a1_commit = _git("log", "-1", "--format=%H", "--", A1_PATH.relative_to(REPO).as_posix())
    dirty += _git(
        "status",
        "--porcelain",
        "--",
        A1_PATH.relative_to(REPO).as_posix(),
        A1_SHA_PATH.relative_to(REPO).as_posix(),
    )
    ok_a2, _ = a2_sha()
    a2_commit = _git("log", "-1", "--format=%H", "--", A2_PATH.relative_to(REPO).as_posix())
    dirty += _git(
        "status",
        "--porcelain",
        "--",
        A2_PATH.relative_to(REPO).as_posix(),
        A2_SHA_PATH.relative_to(REPO).as_posix(),
        PRECHECK.relative_to(REPO).as_posix(),
    )
    ok = ok and ok_a1 and bool(a1_commit) and ok_a2 and bool(a2_commit)
    if not (ok and commit and cov_commit and not dirty and fz_ok):
        print(
            json.dumps(
                {
                    "sha_ok": ok,
                    "rule_committed": bool(commit),
                    "coverage_committed": bool(cov_commit),
                    "dirty": dirty,
                    "frozen_ok": fz_ok,
                }
            ),
            file=sys.stderr,
        )
        raise SystemExit(2)
    return sha


def read_log_has(sha: str, path: Path = READ_LOG) -> bool:
    if not path.exists():
        return False
    return any(
        ln.strip() and json.loads(ln).get("rule_sha256") == sha
        for ln in path.read_text(encoding="utf-8").splitlines()
    )


# ================================================================================================ outcome-free prep
def v5_2026(meta: Mapping[str, Mapping[str, Any]], workers: int = 6) -> dict[str, dict[str, float]]:
    """Served v5 engine means for the 2026 cohort (phase-1 ``baseline._v5_worker`` unchanged, no closes passed, so
    only mu / total are produced). Cached; outcome-free (the rows carry no margin or total)."""
    if V5_2026_CACHE.exists():
        return {r["event_id"]: r for r in fc._jsonl(V5_2026_CACHE)}
    rows = [dict(r) for r in meta.values()]
    for r in rows:
        if set(r) & fc.OUTCOME_KEYS:
            raise nc.PriorSeasonGuardError("outcome field in a 2026 v5 input row")
    chunks = [rows[i::workers] for i in range(workers)]
    out: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _, part in pool.map(_b()._v5_worker, [(2026 * 100 + i, c, {}) for i, c in enumerate(chunks)]):
            out.extend(part)
    out.sort(key=lambda x: x["event_id"])
    nc.write_jsonl(V5_2026_CACHE, out)
    return {r["event_id"]: r for r in out}


class Prep:
    """Outcome-free inputs of the read."""

    def __init__(self, with_ledger: bool = True) -> None:
        b = _b()
        fz = frozen()
        c = fz["v6_frozen_calibrator"]
        self.cal_a = (c["coef_log_p"], c["coef_neg_log_1mp"], c["intercept"])
        self.base_rate = c["train_base_rate"]
        self.deff_v6 = fz["phase1_holdout_design_effect"]["deff"]
        self.proxy = fz["arm_b_proxy_2025"]
        self.meta = fc.forward_meta()
        self.walk = fc.forward_walk()
        self.called = [r for r in self.walk if "no_call" not in r]
        self.closes, self.closes_audit = fc.forward_closes(self.meta)
        self.prior_closes = b.espn_close()
        self.fit_a = fc.arm_a()
        self.fit_a.cal = self.cal_a
        self.pa = fc.arm_probs(self.called, self.fit_a)
        self.ca = fc.home_cover_at_close(self.called, self.pa, self.closes)
        self.v5 = v5_2026(self.meta)
        self.cfbd = fc.cfbd_consensus_2026(fc.cfbd_lines_2026(self.meta))
        card = json.loads(STRUCTURAL_CARD.read_text(encoding="utf-8"))
        self.sides = card["sides"]
        # the card stores the C1 pmf fit without theta; the full fit is structural's PMF_CACHE for the same rule
        pmf_cache = json.loads(
            (nc.LAB_DIR / "structural" / "c1_consensus_pmf_fit.json").read_text(encoding="utf-8")
        )
        if (
            pmf_cache["rule_sha256"] != card["rule_sha256"]
            or pmf_cache["fit"]["sd_coef"] != card["c1_pmf_fit"]["sd_coef"]
        ):
            raise nc.PriorSeasonGuardError("C1 pmf cache does not match the structural card")
        self.c1_fit = pmf_cache["fit"]
        self.cut = float(card["low_liquidity_cut_points"])
        self.maker_taker = card["maker_vs_taker_finding"]
        self.ledger: list[dict[str, Any]] = []
        self.ask_counts: dict[str, Any] = {}
        if with_ledger:
            rp = fc.runtime_paths()
            self.ledger = fc.first_sightings(rp.ledgers_db)
            self.ask_counts = fc.recover_asks(self.ledger, Path(rp.runtime_root))

    def f1_rows(self) -> np.ndarray:
        return np.isfinite(self.ca)

    def week(self, r: Mapping[str, Any]) -> str:
        return f"{r['season']}-{int(r['week']):02d}"


def coverage(prep: Prep) -> dict[str, Any]:
    """Outcome-free coverage and MDE for every family member and descriptive item."""
    rows = prep.called
    f1 = prep.f1_rows()
    p0 = prep.ca[f1]
    p1 = fc.apply_beta(prep.cal_a, p0)
    kicks = sorted(r["start_utc"] for r in rows)
    wk = Counter(prep.week(r) for r, m in zip(rows, f1, strict=True) if m)
    n1 = int(f1.sum())
    m1 = mde_f1(p0, p1, prep.deff_v6)
    m2 = mde_paired(n1, prep.proxy["v6_brier_A_minus_B"])
    seg = segments(prep)
    r2_trig = 0
    for i, r in enumerate(rows):
        c = prep.closes.get(r["event_id"]) or {}
        if c.get("hsl") is not None and abs(prep.pa["mu"][i] + c["hsl"]) >= 3.0:
            r2_trig += 1
    hit_mde = fc.z(1 - 0.05 / 16) + POWER_Z
    struct = {}
    for name, m in seg.items():
        n_s = int(m.sum())
        struct[name] = {
            "lined_rows": n_s,
            "iid_hit_mde_pts": None
            if n_s == 0
            else round(100 * hit_mde * math.sqrt(0.5275 * 0.4725 / n_s), 2),
            "iid_roi_mde_pts": None
            if n_s == 0
            else round(100 * hit_mde * math.sqrt(0.5275 * 0.4725 / n_s) / 0.5275, 2),
        }
    c1 = c1_inputs(prep)
    led = Counter(
        (r["ledger_tier"], r["model_id"], r["market_type"], r.get("family", "no_record"), "ask" in r)
        for r in prep.ledger
    )
    in_cohort = sum(1 for r in prep.ledger if str(r["event_id"]) in prep.meta)
    return {
        "id": "ncaaf-forward-coverage-261127",
        "as_of_utc": now_iso(),
        "outcome_free": True,
        "cohort": {
            "v5_rows_2026": len(prep.meta),
            "v71_walk_rows_2026": len(prep.walk),
            "v71_called": len(rows),
            "v71_no_call": len(prep.walk) - len(rows),
            "kickoff_range": [kicks[0], kicks[-1]] if kicks else None,
            "espn_close_audit": prep.closes_audit,
            "closes_kept": len(prep.closes),
        },
        "F1_v6_confirm": {
            "n_candidate_rows": n1,
            "note": "pushes are excluded at scoring (they need the outcome), so the scored n is at most this",
            "rows_per_week": dict(sorted(wk.items())),
            "mean_abs_shift_pts": float(np.mean(np.abs(p0 - p1)) * 100) if n1 else None,
            "mde_brier": m1,
            "reference_phase1_estimate": PHASE1_V6_HOLDOUT["estimate"],
            "expected_label_if_not_significant": "INSUFFICIENT-N"
            if (n1 < MIN_N or m1 > PHASE1_V6_HOLDOUT["estimate"])
            else "NOT-CONFIRMED",
        },
        "F2_arm_b_vs_a": {
            "n_candidate_rows": n1,
            "n_week_clusters": len(wk),
            "mde_brier": m2,
            "smallest_effect": SMALLEST_EFFECT["v6_brier"],
            "proxy": prep.proxy["v6_brier_A_minus_B"],
            "expected_label_if_not_significant": "INSUFFICIENT-N"
            if (n1 < MIN_N or m2 > SMALLEST_EFFECT["v6_brier"])
            else "NO-DIFFERENCE",
        },
        "D1_mae": {
            "rows_called_with_close_spread": int(
                sum(1 for r in rows if (prep.closes.get(r["event_id"]) or {}).get("hsl") is not None)
            ),
            "rows_called_with_close_total": int(
                sum(1 for r in rows if (prep.closes.get(r["event_id"]) or {}).get("total") is not None)
            ),
            "v5_engine_rows": sum(1 for e in prep.meta if (prep.v5.get(e) or {}).get("v5_mu") is not None),
            "mde_A_vs_B_margin_mae": mde_paired(n1, prep.proxy["margin_abs_err_A_minus_B"]),
            "mde_A_vs_B_total_mae": mde_paired(n1, prep.proxy["total_abs_err_A_minus_B"]),
            "smallest_effect_points": SMALLEST_EFFECT["mae_points"],
        },
        "D2_structural": {
            "segments": struct,
            "g5_vs_g5": "DATA-GAP (no 2026 CFBD games file; no conference proxy)",
            "R2_triggers_v71_3pts": r2_trig,
            "C1": {"eligible": int(c1["eligible"].sum()), "triggered": int(c1["triggered"].sum())},
        },
        "D4_D5_ledger": {
            "first_sighting_keys": [
                {
                    "tier": k[0],
                    "model": k[1],
                    "market": k[2],
                    "family": k[3],
                    "ask_recovered": k[4],
                    "keys": v,
                }
                for k, v in sorted(led.items())
            ],
            "ask_recovery": prep.ask_counts,
            "keys_in_cohort": in_cohort,
        },
    }


def segments(prep: Prep, market: str = "spread") -> dict[str, np.ndarray]:
    """Phase-1 structural segments on every 2026 walk row (R1 is model-free, so v7.1 no-calls count), lined with
    an ESPN close for ``market``."""
    rows = prep.walk
    key = "hsl" if market == "spread" else "total"
    lined = np.array([(prep.closes.get(r["event_id"]) or {}).get(key) is not None for r in rows])
    fcs = np.array([bool(prep.meta[r["event_id"]].get("is_fcs")) for r in rows])
    week = np.array([int(r["week"]) for r in rows])
    disp = np.array(
        [(prep.cfbd.get(r["event_id"]) or {}).get("dispersion", np.nan) for r in rows], dtype=float
    )
    post = np.zeros(len(rows), bool)  # no 2026 postseason game is in the cohort
    return {
        "fbs_vs_fcs": lined & fcs,
        "weeks_0_4": lined & (week <= 4) & ~post,
        "postseason": lined & post,
        "low_liquidity": lined & (disp > prep.cut),
    }


def c1_inputs(prep: Prep) -> dict[str, np.ndarray]:
    import structural as st

    v7, _ = fc.v71()
    rows = prep.walk
    cm = np.array([(prep.cfbd.get(r["event_id"]) or {}).get("margin", np.nan) for r in rows], dtype=float)
    ct = np.array([(prep.cfbd.get(r["event_id"]) or {}).get("total", np.nan) for r in rows], dtype=float)
    ml = np.array(
        [(prep.cfbd.get(r["event_id"]) or {}).get("ml_novig_home", np.nan) for r in rows], dtype=float
    )
    g = np.array([min(r.get("home_games", 0), r.get("away_games", 0)) for r in rows], dtype=float)
    early = (g < v7.EARLY_GAMES).astype(float)  # no-call (no history) -> early, as in phase 1
    fcs = np.array([float(bool(prep.meta[r["event_id"]].get("is_fcs"))) for r in rows])
    elig = np.isfinite(cm) & np.isfinite(ct) & np.isfinite(ml)
    ps = np.full(len(rows), np.nan)
    if elig.any():
        ps[elig] = st.spread_implied_home_win(cm[elig], ct[elig], early[elig], fcs[elig], prep.c1_fit)
    gap = ps - ml
    return {"eligible": elig, "p_spread": ps, "ml": ml, "triggered": elig & (np.abs(gap) >= st.C1_GAP)}


def render_coverage(cov: Mapping[str, Any]) -> str:
    f1, f2, d1, d2 = cov["F1_v6_confirm"], cov["F2_arm_b_vs_a"], cov["D1_mae"], cov["D2_structural"]
    L = [
        "# NCAAF forward read: outcome-free coverage and MDE (quick-261127-fwd-ncaaf-forward-read)",
        "",
        (
            f"Written {cov['as_of_utc']} BEFORE any 2026 outcome was joined. No margin, total, score, result or pnl "
            "field of a 2026 game was read for this file."
        ),
        "",
        "## Cohort",
        "",
        (
            f"- 2026 games in the window: {cov['cohort']['v5_rows_2026']} (v7.1 walk rows {cov['cohort']['v71_walk_rows_2026']}, "
            f"called {cov['cohort']['v71_called']}, no-call {cov['cohort']['v71_no_call']}); kickoffs "
            f"{cov['cohort']['kickoff_range'][0]} to {cov['cohort']['kickoff_range'][1]}."
        ),
        f"- ESPN closes kept (fetched at or after kickoff + 5 h): {cov['cohort']['closes_kept']}. Per file: "
        + "; ".join(
            f"{k}: {v['kept']} kept of {v['rows_2026']}, {v['not_final_at_fetch']} not final at fetch"
            for k, v in cov["cohort"]["espn_close_audit"].items()
        )
        + ".",
        "",
        "## Family (K = 2, Holm)",
        "",
        "| Member | n candidate rows | MDE at alpha / K, 80% power | Reference | Label if not significant |",
        "|---|---|---|---|---|",
        (
            f"| F1 V6-A confirmation (cover Brier improvement) | {f1['n_candidate_rows']} | {f1['mde_brier']:.4f} | "
            f"phase-1 holdout {f1['reference_phase1_estimate']:.4f} | {f1['expected_label_if_not_significant']} |"
        ),
        (
            f"| F2 ARM B vs ARM A (V6 cover Brier, paired) | {f2['n_candidate_rows']} ({f2['n_week_clusters']} weeks) | "
            f"{f2['mde_brier']:.4f} | smallest effect {f2['smallest_effect']} | {f2['expected_label_if_not_significant']} |"
        ),
        "",
        f"F1: the frozen V6 moves v7.1's cover probability by {f1['mean_abs_shift_pts']:.2f} points on average. Rows "
        "per week: " + ", ".join(f"{k} {v}" for k, v in f1["rows_per_week"].items()) + ".",
        "",
        (
            "F2's MDE uses the 2025 proxy (one ARM-B-style refit on <= 2024 scored on 2025, prior-season): per-row SD "
            f"{f2['proxy']['sd_per_row']:.4f}, week-cluster design effect {f2['proxy']['deff_week']:.2f}."
        ),
        "",
        "## Descriptive coverage",
        "",
        (
            f"- D1 MAE: called rows with an ESPN close spread {d1['rows_called_with_close_spread']}, total "
            f"{d1['rows_called_with_close_total']}; v5 engine rows {d1['v5_engine_rows']}. A-vs-B MDE: margin MAE "
            f"{d1['mde_A_vs_B_margin_mae']:.3f} points, total MAE {d1['mde_A_vs_B_total_mae']:.3f} points (smallest "
            f"effect {d1['smallest_effect_points']})."
        ),
        "- D2 structural (lined 2026 rows; iid MDE at alpha 0.05/16, 80% power, at 52.75 cents all-in):",
    ]
    for k, v in d2["segments"].items():
        L.append(
            f"  - {k}: n {v['lined_rows']}, hit-rate MDE {v['iid_hit_mde_pts']} points, ROI MDE "
            f"{v['iid_roi_mde_pts']} points"
        )
    L += [
        f"  - g5_vs_g5: {d2['g5_vs_g5']}",
        (
            f"  - R2 (|v7.1 - close| >= 3 points) triggers: {d2['R2_triggers_v71_3pts']}; C1 eligible "
            f"{d2['C1']['eligible']}, triggered {d2['C1']['triggered']}."
        ),
        (
            f"- D4/D5 ledger first sightings: {cov['D4_D5_ledger']['ask_recovery']}; keys on cohort events "
            f"{cov['D4_D5_ledger']['keys_in_cohort']}."
        ),
        "",
        "| Tier | Model | Market | Family | Ask recovered | Keys |",
        "|---|---|---|---|---|---|",
    ]
    for r in cov["D4_D5_ledger"]["first_sighting_keys"]:
        L.append(
            f"| {r['tier']} | {r['model']} | {r['market']} | {r['family']} | {r['ask_recovered']} | {r['keys']} |"
        )
    text = "\n".join(L) + "\n"
    nc.assert_no_american_odds(text)
    return text


def cmd_coverage(_: argparse.Namespace) -> int:
    ok, _sha = rule_sha()
    if not ok:
        print("addendum sha mismatch", file=sys.stderr)
        return 2
    prep = Prep()
    cov = coverage(prep)
    cov["rule_sha256"] = _sha
    nc.write_json(COVERAGE_JSON, cov)
    COVERAGE_MD.write_text(render_coverage(cov), encoding="utf-8", newline="\n")
    print(json.dumps({k: cov[k] for k in ("F1_v6_confirm", "F2_arm_b_vs_a")}, indent=1, default=str))
    return 0


# ================================================================================================ the read
def _week_fit(args: tuple[str, str, list[dict[str, Any]], list[str], dict[str, Any]]) -> tuple[str, Any]:
    """One ARM B refit (a top-level function for the Windows spawn pool): prior seasons plus the 2026 games
    settled strictly before the week's decision time, never a scored game."""
    label, decision_iso, cur_rows, scored_ids, closes_2026 = args
    decision = fc._kick(decision_iso)
    fit_cur = fc.select_fit_rows(cur_rows, decision)
    fc.assert_settled_before(
        [fc._kick(r["start_utc"]) for r in fit_cur], decision, scored_ids, [r["event_id"] for r in fit_cur]
    )
    closes = {**_b().espn_close(), **closes_2026}
    fit = fc.refit_arm(prior_walk() + fit_cur, closes)
    fit.info = {
        **(fit.info or {}),
        "decision_utc": decision_iso,
        "n_fit_2026": len(fit_cur),
        "fit_hash": fc.arm_fit_hash(fit),
    }
    return label, fit


def arm_b(prep: Prep, cur: list[dict[str, Any]], workers: int = 7) -> tuple[dict[str, Any], dict[str, Any]]:
    """Weekly ARM B fits and B0 (pre-season refit, no 2026 game). Returns (fits by week label, B0 fit)."""
    by_week: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in cur:
        by_week[prep.week(r)].append(r)
    dec = {w: min(r["decision_utc"] for r in rs) for w, rs in by_week.items()}
    jobs = [(w, dec[w], cur, [r["event_id"] for r in by_week[w]], prep.closes) for w in sorted(by_week)]
    jobs.append(("B0", fc.COHORT_KICKOFF_FROM, cur, [], prep.closes))
    fits: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for label, fit in pool.map(_week_fit, jobs):
            fits[label] = fit
    b0 = fits.pop("B0")
    if b0.info["n_fit_2026"] != 0:
        raise fc.ForwardLeakError("B0 holds a 2026 game")
    return fits, b0


def arm_arrays(prep: Prep, fits: Mapping[str, Any] | None, b0: Any | None) -> dict[str, np.ndarray]:
    """mu, total, P(home cover) at the close, calibrated cover, and per-row pmfs for an arm over prep.called.
    ``fits`` None -> ARM A; ``b0`` -> B0 for every row; else the row's week fit."""
    rows = prep.called
    n = len(rows)
    out = {
        "mu": np.full(n, np.nan),
        "tot": np.full(n, np.nan),
        "pc": np.full(n, np.nan),
        "pcal": np.full(n, np.nan),
    }
    pmfs: list[Any] = [None] * n
    tpmfs: list[Any] = [None] * n
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups["A" if fits is None and b0 is None else ("B0" if b0 is not None else prep.week(r))].append(i)
    for g, idx in groups.items():
        fit = prep.fit_a if g == "A" else (b0 if g == "B0" else fits[g])  # type: ignore[index]
        sub = [rows[i] for i in idx]
        pr = fc.arm_probs(sub, fit)
        pc = fc.home_cover_at_close(sub, pr, prep.closes)
        out["mu"][idx], out["tot"][idx], out["pc"][idx] = pr["mu"], pr["tot"], pc
        out["pcal"][idx] = np.where(
            np.isfinite(pc), fc.apply_beta(fit.cal, np.nan_to_num(pc, nan=0.5)), np.nan
        )
        for j, i in enumerate(idx):
            pmfs[i], tpmfs[i] = pr["pmf"][j], pr["tpmf"][j]
    out["pmf"], out["tpmf"] = pmfs, tpmfs  # type: ignore[assignment]
    return out


def label_pair(est: float, p_adj: float, n: int, mde: float, smallest: float) -> str:
    if n >= MIN_N and p_adj < ALPHA:
        return "B-BETTER" if est > 0 else "A-BETTER"
    if n < MIN_N or mde > smallest:
        return "INSUFFICIENT-N"
    return "NO-DIFFERENCE"


def within_week_derangement(weeks: np.ndarray, ok: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A1: a random cyclic derangement of the ``ok`` rows within each ESPN week (no row keeps its own value). A
    within-date permutation leaves single-game dates and chance fixed points unshuffled (about 7% of 2026 rows),
    and those rows carry the real signal into the null."""
    perm = np.arange(len(weeks))
    for w in np.unique(weeks[ok]):
        ix = np.where(ok & (weeks == w))[0]
        if len(ix) < 2:
            continue
        order = rng.permutation(ix)
        perm[order] = np.roll(order, -1)
    return perm


def shuffle_gate(
    prep: Prep,
    arms: Mapping[str, Mapping[str, np.ndarray]],
    fits: Mapping[str, Any],
    y: np.ndarray,
    ok: np.ndarray,
    dates: np.ndarray,
    weeks: np.ndarray,
) -> dict[str, Any]:
    trials = []
    rows = prep.called
    for arm in ("A", "B"):
        pc = arms[arm]["pc"]
        for base_seed in SHUFFLE_SEEDS:
            seed = base_seed if arm == "A" else base_seed + 100  # A1: independent permutations per arm
            rng = np.random.default_rng(seed)
            pp = pc[within_week_derangement(weeks, ok, rng)]
            if arm == "A":
                cal = fc.apply_beta(prep.cal_a, np.nan_to_num(pp, nan=0.5))
            else:
                cal = np.array(
                    [
                        fc.apply_beta(fits[prep.week(r)].cal, np.array([q]))[0] if np.isfinite(q) else np.nan
                        for r, q in zip(rows, pp, strict=True)
                    ]
                )
            # amendment A1: the reference is the trial's own mean calibrated probability (outcome-free), not the
            # frozen train base rate, whose drift alone passes a leak-free shuffle (synthetic dry run: 6 of 10)
            ref = float(np.mean(cal[ok]))
            imp = brier(np.full(len(y), ref), y) - brier(cal, y)
            s = fc.summarise(imp[ok], dates[ok], two_sided=False, alpha=0.025)
            trials.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "estimate": s["estimate"],
                    "lower95": s["lower_bound_at_alpha"],
                    "pass": s["lower_bound_at_alpha"] > 0,
                }
            )
    share = sum(t["pass"] for t in trials) / len(trials)
    return {"trials": trials, "pass_share": share, "status": "LEAK_SUSPECT" if share > LEAK_SHARE else "OK"}


def mae_block(y: np.ndarray, preds: Mapping[str, np.ndarray], dates: np.ndarray) -> dict[str, Any]:
    ok = np.isfinite(y)
    for v in preds.values():
        ok &= np.isfinite(v)
    out: dict[str, Any] = {"n": int(ok.sum())}
    if not ok.any():
        return out
    err = {k: np.abs(y[ok] - v[ok]) for k, v in preds.items()}
    out["mae"] = {k: float(e.mean()) for k, e in err.items()}
    pairs = [("v52", "A"), ("A", "close"), ("v52", "close"), ("A", "B"), ("A", "B0"), ("B", "close")]
    out["paired_ci95_date_cluster"] = {}
    for a, b in pairs:
        if a in err and b in err:
            s = fc.summarise(err[a] - err[b], dates[ok], two_sided=True, alpha=0.05)
            out["paired_ci95_date_cluster"][f"{a}_minus_{b}"] = {"estimate": s["estimate"], "ci95": s["ci95"]}
    return out


def structural_block(
    prep: Prep, ym: np.ndarray, yt: np.ndarray, mu_a: np.ndarray, dates: np.ndarray
) -> dict[str, Any]:
    """The 16 phase-1 structural rules on the 2026 rows (descriptive), frozen sides / pmf / cut."""
    import structural as st

    rows = prep.walk
    hsl = np.array([(prep.closes.get(r["event_id"]) or {}).get("hsl", np.nan) for r in rows], dtype=float)
    tcl = np.array([(prep.closes.get(r["event_id"]) or {}).get("total", np.nan) for r in rows], dtype=float)
    hsl = np.where(np.equal(hsl, None), np.nan, hsl).astype(float)
    tcl = np.where(np.equal(tcl, None), np.nan, tcl).astype(float)
    cm = -hsl
    price = 0.5 + nc.VERDICT_PREMIUM
    alpha = 0.05 / 16
    zz = fc.z(1 - alpha) + POWER_Z
    seg_s, seg_t = segments(prep, "spread"), segments(prep, "total")

    def stats(won: np.ndarray, cost: np.ndarray, d: np.ndarray) -> dict[str, Any]:
        n = len(won)
        if n == 0:
            return {"n_bets": 0, "verdict": "INSUFFICIENT-N"}
        r = np.where(won, 1.0 / cost, 0.0) - 1.0
        s = fc.summarise(r, d, two_sided=False, alpha=alpha)
        a = float(np.mean(cost))
        mde_roi = 100 * zz * math.sqrt(a * (1 - a) / n) / a
        verdict = (
            "INSUFFICIENT-N"
            if n < MIN_N
            else "POSITIVE-DESCRIPTIVE"
            if s["lower_bound_at_alpha"] > 0
            else "NO-GO-DESCRIPTIVE"
        )
        return {
            "n_bets": n,
            "hit_pct": 100 * float(np.mean(won)),
            "all_in_cents": 100 * a,
            "roi_pct": 100 * s["estimate"],
            "ci95_pct": [100 * x for x in s["ci95"]],
            "lower_bound_pct_at_0.05_16": 100 * s["lower_bound_at_alpha"],
            "iid_roi_mde_pts": mde_roi,
            "verdict": verdict,
        }

    out: dict[str, Any] = {}
    cost_st = price + float(st.fee(price))
    for segname in st.SEGMENTS:
        for market in ("spread", "total"):
            name = f"R1_{market}_{segname}"
            if segname == "g5_vs_g5":
                out[name] = {"verdict": "DATA-GAP", "reason": "no 2026 CFBD games file (conference)"}
                continue
            side = 1 if prep.sides[segname][market]["side"] in ("favourite", "over") else -1
            m = (seg_s if market == "spread" else seg_t)[segname]
            res = st.fav_residual(ym, cm) if market == "spread" else yt - tcl
            g, won = st.side_bets(np.where(m, res, np.nan), side)
            out[name] = {
                "side": prep.sides[segname][market]["side"],
                **stats(won, np.full(len(won), cost_st), dates[g]),
            }
    for segname in st.SEGMENTS:
        name = f"R2_spread_{segname}"
        if segname == "g5_vs_g5":
            out[name] = {"verdict": "DATA-GAP", "reason": "no 2026 CFBD games file (conference)"}
            continue
        m = seg_s[segname] & np.isfinite(mu_a)
        g, won = st.r2_bets(np.where(m, ym, np.nan), np.where(m, cm, np.nan), np.where(m, mu_a, np.nan))
        out[name] = stats(won, np.full(len(won), cost_st), dates[g])
    c1 = c1_inputs(prep)
    elig = c1["eligible"]
    bet, won, fair, counts = st.c1_bets(
        np.where(elig, c1["p_spread"], np.nan), np.where(elig, c1["ml"], np.nan), ym > 0
    )
    paid = fair + nc.VERDICT_PREMIUM
    out["C1_ml_vs_spread"] = {"counts": counts, **stats(won, paid + st.fee(paid), dates[bet])}
    return out


def ledger_block(prep: Prep, scores: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """D4: fee-netted ROI of the served first-sighting rows per tier and model_id (never pooled)."""
    groups: dict[tuple, list[tuple[bool, float, str]]] = defaultdict(list)
    skipped: Counter = Counter()
    for r in prep.ledger:
        if "ask" not in r:
            skipped["ask_unrecovered"] += 1
            continue
        fam = str(r.get("family", ""))
        if not fam.endswith(":full"):
            skipped[f"family_{fam or 'unknown'}"] += 1
            continue
        if r.get("identity") != "match" or r.get("contract") is None:
            skipped[f"identity_{r.get('identity', 'unknown')}"] += 1  # A2: wrong-event or unresolved quote
            continue
        sc = scores.get(str(r["event_id"]))
        if sc is None:
            skipped["no_final_score"] += 1
            continue
        if r.get("orientation") == "disagree":
            skipped["graded_on_snapshot_contract_orientation_disagree"] += 1
        w = fc.grade_contract(
            r["contract"], str(r["market_type"]).lower(), sc
        )  # A2: the contract the ask pays
        if w is None:
            skipped["push_or_unparsed"] += 1
            continue
        d = nc.eastern_date(sc["start_utc"])
        groups[(r["ledger_tier"], r["model_id"], str(r["market_type"]).lower())].append(
            (w, float(r["ask"]), d)
        )
    rows = []
    for (tier, model, mt), g in sorted(groups.items()):
        won = np.array([x[0] for x in g])
        ask = np.array([x[1] for x in g])
        d = np.array([x[2] for x in g])
        ret = fc.roi_returns(won, ask)
        s = fc.summarise(ret, d, two_sided=True, alpha=0.05)
        rows.append(
            {
                "tier": tier,
                "model": model,
                "market": mt,
                "n_bets": len(g),
                "hit_pct": 100 * won.mean(),
                "mean_ask_cents": 100 * ask.mean(),
                "mean_all_in_cents": 100 * float(np.mean(ask + fc.taker_fee(ask))),
                "roi_pct": 100 * s["estimate"],
                "ci95_pct": [100 * x for x in s["ci95"]],
                "n_dates": s["n_clusters"],
            }
        )
    return {"rows": rows, "skipped": dict(skipped)}


def arm_roi_block(
    prep: Prep,
    arms: Mapping[str, Mapping[str, Any]],
    fits: Mapping[str, Any],
    outcomes: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    """D5: each arm's v7.1 probability for the selection at the row's line on first-sighting verified-quote
    spread / total keys in the cohort; bet when above ask + fee. Paired per-opportunity return difference."""
    idx = {r["event_id"]: i for i, r in enumerate(prep.called)}
    best: dict[tuple, dict[str, Any]] = {}
    for r in prep.ledger:
        eid = str(r["event_id"])
        mt = str(r["market_type"]).lower()
        if mt not in ("spread", "total") or eid not in idx or "ask" not in r:
            continue
        if not str(r.get("family", "")).endswith(":full"):
            continue
        if r.get("identity") != "match" or r.get("contract") is None:
            continue
        key = (eid, mt, str(r["contract"][0]))
        if key not in best or str(r["created_at_utc"]) < str(best[key]["created_at_utc"]):
            best[key] = r
    recs: list[dict[str, Any]] = []
    for (eid, mt, sel), r in sorted(best.items()):
        i = idx[eid]
        row = prep.called[i]
        w = fc.grade_contract(r["contract"], mt, outcomes[eid])
        if w is None:
            continue
        line, ask = float(r["contract"][1]), float(r["ask"])
        hurdle = ask + float(fc.taker_fee(ask))
        rec: dict[str, Any] = {
            "event_id": eid,
            "market": mt,
            "won": w,
            "ask": ask,
            "week": prep.week(row),
            "date": nc.eastern_date(row["start_utc"]),
        }
        for arm in ("A", "B"):
            fit = prep.fit_a if arm == "A" else fits[prep.week(row)]
            if mt == "spread":
                hm = -line if sel == "home" else line
                p_home = fc.cover_prob(arms[arm]["pmf"][i], hm, "home")
                p = p_home if sel == "home" else 1.0 - p_home
                ph_cal = float(fc.apply_beta(fit.cal, np.array([p_home]))[0])
                pv6 = ph_cal if sel == "home" else 1.0 - ph_cal
            else:
                p = fc.over_prob(arms[arm]["tpmf"][i], line, sel)
                pv6 = math.nan
            rec[f"p_{arm}"], rec[f"pv6_{arm}"] = p, pv6
            rec[f"bet_{arm}"] = bool(np.isfinite(p) and p > hurdle)
            rec[f"betv6_{arm}"] = bool(np.isfinite(pv6) and pv6 > hurdle)
        recs.append(rec)
    out: dict[str, Any] = {"opportunities": len(recs)}
    for rule in ("bet", "betv6"):
        for mt in ("spread", "total"):
            if rule == "betv6" and mt == "total":
                continue
            sub = [x for x in recs if x["market"] == mt]
            blk: dict[str, Any] = {"opportunities": len(sub)}
            per: dict[str, np.ndarray] = {}
            for arm in ("A", "B"):
                b = np.array([x[f"{rule}_{arm}"] for x in sub], dtype=bool)
                won = np.array([x["won"] for x in sub], dtype=bool)
                ask = np.array([x["ask"] for x in sub], dtype=float)
                ret = np.where(b, fc.roi_returns(won, ask), 0.0) if len(sub) else np.zeros(0)
                per[arm] = ret
                nb = int(b.sum())
                blk[arm] = {
                    "n_bets": nb,
                    "roi_pct": 100 * float(ret[b].mean()) if nb else None,
                    "hit_pct": 100 * float(won[b].mean()) if nb else None,
                }
            if sub:
                s = fc.summarise(
                    per["B"] - per["A"], np.array([x["week"] for x in sub]), two_sided=True, alpha=0.05
                )
                blk["paired_B_minus_A_return_per_opportunity"] = {
                    "estimate": s["estimate"],
                    "ci95": s["ci95"],
                    "n_week_clusters": s["n_clusters"],
                }
            out[f"{rule}_{mt}"] = blk
    return out


def _safe(result: dict[str, Any], key: str, fn: Any, *args: Any) -> None:
    """A descriptive block that fails records its error instead of burning the logged read."""
    try:
        result[key] = fn(*args)
    except Exception as exc:  # noqa: BLE001 - descriptive only; the family is already on disk
        result[key] = {"error": f"{type(exc).__name__}: {exc}"}


def pipeline(
    prep: Prep,
    outcomes: Mapping[str, Mapping[str, float]],
    scores: Mapping[str, Mapping[str, Any]],
    *,
    synthetic: bool,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    rows = prep.called
    cur = [
        {**r, "margin": outcomes[r["event_id"]]["margin"], "total": outcomes[r["event_id"]]["total"]}
        for r in rows
    ]
    fits, b0 = arm_b(prep, cur)
    arms = {
        "A": arm_arrays(prep, None, None),
        "B": arm_arrays(prep, fits, None),
        "B0": arm_arrays(prep, None, b0),
    }
    ym = np.array([outcomes[r["event_id"]]["margin"] for r in rows], dtype=float)
    yt = np.array([outcomes[r["event_id"]]["total"] for r in rows], dtype=float)
    hsl = np.array([(prep.closes.get(r["event_id"]) or {}).get("hsl") for r in rows], dtype=float)
    tcl = np.array([(prep.closes.get(r["event_id"]) or {}).get("total") for r in rows], dtype=float)
    dates = np.array([nc.eastern_date(r["start_utc"]) for r in rows])
    weeks = np.array([prep.week(r) for r in rows])
    res = ym + hsl
    ok = np.isfinite(res) & (res != 0) & np.isfinite(arms["A"]["pc"]) & np.isfinite(arms["B"]["pc"])
    y = (res > 0).astype(float)
    shuffle = shuffle_gate(prep, arms, fits, y, ok, dates, weeks)
    result: dict[str, Any] = {"synthetic": synthetic, "shuffled_plumbing": shuffle}
    result["arm_b_fits"] = {w: f.info for w, f in sorted(fits.items())} | {"B0": b0.info}
    if shuffle["status"] != "OK":
        result["status"] = "LEAK_SUSPECT"
        return result
    pa, pa_cal = arms["A"]["pc"][ok], arms["A"]["pcal"][ok]
    pb_cal = arms["B"]["pcal"][ok]
    f1_imp = brier(pa, y[ok]) - brier(pa_cal, y[ok])
    f1 = fc.summarise(f1_imp, dates[ok], two_sided=False, alpha=ALPHA / K)
    f1["mde_realised"] = mde_f1(pa, pa_cal, prep.deff_v6)
    f2_d = brier(pa_cal, y[ok]) - brier(pb_cal, y[ok])
    f2 = fc.summarise(f2_d, weeks[ok], two_sided=True, alpha=ALPHA / K)
    f2["date_cluster_ci95"] = fc.summarise(f2_d, dates[ok], two_sided=True, alpha=0.05)["ci95"]
    f2["mde_realised"] = mde_paired(int(ok.sum()), prep.proxy["v6_brier_A_minus_B"])
    adj = fc.holm([f1["p"], f2["p"]])
    f1["holm_p"], f2["holm_p"] = adj
    n1 = f1["n"]
    f1["verdict"] = (
        "CONFIRMED-FORWARD"
        if n1 >= MIN_N and adj[0] < ALPHA
        else "NOT-CONFIRMED"
        if n1 >= MIN_N and f1["ci95"][1] < 0  # A1: significantly worse is a read, not a lack of power
        else "INSUFFICIENT-N"
        if (n1 < MIN_N or f1["mde_realised"] > PHASE1_V6_HOLDOUT["estimate"])
        else "NOT-CONFIRMED"
    )
    f1["label"] = "PROVISIONAL"
    f2["verdict"] = label_pair(
        f2["estimate"], adj[1], f2["n"], f2["mde_realised"], SMALLEST_EFFECT["v6_brier"]
    )
    # descriptive A-vs-B MAE (week-clustered) and the pre-pinned Holm m = 4 sensitivity
    called_ok = np.isfinite(ym)
    mae_ab = {}
    for name, yy, key, proxy in (
        ("margin", ym, "mu", "margin_abs_err_A_minus_B"),
        ("total", yt, "tot", "total_abs_err_A_minus_B"),
    ):
        d = np.abs(yy - arms["A"][key]) - np.abs(yy - arms["B"][key])
        s = fc.summarise(d[called_ok], weeks[called_ok], two_sided=True, alpha=ALPHA / K)
        s["mde_realised"] = mde_paired(s["n"], prep.proxy[proxy])
        s["verdict_descriptive"] = label_pair(
            s["estimate"], s["p"], s["n"], s["mde_realised"], SMALLEST_EFFECT["mae_points"]
        )
        mae_ab[name] = s
    adj4 = fc.holm([f1["p"], f2["p"], mae_ab["margin"]["p"], mae_ab["total"]["p"]])
    result["family"] = {
        "F1_v6_confirm": f1,
        "F2_arm_b_vs_a": f2,
        "holm_m4_sensitivity": dict(zip(["F1", "F2", "margin_mae_AB", "total_mae_AB"], adj4, strict=True)),
    }
    result["F1_mean_abs_shift_pts"] = 100 * float(np.mean(np.abs(pa - pa_cal)))
    # A2 descriptive: B0 (pre-season refit on <= 2025, held all season) splits extra seasons from in-season refit
    pb0_cal = arms["B0"]["pcal"][ok]
    result["B0_v6_brier_descriptive"] = {
        "A_minus_B0": fc.summarise(
            brier(pa_cal, y[ok]) - brier(pb0_cal, y[ok]), weeks[ok], two_sided=True, alpha=0.05
        ),
        "B0_minus_B": fc.summarise(
            brier(pb0_cal, y[ok]) - brier(pb_cal, y[ok]), weeks[ok], two_sided=True, alpha=0.05
        ),
    }
    if out_dir is not None:  # the family is on disk before any descriptive block runs
        nc.write_json(out_dir / "forward_result.partial.json", result)
    v5mu = np.array([(prep.v5.get(r["event_id"]) or {}).get("v5_mu", np.nan) for r in rows], dtype=float)
    v5tot = np.array([(prep.v5.get(r["event_id"]) or {}).get("v5_tot", np.nan) for r in rows], dtype=float)
    _safe(
        result,
        "D1_mae",
        lambda: {
            "margin": mae_block(
                ym,
                {
                    "A": arms["A"]["mu"],
                    "B": arms["B"]["mu"],
                    "B0": arms["B0"]["mu"],
                    "v52": v5mu,
                    "close": -hsl,
                },
                dates,
            ),
            "total": mae_block(
                yt,
                {
                    "A": arms["A"]["tot"],
                    "B": arms["B"]["tot"],
                    "B0": arms["B0"]["tot"],
                    "v52": v5tot,
                    "close": tcl,
                },
                dates,
            ),
            "margin_all_called_A_B": mae_block(ym, {"A": arms["A"]["mu"], "B": arms["B"]["mu"]}, dates),
            "A_vs_B_week_cluster": mae_ab,
            "label": "PROVISIONAL: the v7.1 holdout read of 2026-11-22 already scored these 2026 v7.1 margins",
        },
    )
    mu_walk = np.full(len(prep.walk), np.nan)
    pos = {r["event_id"]: i for i, r in enumerate(rows)}
    for j, r in enumerate(prep.walk):
        if r["event_id"] in pos:
            mu_walk[j] = arms["A"]["mu"][pos[r["event_id"]]]
    ym_w = np.array([outcomes[r["event_id"]]["margin"] for r in prep.walk], dtype=float)
    yt_w = np.array([outcomes[r["event_id"]]["total"] for r in prep.walk], dtype=float)
    dates_w = np.array([nc.eastern_date(r["start_utc"]) for r in prep.walk])
    _safe(result, "D2_structural", structural_block, prep, ym_w, yt_w, mu_walk, dates_w)
    result["D3_maker_taker"] = prep.maker_taker
    _safe(result, "D4_served_baseline", ledger_block, prep, scores)
    _safe(result, "D5_arm_roi", arm_roi_block, prep, arms, fits, outcomes)
    result["quote_identity_counts"] = prep.ask_counts
    if out_dir is not None:
        np.savez_compressed(
            DATA / ("scored_rows_synthetic.npz" if synthetic else "scored_rows.npz"),
            event_id=np.array([r["event_id"] for r in rows]),
            ym=ym,
            yt=yt,
            hsl=hsl,
            tcl=tcl,
            ok=ok,
            pa=arms["A"]["pc"],
            pa_cal=arms["A"]["pcal"],
            pb=arms["B"]["pc"],
            pb_cal=arms["B"]["pcal"],
            mu_a=arms["A"]["mu"],
            mu_b=arms["B"]["mu"],
            tot_a=arms["A"]["tot"],
            tot_b=arms["B"]["tot"],
        )
    over = [e for e in outcomes if e in scores]
    result["outcome_cross_check"] = {
        "overlap": len(over),
        "margin_mismatch": sum(1 for e in over if abs(outcomes[e]["margin"] - scores[e]["margin"]) > 1e-9),
        "total_mismatch": sum(1 for e in over if abs(outcomes[e]["total"] - scores[e]["total"]) > 1e-9),
    }
    result["status"] = "OK"
    result["seconds"] = round(time.time() - t0, 1)
    return result


def forward_audit(
    prep: Prep, outcome_audit: Mapping[str, Any], score_audit: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "phase1_guard_untouched": "ncaaf_common_261127 CURRENT_SEASON 2026 and KICKOFF_CUTOFF unchanged; nc.join_outcomes"
        " never called on a 2026 id",
        "current_season": nc.CURRENT_SEASON,
        "kickoff_cutoff_utc": nc.KICKOFF_CUTOFF_UTC,
        "cohort": [fc.COHORT_KICKOFF_FROM, fc.COHORT_KICKOFF_TO],
        "outcomes": dict(outcome_audit),
        "scores": dict(score_audit),
        "closes": prep.closes_audit,
    }


def synthetic_outcomes(prep: Prep, seed: int = 7) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    pos = {r["event_id"]: i for i, r in enumerate(prep.called)}
    out = {}
    for r in prep.walk:
        i = pos.get(r["event_id"])
        mu = prep.pa["mu"][i] if i is not None else 0.0
        tot = prep.pa["tot"][i] if i is not None else 52.0
        out[r["event_id"]] = {
            "margin": float(round(mu + rng.normal(0, 14))),
            "total": float(max(3, round(tot + rng.normal(0, 14)))),
        }
    return out


def write_outputs(out_dir: Path, result: Mapping[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    nc.write_json(out_dir / RESULT_JSON.name, result)
    text = render_card(result)
    nc.assert_no_american_odds(text)
    (out_dir / CARD_MD.name).write_text(text, encoding="utf-8", newline="\n")


def cmd_dryrun(args: argparse.Namespace) -> int:
    out = Path(args.out).resolve()
    if str(out).lower().startswith(str((REPO / "outputs").resolve()).lower()):
        print("dryrun output must not be under outputs/", file=sys.stderr)
        return 2
    prep = Prep()
    outcomes = synthetic_outcomes(prep, args.seed)
    scores = {e: {**v, "start_utc": prep.meta[e]["start_utc"]} for e, v in outcomes.items()}
    rng = np.random.default_rng(args.seed + 1000)
    for r in prep.ledger:  # every ledger event gets a fake final, so D4 exercises every model and tier
        e = str(r["event_id"])
        if e not in scores and r.get("event_start_utc"):
            m, t = float(round(rng.normal(3, 15))), float(max(3, round(rng.normal(52, 14))))
            scores[e] = {"margin": m, "total": t, "start_utc": r["event_start_utc"]}
    res = pipeline(prep, outcomes, scores, synthetic=True, out_dir=out)
    res["rule_sha256"] = rule_sha()[1]
    res["forward_audit"] = forward_audit(prep, {"synthetic": True}, {"synthetic": True})
    write_outputs(out, res)
    print(
        json.dumps(
            {
                "status": res["status"],
                "shuffle": res["shuffled_plumbing"]["pass_share"],
                "family": {
                    k: v.get("verdict") for k, v in res.get("family", {}).items() if isinstance(v, dict)
                },
                "seconds": res.get("seconds"),
            },
            indent=1,
        )
    )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    fc.require_opt_in(args.opt_in)
    sha = pin_guard()
    if read_log_has(sha):
        print(
            "the forward read for this rule sha is already logged; a second read is refused", file=sys.stderr
        )
        return 2
    prep = Prep()
    entry = {
        "rule_sha256": sha,
        "read_at_utc": now_iso(),
        "head": _git("rev-parse", "HEAD"),
        "what": "2026 cohort outcomes (v5 replay rows) and local finals (games.jsonl)",
    }
    READ_LOG.parent.mkdir(parents=True, exist_ok=True)
    with READ_LOG.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    outcomes, o_audit = fc.forward_outcomes([r["event_id"] for r in prep.walk], opt_in=args.opt_in)
    scores, s_audit = fc.forward_scores(opt_in=args.opt_in)
    res = pipeline(prep, outcomes, scores, synthetic=False, out_dir=OUT)
    res["rule_sha256"] = sha
    res["a1_sha256"] = a1_sha()[1]
    res["a2_sha256"] = a2_sha()[1]
    res["read"] = entry
    res["forward_audit"] = forward_audit(prep, o_audit, s_audit)
    write_outputs(OUT, res)
    print(
        json.dumps(
            {
                "status": res["status"],
                "family": {
                    k: v.get("verdict") for k, v in res.get("family", {}).items() if isinstance(v, dict)
                },
            },
            indent=1,
        )
    )
    return 0


# ================================================================================================ card
def _p(x: Any, nd: int = 2) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def _ci(c: Sequence[float] | None, nd: int = 4) -> str:
    return "n/a" if not c else f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


def render_card(r: Mapping[str, Any]) -> str:
    L = ["# NCAAF forward read on settled 2026 games: result card (quick-261127-fwd-ncaaf-forward-read)", ""]
    L.append(
        f"Synthetic: {r['synthetic']}. Status: {r['status']}. Rule sha256 {str(r.get('rule_sha256'))[:12]}. "
        "Prices in percent or cents only."
    )
    sh = r["shuffled_plumbing"]
    L += [
        "",
        (
            f"Shuffled plumbing: {sum(t['pass'] for t in sh['trials'])} of {len(sh['trials'])} (arm, seed) trials "
            f"pass, share {sh['pass_share']:.2f}, status {sh['status']}."
        ),
        "",
    ]
    if r["status"] != "OK":
        return "\n".join(L) + "\n"
    f1, f2 = r["family"]["F1_v6_confirm"], r["family"]["F2_arm_b_vs_a"]
    L += [
        "## Family (K = 2, Holm)",
        "",
        "| Member | n | Estimate | 95% CI | Bound at alpha/K | p | Holm p | MDE | Verdict |",
        "|---|---|---|---|---|---|---|---|---|",
        (
            f"| F1 V6-A cover Brier improvement | {f1['n']} | {f1['estimate']:.4f} | {_ci(f1['ci95'])} | lower "
            f"{f1['lower_bound_at_alpha']:.4f} | {f1['p']:.4f} | {f1['holm_p']:.4f} | {f1['mde_realised']:.4f} | "
            f"{f1['verdict']} ({f1['label']}) |"
        ),
        (
            f"| F2 ARM B vs A, Brier(V6_A) - Brier(V6_B) | {f2['n']} ({f2['n_clusters']} weeks) | {f2['estimate']:.5f} | "
            f"{_ci(f2['ci95'], 5)} | {_ci(f2['interval_at_alpha'], 5)} | {f2['p']:.4f} | {f2['holm_p']:.4f} | "
            f"{f2['mde_realised']:.5f} | {f2['verdict']} |"
        ),
        "",
        f"F2 date-clustered 95% CI {_ci(f2['date_cluster_ci95'], 5)}. Holm m = 4 sensitivity: "
        + ", ".join(f"{k} {v:.4f}" for k, v in r["family"]["holm_m4_sensitivity"].items())
        + ".",
        f"Frozen V6 mean absolute shift of the cover probability: {r['F1_mean_abs_shift_pts']:.2f} points.",
        "",
        "## D1 MAE on identical 2026 rows (points)",
        "",
    ]
    for k in ("margin", "total"):
        blk = r["D1_mae"][k]
        if "mae" not in blk:
            continue
        L.append(f"- {k} (n {blk['n']}): " + ", ".join(f"{a} {v:.3f}" for a, v in blk["mae"].items()))
        for pk, pv in blk["paired_ci95_date_cluster"].items():
            L.append(f"  - {pk}: {pv['estimate']:.3f} {_ci(pv['ci95'], 3)}")
    for k, s in r["D1_mae"]["A_vs_B_week_cluster"].items():
        L.append(
            f"- A-vs-B {k} MAE (|err A| - |err B|, all called, week-clustered): {s['estimate']:.3f} "
            f"{_ci(s['ci95'], 3)}, n {s['n']}, MDE {s['mde_realised']:.3f}, {s['verdict_descriptive']} "
            "(descriptive)"
        )
    L += [
        "",
        f"Label: {r['D1_mae']['label']}.",
        "",
        "## D2 structural rules on 2026 rows (descriptive)",
        "",
        "| Rule | n bets | Hit % | All-in cents | ROI % | 95% CI | Lower at 0.05/16 | iid ROI MDE | Label |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in r["D2_structural"].items():
        if s.get("verdict") == "DATA-GAP":
            L.append(f"| {name} | | | | | | | | DATA-GAP |")
            continue
        L.append(
            f"| {name} | {s['n_bets']} | {_p(s.get('hit_pct'))} | {_p(s.get('all_in_cents'))} | "
            f"{_p(s.get('roi_pct'))} | {_ci(s.get('ci95_pct'), 2)} | {_p(s.get('lower_bound_pct_at_0.05_16'))} | "
            f"{_p(s.get('iid_roi_mde_pts'))} | {s['verdict']} |"
        )
    L += [
        "",
        "## D4 served first-sighting baseline (fee-netted, per tier and model)",
        "",
        "| Tier | Model | Market | n | Dates | Hit % | Mean ask cents | All-in cents | ROI % | 95% CI |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for x in r["D4_served_baseline"]["rows"]:
        L.append(
            f"| {x['tier']} | {x['model']} | {x['market']} | {x['n_bets']} | {x['n_dates']} | {_p(x['hit_pct'])} | "
            f"{_p(x['mean_ask_cents'])} | {_p(x['mean_all_in_cents'])} | {_p(x['roi_pct'])} | "
            f"{_ci(x['ci95_pct'], 2) if x['n_dates'] >= 5 else 'n/a (< 5 dates)'} |"
        )
    L += [
        "",
        f"Skipped: {r['D4_served_baseline']['skipped']}.",
        "",
        "## D5 arm ROI on ledger opportunities",
        "",
    ]
    for k, blk in r["D5_arm_roi"].items():
        if not isinstance(blk, dict):
            continue
        pr = blk.get("paired_B_minus_A_return_per_opportunity") or {}
        L.append(
            f"- {k}: opportunities {blk['opportunities']}; A {blk['A']['n_bets']} bets ROI "
            f"{_p(blk['A']['roi_pct'])}%; B {blk['B']['n_bets']} bets ROI {_p(blk['B']['roi_pct'])}%; paired "
            f"B - A per opportunity {_p(pr.get('estimate'), 4)} {_ci(pr.get('ci95'))}"
        )
    b0 = r.get("B0_v6_brier_descriptive") or {}
    if b0:
        L += [
            "## B0 (pre-season refit on <= 2025, held fixed): V6 cover Brier, week-clustered (descriptive)",
            "",
        ]
        for k, v in b0.items():
            L.append(f"- {k}: {v['estimate']:.5f} {_ci(v['ci95'], 5)} (n {v['n']}, {v['n_clusters']} weeks)")
        L.append("")
    qc = r.get("quote_identity_counts") or {}
    L.append(
        "Quote identity (first sightings): " + ", ".join(f"{k} {v}" for k, v in sorted(qc.items())) + "."
    )
    cc = r["outcome_cross_check"]
    L += [
        "",
        (
            f"Outcome cross-check (v5 replay vs games.jsonl): overlap {cc['overlap']}, margin mismatches "
            f"{cc['margin_mismatch']}, total mismatches {cc['total_mismatch']}."
        ),
        "",
    ]
    return "\n".join(L) + "\n"


# ================================================================================================ precheck
def cmd_precheck(_: argparse.Namespace) -> int:
    """Outcome-free pre-read checks (A2): outcome-field presence (never values) in the 2026 cohort rows, ledger
    event ids vs the local finals file (ids and kickoffs only), and v7.1-vs-close alignment against the phase-1
    holdout (predictions and lines only)."""
    import pandas as pd

    null_rows = 0
    n_rows = 0
    for r in fc._jsonl(fc.V5_REPLAY):
        if r.get("season") == fc.FORWARD_SEASON and fc.in_cohort(r.get("start_utc")):
            n_rows += 1
            null_rows += int(r.get("margin") is None or r.get("total") is None)  # presence only
    ids_final = set()
    for g in fc._jsonl(fc.SCORES):
        k = nc.parse_kickoff(g.get("event_start_utc") or g.get("game_start_utc"))
        if k is not None and k >= fc._kick(fc.COHORT_KICKOFF_FROM):
            ids_final.add(str(g.get("event_id")))  # ids only; no status, score or result field is read
    prep = Prep()
    led_ids = {str(r["event_id"]) for r in prep.ledger}
    post = {str(r["event_id"]) for r in prep.ledger if str(r.get("event_start_utc") or "") >= "2026-11-21"}
    hsl = np.array([(prep.closes.get(r["event_id"]) or {}).get("hsl") for r in prep.called], dtype=float)
    m = np.isfinite(hsl)
    mu = prep.pa["mu"][m]
    close = -hsl[m]
    base = pd.read_parquet(_b().PARQUET)
    bounds = json.loads(PHASE1_RULES["baseline"].read_text(encoding="utf-8"))["split"]
    base["window"] = [nc.window_of(d, bounds) for d in base["eastern_date"]]
    h = base[(base["window"] == "holdout") & base["v71_mu"].notna() & base["close_home_margin"].notna()]
    out = {
        "id": "ncaaf-forward-precheck-261127",
        "as_of_utc": now_iso(),
        "outcome_free": True,
        "v5_2026_cohort_rows": n_rows,
        "v5_2026_rows_with_null_margin_or_total": null_rows,
        "ledger_event_ids": len(led_ids),
        "ledger_event_ids_in_games_jsonl": len(led_ids & ids_final),
        "ledger_event_ids_from_2026_11_21": len(post),
        "ledger_event_ids_from_2026_11_21_in_games_jsonl": len(post & ids_final),
        "close_alignment": {
            "2026": {
                "n": int(m.sum()),
                "corr_v71_mu_close": float(np.corrcoef(mu, close)[0, 1]),
                "mean_abs_v71_minus_close": float(np.mean(np.abs(mu - close))),
                "share_abs_ge_3": float(np.mean(np.abs(mu - close) >= 3)),
                "sd_close": float(np.std(close)),
            },
            "phase1_holdout": {
                "n": len(h),
                "corr_v71_mu_close": float(np.corrcoef(h["v71_mu"], h["close_home_margin"])[0, 1]),
                "mean_abs_v71_minus_close": float(np.mean(np.abs(h["v71_mu"] - h["close_home_margin"]))),
                "share_abs_ge_3": float(np.mean(np.abs(h["v71_mu"] - h["close_home_margin"]) >= 3)),
                "sd_close": float(np.std(h["close_home_margin"])),
            },
        },
        "quote_identity_counts": prep.ask_counts,
    }
    nc.write_json(PRECHECK, out)
    print(json.dumps(out, indent=1))
    return 0


# ================================================================================================ main
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze").set_defaults(fn=cmd_freeze)
    sub.add_parser("rule").set_defaults(fn=cmd_rule)
    sub.add_parser("verify-pin").set_defaults(fn=cmd_verify_pin)
    am = sub.add_parser("amend")
    am.add_argument("--which", choices=("A1", "A2"), default="A1")
    am.set_defaults(fn=cmd_amend)
    sub.add_parser("precheck").set_defaults(fn=cmd_precheck)
    sub.add_parser("coverage").set_defaults(fn=cmd_coverage)
    d = sub.add_parser("dryrun")
    d.add_argument("--out", required=True)
    d.add_argument("--seed", type=int, default=7)
    d.set_defaults(fn=cmd_dryrun)
    r = sub.add_parser("run")
    r.add_argument("--opt-in", default=None)
    r.set_defaults(fn=cmd_run)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
