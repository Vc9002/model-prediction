"""NCAAB total bias-correction challenger "total-v6-bc-candidate" (quick 261127-fwd-ncaab-forward-read, addendum-4).

Operator instruction 2026-11-27: "build and test, and then compare with current model PnL and accuracy".
Research only: NOT a promotion, NOT served, NOT wired into any job. No src/, config, calibrator, ledger or
state write; the ledger is read with a mode=ro URI through the forward modules.

Candidate = served total v6 mean + a frozen correction fitted on the phase-1 TRAIN window (< 2023-12-18) and
chosen on the phase-1 VALIDATION window only (2023-12-18 .. 2025-02-09):
    S0  = constant shift (the train mean residual, i.e. the A1 intercept, -1.79 points)
    Sg  = ridge with intercept on the served residual, over phase-1 feature groups g (N1/N3/N5/V8/N11 subsets)
Exploratory spread arm (v7 margin): S0 shift and ridges over V7 / N1. No moneyline arm (phase 1: NO-IMPROVEMENT).

Stages (OPENBLAS_NUM_THREADS=1):
    select                       validation-only spec choice -> artifacts (outcome reads only <= 2025-26 train/val)
    features --allow-2027-history  PIT features for the 2026-27 first-sighting keys (outcome-free)
    w3-coverage                  W3 counts only (served events, settled locally, trigger); prints, writes nothing
                                 (--allow-2027-history also rehearses the feature and candidate build)
    pin / verify-pin             addendum-4 + sha256
    read --window W1|W2 [--allow-2027-outcomes]   one read per window
    read --window W3 --allow-2027-history --allow-2027-outcomes   the single W3 read (>= 2026-12-20, >= 700 games;
                                 main checkout only, marker under the git common directory: ../sealed_guard.py);
                                 each gap needs its own --accept-... N giving exactly the count w3-coverage shows
Choices made where addendum-4 is silent about the W3 read: W3_READ_NOTES_261204.md next to this file.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FWD = HERE.parent / "forward_261127"
for _p in (FWD,):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
if str(HERE.parent) not in sys.path:
    sys.path.append(str(HERE.parent))

import forward as fw
import forward_accuracy as fa
import forward_pnl as fp
import sealed_guard

ev, lc = fw.ev, fw.lc
REPO = fw.REPO
OUT = REPO / "outputs" / "ncaab" / "challenger_261127"
SELECT_PATH = OUT / "selection_validation.json"
ART_TOTAL = OUT / "total_v6_bc_candidate.json"
ART_SPREAD = OUT / "spread_v7_bc_exploratory.json"
KEY_FEATS = REPO / "data" / "research" / "ncaab_market" / "forward_261127" / "challenger_key_features.parquet"
KEY_MANIFEST = OUT / "key_features_manifest.json"
W3_COVERAGE = OUT / "w3_coverage.json"
READ_LOG = OUT / "read_log.jsonl"
ADD4_PATH = HERE / "addendum_challenger_261127.json"
ADD4_STAMP = HERE / "addendum_challenger_261127.sha256"
ADD4_REL = "scripts/ncaab_research/challenger_261127/addendum_challenger_261127.json"
ADD4_STAMP_REL = "scripts/ncaab_research/challenger_261127/addendum_challenger_261127.sha256"
ALPHAS = (1.0, 10.0, 100.0, 1000.0)
TOTAL_GROUPS = (("N3",), ("N5",), ("N1",), ("V8",), ("N11",), ("N3", "N5"), ("N1", "N3", "N5"),
                ("N1", "N3", "N5", "V8", "N11"))  # fmt: skip
SPREAD_GROUPS = (("V7",), ("N1",), ("V7", "N1"))
EDGE_BAND = (0.05, 0.12)
W3_FIRST_DAY = "2026-11-27"
W3_MIN_GAMES = (
    700  # MAE MDE ~= 0.185 points (the W2 A1 gain) at the holdout per-game SD 1.76, two-sided 5%, 80%
)
W3_EARLIEST_READ = "2026-12-20"
# W3 read guards: where the log and result are committed, and the code that must be committed clean
W3_READ_LOG_REL = "outputs/ncaab/challenger_261127/read_log.jsonl"
W3_RESULT_REL = "outputs/ncaab/challenger_261127/result_W3.json"
W3_MARKER = "ncaab_w3_total_challenger"
W3_CLEAN_PATHS = ("scripts/ncaab_research", "src/model_prediction")
W3_TRACKED = ("scripts/ncaab_research/challenger_261127/challenger.py", sealed_guard.SCRIPT_REL)
GUARD_REPO = REPO


# ============================================================================================ specs
def template(rule: dict, market: str) -> Any:
    """A phase-1 group candidate used only as the design template (target a, no baseline subtraction)."""
    return next(c for c in ev.build_candidates(rule) if c.cid == f"a:{market}:N1")


def group_cols(rule: dict, groups: tuple[str, ...], market: str) -> list[str]:
    dc, cols = rule["design_columns"], []
    for g in groups:
        spec = dc[g][market]
        if isinstance(spec, dict):  # grid families: the phase-1 validation choice
            screen = json.loads(fw.PHASE1_SCREEN.read_text(encoding="utf-8"))
            grid = next(e["grid"] for e in screen["entries"] if e["id"] == f"a:{market}:{g}")
            spec = spec[grid]
        cols += [c for c in spec if c not in cols]
    return cols


def design(d: pd.DataFrame, rule: dict, groups: tuple[str, ...], market: str) -> np.ndarray:
    x, _ = ev.design(d, group_cols(rule, groups, market), template(rule, market), market)
    return x


def rows_for(joined: pd.DataFrame, rule: dict, market: str, window: str) -> pd.DataFrame:
    c = next(x for x in ev.build_candidates(rule) if x.cid == f"a:{market}:V10")
    return joined.loc[ev.eligible(joined, c) & (joined["window"] == window).to_numpy()].reset_index(drop=True)


def ycol(market: str) -> str:
    return "y_a_spread" if market == "spread" else "y_a_total"


def select_market(rule: dict, joined: pd.DataFrame, market: str, groups_list: tuple) -> dict[str, Any]:
    tr, va = rows_for(joined, rule, market, "train"), rows_for(joined, rule, market, "validation")
    ytr, yva = tr[ycol(market)].to_numpy(float), va[ycol(market)].to_numpy(float)
    k0 = float(ytr.mean())
    dates = va["game_date"].to_numpy()
    bt = ev.Boot(dates, 4000, 17)
    base_ae = np.abs(yva - k0)
    res: dict[str, Any] = {"k0": k0, "n_train": len(tr), "n_validation": len(va),
                           "S0_validation_mae": float(base_ae.mean()), "specs": []}  # fmt: skip
    for groups in groups_list:
        xtr, xva = design(tr, rule, groups, market), design(va, rule, groups, market)
        for alpha in ALPHAS:
            fit = ev.fit_ridge(xtr, ytr, alpha)
            ae = np.abs(yva - fit.predict(xva))
            s = ev.mean_stat(bt, dates, base_ae - ae)
            res["specs"].append({"groups": list(groups), "alpha": alpha, "validation_mae": float(ae.mean()),
                                 "gain_vs_S0": s["point"], "gain_ci95": s["ci95"]})  # fmt: skip
    best = min(res["specs"], key=lambda s: (s["validation_mae"], len(s["groups"]), -s["alpha"]))
    res["best"] = best
    # pinned rule: the best validation-MAE spec, unless its plain 95% lower bound vs S0 is <= 0 -> S0
    res["chosen"] = (
        best if best["gain_ci95"][0] > 0 else {"groups": [], "alpha": None, "note": "S0 (shift only)"}
    )
    return res


def make_artifact(rule: dict, joined: pd.DataFrame, market: str, chosen: dict, k0: float) -> dict[str, Any]:
    tr = rows_for(joined, rule, market, "train")
    art: dict[str, Any] = {
        "id": "total-v6-bc-candidate" if market == "total" else "spread-v7-bc-exploratory",
        "market": market,
        "base_model": "ncaab-total-v6" if market == "total" else "ncaab-spread-v7",
        "fit_window": "phase-1 train: game_date < 2023-12-18 (rule 58833750, A1)",
        "chosen_on": "phase-1 validation 2023-12-18 .. 2025-02-09, MAE of the served residual",
        "k0_shift_points": k0,
        "groups": chosen["groups"],
        "alpha": chosen["alpha"],
        "probability": "served scale and dist (total normal, spread t8) around the corrected mean at the line",
        "not_served": True,
    }
    if chosen["groups"]:
        fit = ev.fit_ridge(design(tr, rule, tuple(chosen["groups"]), market), tr[ycol(market)].to_numpy(float),
                           float(chosen["alpha"]))  # fmt: skip
        art.update(
            columns=group_cols(rule, tuple(chosen["groups"]), market),
            ridge=fp.fw.Ridge.from_fit(fit).to_json(),
        )
    art["artifact_sha256"] = lc.canonical_sha256(ev._jsonable(art))
    return art


def cmd_select(_a: argparse.Namespace) -> int:
    rule, joined = fw.phase1_joined()
    out = {"total": select_market(rule, joined, "total", TOTAL_GROUPS),
           "spread_exploratory": select_market(rule, joined, "spread", SPREAD_GROUPS)}  # fmt: skip
    fw.write_json(SELECT_PATH, out)
    fw.write_json(ART_TOTAL, make_artifact(rule, joined, "total", out["total"]["chosen"], out["total"]["k0"]))
    sp = out["spread_exploratory"]
    fw.write_json(ART_SPREAD, make_artifact(rule, joined, "spread", sp["chosen"], sp["k0"]))
    for k, v in out.items():
        print(k, "k0", round(v["k0"], 3), "S0 val MAE", round(v["S0_validation_mae"], 4), "best", v["best"],
              "chosen", v["chosen"])  # fmt: skip
    return 0


# ============================================================================================ predict
def correction(art: dict, d: pd.DataFrame, rule: dict) -> np.ndarray:
    if not art["groups"]:
        return np.full(len(d), float(art["k0_shift_points"]))
    rg = fw.Ridge.from_json(art["ridge"])
    return rg.predict(design(d, rule, tuple(art["groups"]), art["market"]))


def prob_home_over(mu: np.ndarray, d: pd.DataFrame, market: str, line: np.ndarray) -> np.ndarray:
    dist = np.full(len(d), "normal" if market == "total" else "t8")
    return ev.p_above_line(mu, d["scale"].to_numpy(float), line, dist)


# ============================================================================================ features (keys)
def cmd_features(a: argparse.Namespace) -> int:
    rows = pd.DataFrame(fw.read_jsonl(fw.ROWS_PATH))
    keys = rows[rows["no_call"].isna() & rows["market_type"].isin(["spread", "total"])].reset_index(drop=True)
    feats, man = fp.build_features(keys, a.allow_2027_history)
    KEY_FEATS.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(KEY_FEATS, index=False)
    man.update(sha256=fw.sha_file(KEY_FEATS), forward_rows_sha256=fw.sha_file(fw.ROWS_PATH), keys=len(keys))
    fw.write_json(KEY_MANIFEST, man)
    print(json.dumps({k: man[k] for k in ("rows", "rated", "keys")}))
    return 0


# ============================================================================================ W3 cohort
def w3_today() -> str:
    return datetime.now(fw.lc.EASTERN).date().isoformat()


def w3_cohort(ledgers_db: Path, today: str) -> pd.DataFrame:
    """Served total v6 events of complete game days (2026-11-27 .. the day before ``today``): the earliest pre-tip
    Flat row per event, ESPN identity from the local box files (the ext schedule ends 2026-11-26), served numbers
    reproduced. Ledger columns are the outcome-free ones."""
    scoreboard_dir = str(HERE.parent / "daily_261127")
    if scoreboard_dir not in sys.path:
        sys.path.append(scoreboard_dir)
    import scoreboard as sb

    rows, archived = fw.load_ledger_rows(Path(ledgers_db))
    saved = fw.LAST_GAME_DAY
    fw.LAST_GAME_DAY = (date.fromisoformat(today) - timedelta(days=1)).isoformat()
    try:
        evr, _ = fa.event_rows(rows, archived)
    finally:
        fw.LAST_GAME_DAY = saved
    evr = [r for r in evr if r["model_id"] == "ncaab-total-v6" and r["game_day"] >= W3_FIRST_DAY]
    for r in evr:
        r["no_call"] = None
    sched = {d: sb.schedule_from_boxes(d)[d] for d in sorted({r["game_day"] for r in evr})}
    fw.map_espn(evr, sched)
    for r in evr:
        if not r["no_call"]:
            fa.served_numbers(r)
    # one ESPN game once, whatever the ledger called it: the earliest usable pre-tip row, else the earliest
    evr.sort(key=lambda r: (fw.parse_utc(r["created_at_utc"]), str(r["pick_id"])))
    chosen: dict[str, int] = {}
    for r in sorted(evr, key=lambda r: bool(r["no_call"])):  # stable: usable rows first, oldest first within each
        if r["espn_event_id"] is not None:
            chosen.setdefault(r["espn_event_id"], id(r))
    kept = [r for r in evr if r["espn_event_id"] is None or chosen[r["espn_event_id"]] == id(r)]
    d = pd.DataFrame(kept)
    d.attrs["duplicate_espn_rows_dropped"] = len(evr) - len(kept)
    return d


def w3_join(d: pd.DataFrame, today: str) -> pd.DataFrame:
    """Rows that can be scored, joined to local finals (actual_total stays NaN without one). A score source with
    a side at 0 points (a box marked final but empty) is dropped, so another box can still score the game."""
    if not len(d):
        return pd.DataFrame(columns=["pick_id", "game_day", "actual_total"])
    called = d[d["no_call"].isna()].reset_index(drop=True)
    finals = fw.index_final_scores((date.fromisoformat(today) - timedelta(days=1)).isoformat())
    real = {
        event: {name: pts for name, pts in sources.items() if all(v > 0 for v in pts.values())}
        for event, sources in finals.items()
    }
    joined, _ = fw.join_outcomes(called, real, True)
    return joined


def w3_player_box_gaps(today: str) -> int:
    """Games of the season (through the day before ``today``) with no played player box: those with a completed
    team box, and those whose final player box is an empty ESPN summary, with or without a team box."""
    last = (date.fromisoformat(today) - timedelta(days=1)).isoformat()

    def records(base: Path) -> Iterator[dict[str, Any]]:
        if not base.is_dir():
            return
        for folder in base.iterdir():
            if folder.is_dir() and fw.SEASON_2027_FIRST_DAY <= folder.name <= last:
                for file in folder.glob("*.json"):
                    yield json.loads(file.read_bytes())

    team = {str(r["event_id"]) for r in records(fw.SERVING_BOXES) if r.get("status") == "completed"}
    finals = [r for r in records(fw.SERVING_PBOXES) if w3_final(r)]
    played = {str(r["event_id"]) for r in finals if w3_played(r)}
    return len((team | {str(r["event_id"]) for r in finals}) - played)


def w3_final(record: dict[str, Any]) -> bool:
    return str(record.get("status_detail") or "").startswith("Final")


def w3_played(record: dict[str, Any]) -> bool:
    """A final player box without a field-goal attempt on both sides is an empty ESPN summary."""
    return w3_final(record) and all(
        ((record.get(side) or {}).get("totals") or {}).get("fga") for side in ("home", "away")
    )


# every ledger-side reason a served event cannot be scored; any other reason refuses with no override
W3_NO_CALLS = {
    "NO_CALL_ESPN_UNMATCHED": "espn_unmatched_or_ambiguous",
    "NO_CALL_ESPN_AMBIGUOUS": "espn_unmatched_or_ambiguous",
    "NO_CALL_SERVED_NOT_REPRODUCED": "served_not_reproduced",
    "NO_CALL_MISSING_SERVED": "missing_served",
}
# (count printed by w3-coverage, the read flag that must give exactly that count, what is counted, what to do)
W3_GAPS = (
    ("espn_unmatched_or_ambiguous", "--accept-unmatched-events", "served events have no ESPN match",
     "backfill the boxes"),
    ("called_events_without_a_final", "--accept-events-without-final", "called events have no local final",
     "backfill the boxes"),
    ("served_not_reproduced", "--accept-served-not-reproduced",
     "served events do not reproduce their served probability", "find out why"),
    ("missing_served", "--accept-missing-served", "served events lack a served number", "find out why"),
    ("games_without_a_usable_player_box", "--accept-player-box-holes", "games have no usable player box",
     "capture them"),
)  # fmt: skip
W3_UNRATED = (("unrated_rows", "--accept-unrated-rows", "scored games have no feature row", "find out why"),)


def w3_gap_refusals(a: argparse.Namespace, counts: dict[str, Any], gaps: tuple) -> list[str]:
    """One reason per gap whose count is not exactly the one accepted (no flag accepts zero)."""
    reasons = []
    for key, flag, what, fix in gaps:
        given = getattr(a, flag.lstrip("-").replace("-", "_"))
        if counts[key] != (given or 0):
            told = "not accepted" if given is None else f"{flag} {given} was given"
            reasons.append(
                f"{counts[key]} {what} ({told}): {fix}, or give {flag} exactly the count w3-coverage shows"
            )
    return reasons


def w3_scored_rows(joined: pd.DataFrame) -> pd.DataFrame:
    """The rows the read scores (those with a local final), outcome columns dropped."""
    settled = joined[joined["actual_total"].notna()].reset_index(drop=True)
    return settled.drop(columns=["pts_home", "pts_away", "actual_margin", "actual_total"], errors="ignore")


def w3_counts(d: pd.DataFrame, joined: pd.DataFrame, today: str) -> dict[str, Any]:
    """Counts only: nothing here carries a score, an error or a rate."""
    settled = joined[joined["actual_total"].notna()]
    served = d["game_day"].value_counts().to_dict() if len(d) else {}
    done = settled["game_day"].value_counts().to_dict() if len(settled) else {}
    no_call = d["no_call"].dropna().value_counts().to_dict() if len(d) else {}
    return {
        "w3_served_total_v6_events_so_far": len(d),
        "w3_game_days_so_far": sorted(served),
        "w3_settled_locally_now": len(settled),
        "per_day": {k: {"served": int(served[k]), "settled": int(done.get(k, 0))} for k in sorted(served)},
        "days_with_served_events_and_no_local_final": sorted(k for k in served if not done.get(k)),
        "no_call": {str(k): int(v) for k, v in sorted(no_call.items())},
        **{
            key: sum(int(v) for k, v in no_call.items() if W3_NO_CALLS.get(k) == key)
            for key in dict.fromkeys(W3_NO_CALLS.values())
        },
        "other_no_call": sum(int(v) for k, v in no_call.items() if k not in W3_NO_CALLS),
        "called_events_without_a_final": len(joined) - len(settled),
        "duplicate_espn_rows_dropped": int(d.attrs.get("duplicate_espn_rows_dropped", 0)),
        "games_without_a_usable_player_box": w3_player_box_gaps(today),
    }


# ============================================================================================ W3 coverage
def cmd_w3_coverage(a: argparse.Namespace) -> int:
    """Prints only: ``w3_coverage.json`` is the 11-27 snapshot whose sha addendum-4 records."""
    today = w3_today()
    d = w3_cohort(Path(a.ledgers_db), today)
    joined = w3_join(d, today)
    out = w3_counts(d, joined, today)
    n = out["w3_settled_locally_now"]
    out = {
        "outcome_free": True,
        "as_of_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "complete_days_before_et": today,
        **out,
        "local_final_box_days_from_w3_start": sorted(
            p.name for p in fw.SERVING_BOXES.iterdir() if p.is_dir() and p.name >= W3_FIRST_DAY
        ),
        "pinned_min_games": W3_MIN_GAMES,
        "pinned_earliest_read": W3_EARLIEST_READ,
        "trigger_met": w3_allowed(date.fromisoformat(today), n),
        "w3_read_already_logged": read_logged(add4_sha(), "W3"),
        "read_refusals_other_than_trigger": w3_refusals(add4_sha()),
        "rated_rows": None,  # needs the feature build: --allow-2027-history
        "unrated_rows": None,
    }
    if a.allow_2027_history:  # rehearsal: the whole read pipeline, scored against made-up totals
        guard4()
        rows = w3_scored_rows(joined)  # the read's rows, so its unrated count is this one
        out["rated_rows"] = out["unrated_rows"] = 0
        if len(rows):
            arts = json.loads(ART_TOTAL.read_text(encoding="utf-8"))
            m = w3_candidate(rows, w3_rule(), arts)
            w3_score(m, w3_made_up_totals(m))
            out["rated_rows"] = int(m["rated"].sum())
            out["unrated_rows"] = int((~m["rated"]).sum())
        out["rehearsal"] = f"ok ({len(rows)} rows built and scored on made-up totals)"
    print(json.dumps(out, indent=1))
    return 0


# ============================================================================================ addendum-4
def build_addendum4() -> dict[str, Any]:
    sel = json.loads(SELECT_PATH.read_text(encoding="utf-8"))
    tot, spr = (json.loads(p.read_text(encoding="utf-8")) for p in (ART_TOTAL, ART_SPREAD))
    return {
        "id": "ncaab-forward-261127-addendum-4-challenger",
        "date": "2026-11-27",
        "operator_instruction": "build and test, and then compare with current model PnL and accuracy",
        "not_a_promotion": "research artifact only; not served, not wired into any job, no src/config/ledger/state edit",
        "relation": {
            "addendum_1": fw.addendum_sha(),
            "a2": fw.a2_sha(),
            "addendum_2": fp.add2_sha(),
            "addendum_3": fa.add3_sha(),
            "phase1_rule": fw.PHASE1_RULE_SHA,
        },
        "spec_selection": {
            "fit": "phase-1 train window (< 2023-12-18); served residual = actual - served v6 total (v7 margin)",
            "choice": "phase-1 validation window only: lowest validation MAE among S0 (shift) and ridge-with-"
            "intercept specs over groups x alpha {1, 10, 100, 1000}; S0 unless the best spec's plain 95% LB of "
            "the MAE gain vs S0 is > 0",
            "total_grid": [list(g) for g in TOTAL_GROUPS],
            "spread_exploratory_grid": [list(g) for g in SPREAD_GROUPS],
            "selection_sha256": fw.sha_file(SELECT_PATH),
            "total_chosen": sel["total"]["chosen"],
            "spread_chosen": sel["spread_exploratory"]["chosen"],
        },
        "artifacts": {
            "total-v6-bc-candidate": {
                "path": str(ART_TOTAL.relative_to(REPO)).replace("\\", "/"),
                "artifact_sha256": tot["artifact_sha256"],
                "file_sha256": fw.sha_file(ART_TOTAL),
            },
            "spread-v7-bc-exploratory": {
                "path": str(ART_SPREAD.relative_to(REPO)).replace("\\", "/"),
                "artifact_sha256": spr["artifact_sha256"],
                "file_sha256": fw.sha_file(ART_SPREAD),
            },
            "moneyline": "none: phase-1 a:moneyline NO-IMPROVEMENT; nothing plausible to build",
        },
        "windows": {
            "W1": "phase-1 holdout (>= 2025-02-09, <= 2025-26): ALREADY READ in phase 1 -> PROVISIONAL; accuracy only "
            "(no historical Polymarket asks, so no PnL)",
            "W2": "2026-27 game days <= 2026-11-26: read three times before (addenda 1-3) -> PROVISIONAL, head-to-head "
            "only; accuracy on the addendum-3 served cohort (one row per game), PnL on the addendum-1 first-sighting "
            "keys (one row per key, real two-sided ask)",
            "W3": f"FRESH: 2026-27 game days >= {W3_FIRST_DAY}, served total v6 events at the earliest pre-tip row, "
            f"local finals only; CONFIRMATORY; read once, not before {W3_EARLIEST_READ} and only with >= "
            f"{W3_MIN_GAMES} games settled locally; primary test = total MAE vs served v6, two-sided 5%, "
            "date-clustered bootstrap; secondary = over Brier; label IMPROVES-ACCURACY / NO-DIFFERENCE / WORSE",
            "w3_coverage_sha256": fw.sha_file(W3_COVERAGE),
        },
        "accuracy_metrics": "total MAE/RMSE, bias (mean actual - mean), over Brier/log-loss/accuracy at the served "
        "line (pushes excluded), 10-bin calibration; paired differences served - candidate, date-clustered",
        "pnl": {
            "unit": "1U flat per first-sighting key at the ledger ask (archived_two_sided_bbo), net of 0.07 p (1 - p); "
            "pushes 0 and excluded",
            "rules": [
                "served as served (every key)",
                "served 5-12% band (ledger edge)",
                "CONTROL: served probability of the key's selection - ask - fee >= 0 (correction = 0)",
                "S0: shift-only probability - ask - fee >= 0",
                "CANDIDATE: candidate probability - ask - fee >= 0",
                "candidate band: candidate probability - ask in [5%, 12%)",
            ],
            "paired": "candidate rule - control rule per key (no bet = 0), date-clustered CI; ROI MDE reported",
        },
        "key_features_sha256": json.loads(KEY_MANIFEST.read_text(encoding="utf-8"))["sha256"],
        "price_format": "percent or cents only",
    }


def cmd_pin(_a: argparse.Namespace) -> int:
    ADD4_PATH.write_text(json.dumps(build_addendum4(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    sha = lc.canonical_sha256(json.loads(ADD4_PATH.read_text(encoding="utf-8")))
    ADD4_STAMP.write_text(f"{sha}  addendum_challenger_261127.json\n", encoding="utf-8")
    print(sha)
    return 0


def add4_sha() -> str:
    return lc.canonical_sha256(json.loads(ADD4_PATH.read_text(encoding="utf-8")))


def cmd_verify_pin(_a: argparse.Namespace) -> int:
    sha = add4_sha()
    ok = sha == ADD4_STAMP.read_text(encoding="utf-8").split()[0]
    print(f"{'OK' if ok else 'MISMATCH'} {sha}")
    return 0 if ok else 1


def _git(args: list[str]) -> bool:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, check=False).returncode == 0


def guard4(git: Callable[[list[str]], bool] | None = _git) -> str:
    sha = add4_sha()
    if sha != ADD4_STAMP.read_text(encoding="utf-8").split()[0]:
        fw.refuse("addendum-4 sha differs from its stamp")
    add = json.loads(ADD4_PATH.read_text(encoding="utf-8"))
    for art in ("total-v6-bc-candidate", "spread-v7-bc-exploratory"):
        if fw.sha_file(REPO / add["artifacts"][art]["path"]) != add["artifacts"][art]["file_sha256"]:
            fw.refuse(f"{art} artifact differs from addendum-4")
    if add["key_features_sha256"] != fw.sha_file(KEY_FEATS):
        fw.refuse("key features differ from addendum-4")
    if git is not None:
        for rel in (ADD4_REL, ADD4_STAMP_REL):
            if not git(["ls-files", "--error-unmatch", rel]) or not git(
                ["diff", "--quiet", "HEAD", "--", rel]
            ):
                fw.refuse(f"{rel} is not committed clean")
    return sha


def read_logged(sha: str, window: str, path: Path | None = None) -> bool:
    p = path or READ_LOG
    if not p.exists():
        return False
    for x in p.read_text(encoding="utf-8").splitlines():
        if x.strip():
            e = json.loads(x)
            if e.get("addendum4_sha256") == sha and e.get("window") == window:
                return True
    return False


def append_read_line(sha: str, window: str, path: Path | None = None) -> None:
    p = path or READ_LOG
    if read_logged(sha, window, p):
        fw.refuse(f"window {window} was already read under this addendum-4 sha (one read per window)")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"addendum4_sha256": sha, "window": window,
                             "at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                             "challenger_py_sha256": fw.sha_file(Path(__file__))}, sort_keys=True) + "\n")  # fmt: skip


def w3_allowed(today: date, n_settled: int) -> bool:
    return today.isoformat() >= W3_EARLIEST_READ and n_settled >= W3_MIN_GAMES


# ============================================================================================ scoring
def accuracy_block(dates: np.ndarray, act: np.ndarray, line: np.ndarray, mu_s: np.ndarray, p_s: np.ndarray,
                   arms: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:  # fmt: skip
    Ls = fa.per_row(mu_s, p_s, act, line)
    o = np.where(np.isnan(act), np.nan, np.where(act > line, 1.0, np.where(act < line, 0.0, np.nan)))
    out: dict[str, Any] = {"served": {**fa.summarize_losses(Ls), "bias": float(np.nanmean(act - mu_s)),
                                      "calibration": fa.calibration_table(p_s, o)}}  # fmt: skip
    for name, (mu, p) in arms.items():
        L = fa.per_row(mu, p, act, line)
        rec = {
            **fa.summarize_losses(L),
            "bias": float(np.nanmean(act - mu)),
            "calibration": fa.calibration_table(p, o),
        }
        for k, key in (("ae", "mae"), ("brier", "brier"), ("logloss", "logloss"), ("miss", "accuracy")):
            rec[f"d_{key}"] = fa.paired_stat(dates, Ls[k] - L[k])
        rec["d_rmse"] = fa.rmse_diff(dates, Ls["se"], L["se"])
        out[name] = rec
    return out


def read_w1(rule: dict, joined: pd.DataFrame, arts: dict) -> dict[str, Any]:
    out = {}
    for market, art in arts.items():
        d = rows_for(joined, rule, market, "holdout")
        mu_col, sc_col, dist_col, line_col = (
            ("served_mu_total", "served_scale_total", "served_dist_total", "line_total") if market == "total"
            else ("served_mu_margin", "served_scale_margin", "served_dist", "line_spread_home"))  # fmt: skip
        mu_s = d[mu_col].to_numpy(float)
        act = mu_s + d[ycol(market)].to_numpy(float)
        line = d[line_col].to_numpy(float)
        sc, dist = d[sc_col].to_numpy(float), d[dist_col].to_numpy()

        def p(
            mu: np.ndarray, sc: np.ndarray = sc, line: np.ndarray = line, dist: np.ndarray = dist
        ) -> np.ndarray:
            return ev.p_above_line(mu, sc, line, dist)

        mu_s0 = mu_s + art["k0_shift_points"]
        arms = {"S0_shift": (mu_s0, p(mu_s0))}
        if art["groups"]:
            mu_c = mu_s + correction(art, d, rule)
            arms["candidate"] = (mu_c, p(mu_c))
        out[market] = {"games": len(d), "line": "ESPN close (phase-1 library)",
                       **accuracy_block(d["game_date"].to_numpy(), act, line, mu_s, p(mu_s), arms)}  # fmt: skip
    return out


def key_frame() -> pd.DataFrame:
    rows = pd.DataFrame(fw.read_jsonl(fw.ROWS_PATH))
    d = rows[rows["no_call"].isna() & rows["market_type"].isin(["spread", "total"])].reset_index(drop=True)
    d = d.merge(pd.read_parquet(KEY_FEATS), on="pick_id", how="left")
    return fa._phase1_cols(d, True)


def pnl_rules(d: pd.DataFrame, market: str, art: dict, rule: dict, act: np.ndarray) -> dict[str, Any]:
    sel = d["selection"].str.lower().to_numpy()
    home = np.isin(sel, ["home", "over"])
    side = np.where(home, 1.0, -1.0)
    ask = d["ask"].astype(float).to_numpy()
    allin = ask + fp.fee(ask)
    line = d["line_home"].to_numpy(float)
    mu_s = d["mu"].to_numpy(float)

    def psel(mu: np.ndarray) -> np.ndarray:
        ph = prob_home_over(mu, d, market, line)
        return np.where(home, ph, 1 - ph)

    p_serv = psel(mu_s)
    p_s0 = psel(mu_s + art["k0_shift_points"])
    p_c = psel(mu_s + correction(art, d, rule)) if art["groups"] else p_s0
    edge = d["edge"].astype(float).to_numpy() if "edge" in d else p_serv - ask
    sides = {
        "served_as_served": side,
        "served_edge_5_12": np.where((edge >= EDGE_BAND[0]) & (edge < EDGE_BAND[1]), side, 0.0),
        "control_served_prob_rule": np.where(p_serv - allin >= 0, side, 0.0),
        "S0_shift_rule": np.where(p_s0 - allin >= 0, side, 0.0),
        "candidate_rule": np.where(p_c - allin >= 0, side, 0.0),
        "candidate_band_5_12": np.where((p_c - ask >= EDGE_BAND[0]) & (p_c - ask < EDGE_BAND[1]), side, 0.0),
    }
    out = {k: fp.block(d, s, ask, act) for k, s in sides.items()}
    dates = d["game_day"].to_numpy()

    def pnl(s: np.ndarray) -> np.ndarray:
        return fp.bet_pnl(fp.side_won(s, act, line), np.where(s != 0, ask, np.nan))

    for name in ("candidate_rule", "S0_shift_rule"):
        diff = pnl(sides[name]) - pnl(sides["control_served_prob_rule"])
        ok = ~np.isnan(act)
        out[f"{name}_minus_control"] = {**fa.paired_stat(dates[ok], diff[ok]), "units": float(diff[ok].sum()),
            "both": int(((sides[name] != 0) & (sides["control_served_prob_rule"] != 0)).sum()),
            "only_rule": int(((sides[name] != 0) & (sides["control_served_prob_rule"] == 0)).sum()),
            "only_control": int(((sides[name] == 0) & (sides["control_served_prob_rule"] != 0)).sum())}  # fmt: skip
    return out


def read_w2(rule: dict, arts: dict) -> dict[str, Any]:
    finals = fw.index_final_scores()
    srv, _ = fw.join_outcomes(fa.load_served(), finals, True)
    keys, _ = fw.join_outcomes(key_frame(), finals, True)
    out = {}
    for market, art in arts.items():
        model = "ncaab-total-v6" if market == "total" else "ncaab-spread-v7"
        d = srv[srv["no_call"].isna() & (srv["model_id"] == model).to_numpy()].reset_index(drop=True)
        act = d["actual_total" if market == "total" else "actual_margin"].to_numpy(float)
        line = d["line_home"].to_numpy(float)
        mu_s = d["mu"].to_numpy(float)
        mu_s0 = mu_s + art["k0_shift_points"]
        arms = {"S0_shift": (mu_s0, prob_home_over(mu_s0, d, market, line))}
        if art["groups"]:
            mu_c = mu_s + correction(art, d, rule)
            arms["candidate"] = (mu_c, prob_home_over(mu_c, d, market, line))
        acc = accuracy_block(d["game_day"].to_numpy(), act, line, mu_s,
                             d["p_home_or_over_served"].to_numpy(float), arms)  # fmt: skip
        k = keys[keys["model_id"] == model].reset_index(drop=True)
        ka = k["actual_total" if market == "total" else "actual_margin"].to_numpy(float)
        out[market] = {"accuracy_games": len(d), "accuracy": acc, "pnl_keys": len(k),
                       "pnl": pnl_rules(k, market, art, rule, ka)}  # fmt: skip
    return out


# ============================================================================================ W3 read
def w3_rule() -> dict[str, Any]:
    """The phase-1 rule (design columns) through its own guard, without loading any phase-1 outcome."""
    rule, sha = ev.guard()
    if sha != fw.PHASE1_RULE_SHA:
        fw.refuse("phase-1 rule sha changed")
    return rule


def w3_candidate(d: pd.DataFrame, rule: dict, art: dict) -> pd.DataFrame:
    """Phase-1 features per decision day (history stops at that day, as ``focus_261127/frame.features``), then
    the frozen candidate's mean and over probability. Uses no target-game outcome."""
    saved, loader = fw.LAST_GAME_DAY, fw.event_from_player_box
    parts = []

    def played_only(record: dict, conference: dict) -> dict | None:
        # the shared loader takes an empty "Final" summary as a real 0-0 game
        return loader(record, conference) if w3_played(record) else None

    fw.event_from_player_box = played_only
    try:
        for day, g in d.groupby("decision_day"):
            fw.LAST_GAME_DAY = day
            feats, _ = fp.build_features(g, True)
            parts.append(feats)
    finally:
        fw.LAST_GAME_DAY, fw.event_from_player_box = saved, loader
    feats = pd.concat(parts, ignore_index=True)
    keep = [c for c in feats.columns if c != "pick_id" and c not in d.columns]
    m = d.merge(feats[["pick_id", *keep]], on="pick_id", how="left", validate="one_to_one")
    m["rated"] = m["rated"].astype("boolean").fillna(False).astype(bool)
    m = fa._phase1_cols(m, True)
    m["mu_candidate"] = m["mu"].to_numpy(float) + correction(art, m, rule)
    m["p_over_candidate"] = prob_home_over(m["mu_candidate"].to_numpy(float), m, "total",
                                           m["line_home"].to_numpy(float))  # fmt: skip
    need = ["mu", "mu_candidate", "p_over_candidate", "p_home_or_over_served", "line_home"]
    if not np.isfinite(m[need].to_numpy(float)).all():
        fw.refuse("a served or candidate number is missing; nothing has been read")
    return m


def w3_made_up_totals(m: pd.DataFrame) -> np.ndarray:
    return m["line_home"].to_numpy(float) + np.where(np.arange(len(m)) % 2 == 0, 3.5, -3.5)


def w3_label(ci95: list[float]) -> str:
    """``ci95`` is of served minus candidate absolute error: above zero means the candidate is more accurate."""
    lo, hi = ci95
    if lo > 0:
        return "IMPROVES-ACCURACY"
    if hi < 0:
        return "WORSE"
    return "NO-DIFFERENCE"


def w3_score(m: pd.DataFrame, act: np.ndarray) -> dict[str, Any]:
    dates = m["game_day"].to_numpy()
    arms = {"candidate": (m["mu_candidate"].to_numpy(float), m["p_over_candidate"].to_numpy(float))}
    acc = accuracy_block(dates, act, m["line_home"].to_numpy(float), m["mu"].to_numpy(float),
                         m["p_home_or_over_served"].to_numpy(float), arms)  # fmt: skip
    cand = acc["candidate"]
    return {
        "games": len(m),
        "game_days": len(set(dates.tolist())),
        "first_day": str(min(dates)),
        "last_day": str(max(dates)),
        "primary_total_mae": {"served_v6": acc["served"]["mae"], "candidate": cand["mae"],
                              "served_minus_candidate": cand["d_mae"]},
        "secondary_over_brier": {"served_v6": acc["served"]["brier"], "candidate": cand["brier"],
                                 "served_minus_candidate": cand["d_brier"]},
        "label": w3_label(cand["d_mae"]["ci95"]),
        "accuracy": acc,
    }


def w3_refusals(sha: str) -> list[str]:
    """Every one-read or pin reason W3 must not run, apart from its trigger and the completeness checks."""
    reasons = []
    if read_logged(sha, "W3"):
        reasons.append("window W3 was already read (one read per window)")
    if (OUT / "result_W3.json").exists():
        reasons.append("result_W3.json exists: window W3 was already read")
    reasons += sealed_guard.unclean(GUARD_REPO, W3_TRACKED, W3_CLEAN_PATHS)
    reasons += sealed_guard.read_once_refusals(
        GUARD_REPO, W3_MARKER, ((W3_RESULT_REL, None), (W3_READ_LOG_REL, '"window": "W3"'))
    )
    return reasons


def cmd_read_w3(a: argparse.Namespace, sha: str) -> int:
    if not (a.allow_2027_history and a.allow_2027_outcomes):
        fw.refuse("W3 is read once: it needs --allow-2027-history and --allow-2027-outcomes")
    path = OUT / "result_W3.json"
    reasons = w3_refusals(sha)
    if reasons:
        fw.refuse("; ".join(reasons))
    today = w3_today()
    if today < W3_EARLIEST_READ:
        fw.refuse(f"W3 is pinned for a read not before {W3_EARLIEST_READ} (Eastern today {today})")
    d = w3_cohort(Path(a.ledgers_db), today)
    joined = w3_join(d, today)
    counts = w3_counts(d, joined, today)
    n = counts["w3_settled_locally_now"]
    if not w3_allowed(date.fromisoformat(today), n):
        fw.refuse(f"W3 needs >= {W3_MIN_GAMES} games settled locally; {n} so far")
    if counts["other_no_call"]:
        fw.refuse(f"{counts['other_no_call']} served events carry an unexpected no-call reason: {counts['no_call']}")
    reasons = w3_gap_refusals(a, counts, W3_GAPS)
    if reasons:
        days = ", ".join(counts["days_with_served_events_and_no_local_final"]) or "none"
        fw.refuse(f"{'; '.join(reasons)} (days with no final at all: {days})")
    settled = joined[joined["actual_total"].notna()]
    actual = dict(zip(settled["pick_id"], settled["actual_total"].astype(float), strict=True))
    art = json.loads(ART_TOTAL.read_text(encoding="utf-8"))
    m = w3_candidate(w3_scored_rows(joined), w3_rule(), art)
    unrated = int((~m["rated"]).sum())
    reasons = w3_gap_refusals(a, {"unrated_rows": unrated}, W3_UNRATED)
    if reasons:
        fw.refuse("; ".join(reasons))
    w3_score(m, w3_made_up_totals(m))  # a code fault must surface before the read is spent
    accepted = {**{key: counts[key] for key, *_ in W3_GAPS}, "unrated_rows": unrated}
    sealed_guard.claim(GUARD_REPO, W3_MARKER, {"addendum4_sha256": sha, "read_on_et_date": today})
    append_read_line(sha, "W3")
    res = {"addendum4_sha256": sha, "window": "W3", "read_on_et_date": today, "coverage": counts,
           "rated_rows": len(m) - unrated, "accepted_gaps": accepted,
           **w3_score(m, m["pick_id"].map(actual).to_numpy(float))}  # fmt: skip
    fw.write_json(path, res)
    print(json.dumps(ev._jsonable({k: res[k] for k in ("games", "game_days", "first_day", "last_day",
                                  "primary_total_mae", "secondary_over_brier", "label")}), indent=1))  # fmt: skip
    print(f"wrote {path}; commit it with {READ_LOG.name}")
    return 0


def cmd_read(a: argparse.Namespace) -> int:
    sha = guard4()
    if a.window == "W3":
        return cmd_read_w3(a, sha)
    if a.window == "W2":
        fw.require_opt_in(a.allow_2027_outcomes, "2026-27 outcomes (challenger W2)")
    rule, joined = fw.phase1_joined()
    arts = {"total": json.loads(ART_TOTAL.read_text(encoding="utf-8")),
            "spread": json.loads(ART_SPREAD.read_text(encoding="utf-8"))}  # fmt: skip
    append_read_line(sha, a.window)
    res = read_w1(rule, joined, arts) if a.window == "W1" else read_w2(rule, arts)
    path = OUT / f"result_{a.window}.json"
    fw.write_json(path, {"addendum4_sha256": sha, "window": a.window, **res})
    print(f"wrote {path}")
    return 0


STAGES: dict[str, Callable[[argparse.Namespace], int]] = {
    "select": cmd_select,
    "features": cmd_features,
    "w3-coverage": cmd_w3_coverage,
    "pin": cmd_pin,
    "verify-pin": cmd_verify_pin,
    "read": cmd_read,
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=list(STAGES))
    p.add_argument("--window", choices=["W1", "W2", "W3"])
    p.add_argument("--ledgers-db", default=str(fw.DEFAULT_LEDGER))
    p.add_argument("--allow-2027-history", action="store_true")
    p.add_argument("--allow-2027-outcomes", action="store_true")
    for _key, flag, what, _fix in (*W3_GAPS, *W3_UNRATED):
        p.add_argument(flag, type=int, metavar="N", help=f"W3: read although exactly N {what}")
    a = p.parse_args(argv)
    return STAGES[a.stage](a)


if __name__ == "__main__":
    raise SystemExit(main())
