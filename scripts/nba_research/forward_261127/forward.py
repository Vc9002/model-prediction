"""NBA forward read of the phase-1 pinned rules on settled 2026-27 games (quick-261127-fwd). RESEARCH ONLY.

Operator correction 2026-11-27: the settled 2026-27 games ARE the intended forward test. Phase 1
(``scripts/nba_research/lab_261127``) fenced them off; its guard, rules and sha256 stamps stay unedited
and are imported read-only. This module is the separate, opt-in path: the only function that attaches a
2026-27 score is ``join_forward_outcomes``, and without ``allow_current_season=True`` it defers to the
phase-1 guard, which refuses. The CLI opt-in is the flag ``--allow-2026-27-outcomes`` on ``read``.

Nothing served is replayed (phase 1's parity check failed): the forward rows are what was SERVED, read
from the flat ledger read-only (first-sighting rows with a decision-time executable quote, the real ask
recovered from the archived snapshot). Outcomes come from the locally ingested ESPN scoreboard.

    python forward.py fit                              # prior-season frozen fits -> frozen_fits.json
    python forward.py verify-pin                       # addendum hash, committed, ancestor of HEAD
    python forward.py coverage                         # outcome-free coverage, MDE, fabricated-null plumbing
    python forward.py read --allow-2026-27-outcomes    # the ONE logged read
"""

from __future__ import annotations

import argparse
import copy
import functools
import json
import math
import sys
import time
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / "lab_261127"
sys.path.insert(0, str(LAB))
import evaluate as ev
import inventory
import lab_common as lc
import structure as st

from model_prediction.domain import EASTERN, parse_utc
from model_prediction.portfolio.auto_buyer_ledger import taker_fee_per_share

REPO = lc.REPO
OUT = REPO / "outputs" / "nba" / "forward_261127"
ADDENDUM = HERE / "rule_forward_addendum_261127.json"
ADDENDUM_SHA = HERE / "rule_forward_addendum_261127.sha256"
FROZEN_FITS = OUT / "frozen_fits.json"
COVERAGE = OUT / "coverage.json"
READ_LOG = OUT / "read_log.jsonl"
RESULTS = OUT / "forward_results.json"
FEATURE_RULE = LAB / "rule_feature_lab_261127.json"
HISTORY = REPO / "data" / "historical" / "nba_games_all.jsonl"
OPT_IN_FLAG = "--allow-2026-27-outcomes"

FORWARD_SEASON_YEAR = lc.BANNED_SEASON_YEAR_MIN  # 2027 = 2026-27
V9_SPREAD = "nba-spread-margin-v9"
ANCHOR = "nba-anchor-v10"
V10_ID = "a|cover|V10"
SIGMA_COVER = ev.SIGMA["spread"]  # 14.0, phase-1 served_probs
PROB_TOL = 0.0015  # ledger model_probability is rounded to 6 dp; the payload mean to full precision
SETTLE_LAG = timedelta(hours=4)  # a game counts as settled 4 h after tip (NBA games end in ~2.5 h)
REFIT_EVERY_DAYS = 7
PHASE1_V10_VALIDATION_POINT = 0.015259785072568715  # validation_screen.json a|cover|V10 stat.point
PHASE1_V10_VALIDATION_N = 853
PHASE1_V10_HOLDOUT_POINT = 0.015531717688379064  # holdout.json a|cover|V10 stat.point
K = 3
ALPHA = 0.05
ALPHA_K_TWO_SIDED = 2 * ALPHA / K  # percentile alpha whose one tail is the one-sided 0.05/K bound
Z_K = float(norm.ppf(1 - ALPHA / K))
Z_POWER = float(norm.ppf(0.80))
MIN_N = 200
DRAWS = lc.BOOTSTRAP_DRAWS
SEED = lc.BOOTSTRAP_SEED
FABRICATED_SEEDS = 100
FABRICATED_DRAWS = 1000
PLUMBING_MAX_SHARE = 0.10
FEE_SENSITIVITY = lc.FEE_SENSITIVITY_COEFFICIENT  # 0.06 (anchor-v10 artifact); primary is 0.07

# The one SQL against the ledger before the read. No result / pnl / score / closing / legacy-odds field.
FORWARD_SQL = (
    "SELECT pick_id, model_id, market_type, selection, line, edge, market_probability, model_probability, "
    "created_at_utc, event_id, event_start_utc, "
    "json_extract(decision_payload_json, '$.market_quote_provenance'), "
    "json_extract(decision_payload_json, '$.market_quote_source'), "
    "json_extract(decision_payload_json, '$.market_quote_observed_at_utc'), "
    "json_extract(decision_payload_json, '$.market_quote_timestamp_valid'), "
    "json_extract(decision_payload_json, '$.market_quote_reconstructed'), "
    "json_extract(decision_payload_json, '$.market_snapshot_archive_path'), "
    "json_extract(decision_payload_json, '$.market_snapshot_record_id'), "
    "json_extract(decision_payload_json, '$.home_team'), "
    "json_extract(decision_payload_json, '$.away_team'), "
    "json_extract(decision_payload_json, '$.model_input_snapshot_json') "
    "FROM ledger_records WHERE ledger_tier = 'flat' AND sport = 'nba'"
)
FORWARD_COLUMNS = (
    "pick_id",
    "model_id",
    "market_type",
    "selection",
    "line",
    "edge",
    "market_probability",
    "model_probability",
    "created_at_utc",
    "event_id",
    "event_start_utc",
    "provenance",
    "quote_source",
    "quote_observed_at_utc",
    "quote_timestamp_valid",
    "quote_reconstructed",
    "snapshot_path",
    "snapshot_record_id",
    "home_team",
    "away_team",
    "model_input",
)
# Read only AFTER the logged read, for the grading-sanity cross-check against the ledger's own grade.
RESULT_SQL = "SELECT pick_id, result FROM ledger_records WHERE ledger_tier = 'flat' AND sport = 'nba'"
HISTORY_KEYS_OUTCOME_FREE = ("event_id", "season_year", "season_type", "status", "event_start_utc")


class ForwardGuardError(Exception):
    """The forward path refused (pin, frozen-fit hash, opt-in or a data conflict)."""


# ------------------------------------------------------------------ the opt-in join


def _forward_labels(row: Mapping[str, Any]) -> tuple[int | None, str | None]:
    season = lc._season_label(row)
    day = lc._date_label(row)
    if season is None and day is None:
        raise lc.CurrentSeasonOutcomeError(f"row has neither season_year nor a parseable date: {dict(row)!r}")
    return season, day


def is_forward_row(row: Mapping[str, Any]) -> bool:
    """2026-27 by both labels whenever present (season_year 2027, ET date on/after 2026-07-01)."""
    season, day = _forward_labels(row)
    if season is not None and season != FORWARD_SEASON_YEAR:
        return False
    return day is None or date.fromisoformat(day) >= date.fromisoformat(lc.OUTCOME_DATE_CUTOFF_ET)


def forward_score_lookup(scoreboard: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """event_id -> score, completed regular-season 2026-27 records only.

    The history file is ingest-ordered and can repeat an event; duplicates must agree or the read fails
    closed (never last-line-wins).
    """
    out: dict[str, dict[str, Any]] = {}
    for rec in scoreboard:
        if str(rec.get("status")) != "completed" or str(rec.get("season_type")) != "regular-season":
            continue
        try:
            if not is_forward_row(rec):
                continue
            home, away = int(rec["home_score"]), int(rec["away_score"])
        except (lc.CurrentSeasonOutcomeError, KeyError, TypeError, ValueError):
            continue
        eid = str(rec["event_id"])
        hit = {
            "home_score": home,
            "away_score": away,
            "score_et_date": lc.et_date_of(rec["event_start_utc"]),
            "score_season_year": FORWARD_SEASON_YEAR,
        }
        if eid in out and (out[eid]["home_score"], out[eid]["away_score"]) != (home, away):
            raise ForwardGuardError(f"conflicting completed score records for event {eid}")
        out[eid] = hit
    return out


def join_forward_outcomes(
    rows: Sequence[Mapping[str, Any]],
    scoreboard: Sequence[Mapping[str, Any]],
    *,
    allow_current_season: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The forward path's ONLY score-attaching function.

    Without the explicit opt-in it is the phase-1 join (which refuses every 2026-27 row). With it, it
    takes 2026-27 rows only: a prior-season row here is a plumbing error and raises.
    """
    if not allow_current_season:
        return lc.join_outcomes(rows, scoreboard)
    for row in rows:
        if not is_forward_row(row):
            raise ForwardGuardError(f"forward join got a non-2026-27 row: {dict(row)!r}")
    lookup = forward_score_lookup(scoreboard)
    joined, unjoinable = [], 0
    for row in rows:
        hit = lookup.get(str(row.get("event_id")))
        if hit is None:
            unjoinable += 1
            continue
        joined.append({**row, **hit})
    days = sorted(r["score_et_date"] for r in joined)
    audit = {
        "guard": "forward_261127.join_forward_outcomes (explicit opt-in)",
        "opt_in": OPT_IN_FLAG,
        "n_input": len(rows),
        "n_joined": len(joined),
        "n_unjoinable": unjoinable,
        "min_et_date": days[0] if days else None,
        "max_et_date": days[-1] if days else None,
        "seasons": [FORWARD_SEASON_YEAR] if joined else [],
    }
    return joined, audit


# ------------------------------------------------------------------ the in-season refit cutoff (ARM B)


def settled_before(event_start_utc: Any, cutoff_utc: datetime) -> bool:
    """A 2026-27 game may train a refit at ``cutoff_utc`` only if it ended strictly before it."""
    return parse_utc(str(event_start_utc)) + SETTLE_LAG < cutoff_utc


def refit_cutoffs(first_decision_et: str, last_decision_et: str) -> list[datetime]:
    """00:00 ET on the first forward decision date and every 7 days after (refit at most weekly)."""
    day = date.fromisoformat(first_decision_et)
    end = date.fromisoformat(last_decision_et)
    out = []
    while day <= end:
        out.append(datetime(day.year, day.month, day.day, tzinfo=EASTERN).astimezone(UTC))
        day += timedelta(days=REFIT_EVERY_DAYS)
    return out


def cutoff_for(decision_utc: datetime, cutoffs: Sequence[datetime]) -> datetime:
    """The latest refit cutoff at or before the decision (never after it)."""
    usable = [c for c in cutoffs if c <= decision_utc]
    if not usable:
        raise ForwardGuardError(f"no refit cutoff at or before {decision_utc.isoformat()}")
    return usable[-1]


def in_season_training(
    rows: Sequence[Mapping[str, Any]], cutoff_utc: datetime, scored_event_ids: set[str] | None = None
) -> list[Mapping[str, Any]]:
    """In-season rows usable by a refit at ``cutoff_utc``: settled strictly before it, never a scored game."""
    out = [r for r in rows if settled_before(r["event_start_utc"], cutoff_utc)]
    if scored_event_ids:
        leaked = {str(r["event_id"]) for r in out} & scored_event_ids
        if leaked:
            raise ForwardGuardError(f"refit would train on the game being scored: {sorted(leaked)[:3]}")
    return out


# ------------------------------------------------------------------ fits (identical code to phase 1)


def logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def fit_logit_slope(p: np.ndarray, o: np.ndarray) -> dict[str, float]:
    """evaluate.calibrator('logit_slope') with its coefficients exposed (same estimator, same features)."""
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), np.asarray(o).astype(int))
    return {"intercept": float(lr.intercept_[0]), "slope": float(lr.coef_[0, 0]), "n": len(p)}


def apply_logit_slope(fit: Mapping[str, float], p: np.ndarray) -> np.ndarray:
    z = fit["intercept"] + fit["slope"] * logit(p)
    return 1.0 / (1.0 + np.exp(-z))


def fit_margin_on_line(line: np.ndarray, margin: np.ndarray) -> dict[str, float]:
    """Transparent baseline: home margin = a + b x line (harness convention), Normal residual."""
    x = np.column_stack([np.ones(len(line)), np.asarray(line, float)])
    coef, *_ = np.linalg.lstsq(x, np.asarray(margin, float), rcond=None)
    resid = np.asarray(margin, float) - x @ coef
    sigma = float(np.sqrt(np.sum(resid**2) / max(1, len(resid) - 2)))
    return {"a": float(coef[0]), "b": float(coef[1]), "sigma": sigma, "n": len(line)}


def margin_line_cover(fit: Mapping[str, float], line: np.ndarray) -> np.ndarray:
    line = np.asarray(line, float)
    p = norm.cdf((fit["a"] + (fit["b"] - 1.0) * line) / fit["sigma"])
    return np.clip(p, 1e-6, 1 - 1e-6)


def _array_sha(*arrays: np.ndarray) -> str:
    import hashlib

    digest = hashlib.sha256()
    for a in arrays:
        digest.update(np.ascontiguousarray(np.asarray(a, float)).tobytes())
    return digest.hexdigest()


@functools.lru_cache(maxsize=1)
def prior_training_sets() -> dict[str, Any]:
    """Phase-1 train rows (ARM A) and all prior seasons (ARM B prior part / B0), both via phase-1 code."""
    rule = json.loads(FEATURE_RULE.read_text(encoding="utf-8"))
    spec = next(s for s in rule["candidates"] if s["id"] == V10_ID)
    frames = ev.load_frames()
    base = frames["base"]
    scoreboard = lc.load_jsonl(ev.ft.SCOREBOARD)

    def data_of(upto: str | None):
        part = base if upto is None else base[base["et_date"] < upto]
        joined, audit = lc.join_outcomes(
            part[["event_id", "season_year", "event_start_utc"]].to_dict("records"), scoreboard
        )
        return ev.attach(part, joined), audit

    data_pre, audit_pre = data_of(rule["split"]["holdout_start"])
    e_a = ev.Evaluator(rule, frames, data_pre, draws=0)
    d_tr, p_tr, o_tr = e_a._prob_rows(spec, "train")
    d_v, p_v, o_v = e_a._prob_rows(spec, "validation")
    rule_all = copy.deepcopy(rule)
    rule_all["split"]["validation_start"] = lc.OUTCOME_DATE_CUTOFF_ET
    rule_all["split"]["holdout_start"] = lc.OUTCOME_DATE_CUTOFF_ET
    data_all, audit_all = data_of(None)
    e_all = ev.Evaluator(rule_all, frames, data_all, draws=0)
    d_all, p_all, o_all = e_all._prob_rows(spec, "train")
    return {
        "rule": rule,
        "spec": spec,
        "train": (d_tr, p_tr, o_tr),
        "validation": (d_v, p_v, o_v),
        "all_prior": (d_all, p_all, o_all),
        "audits": [audit_pre, audit_all],
    }


def frozen_fits() -> dict[str, Any]:
    sets = prior_training_sets()
    d_tr, p_tr, o_tr = sets["train"]
    _d_v, p_v, o_v = sets["validation"]
    d_all, p_all, o_all = sets["all_prior"]
    arm_a = fit_logit_slope(p_tr, o_tr) | {"train_base_rate": float(np.mean(o_tr))}
    # identity check 1: same predictions as phase 1's calibrator object
    phase1_cal = ev.calibrator("logit_slope", p_tr, o_tr)
    max_dev = float(np.max(np.abs(phase1_cal(p_v) - apply_logit_slope(arm_a, p_v))))
    # identity check 2: reproduce the pinned phase-1 validation point
    point = float(np.mean((p_v - o_v) ** 2 - (apply_logit_slope(arm_a, p_v) - o_v) ** 2))
    reproduced = len(o_v) == PHASE1_V10_VALIDATION_N and abs(point - PHASE1_V10_VALIDATION_POINT) < 1e-9
    if not reproduced or max_dev > 1e-9:
        raise ForwardGuardError(
            f"phase-1 V10 fit not reproduced: n {len(o_v)}, point {point!r}, calibrator max dev {max_dev}"
        )
    b0 = fit_logit_slope(p_all, o_all)
    tb_a = fit_margin_on_line(d_tr["line_margin"].to_numpy(), d_tr["y_margin"].to_numpy())
    tb_b0 = fit_margin_on_line(d_all["line_margin"].to_numpy(), d_all["y_margin"].to_numpy())
    payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "source": "phase-1 code (evaluate.load_frames, Evaluator._prob_rows, calibrator logit_slope), prior seasons only",
        "v10_arm_a": arm_a
        | {
            "train_window": f"et_date < {sets['rule']['split']['validation_start']} (phase-1 train split)",
            "train_sha": _array_sha(p_tr, o_tr),
            "validation_reproduction": {
                "n": len(o_v),
                "point": point,
                "phase1_point": PHASE1_V10_VALIDATION_POINT,
                "match": reproduced,
                "max_abs_dev_vs_phase1_calibrator": max_dev,
            },
        },
        "v10_b0_all_prior": b0
        | {
            "train_window": "every prior-season library row (2017-18 .. 2025-26), deep replay",
            "train_sha": _array_sha(p_all, o_all),
            "role": "descriptive decomposition (ARM B prior part without in-season rows)",
        },
        "margin_on_line_a": tb_a | {"train_window": "phase-1 train split, close line", "role": "descriptive"},
        "margin_on_line_b0": tb_b0 | {"train_window": "all prior seasons, close line", "role": "descriptive"},
        "prior_outcome_join_audit": lc.merge_audits(sets["audits"]),
    }
    payload["fit_hash"] = lc.canonical_sha256(
        {k: payload[k] for k in ("v10_arm_a", "v10_b0_all_prior", "margin_on_line_a", "margin_on_line_b0")}
        | {"generated_utc": None}
    )
    return payload


def _fits_hash(fits: Mapping[str, Any]) -> str:
    """Recomputes the stored hash over the coefficient blocks (validation stats included)."""
    return lc.canonical_sha256(
        {k: fits[k] for k in ("v10_arm_a", "v10_b0_all_prior", "margin_on_line_a", "margin_on_line_b0")}
        | {"generated_utc": None}
    )


# ------------------------------------------------------------------ forward rows (outcome-free)


def load_forward_ledger(ledgers_db: Path) -> list[dict[str, Any]]:
    conn = lc.connect_ro(ledgers_db)
    try:
        fetched = conn.execute(FORWARD_SQL).fetchall()
    finally:
        conn.close()
    rows = [dict(zip(FORWARD_COLUMNS, rec, strict=True)) for rec in fetched]
    return [r for r in rows if r.get("event_start_utc") and is_forward_row(r)]


def load_history_outcome_free(path: Path = HISTORY) -> dict[str, dict[str, Any]]:
    """event_id -> {season_year, season_type, status, event_start_utc}; no score field is kept."""
    out: dict[str, dict[str, Any]] = {}
    for rec in lc.load_jsonl(path):
        row = {k: rec.get(k) for k in HISTORY_KEYS_OUTCOME_FREE}
        if str(row.get("status")) != "completed" or str(row.get("season_type")) != "regular-season":
            continue
        try:
            if not is_forward_row(row):
                continue
        except lc.CurrentSeasonOutcomeError:
            continue
        out[str(row["event_id"])] = row
    return out


def v10_input(row: Mapping[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Served home-cover probability Phi((mean - L) / 14) from the served payload, fail closed.

    L is the payload's ``inference_inputs.line`` (away line = home-margin line, + = home favoured). The
    ledger ``line`` is selection-oriented, so a home row must carry -L and an away row +L; the selected
    side's probability must reproduce the ledger ``model_probability``.
    """
    try:
        mi = row.get("model_input")
        mi = json.loads(mi) if isinstance(mi, str) else (mi or {})
        inp = mi.get("inference_inputs") or {}
        mean, line, sd = float(inp["mean"]), float(inp["line"]), float(inp["sd"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None, "NO_CALL_INPUT_MISSING"
    if not all(math.isfinite(v) for v in (mean, line, sd)):
        return None, "NO_CALL_INPUT_MISSING"
    selection = str(row.get("selection") or "").lower()
    try:
        ledger_line = float(row["line"])
        served = float(row["model_probability"])
    except (KeyError, TypeError, ValueError):
        return None, "NO_CALL_LEDGER_FIELD_MISSING"
    expected = {"home": -line, "away": line}.get(selection)
    if expected is None or abs(ledger_line - expected) > 1e-9:
        return None, "NO_CALL_SIGN_MISMATCH"
    if abs(sd - SIGMA_COVER) > 1e-9:
        return None, "NO_CALL_SD_NOT_14"
    p_home = float(norm.cdf((mean - line) / SIGMA_COVER))
    p_sel = p_home if selection == "home" else 1.0 - p_home
    if abs(p_sel - served) > PROB_TOL:
        return None, "NO_CALL_PROB_MISMATCH"
    return {"p_home_cover": p_home, "home_line": line, "mean": mean, "away_favoured": line < 0}, "ok"


def decision_et_date(row: Mapping[str, Any]) -> str:
    return parse_utc(str(row["created_at_utc"])).astimezone(EASTERN).date().isoformat()


def v10_forward_rows(
    ledger: Sequence[Mapping[str, Any]], history: Mapping[str, Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One row per (event, spread, selection) key: earliest qualifying v9 row, inputs verified."""
    rows = [r for r in ledger if r["model_id"] == V9_SPREAD and str(r["market_type"]).lower() == "spread"]
    fs = inventory.first_sightings(rows)
    causes: Counter[str] = Counter()
    sign_check: Counter[str] = Counter()
    out = []
    for key, v in sorted(fs.items()):
        first = v["first"]
        if first is None:
            causes["no_qualifying_row"] += 1
            continue
        inp, why = v10_input(first)
        if inp is None:
            causes[why] += 1
            continue
        sign_check[f"{'away' if inp['away_favoured'] else 'home'}_favoured_{first['selection']}"] += 1
        settled = str(first["event_id"]) in history
        causes["ok_settled" if settled else "ok_not_yet_settled"] += 1
        if not settled:
            continue
        out.append(
            {
                "key": "|".join(key),
                "event_id": str(first["event_id"]),
                "event_start_utc": str(first["event_start_utc"]),
                "season_year": FORWARD_SEASON_YEAR,
                "created_at_utc": str(first["created_at_utc"]),
                "decision_et_date": decision_et_date(first),
                "et_date": lc.et_date_of(first["event_start_utc"]),
                "selection": str(first["selection"]).lower(),
                **inp,
            }
        )
    every_row = Counter(v10_input(r)[1] for r in rows)
    return out, {
        "v9_spread_rows": len(rows),
        "keys": len(fs),
        "key_causes": dict(causes),
        "every_row_input_check": dict(every_row),
        "orientation_of_ok_first_sightings": dict(sign_check),
    }


# ------------------------------------------------------------------ S2 forward candidates (price-only)


def s2_candidates(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """First qualifying DraftKings TOTAL move per event (phase-1 S2 semantics), priced on Polymarket.

    Move: consecutive DK observations, |delta| >= 1.0 pt, later observation >= 30 min before tip, first
    such move only (``structure.first_qualifying_move``). Bet: the moved-toward side at the PRE-move line,
    at the first Polymarket instant at/after the move and before tip, real ask on that contract. A pre-move
    line with no half-point Polymarket rung is NO_CALL.
    """
    snaps = st.load_snapshots(root)
    per_event = st._instants(snaps)
    pm_index: dict[tuple[datetime, str], str] = {}
    for eid, seq in per_event.items():
        if seq:
            nick = st.home_nickname(next((r.get("event_title") for r in seq[0][1]), None))
            if nick:
                pm_index[(seq[0][1][0]["_start"], nick.lower())] = eid
    dk: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    seen = set()
    for r in st.load_espn_capture(root):
        key = (r["event_id"], r["_t"])
        if key not in seen and r.get("total_line") is not None:
            seen.add(key)
            dk[str(r["event_id"])].append(r)
    causes: Counter[str] = Counter()
    out = []
    dk_dates = sorted({r["_t"].astimezone(EASTERN).date().isoformat() for seq in dk.values() for r in seq})
    for espn_id, seq in sorted(dk.items()):
        seq.sort(key=lambda r: r["_t"])
        start, home = seq[0]["_start"], str(seq[0].get("home_team") or "")
        movement = [{"t": r["_t"].isoformat(), "line": float(r["total_line"])} for r in seq]
        move = st.first_qualifying_move(movement, start.isoformat(), "total")
        if move is None:
            causes["no_qualifying_move"] += 1
            continue
        pm_eid = next((e for (s, n), e in pm_index.items() if s == start and home.lower().endswith(n)), None)
        if pm_eid is None:
            causes["NO_CALL_NO_POLYMARKET_EVENT"] += 1
            continue
        pm_seq = per_event[pm_eid]
        nick = st.home_nickname(next((r.get("event_title") for r in pm_seq[0][1]), None))
        side = "yes" if move["direction"] == "up" else "no"
        x = float(move["pre_line"])
        if abs(x * 2 % 2 - 1) > 1e-9:
            causes["NO_CALL_INTEGER_PRE_LINE"] += 1
            continue
        move_t = parse_utc(move["move_utc"])
        times = [t for t, _ in pm_seq]
        i = bisect_left(times, move_t)
        ask, t_pm = None, None
        while i < len(pm_seq) and pm_seq[i][0] < start:
            ask = st._pm_contract(pm_seq[i][1], "total", x, side, nick)
            if ask is not None:
                t_pm = pm_seq[i][0]
                break
            i += 1
        if ask is None:
            causes["NO_CALL_NO_RUNG_AT_PRE_LINE_BEFORE_TIP"] += 1
            continue
        before = None  # premise descriptive: the same contract's ask at the last PM instant before the move
        j = bisect_left(times, move_t) - 1
        while j >= 0:
            before = st._pm_contract(pm_seq[j][1], "total", x, side, nick)
            if before is not None:
                break
            j -= 1
        causes["priced"] += 1
        out.append(
            {
                "event_id": espn_id,
                "event_start_utc": start.isoformat(),
                "season_year": FORWARD_SEASON_YEAR,
                "et_date": start.astimezone(EASTERN).date().isoformat(),
                "pre_line": x,
                "post_line": float(move["post_line"]),
                "direction": move["direction"],
                "move_utc": move["move_utc"],
                "minutes_before_tip": move["minutes_before_tip"],
                "first_dk_item_is_pre_line": bool(move["opening_jump"]),
                "pm_observed_utc": t_pm.isoformat() if t_pm else None,
                "pm_delay_min": (t_pm - move_t).total_seconds() / 60.0 if t_pm else None,
                "ask": float(ask),
                "fee": float(taker_fee_per_share(float(ask))),
                "ask_before_move": None if before is None else float(before),
            }
        )
    return out, {
        "dk_events": len(dk),
        "dk_capture_dates": dk_dates,
        "causes": dict(causes),
        "left_truncation": "the DK capture starts some hours before tip, so the 'first' move is the first "
        "one inside the capture window, not the first since the market opened",
    }


# ------------------------------------------------------------------ descriptive ledger keys (all models)


def priced_first_sightings(
    ledger: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Per model and market: first qualifying row per key with the real ask recovered from the snapshot."""
    snaps = inventory.SnapshotIndex()
    out, causes = [], Counter()
    by_model: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in ledger:
        by_model[(str(r["model_id"]), str(r["market_type"]).lower())].append(r)
    for (model, market), rows in sorted(by_model.items()):
        for key, v in sorted(inventory.first_sightings(rows).items()):
            first = v["first"]
            if first is None:
                causes[f"{model}|no_qualifying_row"] += 1
                continue
            if not first.get("snapshot_path") or not first.get("snapshot_record_id"):
                causes[f"{model}|no_snapshot_path"] += 1
                continue
            snap, why = snaps.lookup(str(first["snapshot_path"]), str(first["snapshot_record_id"]))
            if snap is None:
                causes[f"{model}|{why}"] += 1
                continue
            ask, why = inventory.recovered_ask(first, snap)
            if ask is None or first.get("model_probability") is None:
                causes[f"{model}|{why if ask is None else 'no_model_probability'}"] += 1
                continue
            out.append(
                {
                    "model_id": model,
                    "market_type": market,
                    "pick_id": first["pick_id"],
                    "event_id": str(first["event_id"]),
                    "event_start_utc": str(first["event_start_utc"]),
                    "season_year": FORWARD_SEASON_YEAR,
                    "et_date": lc.et_date_of(first["event_start_utc"]),
                    "selection": str(first["selection"]).lower(),
                    "line": None if first.get("line") in (None, "") else float(first["line"]),
                    "model_probability": float(first["model_probability"]),
                    "stored_edge": None if first.get("edge") in (None, "") else float(first["edge"]),
                    "ask": float(ask),
                    "real_edge": float(first["model_probability"]) - float(ask),
                }
            )
    return out, dict(causes)


def grade_selection(market: str, selection: str, line: float | None, home: int, away: int) -> int | None:
    """1 win / 0 loss / None push for a selection-oriented ledger line (spread line is the selection's)."""
    if market == "moneyline":
        return int((home > away) if selection == "home" else (away > home)) if home != away else None
    if line is None:
        return None
    if market == "spread":
        own = (home - away) if selection == "home" else (away - home)
        value = own + line
        return None if value == 0 else int(value > 0)
    if market == "total":
        total = home + away
        if total == line:
            return None
        return int(total > line) if selection == "over" else int(total < line)
    return None


# ------------------------------------------------------------------ statistics


def boot(
    terms: Mapping[str, np.ndarray],
    dates: Sequence[str],
    fn: Callable[[Mapping[str, float]], float],
    draws: int = DRAWS,
    seed: int = SEED,
) -> dict[str, Any]:
    """Date-clustered percentile bootstrap (phase-1 stream): point, plain 95%, K=3 one-sided bounds, p."""
    unique = {d: i for i, d in enumerate(sorted(set(dates)))}
    codes = np.array([unique[d] for d in dates], dtype=np.int64)
    n_dates = len(unique)
    per = {k: np.bincount(codes, weights=np.asarray(v, float), minlength=n_dates) for k, v in terms.items()}
    point = fn({k: float(v.sum()) for k, v in per.items()})
    rng = np.random.default_rng(seed)
    vals = np.empty(draws)
    for i in range(draws):
        counts = np.bincount(rng.integers(0, n_dates, size=n_dates), minlength=n_dates)
        vals[i] = fn({k: float(counts @ v) for k, v in per.items()})
    vals = vals[np.isfinite(vals)]
    nan = float("nan")
    if len(vals) == 0 or n_dates == 0:
        return {
            "point": point,
            "lo95": nan,
            "hi95": nan,
            "lo_k": nan,
            "hi_k": nan,
            "p_gt0": nan,
            "p_lt0": nan,
            "se": nan,
            "n_dates": n_dates,
            "draws": 0,
        }
    lo, hi = np.percentile(vals, [2.5, 97.5])
    lo_k, hi_k = np.percentile(vals, [100 * ALPHA_K_TWO_SIDED / 2, 100 * (1 - ALPHA_K_TWO_SIDED / 2)])
    return {
        "point": float(point),
        "lo95": float(lo),
        "hi95": float(hi),
        "lo_k": float(lo_k),
        "hi_k": float(hi_k),
        "p_gt0": (float(np.sum(vals <= 0)) + 1.0) / (len(vals) + 1.0),
        "p_lt0": (float(np.sum(vals >= 0)) + 1.0) / (len(vals) + 1.0),
        "se": float(np.std(vals, ddof=1)),
        "n_dates": n_dates,
        "draws": len(vals),
    }


def mean_fn(s: Mapping[str, float]) -> float:
    return s["d"] / s["n"] if s["n"] else float("nan")


def stat_mean(d: np.ndarray, dates: Sequence[str], draws: int = DRAWS) -> dict[str, Any]:
    return boot({"d": np.asarray(d, float), "n": np.ones(len(d))}, dates, mean_fn, draws=draws)


def holm(pvals: Mapping[str, float]) -> dict[str, float]:
    return ev.holm(pvals)


def mde(se: float) -> float:
    return (Z_K + Z_POWER) * se


# ------------------------------------------------------------------ the three family members


def cover_outcomes(rows: Sequence[Mapping[str, Any]], scores: Mapping[str, Mapping[str, Any]]):
    """(kept rows, home-cover outcome) at each key's own decision line; pushes and unscored dropped."""
    kept, o = [], []
    for r in rows:
        s = scores.get(r["event_id"])
        if s is None:
            continue
        margin = s["home_score"] - s["away_score"]
        if margin == r["home_line"]:
            continue
        kept.append(r)
        o.append(int(margin > r["home_line"]))
    return kept, np.asarray(o, int)


def arm_b_predictions(
    rows: Sequence[Mapping[str, Any]],
    outcomes: np.ndarray,
    prior: tuple[np.ndarray, np.ndarray],
    train_pool: Sequence[Mapping[str, Any]],
    pool_outcomes: np.ndarray,
    fitter: Callable[[np.ndarray, np.ndarray], Mapping[str, float]] = fit_logit_slope,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Walk-forward ARM B: per scored row, the refit at its latest weekly cutoff (strictly-prior games).

    ``train_pool`` are the in-season rows that may train (their outcome comes from ``pool_outcomes``),
    gated by ``in_season_training``; the scored rows' own games are refused by the leak check.
    """
    p_prior, o_prior = prior
    decisions = [parse_utc(r["created_at_utc"]) for r in rows]
    if not rows:
        return np.empty(0), []
    first = min(d.astimezone(EASTERN).date() for d in decisions).isoformat()
    last = max(d.astimezone(EASTERN).date() for d in decisions).isoformat()
    cutoffs = refit_cutoffs(first, last)
    fits: dict[datetime, Mapping[str, float]] = {}
    log = []
    pool_index = {id(r): i for i, r in enumerate(train_pool)}
    for c in cutoffs:
        scored = {r["event_id"] for r, d in zip(rows, decisions, strict=True) if cutoff_for(d, cutoffs) == c}
        usable = in_season_training(train_pool, c, scored)
        idx = [pool_index[id(r)] for r in usable]
        p_in = np.asarray([train_pool[i]["p_home_cover"] for i in idx], float)
        o_in = np.asarray(pool_outcomes[idx], int) if idx else np.empty(0, int)
        fit = fitter(np.concatenate([p_prior, p_in]), np.concatenate([o_prior, o_in]))
        fits[c] = fit
        log.append(
            {
                "cutoff_utc": c.isoformat(),
                "in_season_rows": len(idx),
                "in_season_games": len({train_pool[i]["event_id"] for i in idx}),
                "prior_rows": len(p_prior),
                "in_season_weight_share": len(idx) / (len(idx) + len(p_prior)),
                "fit": dict(fit),
                "scored_rows": sum(1 for d in decisions if cutoff_for(d, cutoffs) == c),
            }
        )
    preds = np.asarray(
        [
            apply_logit_slope(fits[cutoff_for(d, cutoffs)], np.asarray([r["p_home_cover"]]))[0]
            for r, d in zip(rows, decisions, strict=True)
        ]
    )
    return preds, log


def family_stats(
    v10_rows: Sequence[Mapping[str, Any]],
    s2_rows: Sequence[Mapping[str, Any]],
    scores: Mapping[str, Mapping[str, Any]],
    fits: Mapping[str, Any],
    prior: tuple[np.ndarray, np.ndarray],
    draws: int = DRAWS,
    plumbing: bool = False,
) -> dict[str, Any]:
    """V10 (served vs ARM A), S2 ROI at the real ask, ARM B vs ARM A (paired Brier). ``plumbing`` swaps
    the V10 reference to the constant train base rate (phase-1 plumbing convention)."""
    kept, o = cover_outcomes(v10_rows, scores)
    p = np.asarray([r["p_home_cover"] for r in kept], float)
    dates = [r["et_date"] for r in kept]
    pa = apply_logit_slope(fits["v10_arm_a"], p)
    ref = np.full(len(o), fits["v10_arm_a"].get("train_base_rate", 0.5)) if plumbing else p
    out: dict[str, Any] = {}
    out["v10"] = {
        "n_rows": len(o),
        "n_games": len({r["event_id"] for r in kept}),
        "stat": stat_mean((ref - o) ** 2 - (pa - o) ** 2, dates, draws),
    }
    if not plumbing and len(o):
        out["v10"]["brier_served"] = float(np.mean((p - o) ** 2))
        out["v10"]["brier_arm_a"] = float(np.mean((pa - o) ** 2))
        out["v10"]["logloss_served"] = ev.logloss(p, o)
        out["v10"]["logloss_arm_a"] = ev.logloss(pa, o)
    pb, log = arm_b_predictions(kept, o, prior, kept, o)
    out["arm_b_vs_a"] = {
        "n_rows": len(o),
        "n_games": out["v10"]["n_games"],
        "stat": stat_mean((pa - o) ** 2 - (pb - o) ** 2, dates, draws),
        "refits": log,
    }
    if not plumbing and len(o):
        out["arm_b_vs_a"]["brier_arm_b"] = float(np.mean((pb - o) ** 2))
    wins, ret, s2_dates = [], [], []
    for r in s2_rows:
        s = scores.get(r["event_id"])
        if s is None:
            continue
        g = st.grade_s2("total", r, s["home_score"], s["away_score"])
        if g is None:
            continue
        cost = r["ask"] + r["fee"]
        wins.append(g)
        ret.append((1.0 - cost) / cost if g else -1.0)
        s2_dates.append(r["et_date"])
    out["s2"] = {
        "n_rows": len(ret),
        "n_games": len(ret),
        "stat": stat_mean(np.asarray(ret, float), s2_dates, draws),
        "hit_rate": float(np.mean(wins)) if wins else None,
        "hit_stat": stat_mean(np.asarray(wins, float) - st.BREAK_EVEN, s2_dates, draws) if wins else None,
        "mean_cost_cents": float(100 * np.mean([r["ask"] + r["fee"] for r in s2_rows])) if s2_rows else None,
    }
    return out


def fabricated_scores(
    v10_rows: Sequence[Mapping[str, Any]], s2_rows: Sequence[Mapping[str, Any]], seed: int
) -> dict[str, dict[str, Any]]:
    """DRY RUN ONLY, never real: a null scoreboard centred on each event's first decision line."""
    rng = np.random.default_rng(seed)
    centre: dict[str, list[float]] = {}
    for r in sorted(v10_rows, key=lambda r: r["created_at_utc"]):
        centre.setdefault(r["event_id"], [float(r["home_line"]), 224.0])
    for r in s2_rows:
        centre.setdefault(r["event_id"], [0.0, 224.0])[1] = float(r["pre_line"])
    out = {}
    for eid, (cm, ct) in sorted(centre.items()):
        margin = cm + rng.normal(0, 13)
        total = ct + rng.normal(0, 18)
        out[eid] = {"home_score": round((total + margin) / 2), "away_score": round((total - margin) / 2)}
    return out


# ------------------------------------------------------------------ pin


def verify_addendum() -> dict[str, str]:
    try:
        return lc.verify_pin(ADDENDUM, ADDENDUM_SHA)
    except lc.PinError as exc:
        raise ForwardGuardError(f"addendum pin refused: {exc}") from None


def load_fits_checked(addendum: Mapping[str, Any]) -> dict[str, Any]:
    fits = json.loads(FROZEN_FITS.read_text(encoding="utf-8"))
    if _fits_hash(fits) != fits["fit_hash"] or fits["fit_hash"] != addendum["frozen_fits"]["fit_hash"]:
        raise ForwardGuardError("frozen_fits.json does not match the hash pinned in the addendum")
    return fits


def _fits_for_stats(fits: Mapping[str, Any], prior: tuple[np.ndarray, np.ndarray]) -> dict[str, Any]:
    a = dict(fits["v10_arm_a"])
    return {"v10_arm_a": a | {"train_base_rate": a.get("train_base_rate", 0.5)}}


# ------------------------------------------------------------------ commands


def cmd_fit(_args: argparse.Namespace) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    payload = frozen_fits()
    ev.write_json(FROZEN_FITS, payload)
    print(json.dumps({k: payload[k] for k in ("v10_arm_a", "v10_b0_all_prior", "fit_hash")}, indent=1))
    return 0


def _forward_inputs(root: Path) -> dict[str, Any]:
    ledger = load_forward_ledger(root / "ledgers" / "ledgers.db")
    history = load_history_outcome_free()
    v10_rows, v10_cov = v10_forward_rows(ledger, history)
    s2_all, s2_cov = s2_candidates(root)
    s2_rows = [r for r in s2_all if r["event_id"] in history]
    s2_cov["priced_settled"] = len(s2_rows)
    s2_cov["priced_not_yet_settled"] = len(s2_all) - len(s2_rows)
    priced, priced_causes = priced_first_sightings(ledger)
    priced_settled = [r for r in priced if r["event_id"] in history]
    return {
        "ledger": ledger,
        "history": history,
        "v10_rows": v10_rows,
        "v10_cov": v10_cov,
        "s2_rows": s2_rows,
        "s2_cov": s2_cov,
        "priced": priced_settled,
        "priced_causes": priced_causes,
        "priced_unsettled": len(priced) - len(priced_settled),
    }


def _span(rows: Sequence[Mapping[str, Any]], key: str = "et_date") -> list[str | None]:
    days = sorted(r[key] for r in rows)
    return [days[0], days[-1]] if days else [None, None]


def cmd_coverage(args: argparse.Namespace) -> int:
    """Outcome-free. Fabricated null scores only; no real 2026-27 score is loaded here."""
    addendum = json.loads(ADDENDUM.read_text(encoding="utf-8"))
    verify_addendum()
    fits = load_fits_checked(addendum)
    root = lc.runtime_root(args.runtime_root)
    t0 = time.time()
    data = _forward_inputs(root)
    sets = prior_training_sets()
    prior = (sets["all_prior"][1], sets["all_prior"][2])
    if _array_sha(*prior) != fits["v10_b0_all_prior"]["train_sha"]:
        raise ForwardGuardError("all-prior training arrays differ from the frozen fit")
    sfits = _fits_for_stats(fits, prior)
    seeds = range(1000, 1000 + args.seeds)
    runs = []
    for seed in seeds:
        fake = fabricated_scores(data["v10_rows"], data["s2_rows"], seed)
        real_ref = family_stats(data["v10_rows"], data["s2_rows"], fake, sfits, prior, args.draws)
        plumb = family_stats(data["v10_rows"], data["s2_rows"], fake, sfits, prior, args.draws, plumbing=True)
        runs.append({"seed": seed, "real_ref": real_ref, "plumb": plumb})
    members = {
        "v10": "V10 cover vs served (Brier)",
        "s2": "S2 stale total (ROI at real ask)",
        "arm_b_vs_a": "ARM B vs ARM A (paired Brier)",
    }
    mde_out, plumbing_out = {}, {}
    for m, label in members.items():
        ses = [r["real_ref"][m]["stat"]["se"] for r in runs if math.isfinite(r["real_ref"][m]["stat"]["se"])]
        n_rows = runs[0]["real_ref"][m]["n_rows"]
        n_games = runs[0]["real_ref"][m]["n_games"]
        med_se = float(np.median(ses)) if ses else float("nan")
        mde_out[m] = {
            "label": label,
            "n_rows_fabricated_run": n_rows,
            "n_games_fabricated_run": n_games,
            "median_se": med_se,
            "mde": mde(med_se) if ses else None,
        }
        if m == "arm_b_vs_a":
            passes = sum(
                1 for r in runs if r["plumb"][m]["stat"]["lo_k"] > 0 or r["plumb"][m]["stat"]["hi_k"] < 0
            )
        else:
            passes = sum(1 for r in runs if r["plumb"][m]["stat"]["lo_k"] > 0)
        plumbing_out[m] = {"seeds": len(runs), "passes": passes, "share": passes / len(runs)}
    insufficient = {
        "v10": data_n_games(data["v10_rows"]) < MIN_N
        or (mde_out["v10"]["mde"] or math.inf) > PHASE1_V10_HOLDOUT_POINT,
        "s2": len(data["s2_rows"]) < MIN_N,
        "arm_b_vs_a": data_n_games(data["v10_rows"]) < MIN_N,
    }
    leak_suspect = any(v["share"] > PLUMBING_MAX_SHARE for v in plumbing_out.values())
    by_model = Counter((r["model_id"], r["market_type"]) for r in data["priced"])
    payload = {
        "label": "OUTCOME-FREE: coverage, minimum detectable effect, fabricated-null plumbing",
        "generated_utc": datetime.now(UTC).isoformat(),
        "addendum_sha256": lc.canonical_sha256(addendum),
        "fit_hash": fits["fit_hash"],
        "history_file": str(HISTORY.relative_to(REPO)).replace("\\", "/"),
        "history_completed_regular_2026_27_events": len(data["history"]),
        "history_last_et_date": max(
            (lc.et_date_of(h["event_start_utc"]) for h in data["history"].values()), default=None
        ),
        "v10": {
            "coverage": data["v10_cov"],
            "settled_keys": len(data["v10_rows"]),
            "settled_games": data_n_games(data["v10_rows"]),
            "game_dates": _span(data["v10_rows"]),
            "decision_dates": _span(data["v10_rows"], "decision_et_date"),
            "et_dates": len({r["et_date"] for r in data["v10_rows"]}),
        },
        "s2": {
            "coverage": data["s2_cov"],
            "settled_priced_moves": len(data["s2_rows"]),
            "game_dates": _span(data["s2_rows"]),
            "median_pm_delay_min": _median([r["pm_delay_min"] for r in data["s2_rows"]]),
            "median_minutes_before_tip": _median([r["minutes_before_tip"] for r in data["s2_rows"]]),
        },
        "descriptive_priced_first_sightings": {
            "settled_keys_by_model_market": {f"{m}|{k}": n for (m, k), n in sorted(by_model.items())},
            "unsettled_keys": data["priced_unsettled"],
            "unpriced_causes": data["priced_causes"],
        },
        "mde": mde_out,
        "mde_method": f"median over {len(runs)} fabricated null scoreboards of the date-clustered bootstrap SE "
        f"({args.draws} draws), times z(1-0.05/{K}) + z(0.80)",
        "plumbing": plumbing_out,
        "plumbing_verdict": "LEAK_SUSPECT" if leak_suspect else "OK",
        "insufficient_n_pre_read": insufficient,
        "seconds": round(time.time() - t0, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    ev.write_json(COVERAGE, payload)
    (OUT / "coverage.md").write_text(render_coverage(payload), encoding="utf-8")
    print(json.dumps({"mde": mde_out, "plumbing": plumbing_out, "insufficient": insufficient}, indent=1))
    return 3 if leak_suspect else 0


def data_n_games(rows: Sequence[Mapping[str, Any]]) -> int:
    return len({r["event_id"] for r in rows})


def _median(values: Sequence[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return float(np.median(vals)) if vals else None


def _f(x: Any, nd: int = 4) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def render_coverage(c: Mapping[str, Any]) -> str:
    v, s = c["v10"], c["s2"]
    lines = [
        "# NBA forward read: outcome-free coverage and MDE (quick-261127-fwd)",
        "",
        (
            f"Generated {c['generated_utc']}. Addendum sha256 `{c['addendum_sha256'][:12]}`, frozen fits "
            f"`{c['fit_hash'][:12]}`. No real 2026-27 score was loaded; MDE and plumbing use fabricated null "
            "scoreboards. Prices in cents."
        ),
        "",
        (
            f"Scores file: `{c['history_file']}`, {c['history_completed_regular_2026_27_events']} completed regular-"
            f"season 2026-27 events, last ET date {c['history_last_et_date']}."
        ),
        "",
        "| Member | Unit | n rows | n games | Dates | Median SE | MDE (K=3, 80% power) | INSUFFICIENT-N (pre-read) |",
        "|---|---|---|---|---|---|---|---|",
        (
            f"| a\\|cover\\|V10 vs served | first-sighting v9 spread key | {v['settled_keys']} | {v['settled_games']} | "
            f"{v['game_dates'][0]} .. {v['game_dates'][1]} | {_f(c['mde']['v10']['median_se'])} Brier | "
            f"{_f(c['mde']['v10']['mde'])} Brier (phase-1 effect 0.0155) | {c['insufficient_n_pre_read']['v10']} |"
        ),
        (
            f"| S2 stale total | first qualifying DK move per game | {s['settled_priced_moves']} | "
            f"{s['settled_priced_moves']} | {s['game_dates'][0]} .. {s['game_dates'][1]} | "
            f"{_f(c['mde']['s2']['median_se'])} ROI | {_f(c['mde']['s2']['mde'])} ROI | "
            f"{c['insufficient_n_pre_read']['s2']} |"
        ),
        (
            f"| ARM B vs ARM A | same rows as V10 | {v['settled_keys']} | {v['settled_games']} | same | "
            f"{_f(c['mde']['arm_b_vs_a']['median_se'], 6)} Brier | {_f(c['mde']['arm_b_vs_a']['mde'], 6)} Brier | "
            f"{c['insufficient_n_pre_read']['arm_b_vs_a']} |"
        ),
        "",
        (
            f"min n = {MIN_N} games (phase-1 structure rule convention). V10 is also INSUFFICIENT-N when its MDE "
            "exceeds the phase-1 holdout effect (0.0155 Brier)."
        ),
        "",
        "## V10 input verification (every v9 spread row, outcome-free)",
        "",
        f"- v9 spread rows: {v['coverage']['v9_spread_rows']}; keys {v['coverage']['keys']}.",
        f"- every-row check: {json.dumps(v['coverage']['every_row_input_check'])}.",
        f"- first-sighting key causes: {json.dumps(v['coverage']['key_causes'])}.",
        f"- orientation of OK first sightings: {json.dumps(v['coverage']['orientation_of_ok_first_sightings'])}.",
        "",
        "## S2 candidates (price-only)",
        "",
        f"- DK events {s['coverage']['dk_events']}, capture dates {s['coverage']['dk_capture_dates']}.",
        (
            f"- causes: {json.dumps(s['coverage']['causes'])}; priced and settled {s['settled_priced_moves']}, "
            f"priced not yet settled {s['coverage']['priced_not_yet_settled']}."
        ),
        (
            f"- median Polymarket delay after the DK move {_f(s['median_pm_delay_min'], 1)} min; median move "
            f"{_f(s['median_minutes_before_tip'], 1)} min before tip."
        ),
        f"- {s['coverage']['left_truncation']}.",
        "",
        "## Descriptive priced first sightings (settled games)",
        "",
        f"- {json.dumps(c['descriptive_priced_first_sightings']['settled_keys_by_model_market'])}",
        f"- unpriced: {json.dumps(c['descriptive_priced_first_sightings']['unpriced_causes'])}",
        "",
        "## Fabricated-null plumbing",
        "",
        (
            f"Verdict **{c['plumbing_verdict']}** (stop if any share > {PLUMBING_MAX_SHARE:.0%}): "
            + "; ".join(f"{k} {v['passes']}/{v['seeds']}" for k, v in c["plumbing"].items())
            + ". V10 uses the phase-1 plumbing reference (constant train base rate), so a pass would mean the "
            "pipeline manufactures skill from noise."
        ),
        "",
    ]
    return "\n".join(lines)


def cmd_verify_pin(_args: argparse.Namespace) -> int:
    pin = verify_addendum()
    addendum = json.loads(ADDENDUM.read_text(encoding="utf-8"))
    load_fits_checked(addendum)
    for name in ("baseline", "feature_lab", "structure"):
        lc.verify_pin(LAB / f"rule_{name}_261127.json", LAB / f"rule_{name}_261127.sha256")
    print(f"addendum ok {pin['rule_sha256'][:12]} commit {pin['rule_commit'][:10]}; phase-1 pins ok")
    return 0


def cmd_read(args: argparse.Namespace) -> int:
    if not args.allow_2026_27_outcomes:
        print(f"REFUSED: the forward read needs {OPT_IN_FLAG}")
        return 2
    addendum = json.loads(ADDENDUM.read_text(encoding="utf-8"))
    pin = verify_addendum()
    fits = load_fits_checked(addendum)
    if not COVERAGE.is_file():
        raise ForwardGuardError("coverage.json (outcome-free, committed) must exist before the read")
    coverage = json.loads(COVERAGE.read_text(encoding="utf-8"))
    if READ_LOG.is_file() and READ_LOG.read_text(encoding="utf-8").strip() and not args.fabricate:
        raise ForwardGuardError("read_log.jsonl already has an entry: the forward read is one-shot")
    root = lc.runtime_root(args.runtime_root)
    t0 = time.time()
    data = _forward_inputs(root)
    sets = prior_training_sets()
    prior = (sets["all_prior"][1], sets["all_prior"][2])
    if _array_sha(*prior) != fits["v10_b0_all_prior"]["train_sha"]:
        raise ForwardGuardError("all-prior training arrays differ from the frozen fit")
    meta = {
        "addendum_sha256": pin["rule_sha256"],
        "addendum_commit": pin["rule_commit"],
        "fit_hash": fits["fit_hash"],
        "mode": "FABRICATED-DRY-RUN" if args.fabricate else "real",
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }
    if args.fabricate:
        scores = fabricated_scores(data["v10_rows"], data["s2_rows"], args.fabricate)
        out_path = Path(args.out) if args.out else OUT / "dry_run_results.json"
        audit = {"mode": "fabricated"}
    else:
        with READ_LOG.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(meta | {"members": ["v10", "s2", "arm_b_vs_a"]}, sort_keys=True) + "\n")
        all_rows = [
            {
                "event_id": r["event_id"],
                "event_start_utc": r["event_start_utc"],
                "season_year": FORWARD_SEASON_YEAR,
            }
            for r in data["v10_rows"] + data["s2_rows"] + data["priced"]
        ]
        joined, audit = join_forward_outcomes(all_rows, lc.load_jsonl(HISTORY), allow_current_season=True)
        scores = {r["event_id"]: r for r in joined}
        out_path = RESULTS
    sfits = _fits_for_stats(fits, prior)
    fam = family_stats(data["v10_rows"], data["s2_rows"], scores, sfits, prior, DRAWS)
    fam_plumb = family_stats(data["v10_rows"], data["s2_rows"], scores, sfits, prior, DRAWS, plumbing=True)
    p = {
        "v10": fam["v10"]["stat"]["p_gt0"],
        "s2": fam["s2"]["stat"]["p_gt0"],
        "arm_b_vs_a": min(fam["arm_b_vs_a"]["stat"]["p_gt0"], fam["arm_b_vs_a"]["stat"]["p_lt0"]),
    }
    adj = holm(p)
    insufficient = coverage["insufficient_n_pre_read"]
    verdicts = {}
    for m in ("v10", "s2"):
        stat = fam[m]["stat"]
        if insufficient[m]:
            verdicts[m] = "INSUFFICIENT-N"
        elif adj.get(m, 1.0) < ALPHA and stat["lo_k"] > 0:
            verdicts[m] = "CONFIRMED-FORWARD"
        else:
            verdicts[m] = "NOT-CONFIRMED"
    stat = fam["arm_b_vs_a"]["stat"]
    if insufficient["arm_b_vs_a"]:
        verdicts["arm_b_vs_a"] = "INSUFFICIENT-N"
    elif adj.get("arm_b_vs_a", 1.0) < ALPHA and stat["lo_k"] > 0:
        verdicts["arm_b_vs_a"] = "B-BETTER"
    elif adj.get("arm_b_vs_a", 1.0) < ALPHA and stat["hi_k"] < 0:
        verdicts["arm_b_vs_a"] = "A-BETTER"
    else:
        verdicts["arm_b_vs_a"] = "NO-DIFFERENCE"
    payload = {
        **meta,
        "label": "PROVISIONAL (phase-1 holdout windows were read before)",
        "outcome_join_audit": audit,
        "family": fam,
        "plumbing_reference_constant": {m: fam_plumb[m]["stat"] for m in ("v10", "arm_b_vs_a")},
        "holm_p": adj,
        "raw_p": p,
        "verdicts": verdicts,
        "descriptive": descriptives(data, scores, fits, prior, args),
        "seconds": None,
    }
    payload["seconds"] = round(time.time() - t0, 1)
    ev.write_json(out_path, payload)
    print(json.dumps({"verdicts": verdicts, "holm": adj, "n": {m: fam[m]["n_rows"] for m in fam}}, indent=1))
    return 0


def descriptives(data, scores, fits, prior, args) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # (a) ARM B decomposition and the transparent margin-on-line baseline (A vs B0 vs B)
    kept, o = cover_outcomes(data["v10_rows"], scores)
    if len(o):
        p = np.asarray([r["p_home_cover"] for r in kept], float)
        dates = [r["et_date"] for r in kept]
        pa = apply_logit_slope(fits["v10_arm_a"], p)
        pb0 = apply_logit_slope(fits["v10_b0_all_prior"], p)
        out["v10_b0_minus_a"] = stat_mean((pa - o) ** 2 - (pb0 - o) ** 2, dates)
        out["v10_brier"] = {
            "served": float(np.mean((p - o) ** 2)),
            "arm_a": float(np.mean((pa - o) ** 2)),
            "b0_all_prior": float(np.mean((pb0 - o) ** 2)),
            "coin_flip": float(np.mean((0.5 - o) ** 2)),
        }
        line = np.asarray([r["home_line"] for r in kept], float)
        ta = margin_line_cover(fits["margin_on_line_a"], line)
        tb0 = margin_line_cover(fits["margin_on_line_b0"], line)
        sets = prior_training_sets()
        d_all = sets["all_prior"][0]
        margins = np.asarray(
            [scores[r["event_id"]]["home_score"] - scores[r["event_id"]]["away_score"] for r in kept], float
        )
        tb = _tb_walk_forward(kept, margins, d_all["line_margin"].to_numpy(), d_all["y_margin"].to_numpy())
        out["margin_on_line"] = {
            "brier": {
                "arm_a": float(np.mean((ta - o) ** 2)),
                "b0": float(np.mean((tb0 - o) ** 2)),
                "arm_b": float(np.mean((tb - o) ** 2)),
            },
            "b_minus_a_improvement": stat_mean((ta - o) ** 2 - (tb - o) ** 2, dates),
            "served_minus_a_improvement": stat_mean((p - o) ** 2 - (ta - o) ** 2, dates),
            "note": "transparent baseline, descriptive only: home margin = a + b x line, Normal residual",
        }
        perm = []
        rng = np.random.default_rng(7)
        resid = margins - line
        by_date: dict[str, list[int]] = defaultdict(list)
        for i, d in enumerate(dates):
            by_date[d].append(i)
        for _ in range(200):
            r2 = resid.copy()
            for idx in by_date.values():
                r2[idx] = rng.permutation(resid[idx])
            keep = r2 != 0
            o2 = (r2 > 0).astype(int)[keep]
            base = np.full(int(keep.sum()), fits["v10_arm_a"]["train_base_rate"])
            s = stat_mean(
                (base - o2) ** 2 - (pa[keep] - o2) ** 2,
                [d for d, k in zip(dates, keep, strict=True) if k],
                500,
            )
            perm.append(s["lo_k"] > 0)
        out["v10_within_date_residual_permutation"] = {"seeds": 200, "passes": int(sum(perm))}
    # (b) S2 premise: did Polymarket still offer the pre-move price?
    s2 = data["s2_rows"]
    moved = [r for r in s2 if r["ask_before_move"] is not None]
    out["s2_premise"] = {
        "priced_moves": len(s2),
        "with_pre_move_pm_quote": len(moved),
        "ask_change_cents_after_minus_before": _dist(
            [100 * (r["ask"] - r["ask_before_move"]) for r in moved]
        ),
        "still_at_or_below_pre_move_ask": sum(1 for r in moved if r["ask"] <= r["ask_before_move"] + 1e-9),
        "cost_cents": _dist([100 * (r["ask"] + r["fee"]) for r in s2]),
        "pm_delay_min": _dist([r["pm_delay_min"] for r in s2]),
        "move_pts": _dist([abs(r["post_line"] - r["pre_line"]) for r in s2]),
    }
    graded = []
    for r in s2:
        sc = scores.get(r["event_id"])
        if sc is None:
            continue
        g = st.grade_s2("total", r, sc["home_score"], sc["away_score"])
        if g is not None:
            graded.append((r, g))
    out["s2_premise"]["graded"] = len(graded)
    out["s2_premise"]["hit_rate"] = float(np.mean([g for _, g in graded])) if graded else None
    out["s2_premise"]["roi_fee_006"] = (
        float(
            np.mean(
                [
                    ((1 - c) / c if g else -1.0)
                    for r, g in graded
                    for c in [r["ask"] + FEE_SENSITIVITY * r["ask"] * (1 - r["ask"])]
                ]
            )
        )
        if graded
        else None
    )
    # (c) all-model edge buckets and anchor-v10, first sighting, real ask, fee-netted
    out["edge_buckets"] = edge_buckets(data["priced"], scores)
    out["grading_sanity_vs_ledger_result"] = grading_sanity(data["priced"], scores, args)
    return out


def _tb_walk_forward(kept, margins, prior_line, prior_margin) -> np.ndarray:
    decisions = [parse_utc(r["created_at_utc"]) for r in kept]
    first = min(d.astimezone(EASTERN).date() for d in decisions).isoformat()
    last = max(d.astimezone(EASTERN).date() for d in decisions).isoformat()
    cutoffs = refit_cutoffs(first, last)
    fits = {}
    for c in cutoffs:
        idx = [i for i, r in enumerate(kept) if settled_before(r["event_start_utc"], c)]
        line = np.concatenate([prior_line, np.asarray([kept[i]["home_line"] for i in idx], float)])
        marg = np.concatenate([prior_margin, margins[idx]])
        fits[c] = fit_margin_on_line(line, marg)
    return np.asarray(
        [
            margin_line_cover(fits[cutoff_for(d, cutoffs)], np.asarray([r["home_line"]]))[0]
            for r, d in zip(kept, decisions, strict=True)
        ]
    )


def _dist(values: Sequence[float]) -> dict[str, Any]:
    return st._dist([v for v in values if v is not None])


def edge_buckets(
    priced: Sequence[Mapping[str, Any]], scores: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    rows = []
    for r in priced:
        s = scores.get(r["event_id"])
        if s is None:
            continue
        g = grade_selection(r["market_type"], r["selection"], r["line"], s["home_score"], s["away_score"])
        if g is None:
            continue
        cost = r["ask"] + taker_fee_per_share(r["ask"])
        cost6 = r["ask"] + FEE_SENSITIVITY * r["ask"] * (1 - r["ask"])
        rows.append(
            r
            | {"win": g, "ret": (1 - cost) / cost if g else -1.0, "ret6": (1 - cost6) / cost6 if g else -1.0}
        )

    def summarize(sub):
        if not sub:
            return {"n": 0}
        ret = np.asarray([x["ret"] for x in sub], float)
        return {
            "n": len(sub),
            "games": len({x["event_id"] for x in sub}),
            "hit_rate": float(np.mean([x["win"] for x in sub])),
            "mean_cost_cents": float(100 * np.mean([x["ask"] + taker_fee_per_share(x["ask"]) for x in sub])),
            "roi": stat_mean(ret, [x["et_date"] for x in sub]),
            "roi_fee_006": float(np.mean([x["ret6"] for x in sub])),
        }

    out: dict[str, Any] = {"all_models_real_edge": {}, "per_model": {}}
    for label, _, _ in inventory.BUCKETS:
        out["all_models_real_edge"][label] = summarize(
            [x for x in rows if inventory.bucket(x["real_edge"]) == label]
        )
    out["all_models_real_edge"]["edge >= 2%"] = summarize([x for x in rows if x["real_edge"] >= 0.02])
    for model, market in sorted({(x["model_id"], x["market_type"]) for x in rows}):
        sub = [x for x in rows if x["model_id"] == model and x["market_type"] == market]
        out["per_model"][f"{model}|{market}"] = {
            "all": summarize(sub),
            "real_edge >= 0": summarize([x for x in sub if x["real_edge"] >= 0]),
            "real_edge >= 2%": summarize([x for x in sub if x["real_edge"] >= 0.02]),
            "real_edge 5-12%": summarize([x for x in sub if 0.05 <= x["real_edge"] < 0.12]),
        }
    return out


def grading_sanity(priced, scores, args) -> dict[str, Any]:
    """After the read only: our ESPN grade vs the ledger's own settled result on the same pick ids."""
    if args.fabricate:
        return {"skipped": "fabricated run"}
    root = lc.runtime_root(args.runtime_root)
    conn = lc.connect_ro(root / "ledgers" / "ledgers.db")
    try:
        res = dict(conn.execute(RESULT_SQL).fetchall())
    finally:
        conn.close()
    agree, disagree, other = 0, [], Counter()
    for r in priced:
        s = scores.get(r["event_id"])
        if s is None:
            continue
        g = grade_selection(r["market_type"], r["selection"], r["line"], s["home_score"], s["away_score"])
        lr = str(res.get(r["pick_id"]) or "").lower()
        mapped = {"win": 1, "won": 1, "loss": 0, "lost": 0, "push": None}.get(lr, "other")
        if mapped == "other":
            other[lr] += 1
            continue
        if mapped == g:
            agree += 1
        else:
            disagree.append({"pick_id": r["pick_id"], "model": r["model_id"], "ours": g, "ledger": lr})
    return {
        "agree": agree,
        "disagree": len(disagree),
        "disagree_examples": disagree[:10],
        "ledger_other": dict(other),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fit")
    sub.add_parser("verify-pin")
    c = sub.add_parser("coverage")
    c.add_argument("--runtime-root")
    c.add_argument("--seeds", type=int, default=FABRICATED_SEEDS)
    c.add_argument("--draws", type=int, default=FABRICATED_DRAWS)
    r = sub.add_parser("read")
    r.add_argument("--runtime-root")
    r.add_argument("--allow-2026-27-outcomes", dest="allow_2026_27_outcomes", action="store_true")
    r.add_argument("--fabricate", type=int, default=0, help="DRY RUN with fake scores (never the real read)")
    r.add_argument("--out")
    args = ap.parse_args(argv)
    try:
        return {"fit": cmd_fit, "verify-pin": cmd_verify_pin, "coverage": cmd_coverage, "read": cmd_read}[
            args.cmd
        ](args)
    except (ForwardGuardError, lc.CurrentSeasonOutcomeError, lc.PinError) as exc:
        print(f"REFUSED: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
