"""Scorer for the pre-registered NCAAB spread v7 afternoon-vs-evening test (sealed test A3).

Spec (frozen, registered 2026-11-25): ``docs/research/ncaab_spread_v7_afternoon_test.md``. Choices made where the
spec is silent are listed in ``NOTES_261204.md`` next to this file.

    counts (default)  qualifying-pick counts, exclusion reasons and trigger status. It returns no result or
                      score column. "interim, no decision".
    read              the SINGLE read. Refuses before the trigger, refuses a second run.

Run from the live checkout (the read log lives under ``outputs/`` of the checkout that runs it):

    python scripts/ncaab_research/spread_v7_afternoon/afternoon.py
    python scripts/ncaab_research/spread_v7_afternoon/afternoon.py counts --rehearse-secondary
    python scripts/ncaab_research/spread_v7_afternoon/afternoon.py read --allow-outcomes

Open picks and placeholder scores through the cutoff block the read unless ``--accept-open-picks N`` and
``--accept-placeholder-scores N`` give exactly the counts that counts mode prints as
``open_picks_that_would_block_the_read`` and ``placeholder_score_picks_that_would_block_the_read``.

The read runs only from the main checkout and leaves a marker under the git common directory
(``sealed_guard``). The ledger and runtime root are only read. Prices are percent or cents.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(HERE.parent) not in sys.path:
    sys.path.append(str(HERE.parent))

import numpy as np
import sealed_guard
from scipy.stats import norm, ttest_ind

from model_prediction.domain import parse_utc
from model_prediction.portfolio.auto_buyer_report import build_auto_buyer_report
from model_prediction.portfolio.auto_buyer_tracking import (
    AT_OR_AFTER_CUTOFF,
    BEFORE_CUTOFF,
    EASTERN,
    tip_fields,
)

SPEC_REL = "docs/research/ncaab_spread_v7_afternoon_test.md"
SCRIPT_REL = "scripts/ncaab_research/spread_v7_afternoon/afternoon.py"
SPEC_PATH = REPO / SPEC_REL
SPEC_SHA256 = "9fbdbc272c14bbe23b66eccb101e2e5f3eedc059d707bf2b734e6f69d43a1417"  # LF line endings
OUT = REPO / "outputs" / "ncaab" / "spread_v7_afternoon"
READ_LOG = OUT / "read_log.jsonl"
RESULT = OUT / "result.json"
# where the log and result are committed, whatever the paths above are pointed at
READ_LOG_REL = "outputs/ncaab/spread_v7_afternoon/read_log.jsonl"
RESULT_REL = "outputs/ncaab/spread_v7_afternoon/result.json"
MARKER_NAME = "ncaab_spread_v7_afternoon"
GUARD_REPO = REPO
CLEAN_PATHS = (
    SPEC_REL,
    SCRIPT_REL,
    sealed_guard.SCRIPT_REL,
    "src/model_prediction/portfolio/auto_buyer_tracking.py",  # the tip window
    "src/model_prediction/portfolio/auto_buyer_report.py",  # the buyer tables
)
DEFAULT_RUNTIME = Path("E:/model-prediction-runtime")

# Fixed by the registration.
MODEL_ID = "ncaab-spread-v7"
FIRST_DAY = "2026-11-21"
BAND = (0.05, 0.12)
PROVENANCE = ("archived_two_sided_bbo", "decision_time_executable_quote")
TARGET_AFTERNOON = 150
DEADLINE = "2027-02-28"
ALPHA = 0.05
WINDOWS = (BEFORE_CUTOFF, AT_OR_AFTER_CUTOFF)
# printed by counts, recorded when accepted
OPEN_COUNT = "open_picks_that_would_block_the_read"
PLACEHOLDER_COUNT = "placeholder_score_picks_that_would_block_the_read"

BUYER_LEDGERS = (
    ("live", Path("auto_buyer_ledger.jsonl")),
    ("paper", Path("paper_auto_buyer") / "auto_buyer_ledger.jsonl"),
)


def refuse(msg: str) -> None:
    print(f"REFUSED: {msg}", file=sys.stderr)
    raise SystemExit(2)


def et_today() -> str:
    return datetime.now(EASTERN).date().isoformat()


def default_ledger(runtime_root: Path) -> Path:
    return runtime_root / "ledgers" / "ledgers.db"


# ============================================================================================ ledger (read only)
_SNAPSHOT = "json_extract(decision_payload_json, '$.model_input_snapshot_json')"
_BASE_COLUMNS = (
    ("pick_id", "pick_id"),
    ("event_id", "event_id"),
    ("event_start_utc", "event_start_utc"),
    ("created_at_utc", "created_at_utc"),
    ("edge", "edge"),
    ("ask", "market_probability"),
    ("selection", "selection"),
    ("line", "line"),
    ("status", "status"),
    (
        # a voided pick is stored as status 'settled', result 'push', with a void_reason
        "voided",
        (
            "(lower(coalesce(status, '')) = 'void' OR lower(coalesce(result, '')) = 'void' "
            "OR trim(coalesce(json_extract(decision_payload_json, '$.void_reason'), '')) <> '')"
        ),
    ),
    ("provenance", "json_extract(decision_payload_json, '$.market_quote_provenance')"),
    ("ts_valid", "json_extract(decision_payload_json, '$.market_quote_timestamp_valid')"),
    ("home_team", "json_extract(decision_payload_json, '$.home_team')"),
    ("away_team", "json_extract(decision_payload_json, '$.away_team')"),
    (
        "margin_engine",
        f"CASE WHEN json_valid({_SNAPSHOT}) THEN json_extract({_SNAPSHOT}, '$.features.margin_engine') END",
    ),
)
def _zero(key: str) -> str:
    value = f"json_extract(decision_payload_json, '$.{key}')"
    return f"(trim(coalesce({value}, '')) <> '' AND CAST({value} AS REAL) = 0)"


# A pick settled from the contract resolution stores made-up scores with one side at 0 (no basketball team
# finishes there). The flag is a yes/no about how the row was settled, not a score.
_BASE_COLUMNS += (("placeholder_score", f"({_zero('home_score')} OR {_zero('away_score')})"),)
_OUTCOME_COLUMNS = (
    ("result", "result"),
    ("home_score", "json_extract(decision_payload_json, '$.home_score')"),
    ("away_score", "json_extract(decision_payload_json, '$.away_score')"),
)


def load_rows(db: Path, *, with_outcomes: bool) -> list[dict[str, Any]]:
    """Flat-tier ``ncaab-spread-v7`` spread CALL rows. Result and score columns only when asked for."""
    if not Path(db).is_file():
        refuse(f"ledgers db not found: {db}")
    cols = _BASE_COLUMNS + (_OUTCOME_COLUMNS if with_outcomes else ())
    sql = (
        f"SELECT {', '.join(expr for _, expr in cols)} FROM ledger_records WHERE ledger_tier = 'flat' "
        "AND sport = 'ncaab' AND model_id = ? AND market_type = 'spread' AND decision = 'CALL'"
    )
    conn = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    try:
        fetched = conn.execute(sql, (MODEL_ID,)).fetchall()
    finally:
        conn.close()
    return [dict(zip((name for name, _ in cols), row, strict=True)) for row in fetched]


# ============================================================================================ population
def flag_true(value: Any) -> bool:
    """Payload booleans can be strings, and the string "False" is truthy: parse explicitly."""
    return str(value).strip().lower() in {"true", "1"}


def _utc(value: Any) -> datetime | None:
    try:
        return parse_utc(str(value or ""))
    except (TypeError, ValueError):
        return None


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def prepare(row: dict[str, Any]) -> dict[str, Any]:
    tip = tip_fields(row.get("event_start_utc"))
    return {
        **row,
        "status": str(row.get("status") or "").lower(),
        "tip": _utc(row.get("event_start_utc")),
        "created": _utc(row.get("created_at_utc")),
        "tip_date": tip["tip_date_et"],
        "tip_window": tip["tip_window"],
        "edge": _number(row.get("edge")),
        "ask": _number(row.get("ask")),
    }


def surviving(r: dict[str, Any]) -> str | None:
    """Reason a row cannot be a pre-tip surviving row at all; None when it can."""
    if r["tip"] is None:
        return "no_tip_time"
    if r["tip_date"] < FIRST_DAY:
        return "before_2026_11_21"
    if r["voided"]:
        return "voided"
    if r["status"] not in ("settled", "open"):
        return "retired_status"
    if r["created"] is None or r["created"] >= r["tip"]:
        return "not_created_before_tip"
    return None


def exclusion(r: dict[str, Any]) -> str | None:
    reason = surviving(r)
    if reason is not None:
        return reason
    if r["edge"] is None or not BAND[0] <= r["edge"] < BAND[1]:
        return "saved_edge_outside_5_to_12pct"
    if r["provenance"] not in PROVENANCE:
        return "quote_not_executable"
    if not flag_true(r["ts_valid"]):
        return "quote_timestamp_not_valid"
    return None


def game_keys(rows: list[dict[str, Any]]) -> dict[str, int]:
    """pick_id -> game number. Rows are one game when they share an event id, or the Eastern tip date and the
    unordered team pair."""
    parent: dict[Any, Any] = {}

    def find(x: Any) -> Any:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        node = ("pick", r["pick_id"])
        links = []
        if r.get("event_id"):
            links.append(("event", str(r["event_id"])))
        teams = {" ".join(str(r.get(k) or "").casefold().split()) for k in ("home_team", "away_team")}
        if r["tip_date"] and len(teams) == 2 and all(teams):
            links.append(("pair", r["tip_date"], frozenset(teams)))
        for link in links:
            parent[find(node)] = find(link)
    ids: dict[Any, int] = {}
    return {r["pick_id"]: ids.setdefault(find(("pick", r["pick_id"])), len(ids)) for r in rows}


def _latest(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return max(rows, key=lambda r: (r["created"], str(r["pick_id"])))


def build_cohort(raw: list[dict[str, Any]]) -> dict[str, Any]:
    """The registered population. Row rules first, then one row per game (latest pre-tip settled row).
    Uses no result or score field."""
    rows = [prepare(r) for r in raw]
    games = game_keys(rows)
    exclusions: Counter = Counter()
    settled: dict[int, list] = {}
    pending: dict[int, list] = {}
    any_settled: dict[int, list] = {}
    for r in rows:
        if surviving(r) is None and r["status"] == "settled":
            any_settled.setdefault(games[r["pick_id"]], []).append(r)
        reason = exclusion(r)
        if reason is not None:
            exclusions[reason] += 1
            continue
        (settled if r["status"] == "settled" else pending).setdefault(games[r["pick_id"]], []).append(r)
    picks, duplicates, merged, order_matters = [], 0, 0, 0
    for game, members in settled.items():
        chosen = _latest(members)
        picks.append(chosen)
        duplicates += len(members) - 1
        merged += int(len({str(m.get("event_id")) for m in members}) > 1)
    # the other reading of the spec (latest row first, then the band and quote rules): how many games differ
    for game, members in any_settled.items():
        last = _latest(members)
        if game in settled and (exclusion(last) is not None or last["pick_id"] != _latest(settled[game])["pick_id"]):
            order_matters += 1
    picks.sort(key=lambda r: (r["tip"], str(r["event_id"]), str(r["pick_id"])))
    open_games = sorted(
        (_latest(m) for g, m in pending.items() if g not in settled),
        key=lambda r: (r["tip"], str(r["pick_id"])),
    )
    return {
        "picks": picks,
        "open": open_games,
        "exclusions": dict(sorted(exclusions.items())),
        "extra_rows_dropped_by_one_per_game": duplicates,
        "games_merged_across_event_ids": merged,
        "games_where_dedup_order_would_matter": order_matters,
    }


def window_counts(picks: list[dict[str, Any]]) -> dict[str, int]:
    return {w: sum(1 for p in picks if p["tip_window"] == w) for w in WINDOWS}


def trigger(cohort: dict[str, Any], today: str) -> dict[str, Any]:
    """Target: the Eastern tip date of the 150th afternoon pick (all picks of both windows through that date).
    Deadline: after 2027-02-28 without a 150th afternoon pick by then."""
    afternoon = [p for p in cohort["picks"] if p["tip_window"] == BEFORE_CUTOFF]
    if len(afternoon) >= TARGET_AFTERNOON:
        day = afternoon[TARGET_AFTERNOON - 1]["tip_date"]
        if day <= DEADLINE:
            if today > day:
                return {"met": True, "mode": "target", "cutoff": day, "why": f"150th afternoon pick tipped {day}"}
            return {"met": False, "mode": None, "cutoff": day, "why": f"the cutoff day {day} is not over"}
    if today > DEADLINE:
        return {"met": True, "mode": "deadline", "cutoff": DEADLINE, "why": "target not reached by 2027-02-28"}
    return {
        "met": False,
        "mode": None,
        "cutoff": None,
        "why": f"{len(afternoon)} of {TARGET_AFTERNOON} afternoon picks and the 2027-02-28 deadline has not passed",
    }


def through(rows: list[dict[str, Any]], cutoff: str) -> list[dict[str, Any]]:
    return [r for r in rows if r["tip_date"] <= cutoff]


def gap_counts(cohort: dict[str, Any], until: str) -> dict[str, int]:
    """The counts the read's two ``--accept-...`` flags must give exactly, for tip dates through ``until``.
    Uses no result or score field."""
    return {
        OPEN_COUNT: len(through(cohort["open"], until)),
        PLACEHOLDER_COUNT: sum(1 for p in through(cohort["picks"], until) if p["placeholder_score"]),
    }


# ============================================================================================ grading + statistics
def grade(pick: dict[str, Any]) -> tuple[str, float | None] | None:
    """(win / loss / push, cover margin in points), or None when the stored fields are missing or disagree.
    A resolution-settled pick (placeholder score) keeps its stored win or loss and has no margin."""
    home, away = _number(pick.get("home_score")), _number(pick.get("away_score"))
    line = _number(pick.get("line"))
    side = str(pick.get("selection") or "").strip().lower()
    result = str(pick.get("result") or "").strip().lower()
    if home is None or away is None or line is None or side not in ("home", "away"):
        return None
    if home == 0 or away == 0:
        return (result, None) if result in ("win", "loss") else None
    margin = round((home - away if side == "home" else away - home) + line, 6)
    expected = "win" if margin > 0 else "loss" if margin < 0 else "push"
    return (expected, margin) if result == expected else None


def two_proportion_z(wins_a: int, n_a: int, wins_b: int, n_b: int) -> tuple[float | None, float | None]:
    """Two-sided two-proportion z-test with the pooled standard error."""
    if n_a == 0 or n_b == 0:
        return None, None
    pooled = (wins_a + wins_b) / (n_a + n_b)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    if se == 0:
        return None, None
    z = (wins_a / n_a - wins_b / n_b) / se
    return float(z), float(2 * norm.sf(abs(z)))


def welch(a: list[float], b: list[float]) -> tuple[float | None, float | None]:
    if len(a) < 2 or len(b) < 2:
        return None, None
    test = ttest_ind(a, b, equal_var=False)
    t, p = float(test.statistic), float(test.pvalue)
    return (t, p) if math.isfinite(t) and math.isfinite(p) else (None, None)


def score(picks: list[dict[str, Any]], grades: dict[str, tuple[str, float | None]], mode: str) -> dict[str, Any]:
    windows: dict[str, Any] = {}
    margins: dict[str, list[float]] = {}
    for w in WINDOWS:
        mine = [p for p in picks if p["tip_window"] == w]
        outcomes = Counter(grades[p["pick_id"]][0] for p in mine)
        margins[w] = [m for m in (grades[p["pick_id"]][1] for p in mine) if m is not None]
        decided = outcomes["win"] + outcomes["loss"]
        windows[w] = {
            "picks": len(mine),
            "wins": outcomes["win"],
            "losses": outcomes["loss"],
            "pushes": outcomes["push"],
            "win_rate_pct": 100 * outcomes["win"] / decided if decided else None,
            "picks_with_a_cover_margin": len(margins[w]),
            "mean_cover_margin_points": float(np.mean(margins[w])) if margins[w] else None,
        }
    a, e = windows[BEFORE_CUTOFF], windows[AT_OR_AFTER_CUTOFF]
    z, p_z = two_proportion_z(a["wins"], a["wins"] + a["losses"], e["wins"], e["wins"] + e["losses"])
    t, p_t = welch(margins[BEFORE_CUTOFF], margins[AT_OR_AFTER_CUTOFF])
    asks = [p["ask"] for p in picks if p["tip_window"] == BEFORE_CUTOFF]
    break_even = 100 * float(np.mean(asks)) if asks else None

    def diff(key: str) -> float | None:
        return None if a[key] is None or e[key] is None else a[key] - e[key]

    d_rate, d_margin = diff("win_rate_pct"), diff("mean_cover_margin_points")
    conditions = {
        "both_differences_negative": d_rate is not None and d_margin is not None and d_rate < 0 and d_margin < 0,
        "both_p_below_0_05": p_z is not None and p_t is not None and p_z < ALPHA and p_t < ALPHA,
        "afternoon_win_rate_below_break_even": break_even is not None
        and a["win_rate_pct"] is not None
        and a["win_rate_pct"] < break_even,
    }
    if mode != "target":
        decision = "INCONCLUSIVE: target not reached by 2027-02-28; extending needs a new registration"
    elif all(conditions.values()):
        decision = (
            "AFTERNOON TIPS WORSE: propose to the operator, as a separate governed decision, that the live "
            "cohort skip pre-5 PM tips"
        )
    else:
        decision = "NO TIME-OF-DAY EFFECT SHOWN: the live cohort is unchanged"
    return {
        "windows": windows,
        "win_rate_difference_pct_points": d_rate,
        "two_proportion_z": z,
        "two_proportion_p": p_z,
        "cover_margin_difference_points": d_margin,
        "welch_t": t,
        "welch_p": p_t,
        "afternoon_break_even_pct": break_even,
        "conditions": conditions if mode == "target" else None,
        "decision": decision,
    }


def rehearse(picks: list[dict[str, Any]], mode: str) -> None:
    """Run the whole primary computation on made-up grades, so a code fault surfaces before the read is spent."""
    cycle = (("win", 3.5), ("loss", -3.5), ("push", 0.0))
    score(picks, {p["pick_id"]: cycle[i % 3] for i, p in enumerate(picks)}, mode)


# ============================================================================================ secondary (buyer)
def buyer_dates(runtime_root: Path, cutoff: str) -> list[str]:
    days = set()
    for _, relative in BUYER_LEDGERS:
        path = runtime_root / relative
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("model_id") != MODEL_ID or str(row.get("market_type") or "").lower() != "spread":
                continue
            day = tip_fields(row.get("event_start_utc"))["tip_date_et"]
            if day and FIRST_DAY <= day <= cutoff:
                days.add(day)
    return sorted(days)


def buy_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    settled = [r for r in rows if str(r.get("status") or "").lower() == "settled"]
    record = Counter(r["record_result"] for r in settled)
    closed = [r for r in rows if r.get("close_independent_of_buy")]

    def mean(values: list[float]) -> float | None:
        return float(np.mean(values)) if values else None

    fills = [100 * r["buy_price"] for r in rows if r.get("buy_price") is not None]
    clv = [r["clv_cents"] for r in closed if r.get("clv_cents") is not None]
    clv_mid = [r["clv_mid_cents"] for r in closed if r.get("clv_mid_cents") is not None]
    return {
        "buys": len(rows),
        "settled": len(settled),
        "wins": record["win"],
        "losses": record["loss"],
        "pushes": record["push"],
        "mean_fill_price_cents": mean(fills),
        "cost_usd": round(sum(r["cost_usd"] for r in rows), 2),
        "pnl_usd_fee_inclusive": round(sum(r["pnl_usd"] or 0.0 for r in settled), 2),
        "clv_n": len(clv),
        "clv_cents_mean": mean(clv),
        "clv_mid_n": len(clv_mid),
        "clv_mid_cents_mean": mean(clv_mid),
    }


def secondary(runtime_root: Path, ledgers_db: Path, days: list[str]) -> dict[str, Any]:
    """Reported, never decisive: the same split on actual live and paper buys, with CLV only at closes seen at
    least 5 minutes after the buy and before tip (the report's ``close_independent_of_buy``)."""
    buys: list[dict[str, Any]] = []
    for day in days:
        report = build_auto_buyer_report(runtime_root, day, ledgers_db=ledgers_db, day_rows_only=True)
        buys += [
            r
            for r in report["rows"]
            if r["model_id"] == MODEL_ID
            and r["market_type"] == "spread"
            and r["cohort"] != "manual"
            and r["shares"] > 0
            and r["result"] != "void"
        ]
    bands = {
        "saved_edge_5_to_12pct": lambda r: r["in_preregistered_band"],
        "live_ask_edge_5_to_12pct": lambda r: r["live_edge"] is not None and BAND[0] <= r["live_edge"] < BAND[1],
    }
    return {
        "tip_dates": len(days),
        "buys_without_a_ledger_pick": sum(1 for r in buys if r["saved_edge"] is None),
        **{
            name: {
                book: {w: buy_stats([r for r in buys if r["book"] == book and r["tip_window"] == w and keep(r)])
                       for w in WINDOWS}
                for book, _ in BUYER_LEDGERS
            }
            for name, keep in bands.items()
        },
    }


# ============================================================================================ guards + commands
def spec_sha() -> str:
    return hashlib.sha256(SPEC_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def refusals() -> list[str]:
    """Every pin or one-read reason the read must not run, apart from the trigger itself."""
    reasons = []
    if spec_sha() != SPEC_SHA256:
        reasons.append("the registration document differs from the one this scorer was written for")
    reasons += sealed_guard.unclean(GUARD_REPO, CLEAN_PATHS, CLEAN_PATHS)
    reasons += sealed_guard.read_once_refusals(GUARD_REPO, MARKER_NAME, ((READ_LOG_REL, None), (RESULT_REL, None)))
    if READ_LOG.exists():
        reasons.append(f"{READ_LOG.name} already records the read: this test is read once")
    if RESULT.exists():
        reasons.append(f"{RESULT.name} already exists: this test is read once")
    return reasons


def counts_report(db: Path, today: str) -> dict[str, Any]:
    cohort = build_cohort(load_rows(db, with_outcomes=False))
    state = trigger(cohort, today)
    picks = through(cohort["picks"], state["cutoff"]) if state["met"] else cohort["picks"]
    rehearse(picks, state["mode"] or "target")
    gaps = gap_counts(cohort, state["cutoff"] or today)
    return {
        "label": "interim, no decision",
        "as_of_et_date": today,
        "qualifying_settled_picks": window_counts(cohort["picks"]),
        "qualifying_open_picks": window_counts(cohort["open"]),
        "afternoon_target": TARGET_AFTERNOON,
        "trigger_met": state["met"],
        "trigger": state["why"],
        **gaps,
        "margin_engine_of_qualifying_picks": dict(Counter(str(p["margin_engine"]) for p in cohort["picks"])),
        "qualifying_picks_without_a_decision_ask": sum(1 for p in cohort["picks"] if p["ask"] is None),
        "qualifying_picks_with_a_placeholder_score": sum(1 for p in cohort["picks"] if p["placeholder_score"]),
        "excluded_rows": cohort["exclusions"],
        "extra_rows_dropped_by_one_per_game": cohort["extra_rows_dropped_by_one_per_game"],
        "games_merged_across_event_ids": cohort["games_merged_across_event_ids"],
        "games_where_dedup_order_would_matter": cohort["games_where_dedup_order_would_matter"],
        "read_refusals_other_than_trigger": refusals(),
        "primary_rehearsal_on_made_up_grades": "ok",
    }


def cmd_counts(a: argparse.Namespace) -> int:
    runtime = Path(a.runtime_root)
    db = Path(a.ledgers_db) if a.ledgers_db else default_ledger(runtime)
    today = et_today()
    report = counts_report(db, today)
    if a.rehearse_secondary:
        days = buyer_dates(runtime, today)[-1:]
        try:
            secondary(runtime, db, days)  # computed and discarded: nothing from it is printed
            report["secondary_rehearsal"] = f"ok ({len(days)} tip date)"
        except Exception as exc:  # noqa: BLE001 - the message could carry a figure; the type cannot
            report["secondary_rehearsal"] = f"FAILED ({type(exc).__name__})"
    print(json.dumps(report, indent=1))
    return 0


def _write(obj: dict[str, Any]) -> None:
    RESULT.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def require_exact(flag: str, given: int | None, key: str, count: int, what: str, fix: str) -> None:
    """Refuse unless ``flag`` gave exactly ``count`` (no flag accepts zero)."""
    if count != (given or 0):
        told = "not accepted" if given is None else f"{flag} {given} was given"
        refuse(f"{count} {what} ({told}): {fix}, or give {flag} exactly the count counts mode prints as {key}")


def cmd_read(a: argparse.Namespace) -> int:
    if not a.allow_outcomes:
        refuse("the read needs --allow-outcomes; it can be run once")
    reasons = refusals()
    if reasons:
        refuse("; ".join(reasons))
    runtime = Path(a.runtime_root)
    db = Path(a.ledgers_db) if a.ledgers_db else default_ledger(runtime)
    today = et_today()
    cohort = build_cohort(load_rows(db, with_outcomes=True))
    state = trigger(cohort, today)
    if not state["met"]:
        refuse(f"trigger not met: {state['why']}")
    cutoff, mode = state["cutoff"], state["mode"]
    gaps = gap_counts(cohort, cutoff)
    require_exact(
        "--accept-open-picks",
        a.accept_open_picks,
        OPEN_COUNT,
        gaps[OPEN_COUNT],
        f"qualifying picks tipping on or before {cutoff} are still open",
        "settle them first",
    )
    picks = through(cohort["picks"], cutoff)
    no_ask = sum(1 for p in picks if p["tip_window"] == BEFORE_CUTOFF and p["ask"] is None)
    if no_ask:
        refuse(f"{no_ask} afternoon picks have no decision ask, so the break-even rate cannot be computed")
    rehearse(picks, mode)
    grades = {p["pick_id"]: grade(p) for p in picks}
    bad = sum(1 for g in grades.values() if g is None)
    if bad:
        refuse(f"{bad} cohort picks have missing scores or a stored result that disagrees with score plus line")
    require_exact(
        "--accept-placeholder-scores",
        a.accept_placeholder_scores,
        PLACEHOLDER_COUNT,
        gaps[PLACEHOLDER_COUNT],
        "cohort picks were settled from the contract resolution (placeholder scores), so their cover margin does "
        "not exist",
        "correct them from real finals first (accepted ones keep their win or loss and stay out of the margin "
        "comparison)",
    )
    no_margin = sum(1 for g in grades.values() if g is not None and g[1] is None)

    header = {
        "test": "ncaab-spread-v7 afternoon vs evening tips",
        "mode": mode,
        "cutoff_et_date": cutoff,
        "read_on_et_date": today,
        "spec_sha256": spec_sha(),
        "scorer_sha256": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "cohort": window_counts(picks),
        "open_picks_left_out": gaps[OPEN_COUNT],
        "picks_without_a_cover_margin": no_margin,
        "accepted_gaps": gaps,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    sealed_guard.claim(GUARD_REPO, MARKER_NAME, header)
    try:
        with READ_LOG.open("x", encoding="utf-8", newline="\n") as fh:  # exclusive: the one-read guard
            fh.write(json.dumps({**header, "at_utc": datetime.now(UTC).isoformat(timespec="seconds")}) + "\n")
    except FileExistsError:
        refuse(f"{READ_LOG.name} already records the read: this test is read once")
    result = {**header, "primary": score(picks, grades, mode)}
    _write(result)
    try:
        result["secondary_never_decisive"] = secondary(runtime, db, buyer_dates(runtime, cutoff))
    except Exception as exc:  # noqa: BLE001 - the primary read is already written; keep it
        result["secondary_never_decisive"] = {"failed": f"{type(exc).__name__}: {exc}"}
    _write(result)
    print(json.dumps(result, indent=1))
    print(f"wrote {RESULT}; commit it with {READ_LOG.name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", nargs="?", choices=["counts", "read"], default="counts")
    p.add_argument("--runtime-root", default=str(DEFAULT_RUNTIME))
    p.add_argument("--ledgers-db", default=None, help="default: <runtime root>/ledgers/ledgers.db")
    p.add_argument("--allow-outcomes", action="store_true", help="required by read")
    p.add_argument("--accept-open-picks", type=int, metavar="N", help="read although exactly N picks are still open")
    p.add_argument(
        "--accept-placeholder-scores", type=int, metavar="N", help="read although exactly N picks have no cover margin"
    )
    p.add_argument("--rehearse-secondary", action="store_true", help="counts: run the buyer tables, print nothing")
    a = p.parse_args(argv)
    return cmd_read(a) if a.stage == "read" else cmd_counts(a)


if __name__ == "__main__":
    raise SystemExit(main())
