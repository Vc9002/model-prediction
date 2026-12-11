""" "Not bought yet" check: live-cohort game markets about to tip with no live position.

Read-only. Given a moment, it finds the open flat picks that match an enabled LIVE cohort, tip within
``within_minutes`` (default 10) and have no live position (by pick id, or by event and market, which is how
the buyer dedups; a dead ledger row, such as a zero-fill void, is not a position; a hand-placed MANUAL row,
a filled buy on the audit log or on the dashboard orders file is, see ``build_held_index``), and returns one entry
per game market. The entry is an ALARM unless the buyer refused the game on purpose.

Intentional refusals (the daily loss stop, the budget, the edge window, the cash halt, the kill switch, a
blacklist ...) are the buyer doing its job: they are listed under ``intentional`` and raise nothing. The
alarms (``alerts``) are shaped like the buyer's cycle-history alarms: ``{alarm, pick_id, market_slug,
order_ids, detail, at_utc}``, and cover only causes nobody chose: no recent live cycle, a failed or empty
order, a stale quote or model, a killed run, or no decision logged at all.

The Telegram widget de-duplicates an alarm on every key except ``at_utc`` (and per ET day), so ``detail``
is built only from values that cannot change while the game stays unbought: the game, the market, the
model and the tip time. The reason is NOT in it: it moves between runs (a cycle gap, then a skip, then a
halt) and each change would be a new alarm for the same game. The reason lives in ``rows``.

Only game markets inside the buyer's own lookahead window can be bought, so the alert window is
``min(within_minutes, max_event_lookahead_hours)``. A cohort with a narrower ``buy_window_minutes`` is only
alarmed once the buyer is overdue inside that window, and for a few minutes after the tip (``_alert_span``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ..domain import utc_now
from .buyer_reporting import (
    NOT_BOUGHT_ALARM,
    build_held_index,
    et_clock,
    et_date,
    game_label,
    held_key,
    last_meaningful_skip,
    live_cohort_view,
    load_state,
    lookahead_minutes,
    market_slug_of,
    minutes_between,
    read_cycle_history,
    read_fill_records,
    read_flat_rows,
    read_live_ledger,
    read_skip_records,
    stamp,
    tip_order_key,
    to_utc,
)

ALARM_KIND = NOT_BOUGHT_ALARM
DEFAULT_WITHIN_MINUTES = 10.0
# A cohort with its own buy window is not late until the buyer has had a pass inside it: the live worker
# runs every 2 minutes, plus the pass itself.
BUY_PASS_GRACE_MINUTES = 2.5
# A 3-minute window (NBA spread, 2026-12-10) leaves under a minute before the tip, which the 5-minute chores
# schedule usually steps over (it alarmed on every game from 10 minutes out instead). So a narrow-window
# cohort is also checked this long after the tip; 12 covers two chores runs, so one failed run loses nothing.
AFTER_TIP_MINUTES = 12.0
# The live worker runs every 2 minutes; this many missing minutes means cycles are not completing.
DEFAULT_STALE_CYCLE_MINUTES = 6.0
HISTORY_PASS = "cohort_live_alarms"
# Reasons that mean the buyer looked at the game and refused it by its own rules (skip-log reason codes,
# ``auto_executor``'s ``rejected_*`` counters). Anything NOT listed is an alarm, so a new or unknown code
# is loud rather than silently ignored. ``rejected_stale_quote``, ``rejected_stale_model`` and
# ``rejected_unmapped_market`` are left out on purpose: they mean data was late or unmapped, not that the
# buyer chose to pass, and the operator can fix them before the tip.
INTENTIONAL_REASONS = frozenset(
    {
        "rejected_daily_loss_breaker",
        "rejected_budget",
        "rejected_unrealistic_edge",
        "rejected_low_edge",
        "rejected_below_win_probability",
        "rejected_min_topup",
        "rejected_live_calibration",
        "rejected_blacklist",
        "rejected_not_whitelisted",
        "rejected_quarantined_model",
        "rejected_disabled_sport_market",
        "rejected_not_qualified_decision",
        "rejected_input_unqualified",
        "rejected_closed_market",
        "rejected_not_open",
        "rejected_unsupported_market",
    }
)
# Live-pass halts that are the buyer's own safety stops (``live_halt_reason``). The other halts
# (submit_unknown, execution_error, ledger_write_failed) are faults and stay alarms.
INTENTIONAL_HALTS = frozenset({"kill_switch", "insufficient_cash"})


def is_intentional_reason(reason: str) -> bool:
    """True when ``reason`` is the buyer deliberately passing on the game, so no alarm is due."""
    if reason.startswith("halted:"):
        return reason.split(":", 1)[1] in INTENTIONAL_HALTS
    return reason in INTENTIONAL_REASONS


@dataclass(frozen=True)
class NotBoughtRow:
    pick_id: str
    game: str
    market: str
    side: str
    model_id: str
    cohort: str
    tip_utc: str
    tip_et: str
    minutes_to_tip: float | None
    reason: str


# A skip record this much older than the newest live cycle is from an earlier cycle: the newest one logged
# nothing for the pick, so the old line says nothing about why it is unbought now.
# Skip records carry the pass's start and cycle history its end, so this must outlast a slow ordering pass.
SKIP_CYCLE_SLACK = timedelta(minutes=3)


def _reason_for(
    root: Path,
    row: dict[str, Any],
    now: datetime,
    *,
    stale_minutes: float,
    dead_rows: list[dict[str, Any]],
) -> str:
    """The best-evidenced reason code this pick has no live position, as of ``now``.

    Cycle recency comes first: with no live cycle in the last ``stale_minutes`` nothing can have decided
    this pick lately, whatever older evidence exists, so the answer is always ``no_recent_live_cycle``."""
    pick_id = str(row.get("pick_id") or "")
    cycles = read_cycle_history(root, now - timedelta(minutes=60), now)
    last = to_utc(cycles[-1].get("executed_at_utc")) if cycles else None
    gap = minutes_between(now, last)
    if last is None or gap is None or gap > stale_minutes:
        return "no_recent_live_cycle"
    if dead_rows:
        # An order went in and came back with nothing (a zero-fill void, a cancel): not a position.
        return "order_not_filled"
    fills = [
        f for f in read_fill_records(root, {pick_id}) if (to_utc(f.get("buyer_decision_utc")) or now) <= now
    ]
    if any(str(f.get("outcome") or "") != "submitted" or f.get("error") for f in fills):
        return "order_attempt_failed"
    if fills:
        # An order went out and the pick is still not held: it filled nothing, which writes no ledger row.
        return "order_not_filled"
    # The buyer files a skip record under the ET date of the pick's TIP (auto_buyer_tracking.append_skip_records),
    # not the date of the cycle: a 12:30 AM ET tip is in tomorrow's file while the cycle runs tonight.
    tip_day = et_date(row.get("event_start_utc"))
    days = {tip_day} if tip_day else set()
    # Only the newest pass's records: it started after the pass before it ended.
    previous = to_utc(cycles[-2].get("executed_at_utc")) if len(cycles) > 1 else None
    since = last - SKIP_CYCLE_SLACK
    skips = [
        r
        for r in read_skip_records(root, days, pick_ids={pick_id})
        if str(r.get("book") or "live") == "live"
        and since <= (at := to_utc(r.get("cycle_at_utc")) or now) <= now
        and (previous is None or at > previous)
    ]
    meaningful = last_meaningful_skip(skips)
    if meaningful is not None:
        return str(meaningful["reason"])
    halt = cycles[-1].get("live_halt_reason")
    if halt:
        return f"halted:{halt}"
    return "no_decision_logged"


def _alert_span(cohort: Any, window: float) -> tuple[float, float]:
    """Minutes before and after the tip in which an unbought game of ``cohort`` is overdue."""
    if cohort.buy_window_minutes is not None:
        due = cohort.buy_window_minutes - BUY_PASS_GRACE_MINUTES
        if due < window:
            return due, AFTER_TIP_MINUTES
    return window, 0.0


def check_not_bought(
    runtime_root: Path | str,
    *,
    now: datetime | None = None,
    within_minutes: float = DEFAULT_WITHIN_MINUTES,
    state: dict[str, Any] | None = None,
    as_of: bool = False,
    stale_cycle_minutes: float = DEFAULT_STALE_CYCLE_MINUTES,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """The check as a JSON-able dict: ``alerts`` (cycle-history alarm shape) with their ``rows``, the
    ``intentional`` refusals (same row shape, no alarm), and context.

    ``as_of`` replays a past ``now``: the open set is rebuilt from the newest row per game market and
    model created by then, and the ledger, skip log and cycle history are read only up to it. Each live
    ledger row is judged by its state today (a zero-fill void settled after ``now`` reads as dead)."""
    from .auto_executor import _row_in_cohort

    root = Path(runtime_root)
    now = (now or utc_now()).astimezone(UTC)
    state = state if state is not None else load_state(root)
    cohorts, cohort_errors, live_on = live_cohort_view(state)
    window = min(float(within_minutes), lookahead_minutes(state))
    report: dict[str, Any] = {
        "as_of_utc": stamp(now),
        "within_minutes": float(within_minutes),
        "effective_window_minutes": round(window, 1),
        "live_switch_on": live_on,
        "live_cohorts": [c.label for c in cohorts],
        "cohort_errors": list(cohort_errors),
        "alerts": [],
        "rows": [],
        "intentional": [],
        "checked_game_markets": 0,
        "note": "",
    }
    if not live_on or not cohorts:
        report["note"] = "real money is off or no live cohort is enabled: nothing is expected to be bought"
        return report

    horizon = now + timedelta(minutes=window)
    lookback = timedelta(minutes=max(_alert_span(c, window)[1] for c in cohorts))
    rows = read_flat_rows(
        root,
        tip_from=now - lookback,
        tip_to=horizon + timedelta(seconds=1),
        statuses=None if as_of else {"open"},
        # The live path (the chores worker, every 5 minutes) reads open rows through the partial index.
        open_rows_only=not as_of,
    )
    if as_of:
        newest: dict[tuple[str, str, str], dict[str, Any]] = {}
        for row in rows:
            created = to_utc(row.get("created_at_utc"))
            if created is None or created > now:
                continue
            key = (
                str(row.get("event_id") or ""),
                str(row.get("market_type") or ""),
                str(row.get("model_id") or ""),
            )
            if key not in newest or str(row.get("created_at_utc")) > str(newest[key].get("created_at_utc")):
                newest[key] = row
        rows = [{**row, "status": "open"} for row in newest.values()]
    # A position the buyer counts as held: a live-ledger row that still holds shares (a zero-fill void or a
    # cancelled order does not), a hand-placed MANUAL row, a filled buy on the audit log or the dashboard
    # orders file. See ``build_held_index`` for what is and is not mirrored.
    held = build_held_index(root, read_live_ledger(root, include_manual=True), now=now, repo_root=repo_root)

    matched: dict[tuple[str, str], tuple[dict[str, Any], Any]] = {}
    for row in sorted(rows, key=tip_order_key):
        tip = to_utc(row.get("event_start_utc"))
        if tip is None:
            continue
        cohort = next((c for c in cohorts if _row_in_cohort(row, c)), None)
        if cohort is None:
            continue
        before, after = _alert_span(cohort, window)
        if not now - timedelta(minutes=after) < tip <= now + timedelta(minutes=before):
            continue
        if held.source_of(row) is not None:
            continue
        # A blank event id has no game identity: such picks stay separate, by pick id.
        key = held_key(row) or (f"pick:{row.get('pick_id')}", str(row.get("market_type") or "").lower())
        matched.setdefault(key, (row, cohort))

    report["checked_game_markets"] = len(matched)
    for row, cohort in matched.values():
        tip = to_utc(row.get("event_start_utc"))
        # After the tip, judge the passes that could still have bought: later ones only say "started".
        reason = _reason_for(
            root,
            row,
            min(now, tip or now),
            stale_minutes=stale_cycle_minutes,
            dead_rows=held.dead_rows_for(row),
        )
        entry = asdict(
            NotBoughtRow(
                pick_id=str(row.get("pick_id") or ""),
                game=game_label(row),
                market=str(row.get("market_type") or ""),
                side=str(row.get("selection") or ""),
                model_id=str(row.get("model_id") or ""),
                cohort=cohort.label,
                tip_utc=str(row.get("event_start_utc") or ""),
                tip_et=et_clock(tip),
                minutes_to_tip=minutes_between(tip, now),
                reason=reason,
            )
        )
        if is_intentional_reason(reason):
            report["intentional"].append(entry)
            continue
        # No reason and no minutes-to-tip in the detail: the widget keys an alarm on every field but at_utc,
        # and both of those change between runs while the game stays unbought.
        detail = (
            f"{game_label(row)} {row.get('market_type')} tips {et_clock(tip)}: "
            f"no live order yet for {row.get('model_id')}"
        )
        report["alerts"].append(
            {
                "alarm": ALARM_KIND,
                "pick_id": str(row.get("pick_id") or ""),
                "market_slug": market_slug_of(row),
                "order_ids": [],
                "detail": detail,
                "at_utc": stamp(now),
            }
        )
        report["rows"].append(entry)
    return report


def history_row(alerts: list[dict[str, Any]], now: datetime) -> dict[str, Any]:
    """The cycle-history row an integration appends so the widget picks the alerts up (the shape the
    widget's alarm reader already takes: ``alarms`` on a row with ``executed_at_utc``)."""
    return {"executed_at_utc": stamp(now), "pass": HISTORY_PASS, "alarms": alerts}


def format_not_bought(report: dict[str, Any]) -> str:
    lines = [
        (
            f"Not-bought check at {report['as_of_utc']}: tips within {report['effective_window_minutes']:g} min "
            f"(asked {report['within_minutes']:g}), {report['checked_game_markets']} unbought live-cohort "
            f"game market(s): {len(report['rows'])} alarm(s), {len(report['intentional'])} intentional"
        )
    ]
    if report["note"]:
        lines.append(report["note"])
    for row in report["rows"]:
        lines.append(_format_row(row, "ALARM"))
    for row in report["intentional"]:
        lines.append(_format_row(row, "intentional"))
    if not report["rows"] and not report["intentional"] and not report["note"]:
        lines.append("  none: every matching game market has a live position")
    return "\n".join(lines)


def _format_row(row: dict[str, Any], kind: str) -> str:
    return (
        f"  {kind:<11} {row['tip_et']:>9} {row['game']:<8} {row['market']:<6} {row['side']:<5} "
        f"{row['model_id']} ({row['minutes_to_tip']:.0f} min to tip): {row['reason']}"
    )


__all__ = [
    "ALARM_KIND",
    "NotBoughtRow",
    "check_not_bought",
    "format_not_bought",
    "history_row",
    "is_intentional_reason",
]
