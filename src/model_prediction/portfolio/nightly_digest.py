"""Nightly digest: one line per NBA spread or total game market for an ET date.

Read-only. For each game market it says whether the live buyer bought, the side and line, how many
minutes before tip the order went in, how old the bought pick was, what the final pre-tip pick was, whether
the pick flipped sides, the result when settled, and, for an unbought market, the true reason.

Sources, all read-only: the flat ledger (every pick the forecast wrote, superseded ones included, so the
pick sequence and ages can be rebuilt), the live ledger (what was bought), the cohort skip log, the fill
log (order attempts), the cycle history (per-cycle halts and alarms) and runs.db (did the live worker run).

The miss reason is not the skip log's last line. The buyer logs ``rejected_started`` for every open row
after tip, bought or not, so the reason is the last MEANINGFUL one: an order attempt that failed, an alarm
naming the pick, the last skip reason that is not "future slate / started / stale / dedup", a halt, or
the absence of any buyer cycle or cohort match in the final lookahead window.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any

from .buyer_reporting import (
    EASTERN,
    NOT_BOUGHT_ALARM,
    build_held_index,
    et_clock,
    et_date,
    finite,
    game_label,
    held_key,
    is_manual_row,
    last_meaningful_skip,
    line_text,
    live_cohort_models,
    load_state,
    lookahead_minutes,
    market_slug_of,
    minutes_between,
    read_cycle_history,
    read_fill_records,
    read_flat_rows,
    read_live_ledger,
    read_live_runs,
    read_skip_records,
    split_live_ledger,
    to_utc,
    usd,
)

DIGEST_MARKETS = ("spread", "total")
# An order attempt outcome that means the order did go in.
_SUBMITTED = "submitted"


@dataclass
class DigestLine:
    game: str
    market: str
    tip_utc: str
    tip_et: str
    bought: bool
    side: str
    line: str
    model_id: str
    minutes_before_tip: float | None
    pick_age_minutes: float | None
    pick_age_basis: str  # "at buy" or "at tip"
    final_pick: dict[str, Any] | None
    picks_before_tip: int
    side_flips: int
    flipped_after_buy: bool | None
    result: str  # win / loss / push / open / ""
    pnl_usd: float | None
    result_basis: str  # "live order" or "model pick, not bought"
    miss_reason: str
    miss_detail: str
    evidence: dict[str, Any] = field(default_factory=dict)
    # Where a position the buyer did not place was found: "hand" (a MANUAL-* row), "audit", "dashboard".
    # Such a line has bought=False and carries no pnl: a hand position is no model result.
    held_by: str = ""


def _group_key(row: dict[str, Any]) -> tuple[str, str]:
    """The game market a pick or ledger row belongs to. A blank event id has no game identity, so such rows
    key on their own pick id instead of all merging into one group."""
    return held_key(row) or (f"pick:{row.get('pick_id')}", str(row.get("market_type") or "").lower())


def _pick_summary(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "pick_id": str(row.get("pick_id") or ""),
        "model_id": str(row.get("model_id") or ""),
        "side": str(row.get("selection") or ""),
        "line": line_text(row.get("line"), str(row.get("market_type") or "")),
        "created_at_utc": str(row.get("created_at_utc") or ""),
        "status": str(row.get("status") or ""),
    }


def _primary_model(
    picks: list[dict[str, Any]], bought_rows: list[dict[str, Any]], enabled: set[str], tip: datetime
) -> str:
    """The model whose pick sequence the line reports (see ``build_nightly_digest``)."""
    if bought_rows:
        return str(bought_rows[0].get("model_id") or "")
    pre_tip = [p for p in picks if (to_utc(p.get("created_at_utc")) or tip) < tip] or picks
    for pick in reversed(pre_tip):
        if str(pick.get("model_id") or "") in enabled:
            return str(pick.get("model_id") or "")
    return str(pre_tip[-1].get("model_id") or "") if pre_tip else ""


def _count_flips(picks: list[dict[str, Any]]) -> int:
    sides = [str(p.get("selection") or "") for p in picks]
    return sum(1 for a, b in pairwise(sides) if a and b and a != b)


def _cohort_window(
    ledger: list[dict[str, Any]], state: dict[str, Any], model: str, market: str, day: date
) -> tuple[float, float | None, str] | None:
    """(floor, exclusive cap or None, where it came from) of the live cohort window in force for a model.

    The window is read from that day's own bought rows (each records ``cohort_min_edge`` and
    ``cohort_max_edge``), because the operator changes windows; only without a bought row that day does
    it fall back to the state file's current entry."""
    for row in reversed(ledger):
        if (
            str(row.get("model_id") or "") == model
            and str(row.get("market_type") or "").lower() == market
            and et_date(row.get("event_start_utc")) == day
            and finite(row.get("cohort_min_edge")) is not None
        ):
            return (
                finite(row["cohort_min_edge"]) or 0.0,
                finite(row.get("cohort_max_edge")),
                "that day's bought rows",
            )
    entries = [
        e
        for e in state.get("cohorts") or []
        if isinstance(e, dict)
        and e.get("mode") == "live"
        and e.get("model_id") == model
        and e.get("market") == market
        and finite(e.get("min_saved_edge")) is not None
    ]
    entries.sort(key=lambda e: e.get("enabled") is True)
    if not entries:
        return None
    entry = entries[-1]
    return (
        float(entry["min_saved_edge"]),
        finite(entry.get("max_saved_edge_exclusive")),
        "the current state file",
    )


def _window_miss(
    final: dict[str, Any] | None,
    ledger: list[dict[str, Any]],
    state: dict[str, Any],
    day: date,
) -> tuple[str, str] | None:
    """Why the final pre-tip pick can never have matched a live cohort, or None when its edge fits."""
    if final is None:
        return None
    edge = finite(final.get("edge"))
    window = _cohort_window(
        ledger, state, str(final.get("model_id") or ""), str(final.get("market_type") or "").lower(), day
    )
    if edge is None or window is None:
        return None
    floor, cap, source = window
    if edge < floor:
        return (
            "edge_below_cohort_floor",
            (
                f"saved edge {edge * 100:.1f}% is under the cohort floor {floor * 100:.1f}% ({source}); "
                "the buyer never logs a pick that matches no cohort"
            ),
        )
    if cap is not None and edge >= cap:
        return (
            "edge_above_cohort_cap",
            f"saved edge {edge * 100:.1f}% is at or over the cohort cap {cap * 100:.1f}% ({source})",
        )
    return None


def _miss_reason(
    runtime_root: Path,
    state: dict[str, Any],
    group_picks: list[dict[str, Any]],
    tip: datetime,
    enabled_models: set[str],
    now: datetime,
    final: dict[str, Any] | None,
    ledger: list[dict[str, Any]],
    dead_rows: list[dict[str, Any]],
) -> tuple[str, str, dict[str, Any]]:
    """(reason code, human detail, evidence counts) for a game market with no live position.

    ``dead_rows`` are ledger rows for this game market that hold no position (a zero-fill void, a
    cancelled or rejected order): the buyer did place an order, and nothing of it filled."""
    pick_ids = {str(p.get("pick_id") or "") for p in group_picks}
    slugs = {market_slug_of(p) for p in group_picks} - {""}
    window_start = tip - timedelta(minutes=lookahead_minutes(state))
    dates = {et_date(tip) or tip.date(), (et_date(tip) or tip.date()) - timedelta(days=1)}
    end = min(tip, now)
    evidence: dict[str, Any] = {
        "window_start_utc": window_start.isoformat(),
        "window_end_utc": end.isoformat(),
    }

    evidence["dead_order_rows"] = len(dead_rows)
    if dead_rows:
        last_dead = dead_rows[-1]
        return (
            "order_not_filled",
            (
                f"{len(dead_rows)} order row(s) went in and none of it filled (status "
                f"{last_dead.get('status')}, order state {last_dead.get('order_state') or 'n/a'}, result "
                f"{last_dead.get('result')}); the buyer does not count such a row as held"
            ),
            evidence,
        )

    fills = [
        f
        for f in read_fill_records(runtime_root, pick_ids)
        if (to_utc(f.get("buyer_decision_utc")) or tip) <= tip
    ]
    failed = [f for f in fills if str(f.get("outcome") or "") != _SUBMITTED or f.get("error")]
    evidence["order_attempts"] = len(fills)
    if failed:
        last = failed[-1]
        detail = str(last.get("error") or last.get("outcome") or "")[:200]
        return "order_attempt_failed", f"an order was attempted and refused or errored: {detail}", evidence

    cycles = read_cycle_history(runtime_root, window_start, end)
    evidence["live_cycles_in_window"] = len(cycles)
    alarms = [
        a
        for cycle in cycles
        for a in [*(cycle.get("alarms") or []), *(cycle.get("cycle_alarms") or [])]
        if isinstance(a, dict)
        and a.get("alarm") != NOT_BOUGHT_ALARM  # our own alert is not evidence of why a game was missed
        and (str(a.get("pick_id") or "") in pick_ids or str(a.get("market_slug") or "") in slugs)
    ]
    if alarms:
        last = alarms[-1]
        return str(last.get("alarm") or "alarm"), str(last.get("detail") or "")[:200], evidence

    skips = [
        r
        for r in read_skip_records(runtime_root, dates, pick_ids=pick_ids)
        if str(r.get("book") or "live") == "live" and (to_utc(r.get("cycle_at_utc")) or tip) < tip
    ]
    evidence["skip_records_before_tip"] = len(skips)
    meaningful = last_meaningful_skip(skips)
    if meaningful is not None:
        detail = str(meaningful.get("detail") or "")
        ask = finite(meaningful.get("ask"))
        extra = f"; live ask {ask * 100:.0f}%" if ask is not None and not detail else ""
        return str(meaningful["reason"]), (detail or "named in the cohort skip log") + extra, evidence

    window_miss = _window_miss(final, ledger, state, et_date(tip) or tip.date())
    if window_miss is not None:
        return window_miss[0], window_miss[1], evidence

    halts = sorted({str(c.get("live_halt_reason")) for c in cycles if c.get("live_halt_reason")})
    if halts:
        return f"halted:{halts[-1]}", "the live pass halted before reaching this pick", evidence
    breaker = [c for c in cycles if (finite(c.get("rejected_daily_loss_breaker")) or 0) > 0]
    if breaker:
        return "rejected_daily_loss_breaker", "the daily loss stop refused live picks in the window", evidence

    # Runs that overlap the window, not only those that started in it: a worker killed at its timeout
    # started long before the window and was still holding the lock inside it. A killed run writes no
    # cycle record and no skip record, so its picks leave no trace anywhere else.
    runs = read_live_runs(runtime_root, window_start - timedelta(hours=2), end, overlapping_from=window_start)
    bad = [r for r in runs if r.get("status") != "completed"]
    evidence["buyer_runs_overlapping_window"] = len(runs)
    if bad:
        worst = bad[-1]
        note = str(worst.get("note") or worst.get("status"))[:120]
        return (
            "buyer_run_failed",
            f"{len(bad)} of {len(runs)} buyer run(s) overlapping the window did not complete "
            f"(latest: {worst['status']}, {note}); a killed run writes no cycle or skip record"
            + (
                ""
                if not cycles
                else f", and this pick has no logged decision in the {len(cycles)} cycle(s) that did"
            )
            + ("; no cycle was logged" if not cycles else ""),
            evidence,
        )
    if not cycles:
        return (
            "no_buyer_cycle_in_window",
            "no live cycle was recorded in the final lookahead window",
            evidence,
        )
    if not enabled_models:
        return (
            "no_enabled_live_cohort",
            "no enabled live cohort covers this market in the current state file",
            evidence,
        )
    return (
        "no_decision_logged",
        (
            f"{len(cycles)} live cycle(s) ran in the window and the saved edge fits the cohort window, but none "
            "logged a decision for this pick: a cycle ended before reaching it, or an unlogged gate "
            "(quote evidence, model id) excluded it"
        ),
        evidence,
    )


def build_nightly_digest(
    runtime_root: Path | str,
    slate_date: date,
    *,
    sport: str = "nba",
    state: dict[str, Any] | None = None,
    now: datetime | None = None,
    repo_root: Path | str | None = None,
) -> list[DigestLine]:
    root = Path(runtime_root)
    now = (now or datetime.now(UTC)).astimezone(UTC)
    state = state if state is not None else load_state(root)
    day_start = datetime.combine(slate_date, datetime.min.time(), tzinfo=EASTERN).astimezone(UTC)
    rows = [
        r
        for r in read_flat_rows(
            root,
            tip_from=day_start,
            tip_to=day_start + timedelta(days=1),
            sport=sport,
            markets=DIGEST_MARKETS,
        )
        if et_date(r.get("event_start_utc")) == slate_date
    ]
    all_rows = read_live_ledger(root, include_manual=True)
    # The model's book: hand-placed MANUAL rows have no edge, so they never feed bought rows, results or P&L.
    ledger = [r for r in all_rows if not is_manual_row(r)]
    held = build_held_index(root, all_rows, repo_root=repo_root)
    # Only a row that still holds a position is "bought"; a zero-fill void or cancelled order is a miss.
    model_held, model_dead = split_live_ledger(ledger)
    live_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in model_held:
        live_by_key.setdefault(_group_key(row), []).append(row)
    dead_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for dead_row in model_dead:
        dead_by_key.setdefault(_group_key(dead_row), []).append(dead_row)

    models: dict[str, tuple[set[str], set[str]]] = {
        market: live_cohort_models(state, sport, market) for market in DIGEST_MARKETS
    }
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        market = str(row.get("market_type") or "").lower()
        key = _group_key(row)
        # Picks of any model with a live cohort entry for the market, plus any model the buyer bought here.
        bought_models = {
            str(r.get("model_id") or "") for r in [*live_by_key.get(key, []), *dead_by_key.get(key, [])]
        }
        if str(row.get("model_id") or "") in models[market][0] | bought_models:
            groups.setdefault(key, []).append(row)

    lines: list[DigestLine] = []
    for (event_id, market), picks in groups.items():
        tip = max((t for t in (to_utc(p.get("event_start_utc")) for p in picks) if t), default=None)
        if tip is None:
            continue
        picks.sort(key=lambda p: str(p.get("created_at_utc") or ""))
        bought_rows = sorted(
            live_by_key.get((event_id, market), []), key=lambda r: str(r.get("executed_at_utc") or "")
        )
        # One model's pick sequence per game market (the bought model, else the newest enabled one, else
        # the newest): mixing two models' picks would count a model changeover as a flip.
        primary = _primary_model(picks, bought_rows, models[market][1], tip)
        picks = [p for p in picks if str(p.get("model_id") or "") == primary] or picks
        pre_tip = [p for p in picks if (to_utc(p.get("created_at_utc")) or tip) < tip]
        final = pre_tip[-1] if pre_tip else None
        sample = final or picks[-1]
        enabled = models[market][1]
        base = {
            "game": game_label(sample),
            "market": market,
            "tip_utc": tip.isoformat().replace("+00:00", "Z"),
            "tip_et": et_clock(tip),
            "final_pick": _pick_summary(final) if final else None,
            "picks_before_tip": len(pre_tip),
            "side_flips": _count_flips(pre_tip),
        }
        if bought_rows:
            bought = bought_rows[0]
            placed = to_utc(bought.get("submitted_at_utc")) or to_utc(bought.get("executed_at_utc"))
            source = next((p for p in picks if str(p.get("pick_id")) == str(bought.get("pick_id"))), None)
            created = to_utc((source or {}).get("created_at_utc"))
            bought_side = str(bought.get("selection") or "")
            result = str(bought.get("result") or "").lower()
            settled = result in {"win", "loss", "push"}
            lines.append(
                DigestLine(
                    **base,
                    bought=True,
                    side=bought_side,
                    line=line_text(bought.get("line"), market),
                    model_id=str(bought.get("model_id") or ""),
                    minutes_before_tip=minutes_between(tip, placed),
                    pick_age_minutes=minutes_between(placed, created),
                    pick_age_basis="at buy",
                    flipped_after_buy=(
                        None if final is None else str(final.get("selection") or "") != bought_side
                    ),
                    result=result if settled else "open",
                    pnl_usd=finite(bought.get("pnl_usd")) if settled else None,
                    result_basis="live order",
                    miss_reason="",
                    miss_detail="",
                    evidence={"order_rows": len(bought_rows)},
                )
            )
            continue
        hand_source = held.source_of(final or picks[-1])
        if hand_source in {"hand", "audit", "dashboard"}:
            # Held outside the model's ledger rows: the buyer will not buy it, and it is not a model result.
            by_hand = hand_source == "hand"
            lines.append(
                DigestLine(
                    **base,
                    bought=False,
                    side=str((final or {}).get("selection") or ""),
                    line=line_text((final or {}).get("line"), market),
                    model_id=str((final or {}).get("model_id") or ""),
                    minutes_before_tip=None,
                    pick_age_minutes=minutes_between(tip, to_utc((final or {}).get("created_at_utc"))),
                    pick_age_basis="at tip",
                    flipped_after_buy=None,
                    result="",
                    pnl_usd=None,
                    result_basis="not a model result",
                    miss_reason="bought_by_hand" if by_hand else f"held_{hand_source}_only",
                    miss_detail=(
                        "a hand-placed (MANUAL) position holds this game market; the buyer does not buy it"
                        if by_hand
                        else f"a filled buy is on the {hand_source} record with no model ledger row"
                    ),
                    held_by=hand_source,
                )
            )
            continue
        reason, detail, evidence = _miss_reason(
            root, state, picks, tip, enabled, now, final, ledger, dead_by_key.get((event_id, market), [])
        )
        flat_result = str((final or {}).get("result") or "").lower()
        lines.append(
            DigestLine(
                **base,
                bought=False,
                side=str((final or {}).get("selection") or ""),
                line=line_text((final or {}).get("line"), market),
                model_id=str((final or {}).get("model_id") or ""),
                minutes_before_tip=None,
                pick_age_minutes=minutes_between(tip, to_utc((final or {}).get("created_at_utc"))),
                pick_age_basis="at tip",
                flipped_after_buy=None,
                result=flat_result if flat_result in {"win", "loss", "push"} else "open" if final else "",
                pnl_usd=None,
                result_basis="model pick, not bought",
                miss_reason=reason,
                miss_detail=detail,
                evidence=evidence,
            )
        )
    lines.sort(key=lambda d: (d.tip_utc, d.market))
    return lines


def _minutes(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f}m"


def format_digest_line(entry: DigestLine) -> str:
    head = f"{entry.tip_et:>9} {entry.game:<8} {entry.market:<6}"
    final = entry.final_pick
    final_text = "none" if final is None else f"{final['side']} {final['line']} ({final['model_id']})"
    if entry.held_by == "hand":
        return f"{head} BOUGHT BY HAND (a MANUAL position holds it; not a model result) | final pre-tip: {final_text}"
    if entry.bought:
        if entry.flipped_after_buy is None:
            flip = "n/a"
        else:
            flip = "FLIPPED after buy" if entry.flipped_after_buy else "held"
        flip += f", {entry.side_flips} side change(s) in {entry.picks_before_tip} picks"
        result = f"{entry.result.upper()} {usd(entry.pnl_usd)}" if entry.pnl_usd is not None else entry.result
        return (
            f"{head} BOUGHT {entry.side} {entry.line} @ {_minutes(entry.minutes_before_tip)} pre-tip, "
            f"pick age {_minutes(entry.pick_age_minutes)} | final pre-tip: {final_text} | {flip} | {result}"
        )
    result = f" | model result {entry.result}" if entry.result not in {"", "open"} else ""
    return (
        f"{head} NOT BOUGHT: {entry.miss_reason} ({entry.miss_detail}) | final pre-tip: {final_text}, "
        f"age at tip {_minutes(entry.pick_age_minutes)}, {entry.side_flips} side change(s) in "
        f"{entry.picks_before_tip} picks{result}"
    )


def format_nightly_digest(slate_date: date, lines: list[DigestLine]) -> str:
    bought = sum(1 for d in lines if d.bought)
    by_hand = sum(1 for d in lines if d.held_by == "hand")
    header = (
        f"NBA live-buyer digest for {slate_date.isoformat()} (ET): {bought} of {len(lines)} game markets bought"
        + (f", {by_hand} bought by hand" if by_hand else "")
    )
    return "\n".join([header, *(format_digest_line(d) for d in lines)])


def digest_to_dicts(lines: list[DigestLine]) -> list[dict[str, Any]]:
    return [asdict(d) for d in lines]


__all__ = [
    "DigestLine",
    "build_nightly_digest",
    "digest_to_dicts",
    "format_digest_line",
    "format_nightly_digest",
]
