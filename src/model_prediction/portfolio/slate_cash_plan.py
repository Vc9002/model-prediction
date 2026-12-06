"""Slate cash plan: what the live buyer is expected to buy today, what it costs, and who goes unbought.

Read-only. It takes today's open flat picks that match an enabled LIVE cohort, sizes each as the buyer
does (cohort ``flat_units`` x ``unit_value_usd``, capped by the per-game cap), and walks them in the
buyer's own spending order (``_auto_buyer_start_order``: earlier tip first, then pick id) against the
daily spend cap, the per-game cap, the daily loss stop and the cash the buyer last saw.

No exchange call is made. Cash is the ``live_cash_check`` the buyer saved in ``auto_buyer_state.json``
(``last_live_run`` or ``last_run``, whichever was observed later); its age is reported so a stale figure
reads as stale. Prices are percentages. The ask used to size a bet is the one the pick was priced against,
so shares and the modeled taker fee are estimates: the buyer re-prices against the live ask when it buys.

Model of the cash walk: each bought bet takes its cost plus modeled fee out of the cash on hand, and
nothing returns (a win that settles between two tips would add cash, so the plan is conservative). The first
bet whose cost exceeds what is left is the buyer's own ``insufficient_cash`` halt, and the buyer ends the
whole pass there (auto_executor sets ``live_halt_reason = "insufficient_cash"`` and breaks), so every later
bet in tip order is listed as ``not_reached_cash``, not as an independent shortfall. A pick with no recorded
ask cannot be sized without inventing a price: it is listed as ``unpriced`` and kept out of the dollars.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from ..domain import utc_now
from .buyer_reporting import (
    EASTERN,
    ask_of,
    build_held_index,
    et_clock,
    et_date,
    finite,
    game_label,
    is_manual_row,
    line_text,
    live_cohort_view,
    load_state,
    minutes_between,
    pct,
    read_flat_rows,
    read_live_ledger,
    stamp,
    tip_order_key,
    to_utc,
    usd,
)

# A cash check older than this reads as stale in the report (the live worker refreshes it every 2 minutes).
CASH_STALE_MINUTES = 30.0
# The buyer's own tolerance on the per-game cap and the smallest room it will still trade into.
GAME_CAP_SLACK_USD = 0.10
MIN_GAME_ROOM_USD = 0.50
DEFAULT_MIN_SHARES = 1.0
INSUFFICIENT_CASH = "insufficient_cash"
NOT_REACHED_CASH = "not_reached_cash"
NO_ASK = "no_ask_recorded"


@dataclass(frozen=True)
class PlannedBet:
    pick_id: str
    game: str
    market: str
    side: str
    line: str
    model_id: str
    cohort: str
    tip_utc: str
    tip_et: str
    ask: float | None
    shares: float
    cost_usd: float
    fee_usd: float
    all_in_usd: float
    verdict: str  # "buy", "skip" or "unpriced" (no ask on the pick: not sized, not in the dollars)
    skip_reason: str
    cash_after_usd: float | None


def read_cash_check(state: dict[str, Any]) -> dict[str, Any] | None:
    """The newest ``live_cash_check`` the buyer saved, from either run summary, or None."""
    best: dict[str, Any] | None = None
    for key in ("last_live_run", "last_run"):
        run = state.get(key)
        check = run.get("live_cash_check") if isinstance(run, dict) else None
        if not isinstance(check, dict) or finite(check.get("available_cash_usd")) is None:
            continue
        if best is None or str(check.get("observed_at_utc") or "") > str(best.get("observed_at_utc") or ""):
            best = check
    return best


def _modeled_fee(shares: float, price: float | None) -> float:
    from .auto_buyer_ledger import modeled_taker_fee_usd

    return modeled_taker_fee_usd(shares, price) if price is not None else 0.0


def day_totals(
    ledger: list[dict[str, Any]], today: date, now: datetime, *, unreadable_usd: float
) -> tuple[float, float, dict[str, float], list[str]]:
    """(spend so far today, realized P&L the loss stop reads, spend by game, rows counted at the cap), as
    of ``now``.

    Mirrors ``_today_auto_buyer_totals`` (live book): spend is cost + fee + the fee-inclusive dollars still
    pending on the exchange (an unfilled resting fallback, an unknown submission) of rows executed on the ET
    day, and a ``cost_usd`` that is present but not a finite number counts ``unreadable_usd`` (the daily
    cap), as the buyer does, so the plan never reads a corrupt row as free. P&L is the net of settled rows
    dated by the game's ET start day, hand sales left out. Rows are the buyer's own (MANUAL rows are no
    buyer spend and no buyer P&L, so callers pass them out)."""
    from .auto_buyer_ledger import row_fee_usd
    from .auto_executor import _pending_exposure, _readable_money

    spend = 0.0
    pnl = 0.0
    by_game: dict[str, float] = {}
    unreadable_rows: list[str] = []
    for row in ledger:
        executed = to_utc(row.get("executed_at_utc"))
        if executed is not None and executed <= now and executed.astimezone(EASTERN).date() == today:
            cost = _readable_money(row.get("cost_usd"))
            if cost is None:
                unreadable_rows.append(f"{row.get('pick_id')} (cost_usd)")
                amount = unreadable_usd
            else:
                pending, pending_unreadable = _pending_exposure(
                    row, with_fee=True, unreadable_usd=unreadable_usd
                )
                if pending_unreadable:
                    unreadable_rows.append(f"{row.get('pick_id')} (pending_exposure)")
                amount = cost + row_fee_usd(row) + pending
            spend += amount
            game = str(row.get("event_id") or "")
            by_game[game] = by_game.get(game, 0.0) + amount
        settled = to_utc(row.get("settled_at_utc"))
        if (
            settled is None
            or settled > now
            or str(row.get("result") or "").lower() not in {"win", "loss", "push"}
        ):
            continue
        if row.get("settlement_source") == "manual_sell":
            continue
        if (et_date(row.get("event_start_utc")) or settled.astimezone(EASTERN).date()) == today:
            pnl += finite(row.get("pnl_usd")) or 0.0
    return round(spend, 4), round(pnl, 4), by_game, unreadable_rows


def _candidate_rows(
    runtime_root: Path, now: datetime, slate: date, *, as_of: bool
) -> tuple[list[dict[str, Any]], int]:
    """(open flat rows with an ET tip on ``slate`` that are still upcoming, how many already started).

    ``as_of`` rebuilds the open set at ``now`` for a past moment: the newest row per game market and model
    created by then, whatever its status is today."""
    day_start = datetime.combine(slate, datetime.min.time(), tzinfo=EASTERN).astimezone(UTC)
    rows = read_flat_rows(
        runtime_root,
        tip_from=day_start,
        tip_to=day_start + timedelta(days=1, hours=6),
        statuses=None if as_of else {"open"},
        open_rows_only=not as_of,  # the live path reads open rows through the partial index
    )
    rows = [r for r in rows if et_date(r.get("event_start_utc")) == slate]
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
            kept = newest.get(key)
            if kept is None or str(row.get("created_at_utc")) > str(kept.get("created_at_utc")):
                newest[key] = row
        rows = [{**row, "status": "open"} for row in newest.values()]
    started = [r for r in rows if (to_utc(r.get("event_start_utc")) or now) <= now]
    upcoming = [r for r in rows if (to_utc(r.get("event_start_utc")) or now) > now]
    return upcoming, len(started)


def build_slate_cash_plan(
    runtime_root: Path | str,
    *,
    now: datetime | None = None,
    slate_date: date | None = None,
    as_of: bool = False,
    state: dict[str, Any] | None = None,
    cash_override_usd: float | None = None,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """The plan as a JSON-able dict (see ``format_slate_cash_plan`` for the text form)."""
    from .auto_executor import _row_in_cohort

    root = Path(runtime_root)
    now = (now or utc_now()).astimezone(UTC)
    today = now.astimezone(EASTERN).date()
    slate = slate_date or today
    state = state if state is not None else load_state(root)
    cohorts, cohort_errors, live_on = live_cohort_view(state)

    unit = finite(state.get("unit_value_usd")) or 5.0
    daily_cap = finite(state.get("max_daily_spend_usd")) or 250.0
    game_cap = finite(state.get("max_game_stake_usd")) or 25.0
    loss_stop = finite(state.get("max_daily_loss_usd"))
    if loss_stop is None:
        loss_stop = round(daily_cap * 0.5, 2)

    cash = read_cash_check(state)
    cash_usd = finite(cash.get("available_cash_usd")) if cash else None
    cash_source = "state file live_cash_check"
    cash_age = minutes_between(now, to_utc(cash.get("observed_at_utc"))) if cash else None
    if cash_override_usd is not None:
        cash_usd, cash_source, cash_age = float(cash_override_usd), "operator override (what-if)", None

    # Rows the buyer had not written yet at ``now`` do not exist for a past moment.
    all_rows = read_live_ledger(root, include_manual=True)
    ledger = [
        r for r in all_rows if not is_manual_row(r) and (to_utc(r.get("executed_at_utc")) or now) <= now
    ]
    # Spend counts every row the buyer wrote; "already bought" counts only rows that still hold a position
    # (a zero-fill void or a cancelled order is a miss the buyer will retry).
    spent_today, pnl_today, spent_by_game, unreadable_rows = day_totals(
        ledger, today, now, unreadable_usd=daily_cap
    )
    # "Already bought" is the buyer's held test: model rows with shares, hand-placed MANUAL rows, filled buys
    # on the audit log and the dashboard orders file (see ``build_held_index``).
    held = build_held_index(root, all_rows, now=now, repo_root=repo_root)
    stop_tripped = pnl_today <= -abs(loss_stop)

    candidates, already_started = _candidate_rows(root, now, slate, as_of=as_of)
    matched: list[tuple[dict[str, Any], Any]] = []
    unmatched = 0
    already_bought: list[dict[str, Any]] = []
    for row in candidates:
        # With the real-money switch off the buyer places no live order, whatever cohorts are enabled.
        cohort = next((c for c in cohorts if live_on and _row_in_cohort(row, c)), None)
        if cohort is None:
            unmatched += 1
        elif (held_by := held.source_of(row)) is not None:
            already_bought.append(
                {
                    "game": game_label(row),
                    "market": row.get("market_type"),
                    "tip_et": et_clock(row.get("event_start_utc")),
                    "held_by": held_by,
                }
            )
        else:
            matched.append((row, cohort))
    matched.sort(key=lambda pair: tip_order_key(pair[0]))

    bets: list[PlannedBet] = []
    cash_left = cash_usd
    committed = spent_today
    planned_by_game = dict(spent_by_game)
    needed_cost = needed_fee = 0.0
    cash_halted = False
    for row, cohort in matched:
        game_id = str(row.get("event_id") or "")
        ask = ask_of(row)
        identity = {
            "pick_id": str(row.get("pick_id") or ""),
            "game": game_label(row),
            "market": str(row.get("market_type") or ""),
            "side": str(row.get("selection") or ""),
            "line": line_text(row.get("line"), str(row.get("market_type") or "")),
            "model_id": str(row.get("model_id") or ""),
            "cohort": cohort.label,
            "tip_utc": str(row.get("event_start_utc") or ""),
            "tip_et": et_clock(row.get("event_start_utc")),
            "ask": ask,
        }
        if ask is None:
            # No recorded ask: sizing at an invented price (the old 50% fallback) would put a made-up
            # dollar figure in the plan. The buyer prices it against the live ask when it buys.
            bets.append(
                PlannedBet(
                    **identity,
                    shares=0.0,
                    cost_usd=0.0,
                    fee_usd=0.0,
                    all_in_usd=0.0,
                    verdict="unpriced",
                    skip_reason=NO_ASK,
                    cash_after_usd=None,
                )
            )
            continue
        target = min((cohort.flat_units or finite(row.get("units")) or 1.0) * unit, game_cap)
        room = round(game_cap - planned_by_game.get(game_id, 0.0), 2)
        reason = ""
        if stop_tripped:
            reason = "daily_loss_stop"
        elif room < MIN_GAME_ROOM_USD:
            reason = "game_cap"
        else:
            target = min(target, room)
        shares = max(DEFAULT_MIN_SHARES, round(target / ask, 2))
        cost = round(shares * ask, 2)
        fee = _modeled_fee(shares, ask)
        all_in = round(cost + fee, 4)
        if not reason and committed + all_in > daily_cap:
            reason = "daily_spend_cap"
        if not reason and planned_by_game.get(game_id, 0.0) + all_in > game_cap + GAME_CAP_SLACK_USD:
            reason = "game_cap"
        if reason:
            # The buyer never gets to a pick after its pass halted on cash.
            reason = NOT_REACHED_CASH if cash_halted else reason
        else:
            # The dollars the day's plan needs, whether or not the cash lasts to this bet.
            needed_cost += cost
            needed_fee += fee
            committed += all_in
            planned_by_game[game_id] = planned_by_game.get(game_id, 0.0) + all_in
            if cash_halted:
                reason = NOT_REACHED_CASH
            elif cash_left is not None and cost > cash_left + 1e-9:
                reason = INSUFFICIENT_CASH  # the buyer halts its whole pass here
                cash_halted = True
            elif cash_left is not None:
                cash_left = round(cash_left - all_in, 4)
        bets.append(
            PlannedBet(
                **identity,
                shares=shares,
                cost_usd=cost,
                fee_usd=fee,
                all_in_usd=all_in,
                verdict="skip" if reason else "buy",
                skip_reason=reason,
                cash_after_usd=None if reason or cash_left is None else cash_left,
            )
        )

    buys = [b for b in bets if b.verdict == "buy"]
    skipped = [b for b in bets if b.verdict == "skip"]
    unpriced = [b for b in bets if b.verdict == "unpriced"]
    needed = round(needed_cost + needed_fee, 2)
    return {
        "as_of_utc": stamp(now),
        "slate_date_et": slate.isoformat(),
        "as_of_reconstruction": as_of,
        "live_switch_on": live_on,
        "live_cohorts": [c.label for c in cohorts],
        "cohort_errors": list(cohort_errors),
        "caps": {
            "unit_value_usd": unit,
            "daily_spend_usd": daily_cap,
            "per_game_usd": game_cap,
            "daily_loss_stop_usd": abs(loss_stop),
        },
        "today": {
            "et_date": today.isoformat(),
            "spent_all_in_usd": round(spent_today, 2),
            "daily_spend_left_usd": round(max(0.0, daily_cap - spent_today), 2),
            "realized_pnl_usd": round(pnl_today, 2),
            "loss_stop_tripped": stop_tripped,
        },
        "cash": {
            "available_usd": cash_usd,
            "source": cash_source,
            "observed_at_utc": cash.get("observed_at_utc") if cash and cash_override_usd is None else None,
            "age_minutes": cash_age,
            "stale": cash_age is not None and (cash_age > CASH_STALE_MINUTES or cash_age < 0),
            "status": cash.get("status") if cash else "missing",
        },
        "expected_bets": len(buys),
        "unpriced_bets": len(unpriced),
        "cash_halted": cash_halted,
        "loss_stop_counts_open_bets_in_state": state.get("loss_stop_counts_open_bets") is True,
        "dollars_needed_usd": needed,
        "dollars_needed_breakdown": {
            "cost_usd": round(needed_cost, 2),
            "modeled_fees_usd": round(needed_fee, 2),
        },
        "cash_on_hand_usd": cash_usd,
        "shortfall_usd": None if cash_usd is None else round(max(0.0, needed - cash_usd), 2),
        "bets": [asdict(b) for b in bets],
        "not_bought": [
            {"game": b.game, "market": b.market, "tip_et": b.tip_et, "reason": b.skip_reason} for b in skipped
        ],
        "unpriced": [{"game": b.game, "market": b.market, "tip_et": b.tip_et} for b in unpriced],
        "already_bought": already_bought,
        "unreadable_ledger_rows": unreadable_rows,
        "already_started": already_started,
        "open_rows_outside_live_cohorts": unmatched,
    }


def _bet_line(bet: dict[str, Any]) -> str:
    ask = "n/a" if bet["ask"] is None else pct(bet["ask"])
    if bet["verdict"] == "buy":
        tail = f"BUY  cost {usd(bet['cost_usd'])} + fee {usd(bet['fee_usd'])}, cash after {usd(bet['cash_after_usd'])}"
    elif bet["verdict"] == "unpriced":
        tail = "UNPRICED (no ask recorded; not sized, not in the dollars)"
    elif bet["skip_reason"] == NOT_REACHED_CASH:
        tail = "SKIP not reached (cash)"
    else:
        tail = f"SKIP {bet['skip_reason']}"
    return (
        f"  {bet['tip_et']:>9} {bet['game']:<8} {bet['market']:<6} {bet['side']} {bet['line']:<7} "
        f"ask {ask:>6} {bet['model_id']}: {tail}"
    )


def format_slate_cash_plan(plan: dict[str, Any], *, max_chars: int | None = None) -> str:
    """The plan as plain text for a terminal or a chat message.

    The summary comes first and the per-bet lines last. With ``max_chars`` the bet lines are cut on a line
    boundary to fit, so a long slate never hides the summary (what would not be bought, what is already
    bought); the summary itself is never cut."""
    caps, today, cash = plan["caps"], plan["today"], plan["cash"]
    lines = [
        f"Slate cash plan for {plan['slate_date_et']} (ET), as of {plan['as_of_utc']}"
        + (" [reconstructed past moment]" if plan["as_of_reconstruction"] else ""),
        (
            f"Real money switch: {'ON' if plan['live_switch_on'] else 'OFF (no live buys)'}; "
            f"live cohorts: {', '.join(plan['live_cohorts']) or 'none'}"
        ),
    ]
    lines += [f"Cohort config error: {e}" for e in plan["cohort_errors"]]
    unpriced_n = plan["unpriced_bets"]
    lines.append(
        f"Expected live bets: {plan['expected_bets']} of {len(plan['bets'])} candidates "
        f"(each flat stake, 1U = {usd(caps['unit_value_usd'])})"
        + (f"; {unpriced_n} unpriced" if unpriced_n else "")
    )
    breakdown = plan["dollars_needed_breakdown"]
    lines.append(
        f"Dollars needed: {usd(plan['dollars_needed_usd'])} "
        f"({usd(breakdown['cost_usd'])} cost + {usd(breakdown['modeled_fees_usd'])} modeled taker fees)"
        + (f", not counting {unpriced_n} unpriced pick(s)" if unpriced_n else "")
    )
    age = cash["age_minutes"]
    if age is None:
        age_text = ""
    elif age < 0:
        age_text = ", saved after this moment"
    else:
        age_text = f", checked {age:.0f} min ago" + (" (STALE)" if cash["stale"] else "")
    lines.append(
        f"Cash on hand: {usd(cash['available_usd'])} [{cash['source']}{age_text}]"
        + (f"; shortfall {usd(plan['shortfall_usd'])}" if plan["shortfall_usd"] else "")
    )
    lines.append(
        f"Caps: daily spend {usd(caps['daily_spend_usd'])} (spent so far {usd(today['spent_all_in_usd'])}, "
        f"left {usd(today['daily_spend_left_usd'])}); per game {usd(caps['per_game_usd'])}; "
        f"daily loss stop {usd(caps['daily_loss_stop_usd'])} (net realized today {usd(today['realized_pnl_usd'])}"
        + (", TRIPPED)" if today["loss_stop_tripped"] else ")")
    )
    refused = [n for n in plan["not_bought"] if n["reason"] != NOT_REACHED_CASH]
    not_reached = [n for n in plan["not_bought"] if n["reason"] == NOT_REACHED_CASH]
    if refused:
        names = ", ".join(f"{n['game']} {n['market']} ({n['reason']})" for n in refused)
        lines.append(f"Would NOT be bought: {names}")
    else:
        lines.append("Would NOT be bought: none")
    if not_reached:
        names = ", ".join(f"{n['game']} {n['market']}" for n in not_reached)
        lines.append(
            f"Not reached (cash): {names}. The buyer halts its whole pass at the first bet it cannot afford."
        )
    if plan["unpriced"]:
        names = ", ".join(f"{n['game']} {n['market']}" for n in plan["unpriced"])
        lines.append(f"Unpriced (no ask recorded, left out of the dollars): {names}")
    if plan["already_bought"]:
        labels = {"hand": ", bought by hand", "audit": ", per audit log", "dashboard": ", dashboard order"}
        names = ", ".join(
            f"{n['game']} {n['market']}{labels.get(n.get('held_by'), '')}" for n in plan["already_bought"]
        )
        lines.append(f"Already bought (buyer spend counted in spent): {names}")
    if plan["unreadable_ledger_rows"]:
        lines.append(
            "Ledger rows counted at the cap for an unreadable amount (as the buyer does): "
            + ", ".join(plan["unreadable_ledger_rows"][:10])
        )
    lines.append(
        f"Not counted: {plan['already_started']} pick row(s) already started, "
        f"{plan['open_rows_outside_live_cohorts']} upcoming open flat row(s) outside every live cohort."
    )
    lines.append(
        "Estimates: shares and fees use the pick's own ask, and cash is not replenished by wins settling "
        "before a later tip; the buyer re-prices against the live ask when it buys."
    )
    lines.append(
        "Not modeled: loss_stop_counts_open_bets (the buyer's optional loss stop on open bets; "
        + (
            "ON in the state file, so the real stop can trip earlier than this plan shows)"
            if plan["loss_stop_counts_open_bets_in_state"]
            else "off in the state file, its default)"
        )
    )
    if not plan["bets"]:
        lines.append("No upcoming open flat pick matches a live cohort.")
        return "\n".join(lines)
    bet_lines = [_bet_line(b) for b in plan["bets"]]
    heading = "In buy order (earlier tip first):"
    if max_chars is not None:
        room = max_chars - len("\n".join([*lines, heading])) - 40
        kept: list[str] = []
        for text in bet_lines:
            if room < len(text) + 1:
                break
            kept.append(text)
            room -= len(text) + 1
        cut = len(bet_lines) - len(kept)
        bet_lines = kept + ([f"  ... {cut} more bet line(s) not shown"] if cut else [])
    return "\n".join([*lines, heading, *bet_lines])


__all__ = ["PlannedBet", "build_slate_cash_plan", "format_slate_cash_plan", "read_cash_check"]
