"""Point-in-time rules for the NCAAB new-data capture (research only).

Every stored record carries two times: `observed_at_utc` (when we fetched it) and `knowable_at_utc` (the earliest
instant a decision may use it). Features must filter on `knowable_at_utc <= decision time`, never on fetch time and
never on a date-only field compared to a timestamp. Date-only values become knowable at the START of the next
Eastern calendar day, so a same-day decision never sees them (same-day is NOT before).
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
EVENT_FACT_BUFFER = timedelta(hours=6)  # starters/officials of a game are knowable this long after its tip
POLL_MAX_LAG = timedelta(
    days=3
)  # lastUpdated must sit within [date - 1 day, date + 3 days] or the row fails closed


def parse_utc(value: str) -> datetime:
    """Parse an ESPN timestamp ('2019-01-07T08:00Z', with seconds, or with an offset) to aware UTC."""
    text = value.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def fmt_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def et_date(dt: datetime) -> date:
    """Eastern calendar date of an instant (a 00:30Z tip belongs to the previous Eastern day)."""
    return dt.astimezone(ET).date()


def season_year_for(dt: datetime) -> int:
    """ESPN season year (2027 = 2026-27). The repo convention: an Eastern date from July 1 starts the next season."""
    d = et_date(dt)
    return d.year + 1 if d.month >= 7 else d.year


def next_et_day_start(d: date) -> datetime:
    """UTC instant of 00:00 Eastern on the day AFTER `d` (when a date-only value dated `d` becomes safe)."""
    return datetime.combine(d + timedelta(days=1), time(0, 0), tzinfo=ET).astimezone(UTC)


def date_only_knowable_at(date_str: str) -> datetime:
    """A date-only field (YYYY-MM-DD) is knowable only from the next Eastern day onward."""
    return next_et_day_start(date.fromisoformat(date_str[:10]))


def poll_knowable_at(date_iso: str | None, last_updated_iso: str | None) -> tuple[datetime | None, str]:
    """When a poll can be used. ESPN's `date` is a week-start stamp (08:00Z), hours BEFORE the real release, so using
    it alone leaks same-day games. Use lastUpdated when it is later than `date`; if lastUpdated is missing or not later, fall back to the next
    Eastern day after `date`; if lastUpdated is far from `date` fail closed (None) rather than guess."""
    if not date_iso:
        return None, "no_date"
    date_dt = parse_utc(date_iso)
    if not last_updated_iso:
        return next_et_day_start(et_date(date_dt)), "date_next_et_day_no_lastUpdated"
    last = parse_utc(last_updated_iso)
    if last < date_dt - timedelta(days=1) or last > date_dt + POLL_MAX_LAG:
        return None, "lastUpdated_far_from_date"
    if last <= date_dt:
        # lastUpdated at or before the week-start stamp carries no release evidence; max() would return the stamp
        # itself, which is hours before the real release, so wait for the next Eastern day instead
        return next_et_day_start(et_date(date_dt)), "date_next_et_day_lastUpdated_not_after_date"
    return last, "lastUpdated"


def season_rollover_knowable_at(season_year: int) -> datetime:
    """A completed season's end-of-season facts (coach, final roster) are safe for the NEXT season: from July 1 of
    the season's year, Eastern midnight. They are never safe inside that season itself."""
    return datetime(season_year, 7, 1, 0, 0, tzinfo=ET).astimezone(UTC)


def event_fact_knowable_at(event_start_iso: str) -> datetime:
    """Starters / officials of a game exist only after it ran; safe once the tip plus a buffer has passed. Never use
    the fetch time (weeks later) as the knowable time."""
    return parse_utc(event_start_iso) + EVENT_FACT_BUFFER


def is_known_at(record: dict[str, Any], decision_utc: datetime) -> bool:
    """True only if the record has a knowable_at_utc and it is not after the decision time."""
    raw = record.get("knowable_at_utc")
    if not raw:
        return False
    return parse_utc(raw) <= decision_utc


def latest_known(records: Iterable[dict[str, Any]], decision_utc: datetime) -> dict[str, Any] | None:
    """The most recently knowable record at the decision time (None if none qualifies)."""
    best: dict[str, Any] | None = None
    best_t: datetime | None = None
    for rec in records:
        if not is_known_at(rec, decision_utc):
            continue
        t = parse_utc(rec["knowable_at_utc"])
        if best_t is None or t > best_t:
            best, best_t = rec, t
    return best


def prior_game_fact(
    facts: Iterable[dict[str, Any]], team_id: str, decision_utc: datetime, exclude_event_id: str | None = None
) -> dict[str, Any] | None:
    """Starters/officials of the team's most recent earlier game that is knowable at the decision time."""
    eligible = [
        f
        for f in facts
        if str(f.get("event_id")) != str(exclude_event_id)
        and team_id in {str(f.get("home_team_id")), str(f.get("away_team_id"))}
    ]
    best: dict[str, Any] | None = None
    best_t: datetime | None = None
    for rec in eligible:
        if not is_known_at(rec, decision_utc):
            continue
        t = parse_utc(rec["event_start_utc"])
        if best_t is None or t > best_t:
            best, best_t = rec, t
    return best


def coach_change_flags(coach_by_season: dict[int, str | None]) -> dict[int, str]:
    """Per season: 'same', 'changed', 'suspect_aba' (A,B,A: ESPN end-of-season values look noisy, do not treat as
    two changes) or 'unknown'. The comparison is season S versus S-1; season S's value is only safe for S+1 games."""
    out: dict[int, str] = {}
    for season in sorted(coach_by_season):
        cur, prev = coach_by_season.get(season), coach_by_season.get(season - 1)
        nxt = coach_by_season.get(season + 1)
        before = coach_by_season.get(season - 2)
        if not cur or not prev:
            out[season] = "unknown"
        elif cur == prev:
            out[season] = "same"
        elif (nxt and nxt == prev) or (before and before == cur):  # A,B,A: both flips are suspect
            out[season] = "suspect_aba"
        else:
            out[season] = "changed"
    return out
