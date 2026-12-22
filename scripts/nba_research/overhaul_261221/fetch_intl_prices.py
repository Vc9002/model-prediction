"""Collect stamped pre-tip market prices for NBA games from Polymarket's public international feed.

  python scripts/nba_research/overhaul_261221/fetch_intl_prices.py --out <file.jsonl> [--limit N]

Why: the repo's ESPN archive has no time-stamped line after 2022-23, only an opener and a close with no
capture time. The public trade feed keeps every fill's own block timestamp for three years, so the price
on record at any past instant can be rebuilt. The older ``prices-history`` route keeps only a 12:00 UTC
point for games this old, which is why trades are used instead.

What is kept: fills on the full-game moneyline, spread and total markets with ``timestamp <= tip``. Nothing
after tip is written, and no score is read. Each fill keeps its own time, so a consumer applies its decision
cutoff itself (``timestamp <= tip - 60 min``); this file does not decide that.

Games tipping on or after 2026-12-04T00:00Z are never requested (sealed tests A1, A2 and A9).
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

_logger = logging.getLogger("fetch_intl_prices")

ROOT = Path(__file__).resolve().parents[3]
SCOREBOARD = ROOT / "data/research/nba_v10/games/scoreboard_index.jsonl"
GAMES_ALL = ROOT / "data/historical/nba_games_all.jsonl"
ET = ZoneInfo("America/New_York")
FIRST_TIP = datetime(2024, 10, 20, tzinfo=UTC)  # the venue lists no per-game NBA market before 2024-25
CUTOFF_TIP = datetime(2026, 12, 4, tzinfo=UTC)  # sealed from here on
EVENTS_URL = "https://gamma-api.polymarket.com/events"
TRADES_URL = "https://data-api.polymarket.com/v2/trades"
KINDS = ("moneyline", "spreads", "totals")
LOOKBACK_S = {"moneyline": 8 * 3600, "other": 30 * 3600}
MAX_PAGES = 14

ABBR = {
    "Atlanta Hawks": "atl", "Boston Celtics": "bos", "Brooklyn Nets": "bkn", "Charlotte Hornets": "cha",
    "Chicago Bulls": "chi", "Cleveland Cavaliers": "cle", "Dallas Mavericks": "dal", "Denver Nuggets": "den",
    "Detroit Pistons": "det", "Golden State Warriors": "gsw", "Houston Rockets": "hou",
    "Indiana Pacers": "ind", "LA Clippers": "lac", "Los Angeles Clippers": "lac", "Los Angeles Lakers": "lal",
    "Memphis Grizzlies": "mem", "Miami Heat": "mia", "Milwaukee Bucks": "mil",
    "Minnesota Timberwolves": "min", "New Orleans Pelicans": "nop", "New York Knicks": "nyk",
    "Oklahoma City Thunder": "okc", "Orlando Magic": "orl", "Philadelphia 76ers": "phi",
    "Phoenix Suns": "phx", "Portland Trail Blazers": "por", "Sacramento Kings": "sac",
    "San Antonio Spurs": "sas", "Toronto Raptors": "tor", "Utah Jazz": "uta", "Washington Wizards": "was",
}  # fmt: skip


def parse_utc(text: str) -> datetime:
    return datetime.fromisoformat(text).astimezone(UTC)


def load_games() -> list[dict]:
    """Event id, tip and teams only; scores are not read."""
    games: dict[str, dict] = {}
    for path in (SCOREBOARD, GAMES_ALL):
        with path.open(encoding="utf-8") as handle:
            for text in handle:
                row = json.loads(text)
                tip = parse_utc(row["event_start_utc"])
                if not FIRST_TIP <= tip < CUTOFF_TIP or row.get("season_type") == "preseason":
                    continue
                home, away = row["home_team"], row["away_team"]
                if home not in ABBR or away not in ABBR:
                    continue
                games.setdefault(
                    str(row["event_id"]),
                    {"event_id": str(row["event_id"]), "tip": tip.isoformat(), "home": home, "away": away},
                )
    return sorted(games.values(), key=lambda g: g["tip"])


class Feed:
    def __init__(self) -> None:
        self.client = httpx.Client(timeout=40, headers={"User-Agent": "research-replay"})
        self.requests = 0

    def get(self, url: str, params: dict) -> object | None:
        for attempt in range(6):
            try:
                response = self.client.get(url, params=params)
                self.requests += 1
                if response.status_code == 429 or response.status_code >= 500:
                    time.sleep(2 * (attempt + 1))
                    continue
                if response.status_code >= 400:
                    _logger.warning("%s returned %s", url, response.status_code)
                    return None
                time.sleep(0.08)
                return response.json()
            except (httpx.HTTPError, json.JSONDecodeError):
                time.sleep(1.5 * (attempt + 1))
        return None

    def event(self, game: dict) -> tuple[str | None, dict | None]:
        """The venue usually names an event by its ET date, but used the UTC date from 2025-10-26 to mid-November.

        Teams can meet on consecutive days, so a name match alone is not enough: the event must also start
        within 12 hours of the scheduled tip.
        """
        tip = parse_utc(game["tip"])
        home, away = ABBR[game["home"]], ABBR[game["away"]]
        days = dict.fromkeys((tip.astimezone(ET).date().isoformat(), tip.date().isoformat()))
        for slug in (f"nba-{a}-{b}-{day}" for day in days for a, b in ((away, home), (home, away))):
            data = self.get(EVENTS_URL, {"slug": slug})
            if isinstance(data, list) and data and starts_near(data[0], tip):
                return slug, data[0]
        return None, None

    def fills(
        self, conditions: list[str], oldest_wanted: int, tip_ts: int, min_cash: float
    ) -> tuple[list, bool]:
        """Fills with ``oldest_wanted < timestamp <= tip``; the flag says whether paging reached that far."""
        kept: list[dict] = []
        params: dict = {"condition": ",".join(conditions), "limit": 1000}
        params |= {"filter_type": "CASH", "filter_amount": min_cash}
        cursor, complete = None, False
        for _ in range(MAX_PAGES):
            page = self.get(TRADES_URL, params | ({"cursor": cursor} if cursor else {}))
            if not isinstance(page, dict):
                break
            rows = page.get("data") or []
            kept += [r for r in rows if oldest_wanted < r["timestamp"] <= tip_ts]
            info = page.get("pagination") or {}
            cursor = info.get("next_cursor")
            if not rows or not info.get("has_more") or not cursor or rows[-1]["timestamp"] <= oldest_wanted:
                complete = True
                break
        return kept, complete


def starts_near(event: dict, tip: datetime) -> bool:
    starts = [m["gameStartTime"] for m in event.get("markets") or [] if m.get("gameStartTime")]
    return any(abs((parse_utc(text) - tip).total_seconds()) <= 12 * 3600 for text in starts)


def cash_floor(volume: float, kind: str) -> float:
    """Skip tiny fills on busy markets so a few pages reach back past the decision time."""
    if kind == "moneyline":
        return 100.0 if volume < 1.5e6 else 500.0 if volume < 1.0e7 else 2000.0
    return 1.0 if volume < 1.0e5 else 10.0 if volume < 1.0e6 else 50.0


def collect(feed: Feed, game: dict) -> dict:
    tip = parse_utc(game["tip"])
    tip_ts = int(tip.timestamp())
    out: dict = {**game, "slug": None, "markets": [], "status": "no_event"}
    slug, event = feed.event(game)
    if event is None:
        return out
    out["slug"], out["status"] = slug, "ok"
    out["other_types"] = dict(Counter(str(m.get("sportsMarketType")) for m in event.get("markets") or []))
    markets = []
    for market in event.get("markets") or []:
        kind = market.get("sportsMarketType")
        if kind not in KINDS:
            continue
        try:
            outcomes = json.loads(market.get("outcomes") or "[]")
        except json.JSONDecodeError:
            continue
        if len(outcomes) != 2 or not market.get("conditionId"):
            continue
        markets.append(
            {
                "kind": kind,
                "line": market.get("line"),
                "question": market.get("question"),
                "outcomes": outcomes,
                "condition": market["conditionId"],
                "game_start": market.get("gameStartTime"),
                "created": market.get("createdAt"),
                "volume": float(market.get("volume") or 0.0),
                "fills": [],
            }
        )
    by_condition = {m["condition"]: m for m in markets}
    groups = [[m] for m in markets if m["kind"] == "moneyline"]
    others = [m for m in markets if m["kind"] != "moneyline"]
    groups += [others[i : i + 12] for i in range(0, len(others), 12)]
    out["complete"] = True
    for group in groups:
        kind = group[0]["kind"]
        back = LOOKBACK_S["moneyline" if kind == "moneyline" else "other"]
        floor = cash_floor(sum(m["volume"] for m in group), kind)
        rows, complete = feed.fills([m["condition"] for m in group], tip_ts - back, tip_ts, floor)
        out["complete"] = out["complete"] and complete
        for market in group:
            market["min_cash"] = floor
        for row in rows:
            market = by_condition.get(row["condition_id"])
            if market is not None:
                # price is quoted for the traded outcome; both outcomes are kept as traded
                market["fills"].append(
                    [row["timestamp"], row["outcome_index"], row["price"], round(row["size"], 2), row["side"]]
                )
    out["markets"] = markets
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--retry-missing", action="store_true", help="ask again for games on file with no event"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    done = set()
    if args.out.is_file():
        with args.out.open(encoding="utf-8") as handle:
            rows = [json.loads(text) for text in handle]
        done = {r["event_id"] for r in rows if r["status"] == "ok" or not args.retry_missing}
    games = [g for g in load_games() if g["event_id"] not in done]
    if args.limit:
        step = max(1, len(games) // args.limit)
        games = games[::step][: args.limit]
    _logger.info("%d games to fetch, %d already on file", len(games), len(done))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock, local, tally = threading.Lock(), threading.local(), Counter()

    def work(game: dict) -> None:
        if not hasattr(local, "feed"):
            local.feed = Feed()
        try:
            record = collect(local.feed, game)
        except Exception:
            _logger.warning("failed on %s", game["event_id"], exc_info=True)
            return
        with lock:
            handle.write(json.dumps(record) + "\n")
            tally[record["status"]] += 1
            if sum(tally.values()) % 100 == 0:
                handle.flush()
                _logger.info("%s", dict(tally))

    with args.out.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, games))
    _logger.info("finished %s", dict(tally))


if __name__ == "__main__":
    main()
