"""Build one day's pregame feature rows for the ``nba-total-v15-deep`` Flat paper challenger.

The research pipeline (``scripts/nba_research/pure_v14``) builds its rows from completed games and
from a cache that only exists after the fact. This runs the same code with today's games as
score-less stubs and everything dated today or later removed, and writes one JSON file per ET day.
The replay takes minutes, so it runs as its own worker and the hourly forecast only reads the file.
A scheduled run (no ``--date``, ``--as-of`` or ``--out-dir``) then logs the Flat paper row of any
pre-tip game that has none, so a rebuild after the last daily run before tip is not lost.

    python -m model_prediction.nba_total_v15_deep_day [--date YYYY-MM-DD] [--as-of ISO] [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
import shutil
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import nba_v10_forward as fwd
from .data_sources import nba_injury_live
from .data_sources.nba_injury_report import TEAM_TRICODES
from .domain import EASTERN, parse_utc, utc_now
from .features.base import GameRecord
from .runtime_paths import RuntimePaths

_logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
DECISION_LEAD = timedelta(minutes=60)  # training reads injury reports at tip - 60
SCHEDULE_CHECK_DAYS = 3  # completed games on these prior days must already be in the history

NO_CALL_TEAM_UNMAPPED = "NO_CALL_TEAM_UNMAPPED"
NO_CALL_BOX_FEED_STALE = "NO_CALL_BOX_FEED_STALE"
NO_CALL_SCHEDULE_STALE = "NO_CALL_SCHEDULE_STALE"
NO_CALL_FEATURES_MISSING = "NO_CALL_FEATURES_MISSING"
NO_CALL_LINEUP_MISSING = "NO_CALL_LINEUP_MISSING"
NO_CALL_INJURY_SOURCES_DISAGREE = "NO_CALL_INJURY_SOURCES_DISAGREE"

CODE_ROOT = Path(__file__).resolve().parents[2]


def work_dir(runtime_root: Path) -> Path:
    return Path(runtime_root) / "research" / "nba_total_v15_deep"


def day_file_path(out_dir: Path, day: str) -> Path:
    return Path(out_dir) / "day" / f"{day}.json"


def _nba_events(payload: Mapping[str, Any]) -> Iterable[tuple[Mapping[str, Any], dict[str, Any]]]:
    """(event, pregame fields) for every non-preseason event. Scores are never read."""
    for event in payload.get("events") or []:
        season = event.get("season") or {}
        if season.get("slug") in (None, "preseason"):
            continue
        sides = {c["homeAway"]: c["team"] for c in event["competitions"][0]["competitors"]}
        home, away = sides["home"], sides["away"]
        if int(home["id"]) > 30 or int(away["id"]) > 30:
            continue  # All-Star and exhibition sides
        start = str(event["date"])
        yield (
            event,
            {
                "event_id": str(event["id"]),
                "date": parse_utc(start).astimezone(EASTERN).date().isoformat(),
                "start_utc": start,
                "season_year": int(season["year"]),
                "season_type": str(season["slug"]),
                "home_id": str(home["id"]),
                "away_id": str(away["id"]),
                "home_name": str(home["displayName"]),
                "away_name": str(away["displayName"]),
                "home_score": 0,
                "away_score": 0,
            },
        )


def pregame_games(payload: Mapping[str, Any], day: str) -> list[dict[str, Any]]:
    games = [
        row
        for event, row in _nba_events(payload)
        if row["date"] == day
        and str(((event["competitions"][0].get("status") or {}).get("type") or {}).get("name"))
        not in ("STATUS_POSTPONED", "STATUS_CANCELED")
    ]
    return sorted(games, key=lambda r: (r["start_utc"], r["event_id"]))


def completed_event_ids(payload: Mapping[str, Any]) -> set[str]:
    return {
        row["event_id"]
        for event, row in _nba_events(payload)
        if ((event["competitions"][0].get("status") or {}).get("type") or {}).get("completed") is True
    }


def decision_at(start_utc: str, at: datetime) -> datetime:
    return min(at, parse_utc(start_utc) - DECISION_LEAD)


def injury_states(
    injury_root: Path, day: str, games: Sequence[Mapping[str, Any]], at: datetime
) -> dict[str, dict[str, Any]]:
    """Per event: what the live injury store says about both teams at ``min(at, tip - 60)``.

    The builder and the forecast hook both call this; a different ``fingerprint`` means the listed
    players changed after the features were built. Fetch times are left out of the fingerprint so a
    republished, unchanged report does not invalidate the day.
    """
    dates = sorted({day, (date.fromisoformat(day) - timedelta(days=1)).isoformat()})
    index = fwd.live_injury_index(
        nba_injury_live.load_reports(injury_root, dates), nba_injury_live.load_rows(injury_root, dates), at
    )
    out: dict[str, dict[str, Any]] = {}
    for g in games:
        home, away = TEAM_TRICODES.get(g["home_name"]), TEAM_TRICODES.get(g["away_name"])
        when = decision_at(str(g["start_utc"]), at)
        sides: dict[str, Any] = {}
        content: dict[str, Any] = {}
        fresh: list[bool] = []
        for side, team in (("home", home), ("away", away)):
            if home is None or away is None or team is None:
                players, reason, observed = None, NO_CALL_TEAM_UNMAPPED, None
            else:
                rep = index.team_report(day, away, home, team, when)
                players = None if rep.players is None else sorted([list(p) for p in rep.players])
                reason, observed = rep.reason, rep.observed_at_utc
                tip_minus_lead = parse_utc(str(g["start_utc"])) - DECISION_LEAD
                fresh.append(index.team_report(day, away, home, team, tip_minus_lead).players is not None)
            sides[side] = {"players": players, "reason": reason, "observed_at_utc": observed}
            content[side] = {"players": players, "reason": reason}
        blob = json.dumps(content, sort_keys=True, separators=(",", ":"))
        out[str(g["event_id"])] = {
            **sides,
            # The features apply the report-age limit at tip - 60, so a fresh republish of the same
            # players can turn a no-call into a call. It triggers a rebuild but is not a content change.
            "fresh_at_tip": fresh,
            "fingerprint": hashlib.sha256(blob.encode()).hexdigest(),
        }
    return out


def sources_disagree(
    index: Any, day: str, stub: Mapping[str, Any], guard: Mapping[str, Any], as_of: datetime
) -> bool:
    """True when the features' injury index and the live guard list different players for a team.

    The research index the bundle was fit on carries a team's previous entry forward when a newer
    report has no rows for it (a cleared roster); the live index reads that as nobody listed. Pricing
    such a game would use an injury that the newest report has already withdrawn.
    """
    when = decision_at(str(stub["start_utc"]), as_of)
    for side in ("home", "away"):
        listed = guard[side]["players"]
        if listed is None:
            continue
        rep = index.team_report(day, stub["away_name"], stub["home_name"], stub[f"{side}_name"], when)
        if rep.players is None or sorted([list(p) for p in rep.players]) != listed:
            return True
    return False


def stale_box_teams(schedule: Sequence[Mapping[str, Any]], boxes: Mapping[str, Any]) -> set[str]:
    """Team ids whose most recent completed game has no player box."""
    last: dict[str, Mapping[str, Any]] = {}
    for row in sorted(schedule, key=lambda r: (r["date"], r["start_utc"])):
        last[row["home_id"]] = last[row["away_id"]] = row
    return {team for team, row in last.items() if not boxes.get(row["event_id"])}


def _as_of_injury_index(index: Any, day: str, as_of: datetime) -> Any:
    """Drop everything about ``day`` that was observed after ``as_of``."""
    row = index._dates.get(day)
    if row is None:
        return index
    reports = [r for r in row["reports"] if parse_utc(r[0]) <= as_of]
    if not reports:
        del index._dates[day]
        return index
    teams = {t: [h for h in hist if parse_utc(h[0]) <= as_of] for t, hist in row["teams"].items()}
    index._dates[day] = {**row, "reports": reports, "teams": {t: h for t, h in teams.items() if h}}
    return index


def _compute_features(
    day: str,
    as_of: datetime,
    stubs: list[dict[str, Any]],
    schedule: list[dict[str, Any]],
    boxes: Mapping[str, Any],
    runtime_root: Path,
    tmp_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, float]], Any]:
    """(tot_pure by event id, deep features by event id, the injury index they read)."""
    for sub in ("scripts/nba_v10", "scripts/nba_research"):
        path = str(CODE_ROOT / sub)
        if path not in sys.path:
            sys.path.insert(0, path)
    import total_v13.models as v13  # type: ignore[import-not-found]
    from pure_v14 import build_pure_dataset as b  # type: ignore[import-not-found]
    from pure_v14.pit_deep_features import extract_pit_deep_features  # type: ignore[import-not-found]

    end = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
    base_store = v13.FeatureStore
    stub_records = [
        GameRecord(
            event_id=s["event_id"],
            event_start_utc=s["start_utc"],
            league="NBA",
            away_team=s["away_name"],
            home_team=s["home_name"],
            away_score=0,
            home_score=0,
            season_type=s["season_type"],
            season_year=s["season_year"],
        )
        for s in stubs
    ]

    class PregameStore(base_store):  # type: ignore[valid-type, misc]
        def load_games(self, *args: Any, **kwargs: Any) -> list[Any]:
            past = [
                g
                for g in super().load_games(*args, **kwargs)
                if g.start.astimezone(EASTERN).date().isoformat() < day
            ]
            return past + stub_records

    class PregameTracker(b.MatchupBoxTracker):  # type: ignore[name-defined, misc]
        def advance_game(self, g: Any) -> None:
            if g.date < day:
                super().advance_game(g)

    inj_post = _as_of_injury_index(
        b.build_post_val_injury_index(
            b.DATA / "injury_reports" / "rows",
            runtime_root / "injury_reports" / "nba",
            start_date=b.HOLDOUT_START,
            end_date_exclusive=(date.fromisoformat(day) + timedelta(days=2)).isoformat(),
        ),
        day,
        as_of,
    )
    sched_all = [*schedule, *stubs]
    games = list(b.load_box_games(b.BOX_PATH))
    games = [g for g in games if g.date < day] + [
        fwd._game_box(r, boxes.get(r["event_id"])) for r in sched_all
    ]
    games.sort(key=lambda g: (g.date, g.start_utc, g.event_id))

    # The research entry point takes its row list from the post-game spread cache; only the ids
    # and dates matter for the totals features, so it gets score-less rows instead.
    rows = [
        {"event_id": g.event_id, "date": g.date, "home_score": 0, "away_score": 0, "pure": {}}
        for g in games
        if g.date >= b.TRAIN_START
    ]
    out_path = tmp_dir / f"tot_pure_{day}.pkl"
    v13.FeatureStore = PregameStore
    b.MatchupBoxTracker = PregameTracker
    b.SPREAD_CACHE = SimpleNamespace(read_bytes=lambda: pickle.dumps({"rows": rows}))
    b.RUNTIME_ROOT = runtime_root
    b.END_DATE_EXCL = end
    b.OUT_PATH = out_path
    b._schedule_after_holdout = lambda *_a, **_k: sched_all
    b._capture_boxes = lambda *_a, **_k: dict(boxes)
    b.build_post_val_injury_index = lambda *_a, **_k: inj_post
    b._select_s27_pm_totals = lambda _rows: ({}, {})
    b.main()
    wanted = {s["event_id"] for s in stubs}
    built = pickle.loads(out_path.read_bytes())["rows"]
    out_path.unlink()
    tot_pure = {str(r["event_id"]): r["tot_pure"] for r in built if str(r["event_id"]) in wanted}

    artifact = json.loads(b.PLAYER_ARTIFACT.read_text(encoding="utf-8"))
    state = b.AdaptiveV13PlayerState(
        b.RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
        b.BoxPrior.from_dict(artifact["box_prior"]["365"]),
        b.MinutesModel.from_dict(artifact["minutes_model"]),
        fringe_rates=[float(x) for x in artifact["box_prior"]["365"]["fringe_rates"]],
        pace_decay=0.90,
        isolate_pace_by_season=False,
    )
    c9 = b.C9Params(
        rot_weight=1.0,
        starter_weight=0.7,
        deep_weight=0.7,
        max_upscale=1.65,
        max_player_min=39.0,
        replacement_scale=1.0,
    )
    deep = extract_pit_deep_features(
        games,
        state,
        b.InjuryReportIndex.from_jsonl(b.INJ_PATH),
        inj_post,
        c9,
        start_date=b.TRAIN_START,
        end_date_excl=end,
    )
    return tot_pure, {e: dict(deep[e]) for e in wanted if e in deep}, inj_post


def _boxes(repo_data: Path, out_dir: Path, runtime_root: Path, schedule: list[dict[str, Any]]) -> Any:
    # Own copy of the parse cache: the v10 forward worker stays the only writer of its file.
    cache = out_dir / "box_cache.jsonl"
    seed = runtime_root / "research" / "nba_v10_forward" / "box_cache.jsonl"
    if not cache.exists() and seed.exists():
        shutil.copy2(seed, cache)
    return fwd._capture_boxes(repo_data, out_dir, schedule)


def build_day(
    day: str,
    *,
    as_of: datetime,
    runtime_root: Path,
    out_dir: Path,
    scoreboard: Any,
    force: bool = False,
) -> dict[str, Any]:
    """Write ``day``'s feature file unless the existing one was built from the same inputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_data = CODE_ROOT / "data"
    stubs = pregame_games(scoreboard(day), day)
    path = day_file_path(out_dir, day)
    if not stubs:
        return {"day": day, "result": "no_games"}

    schedule = fwd._schedule_after_holdout(repo_data, day)
    boxes = _boxes(repo_data, out_dir, runtime_root, schedule)
    injuries = injury_states(runtime_root / "injury_reports" / "nba", day, stubs, as_of)
    inputs = {
        "games": stubs,
        "fingerprints": {e: [v["fingerprint"], v["fresh_at_tip"]] for e, v in injuries.items()},
        "history_games": len(schedule),
        "history_boxes": sorted(e for e, players in boxes.items() if players),
    }
    inputs_key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    if not force and path.exists():
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("inputs_key") == inputs_key:
                return {"day": day, "result": "unchanged", "path": str(path)}
        except ValueError:
            _logger.warning("unreadable day file %s, rebuilding", path, exc_info=True)

    have = {row["event_id"] for row in schedule}
    missing: set[str] = set()
    for back in range(1, SCHEDULE_CHECK_DAYS + 1):
        prior = (date.fromisoformat(day) - timedelta(days=back)).isoformat()
        missing |= completed_event_ids(scoreboard(prior)) - have
    stale = stale_box_teams(schedule, boxes)

    t0 = time.monotonic()
    tot_pure, deep, inj_index = _compute_features(day, as_of, stubs, schedule, boxes, runtime_root, out_dir)
    games: dict[str, Any] = {}
    for s in stubs:
        eid = s["event_id"]
        inj = injuries[eid]
        tp, dp = tot_pure.get(eid), deep.get(eid)
        reason = next((inj[k]["reason"] for k in ("home", "away") if inj[k]["players"] is None), None)
        if missing:
            reason = NO_CALL_SCHEDULE_STALE
        elif {s["home_id"], s["away_id"]} & stale:
            reason = NO_CALL_BOX_FEED_STALE
        elif reason is None and sources_disagree(inj_index, day, s, inj, as_of):
            reason = NO_CALL_INJURY_SOURCES_DISAGREE
        elif reason is None and (not tp or not dp):
            reason = NO_CALL_FEATURES_MISSING
        elif reason is None:
            lineup = sys.modules["pure_v14.lineup_features"].LINEUP_ARCHETYPE_KEYS
            if not any(tp["feats"].get(k) for k in lineup):
                reason = NO_CALL_LINEUP_MISSING
        games[eid] = {
            "home_team": s["home_name"],
            "away_team": s["away_name"],
            "start_utc": s["start_utc"],
            "season_type": s["season_type"],
            "no_call": reason,
            "injuries": inj,
            "base_4layer": tp["base_4layer"] if tp else None,
            "tot_feats": tp["feats"] if tp else None,
            "deep": dp,
        }
    fwd._write_json_atomic(
        path,
        {
            "schema_version": SCHEMA_VERSION,
            "day": day,
            "as_of_utc": as_of.isoformat(),
            "built_at_utc": utc_now().isoformat(),
            "inputs_key": inputs_key,
            "history_games": len(schedule),
            "schedule_missing": sorted(missing),
            "games": games,
        },
    )
    return {
        "day": day,
        "result": "built",
        "path": str(path),
        "seconds": round(time.monotonic() - t0, 1),
        "games": len(games),
        "no_call": {e: g["no_call"] for e, g in games.items() if g["no_call"]},
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", help="ET game date; default today")
    parser.add_argument("--as-of", help="UTC decision time; default now")
    parser.add_argument("--out-dir", type=Path, help="default <runtime>/research/nba_total_v15_deep")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from .data_sources.espn import ESPNClient

    paths = RuntimePaths.resolve(repo_root=CODE_ROOT, require_external_runtime=True)
    as_of = parse_utc(args.as_of) if args.as_of else utc_now()
    day = args.date or as_of.astimezone(EASTERN).date().isoformat()
    client = ESPNClient()
    result = build_day(
        day,
        as_of=as_of,
        runtime_root=paths.runtime_root,
        out_dir=args.out_dir or work_dir(paths.runtime_root),
        scoreboard=lambda d: client.scoreboard("NBA", d),
        force=args.force,
    )
    _logger.info("%s", json.dumps(result))
    # A replay must never write the ledger.
    if not (args.date or args.as_of or args.out_dir) and result["result"] != "no_games":
        try:
            from .cli.forecast_nba_total_v15_deep import log_after_day_build

            _logger.info("%s", json.dumps({"flat_log": log_after_day_build(day)}, default=str))
        except Exception:  # the day file is written; logging must not fail the worker
            _logger.warning("flat logging after the day build did not run", exc_info=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
