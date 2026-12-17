"""Forward logger for the two frozen December challengers. See README.md, "Forward logging".

``tick`` builds the base packets for games close to their T-60 cutoff and hands them to the frozen
``study.py predict-date``, which writes the one permanent record per game and model. It is safe to
run every five minutes and does nothing when no game is near its cutoff.

Nothing here prints a forecast, a correction or a final: the test is sealed until its 500-game read,
so stdout carries counts and status codes only.

    python scripts/nba_research/dec26_accuracy/forward.py tick
    python scripts/nba_research/dec26_accuracy/forward.py counts
    python scripts/nba_research/dec26_accuracy/forward.py backfill --through 2026-12-16
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import produce_packets as pp  # sibling module: the script's own directory is on sys.path

HERE = Path(__file__).resolve().parent
SPECS = {
    "winner": "c80bf491482d7c6e6f10f06347eb1f8b3bd1d3502837a78862680f0877a4cd2a",
    "total": "1a5716bf1872c1dfc1feb35fd647e7ce3f3d27b74b63e6948ec6926b071d8f66",
}
# The first game in the sealed cohort tips, and reaches its cutoff, after this.
COHORT_START = datetime(2026, 12, 31, 17, tzinfo=UTC)
TARGET_GAMES = 500
FIRST_HISTORY_DAY = date(2026, 12, 3)  # the day after the last replay packet study.py was fitted with
LAST_HISTORY_DAY = date(2026, 12, 16)  # live logging starts here; a later gap stays a gap
# Leaves a slow or hung build time to still send its games, as NO_CALL, before the cutoff.
BUILD_SECONDS = 75
# A tick with another one to come can let a cold state build finish: killing it early would only make
# the next tick start the same build over.
EARLY_BUILD_SECONDS = 150
# The pre-tip worker's own forward step (90 s, feeds the sealed injury-side log) starts as we do.
WARM_DELAY_SECONDS = 95
LOCK_WAIT_SECONDS = 45
ISSUE_WINDOW = timedelta(minutes=10)
# With less than this left no later five-minute tick is sure to finish in time, so issue what exists.
LAST_CHANCE = timedelta(minutes=5, seconds=30)
WARM_AHEAD = timedelta(hours=3)
DEADLINE_SECONDS = 240
FINALS_RETRY = timedelta(minutes=30)
FINALS_LOOKBACK_DAYS = 35


def runtime_root() -> Path:
    from model_prediction.runtime_paths import RuntimePaths

    return Path(RuntimePaths.resolve(repo_root=pp.ROOT, require_external_runtime=True).runtime_root)


def work_dir(root: Path) -> Path:
    return root / "research" / "nba_dec26_accuracy_forward"


def records_dir(root: Path) -> Path:
    return root / "research" / "nba_dec26_accuracy"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path, default: Any) -> Any:
    return json.loads(path.read_bytes()) if path.exists() else default


@contextmanager
def single_instance(path: Path, wait: float = 0) -> Iterator[bool]:
    """OS lock, tried for ``wait`` seconds and released by the OS if the process is killed."""
    import msvcrt

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        give_up = time.monotonic() + wait
        while True:
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= give_up:
                    yield False
                    return
                time.sleep(min(2, wait))
        try:
            yield True
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def pinned(path: Path, digest: str) -> bool:
    """True when the file is the pinned one, whichever line endings git checked it out with."""
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return digest in {hashlib.sha256(b).hexdigest() for b in (raw, lf, lf.replace(b"\n", b"\r\n"))}


def spec_of(model: str) -> dict:
    path = HERE / f"{model}.spec.json"
    if pp.sha(path) != SPECS[model]:
        raise ValueError(f"{model} spec is not the frozen one")
    return json.loads(path.read_bytes())


# --------------------------------------------------------------------------- schedule
def scheduled_games(payload: Mapping[str, Any]) -> list[dict]:
    """Regular and postseason franchise games in an ESPN scoreboard, finished or not. No scores."""
    from model_prediction.learned_forward import _teams
    from model_prediction.models.nba_ml_v13 import NBA_FRANCHISES
    from model_prediction.models.nba_total_v14 import TEAM_ALIASES

    games = []
    for event in payload.get("events", []):
        season_type = str((event.get("season") or {}).get("slug") or "regular-season")
        if season_type in {"preseason", "all-star", "exhibition"}:
            continue
        status = (event.get("status") or {}).get("type") or {}
        if str(status.get("name")) in {"STATUS_POSTPONED", "STATUS_CANCELED"}:
            continue
        away, home = _teams(event)
        if not {TEAM_ALIASES.get(t, t) for t in (home, away)} <= NBA_FRANCHISES:
            continue
        games.append({"id": str(event["id"]), "tip": pp.utc(str(event["date"])).isoformat(),
                      "home": home, "away": away, "season_type": season_type, "event": event})
    return games


def cutoff_of(game: Mapping[str, Any]) -> datetime:
    return pp.utc(game["tip"]) - timedelta(hours=1)


def recorded(root: Path, model: str, event_id: str) -> bool:
    event = hashlib.sha256(event_id.encode()).hexdigest()[:16]
    return any(records_dir(root).glob(f"*-{model}-{event}.json"))


# --------------------------------------------------------------------------- base forecasts
@contextmanager
def isolated_states(work: Path) -> Iterator[None]:
    """Point both production engines' state and parse caches at our own directory.

    The production loaders keep one day's pickle and delete the others, so sharing their cache would
    make this job and the daily run evict each other.
    """
    from model_prediction.models import nba_ml_v13 as m13
    from model_prediction.models import nba_total_v14 as m14

    originals = {m: m._load_or_build_day_state for m in (m13, m14)}
    boxes = work / "box"
    boxes.mkdir(parents=True, exist_ok=True)

    def wrap(load: Callable[..., Any]) -> Callable[..., Any]:
        def inner(cfg: Any, day: str, art: Any) -> Any:
            seed, own = cfg.out_root / "box_cache.jsonl", boxes / "box_cache.jsonl"
            if not own.exists() and seed.exists():
                shutil.copyfile(seed, own)
            return load(dataclasses.replace(cfg, runtime_root=work, out_root=boxes), day, art)

        return inner

    for module, load in originals.items():
        module._load_or_build_day_state = wrap(load)
    try:
        yield
    finally:
        for module, load in originals.items():
            module._load_or_build_day_state = load


class _Scoreboard:
    def __init__(self, games: Iterable[Mapping[str, Any]]) -> None:
        self.events = [g["event"] for g in games]

    def scoreboard(self, _league: str, _date: str) -> dict:
        return {"events": self.events}


def winner_packets(day: str, games: list[dict], at: datetime, digest: str) -> dict[str, dict]:
    """What production's nba-ml-v13 serves for these games at ``at``. Fallback scores are refused."""
    from model_prediction.models.nba_ml_v13 import build_nba_ml_v13_slate

    if not pinned(pp.V13_ARTIFACT, digest):
        raise ValueError("nba-ml-v13.json is not the artifact the winner spec was fitted on")
    candidates, _, _ = build_nba_ml_v13_slate(game_date=day, client=_Scoreboard(games), observed_at=at)
    out = {}
    for c in candidates:
        if {"team_id_fallback", "player_ratings_fallback"} & set(c.unavailable_features):
            continue
        out[str(c.event_id)] = {
            "version": "nba-ml-v13", "artifact_sha256": digest,
            "point": float(c.feature_basis["m_v10"]), "probability": float(c.home_probability),
            "flags": sorted(c.unavailable_features),
        }
    return out


def v14_model(work: Path, digest: str) -> tuple[Any, dict]:
    """The frozen v14 HGBR leg, fitted once from the pinned cache and reused from disk after that."""
    import numpy as np
    import sklearn
    from sklearn.ensemble import HistGradientBoostingRegressor

    if pp.sha(pp.V14_MANIFEST) != digest:
        raise ValueError("base_v14_hgbr.json is not the manifest the total spec was fitted on")
    manifest = json.loads(pp.V14_MANIFEST.read_bytes())
    identity = {"manifest_sha256": digest, "sklearn": sklearn.__version__, "numpy": np.__version__}
    path, meta_path = work / "v14_hgbr.pkl", work / "v14_hgbr.meta.json"
    meta = read_json(meta_path, {})
    if path.exists() and meta == identity | {"model_sha256": pp.sha(path)}:
        with path.open("rb") as handle:
            return pickle.load(handle), manifest
    if (identity["sklearn"], identity["numpy"]) != (manifest["versions"]["scikit-learn"], manifest["versions"]["numpy"]):
        raise ValueError("sklearn or numpy differs from the version the v14 leg was frozen with")
    if pp.sha(pp.V14_CACHE) != manifest["cache_sha256"]:
        raise ValueError("v14 dataset cache does not match base_v14_hgbr.json")
    cache = json.loads(pp.V14_CACHE.read_bytes())
    columns = [cache["feat_names"].index(key) for key in manifest["feature_keys"]]
    rows = cache["tr_rows"]
    x = np.array([r["feat"] for r in rows], float)[:, columns]
    blend = sum(w * np.array([r[k] for r in rows], float) for k, w in manifest["base_weights"].items())
    model = HistGradientBoostingRegressor(**manifest["hgbr"]).fit(
        x, np.array([r["actual"] for r in rows], float) - blend
    )
    work.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".tmp").open("wb") as handle:
        pickle.dump(model, handle)
    os.replace(path.with_suffix(".tmp"), path)
    write_json(meta_path, identity | {"model_sha256": pp.sha(path)})
    return model, manifest


def v14_point(model: Any, manifest: Mapping[str, Any], ctx: Mapping[str, Any]) -> float | None:
    import numpy as np

    if ctx.get("fallback", True):
        return None
    legs = {"iso90_avail": ctx["p90"], "iso180_avail": ctx["p180"], "v10_avail": ctx["pv10"],
            "v9_1_hl_blend": ctx["hl_blend"]}
    blend = sum(weight * legs[key] for key, weight in manifest["base_weights"].items())
    x = np.array([[ctx["ortho"][key] for key in manifest["feature_keys"]]], float)
    point = float(blend + model.predict(x)[0])
    return point if np.isfinite(point) else None


def v14_contexts(day: str, games: list[dict]) -> dict[str, dict]:
    from model_prediction.features.base import FeatureStore
    from model_prediction.models.nba_total_v14 import TotalV14ProductionEngine

    art = json.loads((pp.ROOT / "config/models/research/nba-total-v14-engine.json").read_bytes())
    history = FeatureStore(pp.ROOT / "data").games_before("nba", day)
    upcoming = [SimpleNamespace(event_id=g["id"], event_start_utc=g["event"]["date"], home_team=g["home"],
                                away_team=g["away"], total_line=None) for g in games]
    predictions = TotalV14ProductionEngine(art).predict_games(
        history, upcoming, season_types={g["id"]: g["season_type"] for g in games}
    )
    out = {}
    for p in predictions:
        ctx = (p.inference_inputs or {}).get("v14_ctx")
        if ctx:
            out[str(p.event_id)] = ctx
    return out


def total_packets(work: Path, day: str, games: list[dict], digest: str) -> dict[str, dict]:
    model, manifest = v14_model(work, digest)
    out = {}
    for event_id, ctx in v14_contexts(day, games).items():
        point = v14_point(model, manifest, ctx)
        if point is not None:
            out[event_id] = {"version": "v14_hgbr", "artifact_sha256": digest, "point": point}
    return out


# Polymarket's full team names occasionally differ from ESPN's, which the frozen side_of matches on.
TEAM_NAME_ALIASES = {"Los Angeles Clippers": "LA Clippers"}


def team_name_alias(name: object) -> str | None:
    return TEAM_NAME_ALIASES.get(name) if isinstance(name, str) else None


def spread_quotes(root: Path, games: list[dict], now: datetime) -> dict[str, dict]:
    records = []
    days = {pp.et_day(g) for g in games}
    for day in sorted({d + timedelta(days=k) for d in days for k in (-2, -1, 0, 1)}):
        path = root / "odds" / "nba" / day.isoformat() / "polymarket_snapshots.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for text in handle:
                if '"spread"' not in text:
                    continue
                try:
                    rec = json.loads(text)
                    known = pp.utc(rec["observed_at_utc"]) <= now and rec.get("event_start_utc")
                except (ValueError, KeyError, TypeError):
                    continue  # a half-written last line while the capture is appending
                if known and rec.get("market_type") == "spread":
                    alias = team_name_alias(rec.get("team"))
                    if alias is not None:
                        rec["team"] = alias
                    records.append(rec)
    def parses(rec: dict) -> bool:
        try:
            for game in games:
                pp.main_spread([rec], game)
        except (ValueError, KeyError, TypeError):
            return False
        return True

    records = [rec for rec in records if parses(rec)]  # one malformed capture must not blank the slate
    quotes = {g["id"]: pp.main_spread(records, g) for g in games}
    return {key: quote for key, quote in quotes.items() if quote is not None}


# --------------------------------------------------------------------------- totals history
def final_total(event: Mapping[str, Any]) -> int | None:
    status = (event.get("status") or {}).get("type") or {}
    if not status.get("completed") or str(status.get("name")) in {"STATUS_POSTPONED", "STATUS_CANCELED"}:
        return None
    competitors = event["competitions"][0]["competitors"]
    return sum(int(c["score"]) for c in competitors)


def update_finals(work: Path, client: Any, now: datetime, clock: Callable[[], datetime]) -> None:
    """Attach finals to logged total packets from earlier ET dates. Values are never printed."""
    finals = read_json(work / "finals.json", {})
    attempts = read_json(work / "finals_attempts.json", {})
    today = now.astimezone(pp.ET).date()
    wanted = set()
    for path in (work / "packets").glob("*.json"):
        row = read_json(path, {})
        played = pp.et_day(row)
        if row["id"] not in finals and today - timedelta(days=FINALS_LOOKBACK_DAYS) <= played < today:
            wanted.add(played.isoformat())
    for day in sorted(wanted):
        last = attempts.get(day)
        if last and now - pp.utc(last) < FINALS_RETRY:
            continue
        payload = client.scoreboard("NBA", day)
        observed = clock().isoformat()
        for event in payload.get("events", []):
            event_id = str(event.get("id"))
            total = final_total(event)
            if total is not None and event_id not in finals:
                finals[event_id] = {"total": total, "observed": observed}
        attempts[day] = now.isoformat()
    if wanted:
        write_json(work / "finals.json", finals)
        write_json(work / "finals_attempts.json", attempts)


def history_rows(work: Path) -> list[dict]:
    finals = read_json(work / "finals.json", {})
    rows = []
    for path in sorted((work / "packets").glob("*.json")):
        row = read_json(path, {})
        final = finals.get(row["id"])
        if final is None:
            continue
        if row["total"].get("replay"):
            final = {"total": final["total"], "observed": pp.final_known(pp.utc(row["tip"]))}
        rows.append(row | {"final": final})
    return rows


def keep_packet(work: Path, game: Mapping[str, Any], packet: Mapping[str, Any]) -> None:
    path = work / "packets" / f"{game['id']}.json"
    if not path.exists():
        write_json(path, {"id": game["id"], "tip": game["tip"], "home": game["home"],
                          "away": game["away"], "total": dict(packet)})


# --------------------------------------------------------------------------- tick
def due_games(root: Path, games: list[dict], model: str, now: datetime) -> list[dict]:
    """Games inside their issue window, or past their cutoff with no record yet."""
    return [g for g in games if now >= cutoff_of(g) - ISSUE_WINDOW and not recorded(root, model, g["id"])]


def predict_date(root: Path, work: Path, model: str, day: str, rows: list[dict]) -> str:
    slate = work / f"slate-{model}.json"
    write_json(slate, rows)
    command = [sys.executable, str(HERE / "study.py"), "predict-date", "--date", day,
               "--slate", str(slate), "--spec", str(HERE / f"{model}.spec.json"),
               "--spec-sha256", SPECS[model], "--runtime-root", str(root)]
    if model == "total":
        write_json(work / "history.json", history_rows(work))
        command += ["--history", str(work / "history.json")]
    done = subprocess.run(command, capture_output=True, text=True, timeout=90, check=False)
    if done.returncode == 0:
        return "ok"
    with (work / "errors.log").open("a", encoding="utf-8") as handle:
        handle.write(f"{datetime.now(UTC).isoformat()} {model} exit {done.returncode}\n{done.stderr[-2000:]}\n")
    return f"failed_exit_{done.returncode}"


def bounded(build: Callable[[], Any], seconds: float) -> Any:
    """Run ``build`` in a daemon thread and give up on it after ``seconds``."""
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = build()
        except Exception as error:  # noqa: BLE001 - re-raised on the calling thread
            box["error"] = error

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        raise TimeoutError(f"base forecast build exceeded {seconds:.0f} s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def build_seconds(open_games: list[dict], started: datetime) -> float:
    earliest = min(cutoff_of(g) for g in open_games)
    if earliest - started <= LAST_CHANCE:
        # A build that outlasts the cutoff would forfeit a row kept from an earlier tick.
        return min(BUILD_SECONDS, max(0.0, (earliest - datetime.now(UTC)).total_seconds() - 30))
    spent = (datetime.now(UTC) - started).total_seconds()
    return max(5.0, min(EARLY_BUILD_SECONDS, DEADLINE_SECONDS - 30 - spent))


def run_model(root: Path, work: Path, model: str, day: str, games: list[dict], status: dict,
              started: datetime | None = None) -> None:
    now = datetime.now(UTC)
    # Whether this is a game's last tick is decided by when the tick began, so a slow build on an
    # earlier tick defers instead of writing a permanent NO_CALL.
    started = started or now
    due = due_games(root, games, model, now)
    if not due:
        return
    open_games = [g for g in due if now <= cutoff_of(g)]
    packets: dict[str, dict] = {}
    quotes: dict[str, dict] = {}
    if open_games:
        digest = spec_of(model)["base_sha256"]
        try:
            if model == "winner":
                packets = bounded(lambda: winner_packets(day, open_games, now, digest),
                                  build_seconds(open_games, started))
                quotes = spread_quotes(root, open_games, datetime.now(UTC))
            else:
                packets = bounded(lambda: total_packets(work, day, open_games, digest),
                                  build_seconds(open_games, started))
        except Exception as error:  # noqa: BLE001 - a broken build must still leave NO_CALL records at last chance
            status[f"{model}_build_error"] = f"{type(error).__name__}: {error}"[:300]
    stamped = datetime.now(UTC)
    rows = []
    for g in due:
        row: dict[str, Any] = {k: g[k] for k in ("id", "tip", "home", "away")}
        packet = packets.get(g["id"])
        if packet is not None:
            row[model] = packet | {"published": stamped.isoformat(), "observed": stamped.isoformat()}
        if g["id"] in quotes:
            row["spread"] = [quotes[g["id"]]]
        ready = packet is not None and (model == "total" or g["id"] in quotes)
        remaining = cutoff_of(g) - datetime.now(UTC)
        pending = work / "pending" / f"{g['id']}.json"
        # The winner waits for its last tick even when ready: spread_rule takes the newest book before
        # the cutoff, and the first record is permanent. The ready row is kept in case that tick fails.
        if (not ready or model == "winner") and cutoff_of(g) - started > LAST_CHANCE:
            if ready and model == "winner":
                write_json(pending, {k: row[k] for k in ("winner", "spread")})
            continue  # try again next tick; the first record is permanent
        if model == "winner" and not ready and remaining > timedelta(0):
            row |= read_json(pending, {})
        if model == "total" and packet is not None and remaining > timedelta(0):
            keep_packet(work, g, row[model])
        rows.append(row)
    if rows:
        status[model] = {"sent": len(rows), "study": predict_date(root, work, model, day, rows)}


def warm(work: Path, day: str, games: list[dict], status: dict) -> None:
    """Build or refresh both day states well before the first cutoff, so an issuing tick is fast."""
    from model_prediction.models import nba_ml_v13 as m13
    from model_prediction.models import nba_total_v14 as m14
    from model_prediction.nba_v10_forward import ForwardConfig

    cfg = ForwardConfig.default(runtime_root(), pp.ROOT, runtime_root() / "research")
    _, v13_engine = m13.load_v13_artifacts(pp.ROOT)
    v14_engine = json.loads((pp.ROOT / "config/models/research/nba-total-v14-engine.json").read_bytes())
    m13._load_or_build_day_state(cfg, day, v13_engine)
    m14._load_or_build_day_state(cfg, day, v14_engine)
    v14_model(work, spec_of("total")["base_sha256"])
    status["warm"] = day


def todays_games(work: Path, client: Any, day: str) -> list[dict]:
    """The day's schedule, from the last good fetch if ESPN fails: a kept row still has to go out."""
    path = work / "schedule.json"
    try:
        games = [g for g in scheduled_games(client.scoreboard("NBA", day)) if pp.et_day(g).isoformat() == day]
    except Exception:
        saved = read_json(path, {})
        if saved.get("day") != day:
            raise
        return saved["games"]
    write_json(path, {"day": day, "games": games})
    return games


def tick() -> int:
    from model_prediction.data_sources.espn import ESPNClient

    root = runtime_root()
    work = work_dir(root)
    with single_instance(work / "tick.lock", wait=LOCK_WAIT_SECONDS) as acquired:
        if not acquired:
            print(json.dumps({"skipped": "locked"}))
            return 0
        watchdog = threading.Timer(DEADLINE_SECONDS, os._exit, args=(75,))
        watchdog.daemon = True
        watchdog.start()
        status: dict[str, Any] = {}
        client = ESPNClient()
        now = datetime.now(UTC)
        day = now.astimezone(pp.ET).date().isoformat()
        games = todays_games(work, client, day)
        status["games"] = len(games)
        with isolated_states(work):
            if any(due_games(root, games, model, now) for model in SPECS):
                for model in SPECS:
                    try:
                        run_model(root, work, model, day, games, status, now)
                    except Exception as error:  # noqa: BLE001 - one challenger failing must not stop the other
                        status[f"{model}_error"] = f"{type(error).__name__}: {error}"[:300]
            elif any(timedelta(0) < cutoff_of(g) - now <= WARM_AHEAD for g in games):
                time.sleep(WARM_DELAY_SECONDS)
                warm(work, day, games, status)
        try:
            update_finals(work, client, now, lambda: datetime.now(UTC))
        except Exception as error:  # noqa: BLE001 - history upkeep is retried next tick
            status["finals_error"] = type(error).__name__
        watchdog.cancel()
        line = json.dumps({"at": now.isoformat()} | status, sort_keys=True)
        if set(status) - {"games"}:
            with (work / "tick.log").open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        print(line)
    return 0


# --------------------------------------------------------------------------- counts and backfill
def counts(root: Path) -> dict[str, Any]:
    """How many records exist, by status and reason. Reads no forecast field and no outcome."""
    out: dict[str, Any] = {}
    for model in SPECS:
        before: Counter[str] = Counter()
        cohort: Counter[str] = Counter()
        for path in records_dir(root).glob(f"*-{model}-*.json"):
            row = json.loads(path.read_bytes())["row"]
            label = row.get("reason") or row["status"]
            bucket = cohort if pp.utc(row["cutoff"]) >= COHORT_START else before
            bucket[label] += 1
        out[model] = {"cohort_games": sum(cohort.values()), "of": TARGET_GAMES, "cohort": dict(cohort),
                      "before_cohort": dict(before)}
    return out


def backfill(through: date) -> int:
    """Replay v14 base packets for games before live logging began, for the totals lookback only.

    These are recomputed after the fact (injury reports as of each game's cutoff) and marked
    ``replay``. They never produce a study.py record and are never scored.
    """
    from model_prediction.data_sources.espn import ESPNClient
    from model_prediction.models import nba_total_v14 as m14

    if through > LAST_HISTORY_DAY:
        raise ValueError(f"replay packets stop at {LAST_HISTORY_DAY}; later lookback packets come from live logging")
    root = runtime_root()
    work = work_dir(root)
    client = ESPNClient()
    digest = spec_of("total")["base_sha256"]
    model, manifest = v14_model(work, digest)
    written = no_packet = present = 0
    real_now = m14.utc_now
    day = FIRST_HISTORY_DAY
    with single_instance(work / "tick.lock") as acquired:
        if not acquired:
            print(json.dumps({"skipped": "locked"}))
            return 75
        with isolated_states(work):
            while day <= through:
                games = [g for g in scheduled_games(client.scoreboard("NBA", day.isoformat()))
                         if pp.et_day(g) == day]
                for g in games:
                    if (work / "packets" / f"{g['id']}.json").exists():
                        present += 1
                        continue
                    at = cutoff_of(g)
                    if at >= datetime.now(UTC):
                        continue
                    m14.utc_now = lambda at=at: at
                    try:
                        ctx = v14_contexts(day.isoformat(), [g]).get(g["id"], {})
                    finally:
                        m14.utc_now = real_now
                    point = v14_point(model, manifest, ctx)
                    if point is None:
                        no_packet += 1
                        continue
                    keep_packet(work, g, {"version": "v14_hgbr", "artifact_sha256": digest, "point": point,
                                          "published": at.isoformat(), "observed": at.isoformat(),
                                          "replay": True})
                    written += 1
                day += timedelta(days=1)
        now = datetime.now(UTC)
        update_finals(work, client, now, lambda: datetime.now(UTC))
    print(json.dumps({"written": written, "already_present": present, "no_packet": no_packet}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime-root", type=Path, help="for a scheduled run with no environment set")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("tick")
    sub.add_parser("counts")
    fill = sub.add_parser("backfill")
    fill.add_argument("--through", type=date.fromisoformat, required=True)
    args = parser.parse_args(argv)
    if args.runtime_root is not None:
        os.environ["MODEL_PREDICTION_RUNTIME_ROOT"] = str(args.runtime_root)
    if args.command == "tick":
        return tick()
    if args.command == "backfill":
        return backfill(args.through)
    print(json.dumps(counts(runtime_root()), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
