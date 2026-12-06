"""NCAAB feature lab, Task 1 (quick 261127-2zu): outcome-free point-in-time feature library and rule pin.

Research only. Writes only:
- ``data/research/ncaab_market/feature_lab_261127/`` (gitignored: library.parquet, caches, probes, price),
- ``outputs/ncaab/feature_lab_261127/library_manifest.json``,
- ``scripts/ncaab_research/feature_lab_261127/rule_feature_lab_261127.{json,sha256}``.
Never writes the runtime root, config/, src/ or any ledger; SQLite is not opened at all.

Outcome discipline:
- Library rows carry NO target-game outcome. Prior-game box scores (strictly earlier Eastern days) are
  point-in-time feature inputs, used in code only; nothing here relates a feature to any outcome.
- The sealed window (season >= 2027 or Eastern day >= 2026-07-01; protocol 261120 plus the operator rule of
  2026-11-27, "no tests on settled 2026-27 games") is dropped on its season/date fields before any other field
  of a record is read. The live serving box trees (data/features/ncaab/...) are never read.

Stages (repo root, OPENBLAS_NUM_THREADS=1):
    build_library.py price --runtime-root <root>   # Polymarket near-line asks, read-only, outcome-free
    build_library.py fetch-ext                     # CBBD rosters + AP polls (<= 14 calls, cached)
    build_library.py build [--seasons 2019 ...]    # library.parquet + manifest (resumable per season)
    build_library.py pin                           # rule JSON + sha256 (canonical JSON)
    build_library.py verify-pin                    # exit 0 iff the stamp, file and manifest agree
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (REPO / "src", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import lab_common as lc

DATA_MKT = REPO / "data" / "research" / "ncaab_market"
EXT = REPO / "data" / "research" / "ncaab_external"
LAB_DATA = DATA_MKT / "feature_lab_261127"
LIBRARY = LAB_DATA / "library.parquet"
PRICE_FILE = LAB_DATA / "price_assumption.json"
CBBD_CACHE = LAB_DATA / "probes" / "cbbd_cache"
OUT_DIR = REPO / "outputs" / "ncaab" / "feature_lab_261127"
MANIFEST = OUT_DIR / "library_manifest.json"
RULE_PATH = HERE / "rule_feature_lab_261127.json"
RULE_SHA_PATH = HERE / "rule_feature_lab_261127.sha256"

SCOREBOARDS = (DATA_MKT / "scoreboard.jsonl", DATA_MKT / "backfill_261120" / "scoreboard.jsonl")
LINES = (DATA_MKT / "espn_lines.jsonl", DATA_MKT / "backfill_261120" / "espn_lines.jsonl")
SERVED_V7 = REPO / "outputs/ncaab/research_261120/D1_prior_regression/v7_served_export.jsonl"
SERVED_CONF = REPO / "outputs/ncaab/research_261120/P1_player_availability/confirmation_v5_preds.jsonl"
C1_BOXES = REPO / "outputs/ncaab/research_261120/C1_ppp_adjusted/boxes_d1_2022_2026.jsonl.gz"
ESPN_BOXES = EXT / "espn_boxscores"
PLAYER_BOXES = EXT / "espn_player_boxes"
PF_NEW = EXT / "player_features" / "pit_player_features.jsonl"
PF_V5 = EXT / "player_features_v5" / "pit_player_features.jsonl"
ARENAS = EXT / "cbbdata" / "data__teams" / "all_44136fa355b3.parquet"

COHORT_SEASONS = (2019, 2020, 2022, 2023, 2024, 2025, 2026)
FIRST_HISTORY_SEASON = 2017  # V5 needs two completed prior seasons for 2019 rows
LAST_FINALS_SEASON = 2025  # 2026 finals would only seed the sealed 2027 season
D1_MIN_GAMES = 8  # a team with fewer completed scoreboard games in a season is not D1 that season
POSS_MIN, POSS_MAX = 45.0, 110.0
H0_DEFAULT_MARGIN = 3.5  # v7's home-edge prior, used only before the first completed season
LAMBDAS_V1 = (1.0, 3.0, 10.0)
LAM_BASE = 3.0  # fixed base ridge strength for V2-V9 and the group ridges (pinned, no new grid)
HALF_LIVES = (15.0, 8.0, 4.0)  # V2 (flat = V1 at LAM_BASE)
WINSOR = (15.0, 20.0, 25.0)
HUBER_DELTA = 10.0
V4_K = (3.0, 6.0, 12.0)
V5_K = (20.0, 50.0)
V7_M3 = (100.0, 250.0, 500.0)
V7_MFT = (100.0, 300.0)
V9_G0 = 10.0
N9_EWMA_HL = 5.0
N9_CLOSE = 3.0
N9_CLOSE_M = 4.0
REST_CUTS = (2.0, 3.0, 4.0, 7.0)  # buckets 0-1 | 2 | 3 | 4-6 | 7+
TRAVEL_CUTS = (300.0, 1000.0, 2000.0)  # km: <300 | 300-1000 | 1000-2000 | >2000
HIGH_MAJOR_TOP = 7  # conferences ranked by prior-season mean final margin rating
N13_MIN_MATCHED = 0.5
BOX_STATS = ("eff", "efg", "tov", "orb", "ftr", "par3", "ftpts")
PLAYER_STATS = ("stl", "blk", "pf")
GROUP_PREFIXES: dict[str, tuple[str, ...]] = {
    "raw": ("raw_",),
    "V1": ("v1_",),
    "V2": ("v2_",),
    "V3": ("v3_",),
    "V4": ("v4_",),
    "V5": ("v5_",),
    "V6": ("v6t_",),
    "V7": ("v7r_",),
    "V8": ("v8_", "rest_days_"),
    "V9": ("v9_",),
    "N1": ("n1_",),
    "N2": ("n2_",),
    "N3": ("n3_",),
    "N4": ("n4_",),
    "N5": ("n5_",),
    "N6": ("n6_",),
    "N7": ("n7_",),
    "N8": ("n8_",),
    "N9": ("n9_",),
    "N10": ("n10_",),
    "N11": ("n11_",),
    "N12": ("n12_",),
    "N13": ("n13_",),
    "N15": ("n15_",),
}


# ============================================================================================ io
def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


def _iso(d: str) -> str:
    d = str(d)
    return f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 and d.isdigit() else d[:10]


def _f(v: Any) -> float | None:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def runtime_root(arg: str | None) -> Path:
    root = arg or os.environ.get("MODEL_PREDICTION_RUNTIME_ROOT")
    if not root:
        raise SystemExit("runtime root not set: pass --runtime-root or set MODEL_PREDICTION_RUNTIME_ROOT")
    p = Path(root)
    if not p.is_dir():
        raise SystemExit(f"runtime root {p} does not exist")
    return p


# ============================================================================================ price (step 6)
def cmd_price(args: argparse.Namespace) -> int:
    from model_prediction.portfolio.auto_buyer_ledger import taker_fee_per_share

    root = runtime_root(args.runtime_root)
    base = root / "odds" / "ncaab"
    files = sorted(base.glob("*/polymarket_snapshots.jsonl"))
    keep = ("market_type", "market_slug", "event_start_utc", "observed_at_utc", "long", "short")

    def rows() -> Iterable[dict[str, Any]]:
        for f in files:
            with f.open(encoding="utf-8") as fh:  # read-only; prices only, no status or resolution field
                for line in fh:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    out = {k: r.get(k) for k in keep}
                    for side in ("long", "short"):
                        s = out.get(side) or {}
                        out[side] = {"bid": s.get("bid"), "ask": s.get("ask")}
                    yield out

    sides = lc.first_near_line_asks(rows())
    res: dict[str, Any] = {
        "source": "runtime odds/ncaab/<date>/polymarket_snapshots.jsonl (read-only)",
        "files": len(files),
        "date_dirs": [files[0].parent.name, files[-1].parent.name] if files else None,
        "selection": "first pre-start observation per contract; side midpoint 45-55 cents; ask-bid <= 5 cents",
        "fields_read": list(keep),
        "markets": {},
    }
    for mtype, pairs in sorted(sides.items()):
        asks = np.array([a for a, _ in pairs])
        bids = np.array([b for _, b in pairs])
        med = float(np.median(asks))
        res["markets"][mtype] = {
            "n_sides": len(asks),
            "ask_median_cents": round(100 * med, 2),
            "ask_p75_cents": round(100 * float(np.percentile(asks, 75)), 2),
            "bid_median_cents": round(100 * float(np.median(bids)), 2),
            "taker_fee_at_median_cents": round(100 * taker_fee_per_share(med), 3),
            "taker_price_cents": round(100 * (med + taker_fee_per_share(med)), 3),
            "maker_reference_cents": round(100 * float(np.median(bids)), 2),
            "maker_fee_cents": 0.0,
        }
    LAB_DATA.mkdir(parents=True, exist_ok=True)
    PRICE_FILE.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


# ============================================================================================ CBBD (N13, N15)
def cmd_fetch_ext(args: argparse.Namespace) -> int:
    from model_prediction.data_sources.ncaab_cbbd import CBBDClient
    from model_prediction.runtime_paths import load_dotenv_into_environ

    load_dotenv_into_environ(REPO / ".env")
    client = CBBDClient(cache_root=CBBD_CACHE)
    cap = int(args.max_calls)
    log = []
    for season in COHORT_SEASONS:
        for ep in ("teams/roster", "rankings"):
            if client.calls_made >= cap:
                print(f"call cap {cap} reached")
                break
            client.fetch(ep, {"season": season})
            time.sleep(0.6)
            log.append({"endpoint": ep, "season": season, "calls_made": client.calls_made})
    print(json.dumps({"calls_made_this_run": client.calls_made, "remaining": client.remaining, "log": log}))
    return 0


def _cbbd_cached(endpoint: str, season: int) -> list[dict[str, Any]] | None:
    from model_prediction.data_sources.ncaab_cbbd import _slug

    folder = CBBD_CACHE / endpoint.replace("/", "__")
    body = folder / f"{_slug(endpoint, {'season': season})}.json"
    if not body.exists():
        return None
    return json.loads(body.read_text(encoding="utf-8"))


# ============================================================================================ loaders
def load_events(digests: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Completed scoreboard events of seasons 2017-2026, lock filter applied first."""
    events: dict[str, dict[str, Any]] = {}
    for path in SCOREBOARDS:
        digests[str(path.relative_to(REPO))] = lc.sha256_file(path)
        for rec in iter_jsonl(path):
            day = rec.get("date")
            if day is None or lc.is_locked(None, _iso(day)) or rec.get("http_status") != 200:
                continue
            for e in rec.get("events") or []:
                sy, start = e.get("season_year"), e.get("start_utc")
                if sy is None or not start:
                    continue
                gd = lc.et_day(start)
                if lc.is_locked(int(sy), gd) or int(sy) < FIRST_HISTORY_SEASON:
                    continue
                eid = str(e["event_id"])
                if eid in events or not e.get("completed"):
                    continue
                if e.get("home_score") is None or e.get("away_score") is None:
                    continue
                side = {}
                for s in ("home", "away"):
                    side[s] = {
                        "team": str(e[f"{s}_team_id"]),
                        "name": e.get(f"{s}_team"),
                        "conf": str(e.get(f"{s}_conference_id") or ""),
                        "pts": float(e[f"{s}_score"]),
                        "fgm": _f(e.get(f"{s}_fieldGoalsMade")),
                        "fga": _f(e.get(f"{s}_fieldGoalsAttempted")),
                        "tpm": _f(e.get(f"{s}_threePointFieldGoalsMade")),
                        "tpa": _f(e.get(f"{s}_threePointFieldGoalsAttempted")),
                        "ftm": _f(e.get(f"{s}_freeThrowsMade")),
                        "fta": _f(e.get(f"{s}_freeThrowsAttempted")),
                        "reb": _f(e.get(f"{s}_rebounds")),
                    }
                events[eid] = {
                    "eid": eid,
                    "season": int(sy),
                    "day": gd,
                    "start": start,
                    "neutral": bool(e.get("neutral")),
                    "conf_game": bool(e.get("conference_competition")),
                    "home": side["home"],
                    "away": side["away"],
                }
    return events


def load_team_boxes(digests: dict[str, str]) -> dict[str, dict[str, dict[str, float]]]:
    """Team-credited ORB/TOV (and FGA/FTA/points) per event: C1 cache, then espn_boxscores."""
    out: dict[str, dict[str, dict[str, float]]] = {}

    def side(s: dict[str, Any]) -> dict[str, float]:
        return {
            "team": str(s.get("team_id")),
            "fga": float(s["field_goal_attempts"]),
            "fta": float(s["free_throw_attempts"]),
            "orb": float(s["offensive_rebounds"]),
            "tov": float(s["turnovers"]),
            "pts": float(s["points"]),
        }

    digests[str(C1_BOXES.relative_to(REPO))] = lc.sha256_file(C1_BOXES)
    for r in iter_jsonl(C1_BOXES):
        try:
            out[str(r["event_id"])] = {"home": side(r["home"]), "away": side(r["away"])}
        except (KeyError, TypeError, ValueError):
            continue
    h = __import__("hashlib").sha256()
    for d in sorted(ESPN_BOXES.iterdir()):
        if not d.is_dir() or lc.is_locked(None, d.name):
            continue
        for f in sorted(d.glob("*.json")):
            raw = f.read_bytes()
            h.update(f.name.encode() + raw)
            try:
                r = json.loads(raw)
                eid = str(r["event_id"])
                if eid not in out:
                    out[eid] = {"home": side(r["home"]), "away": side(r["away"])}
            except (KeyError, TypeError, ValueError):
                continue
    digests[str(ESPN_BOXES.relative_to(REPO)) + "/"] = h.hexdigest()
    return out


def load_player_boxes(digests: dict[str, str], cache: Path) -> dict[str, dict[str, Any]]:
    """Per event, per side: player-sum stats, team totals block, per-player minutes/usage/starter."""
    pk = cache / "player_boxes_v2.pkl"
    if pk.exists():
        obj = pickle.loads(pk.read_bytes())
        digests.update(obj["digest"])
        return obj["boxes"]
    out: dict[str, dict[str, Any]] = {}
    h = __import__("hashlib").sha256()
    for d in sorted(PLAYER_BOXES.iterdir()):
        if not d.is_dir() or lc.is_locked(None, d.name):
            continue
        for f in sorted(d.glob("*.json")):
            raw = f.read_bytes()
            h.update(f.name.encode() + raw)
            try:
                r = json.loads(raw)
            except ValueError:
                continue
            if lc.is_locked(r.get("season_year"), r.get("game_date")):
                continue
            rec: dict[str, Any] = {"d1_vs_d1": bool(r.get("d1_vs_d1"))}
            for s in ("home", "away"):
                t = r.get(s) or {}
                if not t.get("player_box_available"):
                    rec[s] = None
                    continue
                sums = Counter()
                players = []
                for p in t.get("players") or []:
                    if not p.get("has_stats") or p.get("did_not_play"):
                        continue
                    for k in (
                        "fga",
                        "fta",
                        "fgm",
                        "ftm",
                        "fg3a",
                        "fg3m",
                        "oreb",
                        "dreb",
                        "stl",
                        "blk",
                        "tov",
                        "pf",
                    ):
                        sums[k] += int(p.get(k) or 0)
                    mins = float(p.get("minutes") or 0)
                    sums["minutes"] += mins
                    usage = (
                        float(p.get("fga") or 0)
                        + lc.FT_WEIGHT * float(p.get("fta") or 0)
                        + float(p.get("tov") or 0)
                    )
                    players.append((str(p.get("athlete_id")), mins, bool(p.get("starter")), usage))
                tot = t.get("totals") or {}
                tot_fga, tot_fta = _f(tot.get("fga")), _f(tot.get("fta"))
                rec[s] = {
                    "team": str(t.get("team_id")),
                    "sums": dict(sums),
                    "tot_fga": tot_fga,
                    "tot_fta": tot_fta,
                    "tot_pts": _f(tot.get("points")),
                    # the per-player list is complete when it sums to the team totals block (older seasons
                    # drop a player on ~7% of sides; the totals block itself matches the scoreboard)
                    "complete": tot_fga is not None
                    and tot_fta is not None
                    and sums.get("fga", 0) == tot_fga
                    and sums.get("fta", 0) == tot_fta,
                    "tot_orb": _f(tot.get("oreb")),
                    "tot_tov": _f(tot.get("tov")),
                    "tot_stl": _f(tot.get("stl")),
                    "tot_blk": _f(tot.get("blk")),
                    "tot_pf": _f(tot.get("pf")),
                    "players": players,
                }
            out[str(r.get("event_id"))] = rec
    digest = {str(PLAYER_BOXES.relative_to(REPO)) + "/": h.hexdigest()}
    digests.update(digest)
    cache.mkdir(parents=True, exist_ok=True)
    pk.write_bytes(pickle.dumps({"boxes": out, "digest": digest}))
    return out


def load_lines(digests: dict[str, str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for path, tag in zip(LINES, ("main", "backfill_261120"), strict=True):
        digests[str(path.relative_to(REPO))] = lc.sha256_file(path)
        for r in iter_jsonl(path):
            if lc.is_locked(r.get("season_year"), None):
                continue
            eid = str(r.get("event_id"))
            if eid in out:
                continue
            sel = r.get("selected") or {}
            hs, tl = _f(sel.get("home_spread_line")), _f(sel.get("total_line"))
            if hs is None and tl is None:
                continue
            ohs = _f(sel.get("open_home_spread_line"))
            out[eid] = {
                "line_spread_home": None if hs is None else -hs,  # implied home margin
                "line_total": tl,
                "open_spread_home": None if ohs is None else -ohs,
                "open_total": _f(sel.get("open_total_line")),
                "line_n_providers": sel.get("n_nonlive_providers"),
                "line_source": tag,
            }
    return out


def load_served(digests: dict[str, str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    digests[str(SERVED_V7.relative_to(REPO))] = lc.sha256_file(SERVED_V7)
    for r in iter_jsonl(SERVED_V7):
        if lc.is_locked(r.get("season"), r.get("game_date")):
            continue
        out[str(r["event_id"])] = {
            "served_source": "v7_served_export",
            "served_mu_margin": r["mu_margin"],
            "served_scale_margin": r["scale_margin"],
            "served_dist": r["dist"],
            "served_p_home_ml_export": r.get("p_home_ml"),
            "served_mu_total": r.get("mu_total"),
            "served_scale_total": r.get("scale_total"),
            "served_dist_total": r.get("dist_total"),
        }
    digests[str(SERVED_CONF.relative_to(REPO))] = lc.sha256_file(SERVED_CONF)
    for r in iter_jsonl(SERVED_CONF):
        if lc.is_locked(r.get("season"), r.get("game_date")) or int(r["season"]) not in (2019, 2020, 2022):
            continue
        eid = str(r["event_id"])
        if eid in out:
            continue
        out[eid] = {
            "served_source": "confirmation_v5_preds(mu_v7)",
            "served_mu_margin": r["mu_v7"],
            "served_scale_margin": r["scale_margin"],
            "served_dist": r["dist"],
            "served_p_home_ml_export": r.get("p_home_ml_v7_served"),
            "served_mu_total": None,
            "served_scale_total": None,
            "served_dist_total": None,
        }
    return out


PF_FIELDS = (
    "avail_top7_prev1",
    "top7_minutes_share_out_3plus",
    "roster_minutes_share_out_prev1",
    "top7_n_out_prev1",
    "top1_out_prev1",
    "continuity_same_team",
    "ret_min_share_same",
    "ret_min_share_transfer_in",
    "ret_gmsc_share_same",
    "ret_gmsc_share_transfer_in",
)


def load_player_features(digests: dict[str, str]) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for path in (PF_NEW, PF_V5):
        digests[str(path.relative_to(REPO))] = lc.sha256_file(path)
        for r in iter_jsonl(path):
            if lc.is_locked(r.get("season"), r.get("game_date")):
                continue
            key = (str(r["event_id"]), str(r["side"]))
            if key not in out:
                out[key] = {k: r.get(k) for k in PF_FIELDS}
    return out


def load_arenas(digests: dict[str, str]) -> dict[str, tuple[float, float, float | None]]:
    digests[str(ARENAS.relative_to(REPO))] = lc.sha256_file(ARENAS)
    df = pd.read_parquet(ARENAS)
    out = {}
    for r in df.itertuples():
        if r.espn_id is None or pd.isna(r.arena_lat) or pd.isna(r.arena_lon):
            continue
        elev = None if pd.isna(r.arena_elevation) else float(r.arena_elevation)
        out[str(r.espn_id)] = (float(r.arena_lat), float(r.arena_lon), elev)
    return out


def load_cbbd(season: int) -> dict[str, Any]:
    """Roster attributes keyed by ESPN athlete id and AP polls keyed by ESPN team id (cached CBBD only)."""
    roster = _cbbd_cached("teams/roster", season)
    ranks = _cbbd_cached("rankings", season)
    res: dict[str, Any] = {"roster_teams": set(), "players": {}, "polls": [], "cbbd_to_espn": {}}
    if roster:
        for t in roster:
            espn = str(t.get("teamSourceId") or "")
            if not espn:
                continue
            res["cbbd_to_espn"][int(t["teamId"])] = espn
            res["roster_teams"].add(espn)
            for p in t.get("players") or []:
                sid = str(p.get("sourceId") or "")
                if sid:
                    tenure = None if p.get("startSeason") is None else season - int(p["startSeason"])
                    res["players"][(espn, sid)] = (p.get("height"), tenure)
    if ranks:
        by_date: dict[str, dict[str, float]] = defaultdict(dict)
        for r in ranks:
            if r.get("pollType") != "AP Top 25" or not r.get("pollDate"):
                continue
            espn = res["cbbd_to_espn"].get(int(r["teamId"]))
            if espn is None:
                continue
            by_date[str(r["pollDate"])[:10]][espn] = float(r.get("points") or 0.0)
        res["polls"] = sorted(by_date.items())
    return res


# ============================================================================================ per-season engine
class Season:
    """D1-vs-D1 game arrays for one season, sorted by (day, tip, id), plus per-team schedules."""

    def __init__(self, season: int, events: list[dict[str, Any]], boxes: dict, pboxes: dict, orb_rule: dict):
        self.season = season
        counts = Counter()
        for e in events:
            counts[e["home"]["team"]] += 1
            counts[e["away"]["team"]] += 1
        self.d1 = sorted(t for t, c in counts.items() if c >= D1_MIN_GAMES)
        self.idx = {t: i for i, t in enumerate(self.d1)}
        self.n = len(self.d1)
        # full schedule (any opponent) for rest / games-in-7 / opener
        self.sched: dict[str, list[str]] = defaultdict(list)
        for e in sorted(events, key=lambda x: (x["day"], x["start"])):
            self.sched[e["home"]["team"]].append(e["day"])
            self.sched[e["away"]["team"]].append(e["day"])
        g = [e for e in events if e["home"]["team"] in self.idx and e["away"]["team"] in self.idx]
        g.sort(key=lambda x: (x["day"], x["start"], x["eid"]))
        self.games = g
        self.opener = g[0]["day"] if g else None
        self.days = [x["day"] for x in g]
        k = len(g)
        self.hidx = np.array([self.idx[x["home"]["team"]] for x in g], dtype=int)
        self.aidx = np.array([self.idx[x["away"]["team"]] for x in g], dtype=int)
        self.venue = np.array([0.0 if x["neutral"] else 1.0 for x in g])
        self.hpts = np.array([x["home"]["pts"] for x in g])
        self.apts = np.array([x["away"]["pts"] for x in g])
        self.margin = self.hpts - self.apts
        # team-game rank within the season (for half-life ages)
        seen = Counter()
        self.rank_h = np.zeros(k, dtype=int)
        self.rank_a = np.zeros(k, dtype=int)
        for i, x in enumerate(g):
            self.rank_h[i] = seen[x["home"]["team"]]
            seen[x["home"]["team"]] += 1
            self.rank_a[i] = seen[x["away"]["team"]]
            seen[x["away"]["team"]] += 1
        # box stats per side (scoreboard shooting + team-credited ORB/TOV + player stl/blk/pf)
        self.box_ok = np.zeros(k, dtype=bool)
        self.player_ok = np.zeros(k, dtype=bool)
        self.Y_h = np.full((k, len(BOX_STATS)), np.nan)
        self.Y_a = np.full((k, len(BOX_STATS)), np.nan)
        self.P_h = np.full((k, len(PLAYER_STATS)), np.nan)
        self.P_a = np.full((k, len(PLAYER_STATS)), np.nan)
        self.poss = np.full(k, np.nan)
        self.sh3 = np.full((k, 4), np.nan)  # home tpm, tpa, ftm, fta
        self.sa3 = np.full((k, 4), np.nan)
        self.orb_source = Counter()
        for i, x in enumerate(g):
            sides = {}
            for s in ("home", "away"):
                sb = x[s]
                sides[s] = dict(sb)
            ok = all(
                sides[s].get(c) is not None
                for s in ("home", "away")
                for c in ("fgm", "fga", "tpm", "tpa", "ftm", "fta")
            )
            if ok:
                self.sh3[i] = [
                    sides["home"]["tpm"],
                    sides["home"]["tpa"],
                    sides["home"]["ftm"],
                    sides["home"]["fta"],
                ]
                self.sa3[i] = [
                    sides["away"]["tpm"],
                    sides["away"]["tpa"],
                    sides["away"]["ftm"],
                    sides["away"]["fta"],
                ]
            orbtov = self._orb_tov(x, boxes, pboxes, orb_rule)
            pb = pboxes.get(x["eid"])
            if ok and orbtov is not None and all(sides[s].get("reb") is not None for s in ("home", "away")):
                for s in ("home", "away"):
                    sides[s]["orb"], sides[s]["tov"] = orbtov[s]
                poss = lc.game_possessions(sides["home"], sides["away"])
                if POSS_MIN <= poss <= POSS_MAX and min(sides["home"]["fga"], sides["away"]["fga"]) > 0:
                    self.box_ok[i] = True
                    self.poss[i] = poss
                    for s, other, Y in (("home", "away", self.Y_h), ("away", "home", self.Y_a)):
                        o, d = sides[s], sides[other]
                        drb_opp = max(d["reb"] - d["orb"], 0.0)
                        Y[i] = [
                            100.0 * o["pts"] / poss,
                            (o["fgm"] + 0.5 * o["tpm"]) / o["fga"],
                            o["tov"] / poss,
                            o["orb"] / max(o["orb"] + drb_opp, 1.0),
                            o["fta"] / o["fga"],
                            o["tpa"] / o["fga"],
                            o["ftm"] / max(o["pts"], 1.0),
                        ]
                    tot_ok = (
                        pb
                        and pb.get("home")
                        and pb.get("away")
                        and all(pb[s][f"tot_{k}"] is not None for s in ("home", "away") for k in PLAYER_STATS)
                    )
                    if tot_ok:
                        self.player_ok[i] = True
                        for s, other, P in (("home", "away", self.P_h), ("away", "home", self.P_a)):
                            dtot = pb[other]
                            # stats committed by the defending side against this offense, from the team
                            # totals block (player sums drop a player on ~7% of older sides)
                            P[i] = [
                                dtot["tot_stl"] / poss,
                                dtot["tot_blk"] / max(sides[s]["fga"] - sides[s]["tpa"], 1.0),
                                dtot["tot_pf"] / poss,
                            ]
        # player-box per team-game for N6 / N13: only sides whose player list sums to the totals block
        self.team_player_games: dict[str, list[tuple[str, list]]] = defaultdict(list)
        for x in g:
            pb = pboxes.get(x["eid"])
            for s in ("home", "away"):
                if pb and pb.get(s) and pb[s].get("complete"):
                    self.team_player_games[x[s]["team"]].append((x["day"], pb[s]["players"]))
        self.team_games: dict[str, list[int]] = defaultdict(list)
        for i, x in enumerate(g):
            self.team_games[x["home"]["team"]].append(i)
            self.team_games[x["away"]["team"]].append(i)

    def _orb_tov(self, x, boxes, pboxes, orb_rule) -> dict[str, tuple[float, float]] | None:
        tb = boxes.get(x["eid"])
        if tb and tb["home"]["team"] == x["home"]["team"]:
            self.orb_source["team_box"] += 1
            return {s: (tb[s]["orb"], tb[s]["tov"]) for s in ("home", "away")}
        pb = pboxes.get(x["eid"])
        if not pb or not pb.get("home") or not pb.get("away"):
            return None
        out = {}
        for s in ("home", "away"):
            r = pb[s]
            if orb_rule["use_totals"] and r["tot_orb"] is not None and r["tot_tov"] is not None:
                out[s] = (r["tot_orb"], r["tot_tov"])
            else:
                out[s] = (
                    r["sums"].get("oreb", 0) + orb_rule["orb_gap"],
                    r["sums"].get("tov", 0) + orb_rule["tov_gap"],
                )
        self.orb_source["player_totals" if orb_rule["use_totals"] else "player_sums_plus_gap"] += 1
        return out


def _priors(prev: dict[str, Any] | None) -> dict[str, Any]:
    if prev is None:
        return {
            "h_margin": H0_DEFAULT_MARGIN,
            "pts_h": H0_DEFAULT_MARGIN,
            "pts_mu": 70.0,
            "box_h": np.zeros(len(BOX_STATS)),
            "box_mu": np.array([100.0, 0.5, 0.18, 0.3, 0.35, 0.35, 0.18]),
            "player_h": np.zeros(len(PLAYER_STATS)),
            "player_mu": np.array([0.1, 0.1, 0.25]),
            "tempo_mu": 68.0,
            "league_3p": 0.34,
            "league_ft": 0.70,
        }
    return prev


def solve_state(S: Season, k: int, prev: dict[str, Any] | None, full: bool) -> dict[str, Any]:
    """All ridge ratings from the first ``k`` games (history strictly before the target day)."""
    pr = _priors(prev)
    n = S.n
    st: dict[str, Any] = {"k": k}
    hi, ai, ven = S.hidx[:k], S.aidx[:k], S.venue[:k]
    marg = S.margin[:k]
    w1 = np.ones(k)
    # margin ridge: raw + winsorised (shared design), Huber
    des = lc.margin_design(hi, ai, ven, n)
    Ym = np.column_stack([marg] + [np.clip(marg, -c, c) for c in WINSOR])
    if k:
        beta = lc.solve_margin_ridge(des, Ym, w1, n, LAM_BASE, pr["h_margin"])
        st["R"] = {"raw": beta[:, 0]} | {f"w{int(c)}": beta[:, j + 1] for j, c in enumerate(WINSOR)}
        if not full:
            st["R"]["huber"] = lc.solve_margin_huber(des, marg, w1, n, LAM_BASE, pr["h_margin"], HUBER_DELTA)
    else:
        z = np.zeros(n + 1)
        z[n] = pr["h_margin"]
        st["R"] = {"raw": z, **{f"w{int(c)}": z for c in WINSOR}, "huber": z}
    # points ridge on the score set (two sides per game)
    off = np.concatenate([hi, ai])
    dfn = np.concatenate([ai, hi])
    vs = np.concatenate([0.5 * ven, -0.5 * ven])
    y = np.concatenate([S.hpts[:k], S.apts[:k]])[:, None]
    G, B = lc.side_normal_equations(off, dfn, vs, np.ones(2 * k), y, n)
    st["P"] = lc.solve_side_ridge(G, B, n, LAM_BASE, np.array([pr["pts_h"]]), np.array([pr["pts_mu"]]))[:, 0]
    # box set ridges
    bm = S.box_ok[:k]
    bi = np.flatnonzero(bm)
    st["n_box"] = len(bi)
    if len(bi):
        off = np.concatenate([S.hidx[bi], S.aidx[bi]])
        dfn = np.concatenate([S.aidx[bi], S.hidx[bi]])
        vs = np.concatenate([0.5 * S.venue[bi], -0.5 * S.venue[bi]])
        Y = np.vstack([S.Y_h[bi], S.Y_a[bi]])
        G, B = lc.side_normal_equations(off, dfn, vs, np.ones(len(off)), Y, n)
        # every stat at the base lambda; efficiency (column 0) only at the other V1 lambdas
        st["box"] = {}
        for lam in LAMBDAS_V1:
            cols = slice(None) if lam == LAM_BASE else slice(0, 1)
            st["box"][lam] = lc.solve_side_ridge(G, B[:, cols], n, lam, pr["box_h"][cols], pr["box_mu"][cols])
        if not full:
            n_before = np.bincount(np.concatenate([hi, ai]), minlength=n)
            age = 0.5 * (
                (n_before[S.hidx[bi]] - 1 - S.rank_h[bi]) + (n_before[S.aidx[bi]] - 1 - S.rank_a[bi])
            )
            st["box_hl"] = {}
            for hl in HALF_LIVES:
                w = np.tile(lc.half_life_weights(age, hl), 2)
                Gw, Bw = lc.side_normal_equations(off, dfn, vs, w, Y[:, :1], n)
                st["box_hl"][hl] = lc.solve_side_ridge(
                    Gw, Bw, n, LAM_BASE, pr["box_h"][:1], pr["box_mu"][:1]
                )[:, 0]
        st["T"] = lc.tempo_ridge(
            S.hidx[bi], S.aidx[bi], S.poss[bi], np.ones(len(bi)), n, LAM_BASE, pr["tempo_mu"]
        )
        pi = bi[S.player_ok[bi]]
        st["n_player"] = len(pi)
        if len(pi):
            off = np.concatenate([S.hidx[pi], S.aidx[pi]])
            dfn = np.concatenate([S.aidx[pi], S.hidx[pi]])
            vs = np.concatenate([0.5 * S.venue[pi], -0.5 * S.venue[pi]])
            Yp = np.vstack([S.P_h[pi], S.P_a[pi]])
            Gp, Bp = lc.side_normal_equations(off, dfn, vs, np.ones(len(off)), Yp, n)
            st["player"] = lc.solve_side_ridge(Gp, Bp, n, LAM_BASE, pr["player_h"], pr["player_mu"])
    return st


def season_finals(S: Season, prev: dict[str, Any] | None) -> dict[str, Any]:
    """End-of-season ratings that seed the next season (all games of a completed season)."""
    k = len(S.games)
    st = solve_state(S, k, prev, full=True)
    pr = _priors(prev)
    n = S.n
    R = st["R"]["raw"]
    fin: dict[str, Any] = {
        "R": {t: float(R[i]) for t, i in S.idx.items()},
        "h_margin": float(R[n]),
        "pts_O": {t: float(st["P"][i]) for t, i in S.idx.items()},
        "pts_D": {t: float(st["P"][n + i]) for t, i in S.idx.items()},
        "pts_h": float(st["P"][2 * n]),
        "pts_mu": float(st["P"][2 * n + 1]),
    }
    if "box" in st:
        b = st["box"][LAM_BASE]
        fin["box_h"], fin["box_mu"] = b[2 * n].copy(), b[2 * n + 1].copy()
        fin["tempo_mu"] = float(st["T"][n])
    else:
        fin["box_h"], fin["box_mu"], fin["tempo_mu"] = pr["box_h"], pr["box_mu"], pr["tempo_mu"]
    if "player" in st:
        fin["player_h"], fin["player_mu"] = st["player"][2 * n].copy(), st["player"][2 * n + 1].copy()
    else:
        fin["player_h"], fin["player_mu"] = pr["player_h"], pr["player_mu"]
    ok = ~np.isnan(S.sh3[:, 0])
    tpm = np.nansum(S.sh3[ok, 0]) + np.nansum(S.sa3[ok, 0])
    tpa = np.nansum(S.sh3[ok, 1]) + np.nansum(S.sa3[ok, 1])
    ftm = np.nansum(S.sh3[ok, 2]) + np.nansum(S.sa3[ok, 2])
    fta = np.nansum(S.sh3[ok, 3]) + np.nansum(S.sa3[ok, 3])
    fin["league_3p"] = float(tpm / tpa) if tpa else pr["league_3p"]
    fin["league_ft"] = float(ftm / fta) if fta else pr["league_ft"]
    # home-game residuals vs final ratings (V5), non-neutral only
    resid = S.margin - (R[S.hidx] - R[S.aidx])
    hres: dict[str, list[float]] = defaultdict(list)
    for i in np.flatnonzero(S.venue > 0):
        hres[S.games[i]["home"]["team"]].append(float(resid[i]))
    fin["home_resid"] = dict(hres)
    conf: dict[str, str] = {}
    for x in S.games:
        conf[x["home"]["team"]] = x["home"]["conf"]
        conf[x["away"]["team"]] = x["away"]["conf"]
    fin["conf"] = conf
    return fin


def _conf_priors(fin: dict[str, Any] | None, cur_conf: dict[str, str]) -> dict[str, Any]:
    """Per current conference: mean prior-season R, pts O/D of current members; high-major set."""
    out = {"R": {}, "O": {}, "D": {}, "high": set()}
    if fin is None:
        return out
    acc: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for t, c in cur_conf.items():
        if t in fin["R"]:
            acc[c].append((fin["R"][t], fin["pts_O"][t], fin["pts_D"][t]))
    for c, v in acc.items():
        a = np.array(v)
        out["R"][c], out["O"][c], out["D"][c] = (
            float(a[:, 0].mean()),
            float(a[:, 1].mean()),
            float(a[:, 2].mean()),
        )
    ranked = sorted(out["R"], key=lambda c: -out["R"][c])
    out["high"] = set(ranked[:HIGH_MAJOR_TOP])
    return out


def _days_between(a: str, b: str) -> int:
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def build_season_rows(
    S: Season,
    cohort: list[dict[str, Any]],
    fin1: dict[str, Any] | None,
    fin2: dict[str, Any] | None,
    pf: dict,
    arenas: dict,
    cb: dict[str, Any],
) -> list[dict[str, Any]]:
    """Feature rows for the season's cohort games; history strictly before each game's Eastern day."""
    n = S.n
    pr = _priors(fin1)
    cur_conf: dict[str, str] = {}
    for x in S.games:
        cur_conf.setdefault(x["home"]["team"], x["home"]["conf"])
        cur_conf.setdefault(x["away"]["team"], x["away"]["conf"])
    cp = _conf_priors(fin1, cur_conf)
    # V5 team HCA from the two completed prior seasons
    league_h = np.mean([f["h_margin"] for f in (fin1, fin2) if f is not None]) if fin1 else H0_DEFAULT_MARGIN
    hres: dict[str, list[float]] = defaultdict(list)
    for f in (fin1, fin2):
        if f is not None:
            for t, v in f["home_resid"].items():
                hres[t].extend(v)
    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cohort:
        by_day[c["day"]].append(c)
    rows = []
    for day in sorted(by_day):
        k = lc.history_end(S.days, day)
        st = solve_state(S, k, fin1, full=False)
        hi, ai = S.hidx[:k], S.aidx[:k]
        n_games = np.bincount(np.concatenate([hi, ai]), minlength=n)
        tg_before = {}
        for g in by_day[day]:
            row = dict(g["identity"])
            th, ta = g["home"], g["away"]
            ih, ia = S.idx.get(th), S.idx.get(ta)
            if ih is None or ia is None:
                continue
            nh, na = int(n_games[ih]), int(n_games[ia])
            row.update(n_home=nh, n_away=na, n_min=min(nh, na))
            row["days_since_opener"] = _days_between(S.opener, day) if S.opener else None
            row["early28"] = bool(row["days_since_opener"] is not None and row["days_since_opener"] < 28)
            ch, ca = cur_conf.get(th, ""), cur_conf.get(ta, "")
            row["tier_pair"] = "".join(sorted("H" if c in cp["high"] else "L" for c in (ch, ca)))
            v = 0.0 if g["neutral"] else 1.0
            have = nh > 0 and na > 0
            # ---- V3 margin ridges (raw + winsor + huber)
            for key, beta in st["R"].items():
                row[f"v3_{key}_margin"] = float(beta[ih] - beta[ia] + v * beta[n]) if have else None
            # ---- points ridge
            P = st["P"]
            # ---- V1 / V2 / V6 / N1-N5 from the box set
            box = st.get("box")
            for t in (th, ta):
                if t not in tg_before:
                    tg_before[t] = [i for i in S.team_games[t] if i < k]
            bh = int(S.box_ok[tg_before[th]].sum()) if tg_before[th] else 0
            ba = int(S.box_ok[tg_before[ta]].sum()) if tg_before[ta] else 0
            row["n_box_min"] = min(bh, ba)
            box_have = box is not None and bh > 0 and ba > 0
            T = st.get("T")
            if box_have:
                poss = T[n] + T[ih] + T[ia]
            for lam in LAMBDAS_V1:
                if box_have:
                    e = box[lam][:, 0]
                    eh = e[2 * n + 1] + e[ih] - e[n + ia] + 0.5 * v * e[2 * n]
                    ea = e[2 * n + 1] + e[ia] - e[n + ih] - 0.5 * v * e[2 * n]
                    row[f"v1_l{int(lam)}_margin"] = float((eh - ea) * poss / 100.0)
                    row[f"v1_l{int(lam)}_total"] = float((eh + ea) * poss / 100.0)
                else:
                    row[f"v1_l{int(lam)}_margin"] = row[f"v1_l{int(lam)}_total"] = None
            for hl in HALF_LIVES:
                if box_have:
                    e = st["box_hl"][hl]
                    eh = e[2 * n + 1] + e[ih] - e[n + ia] + 0.5 * v * e[2 * n]
                    ea = e[2 * n + 1] + e[ia] - e[n + ih] - 0.5 * v * e[2 * n]
                    row[f"v2_h{int(hl)}_margin"] = float((eh - ea) * poss / 100.0)
                    row[f"v2_h{int(hl)}_total"] = float((eh + ea) * poss / 100.0)
                else:
                    row[f"v2_h{int(hl)}_margin"] = row[f"v2_h{int(hl)}_total"] = None
            # raw simple-average comparator (points per game, venue-adjusted by the prior-season edge)
            sh = _team_simple(S, tg_before[th], th, pr["h_margin"])
            sa = _team_simple(S, tg_before[ta], ta, pr["h_margin"])
            if have:
                row["raw_avg_margin"] = sh["m_adj"] - sa["m_adj"] + v * pr["h_margin"]
                row["raw_avg_total"] = 0.5 * (sh["pf"] + sa["pa"]) + 0.5 * (sa["pf"] + sh["pa"])
            else:
                row["raw_avg_margin"] = row["raw_avg_total"] = None
            # ---- V6 tempo totals
            if box_have:
                e = box[LAM_BASE][:, 0]
                eh = e[2 * n + 1] + e[ih] - e[n + ia] + 0.5 * v * e[2 * n]
                ea = e[2 * n + 1] + e[ia] - e[n + ih] - 0.5 * v * e[2 * n]
                th_mean, ta_mean = sh["poss_mean"], sa["poss_mean"]
                if th_mean is not None and ta_mean is not None:
                    row["v6t_mean_total"] = float(0.5 * (th_mean + ta_mean) * (eh + ea) / 100.0)
                    blend = (0.6 * th_mean + 0.4 * ta_mean) if v else 0.5 * (th_mean + ta_mean)
                    row["v6t_h60_total"] = float(blend * (eh + ea) / 100.0)
            row.setdefault("v6t_mean_total", None)
            row.setdefault("v6t_h60_total", None)
            # ---- V4 EB shrink toward the conference prior
            for kk in V4_K:
                if fin1 is None:
                    row[f"v4_k{int(kk)}_margin"] = row[f"v4_k{int(kk)}_total"] = None
                    continue
                rh = (
                    (nh * sh["m_adj"] + kk * cp["R"].get(ch, 0.0)) / (nh + kk) if nh else cp["R"].get(ch, 0.0)
                )
                ra = (
                    (na * sa["m_adj"] + kk * cp["R"].get(ca, 0.0)) / (na + kk) if na else cp["R"].get(ca, 0.0)
                )
                row[f"v4_k{int(kk)}_margin"] = float(rh - ra + v * pr["h_margin"])
                mu = pr["pts_mu"]
                oh = _shrink(sh["pf"], nh, kk, mu + cp["O"].get(ch, 0.0))
                dh = _shrink(sh["pa"], nh, kk, mu - cp["D"].get(ch, 0.0))
                oa = _shrink(sa["pf"], na, kk, mu + cp["O"].get(ca, 0.0))
                da = _shrink(sa["pa"], na, kk, mu - cp["D"].get(ca, 0.0))
                row[f"v4_k{int(kk)}_total"] = float(0.5 * (oh + da) + 0.5 * (oa + dh))
            # ---- V5 team HCA (home team only, non-neutral)
            for kk in V5_K:
                if fin1 is None:
                    row[f"v5_k{int(kk)}_hca_dev"] = None
                    continue
                res = hres.get(th, [])
                nres = len(res)
                hca_t = (nres * (float(np.mean(res)) if nres else 0.0) + kk * league_h) / (nres + kk)
                row[f"v5_k{int(kk)}_hca_dev"] = float((hca_t - league_h) * v)
            # ---- V7 regression of 3P% / FT% (expected points correction)
            for m3 in V7_M3:
                cm, ct = _luck_pair(sh, sa, "3", m3, pr["league_3p"], 3.0)
                row[f"v7r_3p_m{int(m3)}_margin"], row[f"v7r_3p_m{int(m3)}_total"] = (
                    (cm, ct) if have else (None, None)
                )
            for mf in V7_MFT:
                cm, ct = _luck_pair(sh, sa, "ft", mf, pr["league_ft"], 1.0)
                row[f"v7r_ft_m{int(mf)}_margin"], row[f"v7r_ft_m{int(mf)}_total"] = (
                    (cm, ct) if have else (None, None)
                )
            # ---- V8 / N11 rest, travel, time zone, elevation
            _schedule_features(row, S, th, ta, day, g["neutral"], arenas)
            # ---- V9 carryover and N12 early prior (need P2 returning shares)
            pfh, pfa = pf.get((g["eid"], "home")), pf.get((g["eid"], "away"))
            row["pf_row_home"], row["pf_row_away"] = pfh is not None, pfa is not None
            Rcur = st["R"]["raw"]
            for side, t, i_t, nt, pft, c in (("h", th, ih, nh, pfh, ch), ("a", ta, ia, na, pfa, ca)):
                ret = _ret_share(pft)
                prior_R = fin1["R"].get(t) if fin1 else None
                cR = cp["R"].get(c, 0.0)
                if fin1 is None or ret is None:
                    row[f"_v9r_{side}"] = row[f"_v9o_{side}"] = row[f"_v9d_{side}"] = None
                else:
                    p = ret * (prior_R if prior_R is not None else cR) + (1 - ret) * cR
                    row[f"_v9r_{side}"] = (nt * Rcur[i_t] + V9_G0 * p) / (nt + V9_G0)
                    pO = fin1["pts_O"].get(t, cp["O"].get(c, 0.0))
                    pD = fin1["pts_D"].get(t, cp["D"].get(c, 0.0))
                    po = ret * pO + (1 - ret) * cp["O"].get(c, 0.0)
                    pdd = ret * pD + (1 - ret) * cp["D"].get(c, 0.0)
                    row[f"_v9o_{side}"] = (nt * P[i_t] + V9_G0 * po) / (nt + V9_G0)
                    row[f"_v9d_{side}"] = (nt * P[n + i_t] + V9_G0 * pdd) / (nt + V9_G0)
                rs = None if pft is None else pft.get("ret_min_share_same")
                if fin1 is not None and prior_R is not None and rs is not None:
                    row[f"n12_prior_ret_{side}"] = float(prior_R * rs)
                    row[f"n12_prior_ret_tot_{side}"] = float((fin1["pts_O"][t] - fin1["pts_D"][t]) * rs)
                else:
                    row[f"n12_prior_ret_{side}"] = row[f"n12_prior_ret_tot_{side}"] = None
            if row["_v9r_h"] is not None and row["_v9r_a"] is not None:
                row["v9_margin"] = float(row["_v9r_h"] - row["_v9r_a"] + v * Rcur[n])
                row["v9_total"] = float(
                    2 * P[2 * n + 1] + (row["_v9o_h"] - row["_v9d_a"]) + (row["_v9o_a"] - row["_v9d_h"])
                )
            else:
                row["v9_margin"] = row["v9_total"] = None
            for key in [c for c in row if c.startswith("_v9")]:
                del row[key]
            # ---- N1-N4 adjusted box/player stat ratings (O and D per side)
            for j, s in enumerate(BOX_STATS[1:], start=1):
                grp = "n1" if s in ("efg", "tov", "orb", "ftr") else "n3"
                b = box[LAM_BASE][:, j] if box_have else None
                for side, i_t in (("h", ih), ("a", ia)):
                    row[f"{grp}_{s}_o_{side}"] = float(b[i_t]) if box_have else None
                    dgrp = "n2" if grp == "n1" else "n3"
                    row[f"{dgrp}_{s}_d_{side}"] = float(b[n + i_t]) if box_have else None
            pl = st.get("player")
            pl_have = pl is not None and box_have
            for j, s in enumerate(PLAYER_STATS):
                for side, i_t in (("h", ih), ("a", ia)):
                    # the defending side's propensity: minus its D term in the offense-indexed design
                    row[f"n4_{s}_{side}"] = float(-pl[n + i_t, j]) if pl_have else None
            # ---- N5 pace mismatch
            if box_have:
                lh, la = T[n] / 2 + T[ih], T[n] / 2 + T[ia]
                row["n5_tempo_absdiff"] = float(abs(lh - la))
                row["n5_slow_share"] = float(min(lh, la) / (lh + la))
            else:
                row["n5_tempo_absdiff"] = row["n5_slow_share"] = None
            # ---- N6 roster structure, N13 roster attributes
            for side, t, pft in (("h", th, pfh), ("a", ta, pfa)):
                _roster_features(row, side, S.team_player_games.get(t, []), day, pft, cb, t)
            # ---- N7 / N8 P1 + P2
            for side, pft in (("h", pfh), ("a", pfa)):
                for fld in PF_FIELDS[:5]:
                    row[f"n7_{fld}_{side}"] = None if pft is None else _f(pft.get(fld))
                for fld in PF_FIELDS[5:]:
                    row[f"n8_{fld}_{side}"] = None if pft is None else _f(pft.get(fld))
            # ---- N9 form and consistency, N10 splits
            for side, t, stt in (("h", th, sh), ("a", ta, sa)):
                ms = stt["margins"]
                row[f"n9_ewma_minus_mean_{side}"] = (
                    lc.ewma_last(ms, N9_EWMA_HL) - float(np.mean(ms)) if ms else None
                )
                row[f"n9_margin_sd_{side}"] = float(np.std(ms, ddof=1)) if len(ms) >= 2 else None
                close = [m for m in ms if abs(m) <= N9_CLOSE]
                wins = sum(1 for m in close if m > 0)
                row[f"n9_close_luck_{side}"] = (
                    (wins + 0.5 * N9_CLOSE_M) / (len(close) + N9_CLOSE_M) - 0.5 if ms else None
                )
                opps = stt["opps"][-5:]
                row[f"n9_sos5_{side}"] = float(np.mean([Rcur[o] for o in opps])) if opps else None
                hm, am = stt["home_m"], stt["away_m"]
                row[f"n10_homeaway_split_{side}"] = float(np.mean(hm) - np.mean(am)) if hm and am else None
            row["n10_neutral_x_v1"] = (
                float(row["v1_l3_margin"]) * (1.0 if g["neutral"] else 0.0)
                if row["v1_l3_margin"] is not None
                else None
            )
            row["n10_conf_game"] = 1.0 if g["conf_game"] else 0.0
            # ---- N15 AP poll points as of the latest poll strictly before the game day
            polls = [p for p in cb.get("polls", []) if p[0] < day]
            for side, t in (("h", th), ("a", ta)):
                if not polls:
                    row[f"n15_ap_points_{side}"] = row[f"n15_ap_ranked_{side}"] = None
                else:
                    pts = polls[-1][1].get(t, 0.0)
                    row[f"n15_ap_points_{side}"] = pts
                    row[f"n15_ap_ranked_{side}"] = 1.0 if pts > 0 else 0.0
            row["n15_team_mapped_home"] = th in cb.get("roster_teams", set())
            row["n15_team_mapped_away"] = ta in cb.get("roster_teams", set())
            rows.append(row)
    return rows


def _shrink(x: float | None, n: int, k: float, prior: float) -> float:
    return prior if not n or x is None else (n * x + k * prior) / (n + k)


def _ret_share(pft: dict[str, Any] | None) -> float | None:
    if pft is None:
        return None
    a, b = _f(pft.get("ret_min_share_same")), _f(pft.get("ret_min_share_transfer_in"))
    if a is None:
        return None
    return float(min(max(a + (b or 0.0), 0.0), 1.0))


def _team_simple(S: Season, idxs: list[int], team: str, h_prev: float) -> dict[str, Any]:
    """Season-to-date simple stats of ``team`` over its prior D1 games ``idxs``."""
    out: dict[str, Any] = {"margins": [], "opps": [], "home_m": [], "away_m": []}
    pf = pa = madj = 0.0
    tp = {"3m": 0.0, "3a": 0.0, "3m_o": 0.0, "3a_o": 0.0, "ftm": 0.0, "fta": 0.0, "ftm_o": 0.0, "fta_o": 0.0}
    poss = []
    ng = 0
    for i in idxs:
        x = S.games[i]
        home = x["home"]["team"] == team
        m = S.margin[i] if home else -S.margin[i]
        vs = 0.0 if x["neutral"] else (1.0 if home else -1.0)
        out["margins"].append(float(m))
        out["opps"].append(int(S.aidx[i] if home else S.hidx[i]))
        if vs > 0:
            out["home_m"].append(float(m))
        elif vs < 0:
            out["away_m"].append(float(m))
        madj += m - vs * h_prev
        pf += S.hpts[i] if home else S.apts[i]
        pa += S.apts[i] if home else S.hpts[i]
        ng += 1
        mine, theirs = (S.sh3[i], S.sa3[i]) if home else (S.sa3[i], S.sh3[i])
        if not np.isnan(mine[0]):
            tp["3m"] += mine[0]
            tp["3a"] += mine[1]
            tp["ftm"] += mine[2]
            tp["fta"] += mine[3]
            tp["3m_o"] += theirs[0]
            tp["3a_o"] += theirs[1]
            tp["ftm_o"] += theirs[2]
            tp["fta_o"] += theirs[3]
        if S.box_ok[i]:
            poss.append(S.poss[i])
    out.update(n=ng, pf=pf / ng if ng else None, pa=pa / ng if ng else None, m_adj=madj / ng if ng else 0.0)
    out["tp"] = tp
    out["poss_mean"] = float(np.mean(poss)) if poss else None
    return out


def _luck_pair(
    sh: dict, sa: dict, kind: str, m: float, league: float, pts: float
) -> tuple[float | None, float | None]:
    """Expected per-game points correction (margin, total) when observed shooting regresses to the EB shrink."""

    def luck(made: float, att: float, games: int) -> float:
        if not games:
            return 0.0
        return (made - att * lc.eb_rate(made, att, league, m)) * pts / games

    keys = ("3m", "3a", "3m_o", "3a_o") if kind == "3" else ("ftm", "fta", "ftm_o", "fta_o")
    if not sh["n"] or not sa["n"]:
        return None, None
    lo_h = luck(sh["tp"][keys[0]], sh["tp"][keys[1]], sh["n"])
    ld_h = luck(sh["tp"][keys[2]], sh["tp"][keys[3]], sh["n"])
    lo_a = luck(sa["tp"][keys[0]], sa["tp"][keys[1]], sa["n"])
    ld_a = luck(sa["tp"][keys[2]], sa["tp"][keys[3]], sa["n"])
    c_h = -lo_h - ld_a
    c_a = -lo_a - ld_h
    return float(c_h - c_a), float(c_h + c_a)


def _schedule_features(row: dict, S: Season, th: str, ta: str, day: str, neutral: bool, arenas: dict) -> None:
    game_loc = None if neutral else arenas.get(th)
    for side, t in (("h", th), ("a", ta)):
        sched = S.sched.get(t, [])
        j = lc.history_end(sched, day)
        prev = sched[j - 1] if j else None
        rest = _days_between(prev, day) if prev else None
        row[f"rest_days_{side}"] = rest
        b = lc.bucket_index(rest if rest is not None else 99.0, REST_CUTS)
        for bi in range(len(REST_CUTS) + 1):
            row[f"v8_rest_b{bi}_{side}"] = 1.0 if b == bi else 0.0
        row[f"n11_games_last7_{side}"] = float(sum(1 for d in sched[:j] if _days_between(d, day) <= 7))
        own = arenas.get(t)
        if own is None or game_loc is None:
            km = tz = el = None
        else:
            km = lc.haversine_km(own[0], own[1], game_loc[0], game_loc[1])
            tz = float(abs(lc.tz_offset_hours(game_loc[1]) - lc.tz_offset_hours(own[1])))
            el = None if own[2] is None or game_loc[2] is None else float(game_loc[2] - own[2])
        row[f"n11_travel_km_{side}"] = km
        row[f"n11_tz_change_{side}"] = tz
        row[f"n11_elev_diff_{side}"] = el
        tb = None if km is None else lc.bucket_index(km, TRAVEL_CUTS)
        for bi in range(len(TRAVEL_CUTS) + 1):
            row[f"v8_travel_b{bi}_{side}"] = None if tb is None else (1.0 if tb == bi else 0.0)
    row["arena_home_known"] = arenas.get(th) is not None
    row["arena_away_known"] = arenas.get(ta) is not None


def _roster_features(
    row: dict, side: str, games: list, day: str, pft: dict | None, cb: dict, team: str
) -> None:
    mins: Counter = Counter()
    usage: Counter = Counter()
    bench = total = 0.0
    for d, players in games:
        if d >= day:
            break
        for aid, mn, starter, us in players:
            mins[aid] += mn
            usage[aid] += us
            total += mn
            if not starter:
                bench += mn
    if total <= 0:
        for c in ("bench_share", "min_hhi", "top_usage", "star_dep", "top5_min_share"):
            row[f"n6_{c}_{side}"] = None
        row[f"n13_height_{side}"] = row[f"n13_tenure_{side}"] = None
        row[f"n13_matched_share_{side}"] = None
        return
    shares = np.array(list(mins.values())) / total
    row[f"n6_bench_share_{side}"] = bench / total
    row[f"n6_min_hhi_{side}"] = float(np.sum(shares**2))
    tu = sum(usage.values())
    top_usage = max(usage.values()) / tu if tu > 0 else None
    row[f"n6_top_usage_{side}"] = top_usage
    top1_out = None if pft is None else _f(pft.get("top1_out_prev1"))
    row[f"n6_star_dep_{side}"] = (
        None if top_usage is None or top1_out is None else top_usage * (1.0 - top1_out)
    )
    row[f"n6_top5_min_share_{side}"] = float(np.sum(sorted(shares, reverse=True)[:5]))
    hw = tw = mw = 0.0
    hsum = tsum = 0.0
    for aid, mn in mins.items():
        attr = cb.get("players", {}).get((team, aid))
        if attr is None:
            continue
        mw += mn
        if attr[0]:
            hsum += mn * float(attr[0])
            hw += mn
        if attr[1] is not None:
            tsum += mn * float(attr[1])
            tw += mn
    matched = mw / total
    row[f"n13_matched_share_{side}"] = matched
    ok = matched >= N13_MIN_MATCHED
    row[f"n13_height_{side}"] = hsum / hw if ok and hw > 0 else None
    row[f"n13_tenure_{side}"] = tsum / tw if ok and tw > 0 else None


# ============================================================================================ build
def orb_tov_rule(boxes: dict, pboxes: dict) -> dict[str, Any]:
    """Pinned before measurement: use the player-box ``totals`` ORB/TOV for seasons without a team box if
    they equal the team box on >= 98% of overlapping sides; otherwise player sums plus the mean team-credited
    gap per team-game measured on the overlap. Report-only otherwise."""
    eq = tot = 0
    gaps_orb, gaps_tov = [], []
    for eid, tb in boxes.items():
        pb = pboxes.get(eid)
        if not pb:
            continue
        for s in ("home", "away"):
            r = pb.get(s)
            if not r or r["team"] != tb[s]["team"]:
                continue
            tot += 1
            if r["tot_orb"] == tb[s]["orb"] and r["tot_tov"] == tb[s]["tov"]:
                eq += 1
            gaps_orb.append(tb[s]["orb"] - r["sums"].get("oreb", 0))
            gaps_tov.append(tb[s]["tov"] - r["sums"].get("tov", 0))
    share = eq / tot if tot else 0.0
    return {
        "overlap_sides": tot,
        "totals_equal_team_box_share": round(share, 4),
        "use_totals": share >= 0.98,
        "orb_gap": float(np.mean(gaps_orb)) if gaps_orb else 0.0,
        "tov_gap": float(np.mean(gaps_tov)) if gaps_tov else 0.0,
        "orb_team_gt_players_share": round(float(np.mean(np.array(gaps_orb) > 0)), 4) if gaps_orb else None,
        "tov_team_gt_players_share": round(float(np.mean(np.array(gaps_tov) > 0)), 4) if gaps_tov else None,
    }


def shooting_gate(events: dict, pboxes: dict, seasons: Iterable[int]) -> dict[str, Any]:
    """Hard gate (<= 1% per season): scoreboard FGA / FTA / points vs the player-box source.

    Reported for both the per-player sums and the team totals block. The gate is applied to the totals block,
    which is what feeds the player-only team stats (stl, blk, pf); per-player lists feed N6/N13 only on sides
    whose sums equal the totals block (``complete``), and the complete share is reported."""
    out = {}
    for s in seasons:
        n = bad_sums = bad_tot = complete = 0
        for eid, e in events.items():
            if e["season"] != s:
                continue
            pb = pboxes.get(eid)
            if not pb:
                continue
            for side in ("home", "away"):
                r = pb.get(side)
                if not r or r["team"] != e[side]["team"] or e[side]["fga"] is None:
                    continue
                n += 1
                sums = r["sums"]
                pts = 2 * sums.get("fgm", 0) + sums.get("fg3m", 0) + sums.get("ftm", 0)
                if (
                    sums.get("fga", 0) != e[side]["fga"]
                    or sums.get("fta", 0) != e[side]["fta"]
                    or pts != e[side]["pts"]
                ):
                    bad_sums += 1
                if (
                    r.get("tot_fga") != e[side]["fga"]
                    or r.get("tot_fta") != e[side]["fta"]
                    or r.get("tot_pts") != e[side]["pts"]
                ):
                    bad_tot += 1
                complete += bool(r.get("complete"))
        tot_share = round(bad_tot / n, 5) if n else None
        out[str(s)] = {
            "sides": n,
            "player_sums_mismatch_share": round(bad_sums / n, 5) if n else None,
            "totals_block_mismatch_share": tot_share,
            "complete_player_list_share": round(complete / n, 5) if n else None,
            "gate_pass": tot_share is not None and tot_share <= 0.01,
        }
    return out


def _coverage(df: pd.DataFrame, season_col: str = "season") -> dict[str, dict[str, float]]:
    """Source-data presence per cohort season (structural nulls never count against coverage)."""
    defs = {
        "box": df["src_box_both"],
        "player_box": df["src_player_both"],
        "pit_player_features": df["pf_row_home"] & df["pf_row_away"],
        "arena": df["arena_home_known"] & df["arena_away_known"],
        "cbbd_roster": df["n15_team_mapped_home"] & df["n15_team_mapped_away"],
        "cbbd_ap_poll": df["src_poll"],
    }
    out: dict[str, dict[str, float]] = {}
    for name, ser in defs.items():
        out[name] = {
            str(s): round(float(ser[df[season_col] == s].mean()), 4) for s in sorted(df[season_col].unique())
        }
    return out


PLANNING_COUNTS = {
    "espn_lines.jsonl records": 25880,
    "backfill_261120/espn_lines.jsonl records": 23795,
    "v7_served_export 2023": 5721,
    "v7_served_export 2024": 5726,
    "v7_served_export 2025": 5764,
    "v7_served_export 2026": 5752,
    "confirmation_v5_preds 2019": 5597,
    "confirmation_v5_preds 2020": 5328,
    "confirmation_v5_preds 2022": 5485,
    "espn_player_boxes files": 48861,
    "C1 boxes_d1_2022_2026 games": 28424,
    "player_features rows": 62078,
    "player_features_v5 rows": 47590,
    "cbbdata arena teams": 364,
}


def input_counts() -> dict[str, dict[str, Any]]:
    """Planning-time vs measured input counts (the Task 1 precondition: > 2% off is recorded, not fatal)."""
    m: Counter = Counter()
    for path, key in (
        (LINES[0], "espn_lines.jsonl records"),
        (LINES[1], "backfill_261120/espn_lines.jsonl records"),
    ):
        m[key] = sum(1 for _ in iter_jsonl(path))
    for r in iter_jsonl(SERVED_V7):
        m[f"v7_served_export {r['season']}"] += 1
    for r in iter_jsonl(SERVED_CONF):
        m[f"confirmation_v5_preds {r['season']}"] += 1
    m["espn_player_boxes files"] = sum(1 for _ in PLAYER_BOXES.glob("*/*.json"))
    m["C1 boxes_d1_2022_2026 games"] = sum(1 for _ in iter_jsonl(C1_BOXES))
    m["player_features rows"] = sum(1 for _ in iter_jsonl(PF_NEW))
    m["player_features_v5 rows"] = sum(1 for _ in iter_jsonl(PF_V5))
    m["cbbdata arena teams"] = len(pd.read_parquet(ARENAS, columns=["espn_id"]))
    out = {}
    for k, plan in PLANNING_COUNTS.items():
        meas = int(m.get(k, 0))
        out[k] = {"planning": plan, "measured": meas, "off_more_than_2pct": abs(meas - plan) > 0.02 * plan}
    return out


def cmd_build(args: argparse.Namespace) -> int:
    t0 = time.time()
    seasons = tuple(sorted({int(s) for s in (args.seasons or COHORT_SEASONS)}))
    if any(s >= lc.LOCK_SEASON_MIN for s in seasons) or any(s not in COHORT_SEASONS for s in seasons):
        raise SystemExit(f"cohort seasons are {COHORT_SEASONS}; 2027 is sealed")
    code_sha = {
        "build_library.py": lc.sha256_file(Path(__file__)),
        "lab_common.py": lc.sha256_file(HERE / "lab_common.py"),
    }
    cache = LAB_DATA / "cache" / (code_sha["build_library.py"][:10] + code_sha["lab_common.py"][:6])
    cache.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    print("loading inputs ...", flush=True)
    events = load_events(digests)
    boxes = load_team_boxes(digests)
    pboxes = load_player_boxes(digests, LAB_DATA / "cache")
    lines = load_lines(digests)
    served = load_served(digests)
    pf = load_player_features(digests)
    arenas = load_arenas(digests)
    print(
        f"  events {len(events)} boxes {len(boxes)} player boxes {len(pboxes)} lines {len(lines)} "
        f"served {len(served)} pf {len(pf)} arenas {len(arenas)} ({time.time() - t0:.0f}s)",
        flush=True,
    )
    rule = orb_tov_rule(boxes, pboxes)
    gate = shooting_gate(events, pboxes, COHORT_SEASONS)
    by_season: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for e in events.values():
        by_season[e["season"]].append(e)
    finals: dict[int, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    cohort_counts: dict[str, Any] = {}
    orb_sources: dict[str, dict[str, int]] = {}
    need = max(seasons)
    for s in range(FIRST_HISTORY_SEASON, need + 1):
        fpk = cache / f"finals_{s}.pkl"
        rpk = cache / f"rows_{s}.pkl"
        need_rows = s in seasons
        finals_ready = fpk.exists() or s > LAST_FINALS_SEASON
        if finals_ready and (not need_rows or rpk.exists()):
            finals[s] = pickle.loads(fpk.read_bytes()) if s <= LAST_FINALS_SEASON else None
            if need_rows:
                obj = pickle.loads(rpk.read_bytes())
                all_rows.extend(obj["rows"])
                cohort_counts[str(s)] = obj["counts"]
                orb_sources[str(s)] = obj["orb"]
            continue
        S = Season(s, by_season.get(s, []), boxes, pboxes, rule)
        orb_sources[str(s)] = dict(S.orb_source)
        if need_rows:
            cohort = []
            cnt = Counter()
            for i_g, x in enumerate(S.games):
                cnt["d1_vs_d1_completed"] += 1
                sv, ln = served.get(x["eid"]), lines.get(x["eid"])
                if sv is None:
                    continue
                cnt["with_served"] += 1
                if ln is None:
                    continue
                cnt["with_served_and_line"] += 1
                pb = pboxes.get(x["eid"])
                ident = {
                    "event_id": x["eid"],
                    "season": s,
                    "game_date": x["day"],
                    "start_utc": x["start"],
                    "home_team_id": x["home"]["team"],
                    "away_team_id": x["away"]["team"],
                    "home_team": x["home"]["name"],
                    "away_team": x["away"]["name"],
                    "home_conf_id": x["home"]["conf"],
                    "away_conf_id": x["away"]["conf"],
                    "neutral": x["neutral"],
                    "src_box_both": bool(S.box_ok[i_g]),
                    "src_player_both": bool(pb and pb.get("home") and pb.get("away")),
                    **ln,
                    **sv,
                }
                cohort.append(
                    {
                        "eid": x["eid"],
                        "day": x["day"],
                        "home": x["home"]["team"],
                        "away": x["away"]["team"],
                        "neutral": x["neutral"],
                        "conf_game": x["conf_game"],
                        "identity": ident,
                    }
                )
            cb = load_cbbd(s)
            polls_ok = bool(cb["polls"])
            rows = build_season_rows(S, cohort, finals.get(s - 1), finals.get(s - 2), pf, arenas, cb)
            for r in rows:
                r["src_poll"] = polls_ok
            cnt["rows"] = len(rows)
            cohort_counts[str(s)] = dict(cnt)
            rpk.write_bytes(pickle.dumps({"rows": rows, "counts": dict(cnt), "orb": dict(S.orb_source)}))
            all_rows.extend(rows)
            print(f"  season {s}: {len(rows)} rows ({time.time() - t0:.0f}s)", flush=True)
        if s <= LAST_FINALS_SEASON:
            finals[s] = season_finals(S, finals.get(s - 1))
            fpk.write_bytes(pickle.dumps(finals[s]))
        else:
            finals[s] = None
    df = pd.DataFrame(all_rows)
    lc.assert_outcome_free(df.columns)
    df = df.sort_values(["game_date", "event_id"]).reset_index(drop=True)
    feature_cols = []
    for grp, prefixes in GROUP_PREFIXES.items():
        cols = [c for c in df.columns if c.startswith(prefixes) and not c.endswith(("_known",))]
        cols = [c for c in cols if not c.startswith("n15_team_mapped")]
        feature_cols.extend(cols)
        df[f"miss_{grp}"] = df[cols].isna().any(axis=1).astype(float) if cols else 1.0
    LAB_DATA.mkdir(parents=True, exist_ok=True)
    out = LIBRARY if not args.out else Path(args.out).resolve()
    df.to_parquet(out, index=False)
    null_rates = {
        c: {
            str(s): round(float(df.loc[df["season"] == s, c].isna().mean()), 4)
            for s in sorted(df["season"].unique())
        }
        for c in feature_cols
    }
    coverage = _coverage(df)
    for s, g in gate.items():
        if s in coverage["player_box"] and not g["gate_pass"]:
            coverage["player_box"][s] = 0.0  # a failed hard gate counts as the source being absent
    # N6/N13 read per-player lists only from complete sides: the season's complete-side share is their source
    coverage["player_list_complete"] = {
        s: g["complete_player_list_share"] for s, g in gate.items() if s in coverage["player_box"]
    }
    manifest = {
        "id": "ncaab-feature-lab-261127-library",
        "built_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "outcome_free": True,
        "operator_rules": OPERATOR_RULES,
        "library_path": str(out.relative_to(REPO)).replace("\\", "/"),
        "library_sha256": lc.sha256_file(out),
        "library_rows": len(df),
        "rows_by_season": {str(k): int(v) for k, v in df["season"].value_counts().sort_index().items()},
        "cohort_counts": cohort_counts,
        "columns": list(df.columns),
        "feature_columns": feature_cols,
        "code_sha256": code_sha,
        "input_sha256": digests,
        "orb_tov_rule": rule,
        "orb_tov_sources_by_season": orb_sources,
        "shooting_gate": gate,
        "coverage": coverage,
        "null_rates": null_rates,
        "input_counts_planning_vs_measured": input_counts(),
        "runtime_seconds": round(time.time() - t0, 1),
        "untracked_dependency": str(SERVED_CONF.relative_to(REPO)).replace("\\", "/")
        + " is another session's UNTRACKED file (2019/2020/2022 served baseline); sha recorded above",
    }
    if MANIFEST.exists() and not args.out:
        old = json.loads(MANIFEST.read_text(encoding="utf-8"))
        manifest["rule_sha256"] = old.get("rule_sha256")
    if not args.out:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: manifest[k]
                for k in (
                    "library_rows",
                    "rows_by_season",
                    "coverage",
                    "shooting_gate",
                    "orb_tov_rule",
                    "runtime_seconds",
                )
            },
            indent=1,
        )
    )
    return 0


# ============================================================================================ rule
OPERATOR_RULES = [
    (
        "OPERATOR HARD RULE 2026-11-27: no testing on settled 2026-27 games. Never read, join, print or score "
        "results, margins, totals, settled status or graded outcomes of any 2026-27 game, from any source, in any "
        "script, test, fixture or report. Every fit, screen, holdout and outcome-based statistic uses seasons "
        "before 2026-27 only. 2026-27 data is used only for outcome-free inventory (row counts, coverage dates) "
        "and for Polymarket pre-start bid/ask prices (price assumption). Any step needing 2026-27 outcomes is "
        "skipped with 'not run: operator rule, no tests on settled 2026-27 games'."
    ),
    "Protocol 261120 seal: season year 2027 (2026-27) is sealed; OUTCOME_JOIN_2027 = no.",
    (
        "Task 1 is outcome-free: no target-game outcome is read or joined before this rule and its sha256 are "
        "committed."
    ),
]


SIDES = ("h", "a")
SOURCES_BY_GROUP = {
    "V1": ["box"],
    "V2": ["box"],
    "V3": [],
    "V4": [],
    "V5": [],
    "V6": ["box"],
    "V7": [],
    "V8": ["arena"],
    "V9": ["pit_player_features"],
    "V10": [],
    "N1": ["box"],
    "N2": ["box"],
    "N3": ["box"],
    "N4": ["box", "player_box"],
    "N5": ["box"],
    "N6": ["player_box", "player_list_complete"],
    "N7": ["pit_player_features"],
    "N8": ["pit_player_features"],
    "N9": [],
    "N10": [],
    "N11": ["arena"],
    "N12": ["pit_player_features"],
    "N13": ["player_box", "player_list_complete", "cbbd_roster"],
    "N15": ["cbbd_ap_poll", "cbbd_roster"],
}
COVERAGE_MIN = 0.90


def design_columns(rule: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Expanded library columns of every candidate per market (paired stems -> _h and _a; + miss_<group>)."""
    out: dict[str, dict[str, Any]] = {}
    for fam, spec in rule["families"].items():
        if fam == "V10":
            continue
        per: dict[str, Any] = {}
        for gv, cols in spec["grid"].items():
            for m in spec["markets"]:
                if "paired" in cols:
                    c = [f"{s}_{x}" for s in cols["paired"] for x in SIDES]
                else:
                    c = list(cols[m])
                per.setdefault(m, {})[gv] = [*c, f"miss_{fam}"]
        out[fam] = per
    for g, spec in rule["groups"].items():
        c = [f"{s}_{x}" for s in spec.get("paired", []) for x in SIDES] + list(spec.get("game", []))
        out[g] = {m: [*c, f"miss_{g}"] for m in ("spread", "total")}
    return out


def assert_columns_exist(rule: dict[str, Any], columns: Iterable[str]) -> None:
    have = set(columns)
    missing = sorted(
        {
            c
            for per in rule["design_columns"].values()
            for grids in per.values()
            for cols in (grids.values() if isinstance(grids, dict) else [grids])
            for c in cols
        }
        - have
    )
    if missing:
        raise SystemExit(f"rule names library columns that do not exist: {missing}")


def _paired(stem: str) -> list[str]:
    return [f"{stem}_{s}" for s in SIDES]


def family_spec() -> dict[str, Any]:
    """Improved-existing ladder V1-V10: exact grids and the library columns of each grid value."""
    pm = "prediction minus baseline (target a: served; target b: closing line)"
    adj = "adjustment used as-is"
    return {
        "V1": {
            "title": "opponent adjustment: ridge AdjO/AdjD per 100 poss with home term, season to date",
            "markets": ["spread", "total"],
            "transform": pm,
            "grid": {
                f"lam{int(lam)}": {"spread": [f"v1_l{int(lam)}_margin"], "total": [f"v1_l{int(lam)}_total"]}
                for lam in LAMBDAS_V1
            },
            "descriptive_comparators": ["raw_avg_margin", "raw_avg_total", "served v7 (rg ridge) itself"],
        },
        "V2": {
            "title": "recency weighting, half-life in team games (base lambda 3)",
            "markets": ["spread", "total"],
            "transform": pm,
            "grid": {"flat": {"spread": ["v1_l3_margin"], "total": ["v1_l3_total"]}}
            | {
                f"hl{int(h)}": {"spread": [f"v2_h{int(h)}_margin"], "total": [f"v2_h{int(h)}_total"]}
                for h in HALF_LIVES
            },
        },
        "V3": {
            "title": "margin handling: winsorised margins and Huber rating vs raw (margin ridge, lambda 3)",
            "markets": ["spread"],
            "transform": pm,
            "grid": {k: {"spread": [f"v3_{k}_margin"]} for k in ("raw", "w15", "w20", "w25", "huber")},
        },
        "V4": {
            "title": "EB shrink n/(n+k) toward the as-of conference prior (prior-season ratings)",
            "markets": ["spread", "total"],
            "transform": pm,
            "grid": {
                f"k{int(k)}": {"spread": [f"v4_k{int(k)}_margin"], "total": [f"v4_k{int(k)}_total"]}
                for k in V4_K
            },
        },
        "V5": {
            "title": "team-specific home court, EB-shrunk (k home games), v6 altitude kept in served",
            "markets": ["spread"],
            "transform": adj,
            "grid": {f"k{int(k)}": {"spread": [f"v5_k{int(k)}_hca_dev"]} for k in V5_K},
        },
        "V6": {
            "title": "tempo-adjusted totals: projected possessions x adjusted efficiencies",
            "markets": ["total"],
            "transform": pm,
            "grid": {b: {"total": [f"v6t_{b}_total"]} for b in ("mean", "h60")},
        },
        "V7": {
            "title": "regression to the mean: 3P% (off and def) and FT% EB-shrunk, expected-points correction",
            "markets": ["spread", "total"],
            "transform": adj,
            "grid": {
                f"m3_{int(a)}_mft_{int(b)}": {
                    "spread": [f"v7r_3p_m{int(a)}_margin", f"v7r_ft_m{int(b)}_margin"],
                    "total": [f"v7r_3p_m{int(a)}_total", f"v7r_ft_m{int(b)}_total"],
                }
                for a in V7_M3
                for b in V7_MFT
            },
        },
        "V8": {
            "title": "rest buckets, travel-km buckets and time-zone change (vs 1m8 linear rest_diff)",
            "markets": ["spread", "total"],
            "transform": "paired columns: spread = home - away, total = home + away",
            "grid": {
                "single": {
                    "paired": [f"v8_rest_b{b}" for b in range(1, len(REST_CUTS) + 1)]
                    + [f"v8_travel_b{b}" for b in range(1, len(TRAVEL_CUTS) + 1)]
                    + ["n11_tz_change"]
                }
            },
        },
        "V9": {
            "title": "cross-season carry: prior final rating x returning+transfer-in minutes, decay g0/(n+g0)",
            "markets": ["spread", "total"],
            "transform": pm,
            "grid": {"single": {"spread": ["v9_margin"], "total": ["v9_total"]}},
        },
        "V10": {
            "title": "final-probability calibration (isotonic, beta) fit on train-window served probabilities",
            "markets": ["spread", "total", "moneyline"],
            "targets": ["a"],
            "grid": {"isotonic": {}, "beta": {}},
            "probabilities": {
                "spread": "P(home covers closing line) from served mu/scale/dist",
                "total": "P(over closing total) from served mu_total/scale_total/dist_total",
                "moneyline": "v7m: P(margin >= 1) = 1 - F((0.5 - mu)/scale) under served dist "
                "(grader.p_home_from_margin)",
            },
        },
    }


def group_spec() -> dict[str, Any]:
    st = ("efg", "tov", "orb", "ftr")
    return {
        "N1": {
            "title": "four factors, offense (opponent-adjusted ridge, lambda 3)",
            "status": "NEW",
            "paired": [f"n1_{s}_o" for s in st],
        },
        "N2": {
            "title": "four factors, defense (opponent-adjusted ridge, lambda 3)",
            "status": "NEW",
            "paired": [f"n2_{s}_d" for s in st],
        },
        "N3": {
            "title": "shot profile: 3PA rate and FT points share, offense and defense (adjusted)",
            "status": "NEW",
            "paired": ["n3_par3_o", "n3_par3_d", "n3_ftpts_o", "n3_ftpts_d"],
        },
        "N4": {
            "title": "defensive style: steals, blocks, fouls per opponent possession / 2PA (adjusted)",
            "status": "NEW",
            "paired": ["n4_stl", "n4_blk", "n4_pf"],
        },
        "N5": {
            "title": "pace mismatch",
            "status": "IMPROVED (1m8 tempo_adj charged)",
            "game": ["n5_tempo_absdiff", "n5_slow_share"],
        },
        "N6": {
            "title": "roster structure",
            "status": "NEW",
            "paired": ["n6_bench_share", "n6_min_hhi", "n6_top_usage", "n6_star_dep", "n6_top5_min_share"],
        },
        "N7": {
            "title": "P1 availability",
            "status": "ALREADY-TESTED",
            "paired": [f"n7_{f}" for f in PF_FIELDS[:5]],
        },
        "N8": {
            "title": "P2 continuity, returning minutes, transfer-in",
            "status": "ALREADY-TESTED",
            "paired": [f"n8_{f}" for f in PF_FIELDS[5:]],
        },
        "N9": {
            "title": "form and consistency",
            "status": "NEW",
            "paired": ["n9_ewma_minus_mean", "n9_margin_sd", "n9_close_luck", "n9_sos5"],
        },
        "N10": {
            "title": "splits and context",
            "status": "NEW",
            "paired": ["n10_homeaway_split"],
            "game": ["n10_neutral_x_v1", "n10_conf_game"],
        },
        "N11": {
            "title": "schedule and travel",
            "status": "NEW",
            "paired": ["n11_games_last7", "n11_travel_km", "n11_elev_diff", "n11_tz_change"],
        },
        "N12": {
            "title": "early-season internal prior: prior final rating x returning share",
            "status": "NEW form; reuses P2's returning-minutes input on P2's early window, so P2's prior K is "
            "charged",
            "paired": ["n12_prior_ret", "n12_prior_ret_tot"],
            "rows": "early28 == True only",
        },
        "N13": {
            "title": "roster attributes: minutes-weighted height and seasons-with-program (CBBD roster)",
            "status": "NEW (conditional)",
            "paired": ["n13_height", "n13_tenure"],
            "note": "class/experience proper is DATA-GAP: CBBD startSeason is per program, not career",
        },
        "N15": {
            "title": "external poll: AP Top 25 points as of the latest poll strictly before game day (CBBD)",
            "status": "NEW (conditional)",
            "paired": ["n15_ap_points", "n15_ap_ranked"],
        },
    }


GROUP_TRANSFORM = (
    "paired columns (_h, _a): spread = home - away, total = home + away; game-level columns as-is"
)


PRIOR_GRIDS = {
    "V1": ["261120 C1_ppp_adjusted NOT_ELIGIBLE", "261120 C2_ppp_into_v7 NOT_ELIGIBLE"],
    "V3": ["261120 B2_target_cap NOT_ELIGIBLE"],
    "V6": ["261121 T1_tempo_eff_total NOT_ELIGIBLE", "261121 T2_total_combiner NOT_ELIGIBLE"],
    "V8": ["1m8 ncaab-residual-rule-1 (rest_diff) NO PICK"],
    "V9": ["261120 D1_prior_regression NOT_ELIGIBLE", "261120 P2_returning_production_early NOT_ELIGIBLE"],
    "V10": [
        "261120 B1_scale_linear_mu NOT_ELIGIBLE",
        "261120 B3_early_scale_floor NOT_ELIGIBLE",
        "261121 T3_total_scale NOT_ELIGIBLE",
        "261120 A_ml_w0 CONFIRMED (is v7m)",
    ],
    "N5": ["1m8 ncaab-residual-rule-1 (tempo_adj) NO PICK"],
    "N7": ["261120 P1_player_availability DEV_ELIGIBLE then CONFIRMED on 2018-2020+2022 (edge False)"],
    "N8": ["261120 P2_returning_production_early NOT_ELIGIBLE"],
    "N12": ["261120 P2_returning_production_early NOT_ELIGIBLE (same returning-minutes input, early window)"],
}
PRIOR_K = {"1m8": {"spread": 9, "total": 9}, "261120": {"spread": 21, "total": 20, "moneyline": 14}}


def _prior_k(grids: list[str], market: str) -> int:
    k = 0
    if any(g.startswith("1m8") for g in grids):
        k += PRIOR_K["1m8"].get(market, 0)
    if any(g.startswith(("261120", "261121")) for g in grids):
        k += PRIOR_K["261120"].get(market, 0)
    return k


def enumerate_candidates(rule: dict[str, Any]) -> list[dict[str, Any]]:
    """Every screen test: (target, market, candidate). Joint models J1/J2 per market and target."""
    out = []
    groups = [g for g in rule["groups"] if not g.startswith("_")]
    for target in ("a", "b"):
        for fam, spec in rule["families"].items():
            if target not in spec.get("targets", ["a", "b"]):
                continue
            for m in spec["markets"]:
                out.append({"target": target, "market": m, "candidate": fam})
        for g in groups:
            for m in ("spread", "total"):
                out.append({"target": target, "market": m, "candidate": g})
        for j in ("J1", "J2"):
            for m in ("spread", "total"):
                out.append({"target": target, "market": m, "candidate": j})
    return out


def assert_k_counts(rule: dict[str, Any]) -> None:
    c = enumerate_candidates(rule)
    n_a = sum(1 for x in c if x["target"] == "a")
    n_b = sum(1 for x in c if x["target"] == "b")
    n_cond = sum(1 for g in rule["groups"] if g in ("N13", "N14", "N15"))
    core_fam = {"V1": 2, "V2": 2, "V3": 1, "V4": 2, "V5": 1, "V6": 1, "V7": 2, "V8": 2, "V9": 2}
    lost_b = sum(v for f, v in core_fam.items() if f not in rule["families"])
    lost_b += 2 * sum(1 for g in [f"N{i}" for i in range(1, 13)] if g not in rule["groups"])
    lost_a = lost_b + (3 if "V10" not in rule["families"] else 0)
    assert n_b == 43 - lost_b + 2 * n_cond, (n_b, n_cond, lost_b)
    assert n_a == 46 - lost_a + 2 * n_cond, (n_a, n_cond, lost_a)
    k = rule["multiplicity"]
    assert k["screen_tests_target_a"] == n_a and k["screen_tests_target_b"] == n_b
    assert k["screen_tests_total"] == n_a + n_b
    assert k["k_holdout"] == 15


def build_rule(
    manifest: dict[str, Any],
    price: dict[str, Any],
    vs: str,
    hs: str,
    n_dates: int,
    split_counts: dict[str, int],
    operator_rules: list[str],
) -> dict[str, Any]:
    cov = manifest["coverage"]
    groups = group_spec()
    fams = family_spec()
    restrictions: dict[str, Any] = {}
    dropped: dict[str, str] = {
        "N14": "DATA-GAP: CBBD /coaches returned HTTP 404 on the single probe; ESPN coach is current-season only"
    }
    seasons = sorted(manifest["rows_by_season"])
    for g, srcs in SOURCES_BY_GROUP.items():
        if not srcs:
            restrictions[g] = {"seasons": [int(s) for s in seasons], "reason": "scoreboard-only inputs"}
            continue
        ok = [s for s in seasons if all(cov[src].get(s, 0.0) >= COVERAGE_MIN for src in srcs)]
        restrictions[g] = {
            "seasons": [int(s) for s in ok],
            "failing": {s: {src: cov[src].get(s) for src in srcs} for s in seasons if s not in ok},
        }
        if not ok:
            dropped[g] = f"no cohort season with source coverage >= {COVERAGE_MIN} for {srcs}"
    for g in list(dropped):
        groups.pop(g, None)
        fams.pop(g, None)
    for g, grids in PRIOR_GRIDS.items():
        target = fams.get(g) or groups.get(g)
        if target is not None:
            target["prior_grids_charged"] = grids
            target["prior_k_by_market"] = {m: _prior_k(grids, m) for m in ("spread", "total", "moneyline")}
    # joint models contain every retained group, so they carry the union of the groups' prior reads
    joint_grids = sorted({x for g in groups for x in PRIOR_GRIDS.get(g, [])})
    joint_k = {m: _prior_k(joint_grids, m) for m in ("spread", "total", "moneyline")}
    n_cond = sum(1 for g in groups if g in ("N13", "N14", "N15"))
    mk = price["markets"]
    rule: dict[str, Any] = {
        "id": "ncaab-feature-lab-rule-1",
        "quick_task": "261127-2zu",
        "operator_rules": operator_rules,
        "research_only": "no serving change, no promotion, no calibrator change; runtime root read-only",
        "library": {
            "path": manifest["library_path"],
            "sha256": manifest["library_sha256"],
            "manifest": "outputs/ncaab/feature_lab_261127/library_manifest.json",
            "rows_by_season": manifest["rows_by_season"],
        },
        "cohort": {
            "definition": "completed D1-vs-D1 games of season years 2019, 2020, 2022-2026 with a served baseline "
            "row and a rule-1 ESPN closing line (main archive first, then backfill_261120)",
            "seasons": list(COHORT_SEASONS),
            "burn_in_only": [2017, 2018],
            "history_only": [2021],
            "excluded_sealed": [2027],
            "d1_definition": f"team with >= {D1_MIN_GAMES} completed scoreboard games in the season",
            "outcome_join": "Task 2 only: final scores from the scoreboard archives by event_id; any season >= "
            "2027 or Eastern date >= 2026-07-01 refused before a score is read",
        },
        "split": {
            "method": "60/20/20 on complete Eastern dates of the cohort (validation.chronological_split semantics)",
            "validation_start": vs,
            "holdout_start": hs,
            "n_dates": n_dates,
            "rows": split_counts,
            "train": f"game_date < {vs}",
            "validation": f"{vs} <= game_date < {hs}",
            "holdout": f"game_date >= {hs} (locked, touched once; unscored for this rule but NOT unread: earlier "
            "grids read 2024-25/2025-26)",
        },
        "targets": {
            "a": {
                "spread": "actual home margin - served_mu_margin",
                "total": "actual total - served_mu_total",
                "moneyline": "home win vs v7m probability",
                "totals_restriction": "served totals exist for 2023-2026 only, so target (a) total uses those "
                "seasons only",
            },
            "b": {"spread": "actual home margin - line_spread_home", "total": "actual total - line_total"},
        },
        "baselines": {
            "a": "served numbers (v7 spread, v6 total via v7_served_export mu_total, v7m moneyline); 2019/2020/2022 "
            "spread from confirmation_v5_preds mu_v7",
            "b": "line-only: closing line plus the train-window mean residual",
        },
        "families": fams,
        "groups": groups,
        "group_transform": GROUP_TRANSFORM,
        "row_eligibility": {
            "a_spread": "served_mu_margin, served_scale_margin, served_dist and line_spread_home non-null (line for "
            "cover Brier); all cohort seasons",
            "a_total": "served_mu_total, served_scale_total, served_dist_total and line_total non-null; seasons "
            "2023-2026 only",
            "a_moneyline": "served_mu_margin, served_scale_margin, served_dist non-null",
            "b_spread": "line_spread_home non-null",
            "b_total": "line_total non-null",
            "group_seasons": "a candidate is fit and scored only on rows of its coverage_restrictions seasons; N12 "
            "only on early28 rows; outcome nulls (incomplete game) are excluded in Task 2",
        },
        "joint": {
            "J1": "ridge over the union of every retained N-group design column (+ missing indicators)",
            "J2": "HistGradientBoostingRegressor over the same columns, fixed hyperparameters below",
            "markets": ["spread", "total"],
            "prior_grids_charged": joint_grids,
            "prior_k_by_market": joint_k,
        },
        "dropped_before_pin": dropped,
        "coverage_rule": f"source data present (box / player file / P1-P2 row / arena / CBBD roster / AP poll) for "
        f">= {COVERAGE_MIN:.0%} of cohort games in a season; structural nulls never count; a group "
        "failing a season is restricted to the passing seasons, failing all is dropped",
        "coverage_restrictions": restrictions,
        "coverage_measured": cov,
        "fixed_definitions": {
            "lambda_base": LAM_BASE,
            "huber_delta": HUBER_DELTA,
            "v9_g0": V9_G0,
            "n9_ewma_half_life_games": N9_EWMA_HL,
            "n9_close_game_abs_margin": N9_CLOSE,
            "n9_close_luck_prior_games": N9_CLOSE_M,
            "rest_buckets": "0-1 | 2 | 3 | 4-6 | 7+ days; no previous game -> 7+",
            "travel_buckets_km": "<300 | 300-1000 | 1000-2000 | >2000; neutral floor -> null (no venue data)",
            "time_zone": "round(longitude / 15) difference, game arena vs own arena (approximation)",
            "v4_conference_prior": "mean prior-season final margin-ridge rating (and points O/D) of the team's "
            "CURRENT conference members",
            "v5_home_residuals": "home-game residuals vs that season's final margin-ridge ratings, two completed "
            "prior seasons, EB toward the mean prior league home edge",
            "prior_season_for_2022": "2021 (history-only season) supplies 2022's prior-season ratings",
            "high_major": f"conference in the top {HIGH_MAJOR_TOP} by prior-season mean final margin rating",
            "orb_tov": manifest["orb_tov_rule"],
            "player_box_gate": {
                "rule": "scoreboard FGA/FTA/points vs the player-box team totals block, mismatch <= 1% per season; "
                "a failing season counts as player_box coverage 0. Steals/blocks/fouls from the totals block; "
                "per-player lists (N6, N13) only from sides whose sums equal the totals block",
                "measured": manifest["shooting_gate"],
            },
            "n13_min_matched_minutes_share": N13_MIN_MATCHED,
            "possessions": "FGA - ORB + TOV + 0.44 FTA averaged over both teams; box kept if 45 <= poss <= 110",
        },
        "preprocessing": {
            "z_score": "train-window mean and SD only (never validation or holdout)",
            "missing": "null -> train mean (0 after z-scoring) plus the group's miss_<group> indicator column",
            "fit": "every coefficient, scaler and imputation mean fit on the train window only",
        },
        "estimators": {
            "ridge": {
                "alpha_grid": [1, 10, 100, 1000],
                "selection": "validation primary metric",
                "intercept": True,
            },
            "gbm": {
                "class": "sklearn HistGradientBoostingRegressor",
                "max_depth": 3,
                "max_iter": 200,
                "learning_rate": 0.05,
                "min_samples_leaf": 200,
                "l2_regularization": 1.0,
                "random_state": 17,
                "early_stopping": False,
            },
            "v10": {
                "isotonic": "sklearn IsotonicRegression(out_of_bounds='clip')",
                "beta": "logistic regression on [ln p, -ln(1-p)] (beta calibration)",
            },
            "grid_selection": "each family's grid value chosen on validation only",
        },
        "betting": {
            "bet_threshold_grid_points": [0.5, 1.0, 1.5, 2.0],
            "threshold_selection": "validation fee-netted ROI at the pinned taker price, among thresholds with >= "
            "200 validation bets; ties -> larger threshold; none qualifies -> 2.0",
            "side": "|adjusted prediction - line| >= threshold, side = sign; pushes excluded",
            "roi": "per unit staked at the pinned taker price p: win +(1/p - 1), loss -1",
        },
        "price": {
            "source": price["source"],
            "selection": price["selection"],
            "taker_price_cents": {m: mk[m]["taker_price_cents"] for m in mk},
            "ask_median_cents": {m: mk[m]["ask_median_cents"] for m in mk},
            "ask_p75_cents": {m: mk[m]["ask_p75_cents"] for m in mk},
            "maker_reference_cents": {m: mk[m]["maker_reference_cents"] for m in mk},
            "maker_fee_cents": 0.0,
            "taker_fee": "0.07 * p * (1 - p) (auto_buyer_ledger.taker_fee_per_share)",
            "n_sides": {m: mk[m]["n_sides"] for m in mk},
            "format": "prices in cents or percent only; no American odds",
        },
        "screen": {
            "metrics_a": "MAE, RMSE of margin/total; cover Brier and log loss at the closing line (served scale "
            "and dist shifted by the adjustment); moneyline Brier and log loss for spread-market "
            "candidates and V10",
            "metrics_b": "MSE delta and OLS slope of (actual - line) on the prediction; cover Brier; side record at "
            "the chosen threshold (pushes excluded); fee-netted ROI at the taker price + maker reference",
            "primary_metric": {
                "a_spread": "MAE improvement (V10: cover Brier improvement)",
                "a_total": "MAE improvement (V10: over Brier improvement)",
                "a_moneyline": "moneyline Brier improvement (V10-moneyline and every spread-market "
                "candidate re-scored on moneyline Brier; same fit, not a new test)",
                "b": "MSE delta vs line-only",
            },
            "ci": "day-clustered bootstrap 95%, 4000 resamples, seed 17",
            "holm": "Holm-adjusted p over all screen tests (reported; no verdict from the screen)",
            "subgroups_descriptive": [
                "early28 (within 28 days of the season opener)",
                "tier_pair (HH / HL / LL)",
            ],
            "per_season_splits": True,
        },
        "shortlist": {
            "rule": "per (target, market) cell at most 3 candidates whose plain 95% validation lower bound of the "
            "primary-metric improvement is > 0, ranked by validation point improvement of the primary metric",
            "ranking": {
                "a_moneyline": "validation point improvement (moneyline Brier)",
                "b_spread": "validation point improvement (MSE delta vs line-only)",
                "b_total": "validation point improvement (MSE delta vs line-only)",
                "a_spread": "mixed cell (MAE for mean adjusters, cover Brier for V10): ranked by validation "
                "improvement divided by its day-clustered bootstrap SE",
                "a_total": "mixed cell (MAE for mean adjusters, over Brier for V10): ranked by validation "
                "improvement divided by its day-clustered bootstrap SE",
                "ties": "fewer design columns first, then candidate id",
            },
            "cells": {"a": ["spread", "total", "moneyline"], "b": ["spread", "total"]},
            "max": 15,
        },
        "holdout": {
            "touched": "once; one read_log.jsonl line with the rule sha and shortlist before scoring",
            "k_holdout": 15,
            "alpha_one_sided": "0.05 / 15 (fixed denominator even if fewer are shortlisted); ALREADY-TESTED "
            "candidates use 0.05 / (15 + prior K of their market), and so do the joint models J1/J2 (their columns "
            "include ALREADY-TESTED groups: joint.prior_k_by_market)",
            "bootstrap": {"resamples": 4000, "cluster": "game_date", "seed": 17},
            "a_pass": "IMPROVES-MODEL iff the K-adjusted lower bound of the MAE improvement OR the cover-Brier "
            "improvement (moneyline cell: moneyline Brier) vs the served number is > 0",
            "b_pass": "GO-PROVISIONAL iff the K-adjusted lower bounds of BOTH the fee-netted ROI at the pinned "
            "taker price AND the MSE delta vs line-only are > 0",
            "any_go_is_provisional": "confirmation needs the sealed 2026-27 forward check (not before 2027-04-15 "
            "without an operator go-ahead)",
        },
        "multiplicity": {
            "screen_tests_target_a": None,
            "screen_tests_target_b": None,
            "screen_tests_total": None,
            "conditional_groups_retained": n_cond,
            "screen_plan_core": 89,
            "screen_plan_max": 99,
            "k_holdout": 15,
            "phase_verdict_tests": 21,
            "prior_reads_charged": {
                "1m8": "ncaab-residual-rule-1 K 9 per market",
                "261120": "K 21 spread / 20 total / 14 moneyline",
            },
        },
        "no_go": [
            (
                "Target (b) is NO-GO unless a shortlisted candidate's holdout K_h-adjusted (alpha 0.05/15) lower bound "
                "is above 0 for BOTH the fee-netted ROI at the pinned taker price AND the MSE delta vs line-only."
            ),
            (
                "Target (a) is NO-IMPROVEMENT unless the holdout K_h-adjusted lower bound of the MAE or cover-Brier "
                "improvement vs the served number is above 0."
            ),
            (
                "Never a pass: a positive point estimate; a validation-only pass; a subgroup-only pass; a pass on a "
                "re-read after any rule edit; an ALREADY-TESTED group passing without its prior K charged; any result "
                "built on a feature whose coverage rule was changed after outcomes were seen."
            ),
            "Any first-sighting ROI on 2026-27 rows: not run: operator rule, no tests on settled 2026-27 games.",
        ],
        "caveats": [
            "served v7 fit seasons 2023-2024 are in-sample for v7",
            "served v6 total uses the market line as an input",
            "2019-2022 lines (backfill_261120) include projection providers (numberfire, teamrankings)",
            "arena coordinates and elevation are today's arenas applied to the past",
            "2019/2020/2022 served baseline reads another session's untracked confirmation_v5_preds.jsonl",
            (
                "2019, 2020 and 2022 are TRAINING rows here; that spends the protocol 261120 addendum-v2 "
                "confirmation window for related candidates (seal conflict for the operator)"
            ),
            "ORB/TOV for seasons without a team box follow orb_tov (era caveat)",
            (
                "player-box per-player lists miss a player on 7-9% of 2019-2023 sides; N6/N13 use complete sides only; "
                "the P1/P2 feature files (N7, N8, V9, N12) were built from the same lists"
            ),
            (
                "served scale_margin: 2019-2022 and 2025-2026 rows carry the frozen v7 bucket scales; 2023-2024 export "
                "rows carry fold-specific bucket scales"
            ),
        ],
    }
    cands = enumerate_candidates(rule)
    rule["screen_candidates"] = [f"{x['target']}:{x['market']}:{x['candidate']}" for x in cands]
    mult = rule["multiplicity"]
    mult["screen_tests_target_a"] = sum(1 for x in cands if x["target"] == "a")
    mult["screen_tests_target_b"] = sum(1 for x in cands if x["target"] == "b")
    mult["screen_tests_total"] = len(cands)
    rule["design_columns"] = design_columns(rule)
    return rule


def cmd_pin(args: argparse.Namespace) -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if lc.sha256_file(REPO / manifest["library_path"]) != manifest["library_sha256"]:
        raise SystemExit("library sha256 differs from the manifest; rebuild before pinning")
    price = json.loads(PRICE_FILE.read_text(encoding="utf-8"))
    df = pd.read_parquet(REPO / manifest["library_path"], columns=["game_date", "season"])
    vs, hs, n_dates = lc.complete_date_split(df["game_date"])
    split_counts = Counter(lc.cohort_of(d, vs, hs) for d in df["game_date"])
    rule = build_rule(manifest, price, vs, hs, n_dates, dict(split_counts), OPERATOR_RULES)
    assert_k_counts(rule)
    assert_columns_exist(rule, manifest["columns"])
    RULE_PATH.write_text(
        json.dumps(rule, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    sha = lc.canonical_sha256(rule)
    RULE_SHA_PATH.write_text(f"{sha}  rule_feature_lab_261127.json\n", encoding="utf-8")
    manifest["rule_sha256"] = sha
    MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"rule_sha256": sha, "split": rule["split"], "k": rule["multiplicity"]}, indent=1))
    return 0


def cmd_verify_pin(_args: argparse.Namespace) -> int:
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    sha = lc.canonical_sha256(rule)
    stamp = RULE_SHA_PATH.read_text(encoding="utf-8").split()[0]
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    ok = sha == stamp == manifest.get("rule_sha256") and rule.get("library", {}).get(
        "sha256"
    ) == manifest.get("library_sha256")
    print(json.dumps({"recomputed": sha, "stamp": stamp, "manifest": manifest.get("rule_sha256"), "ok": ok}))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("price")
    p.add_argument("--runtime-root")
    p = sub.add_parser("fetch-ext")
    p.add_argument("--max-calls", default=14, type=int)
    p = sub.add_parser("build")
    p.add_argument("--seasons", nargs="*", type=int)
    p.add_argument("--out")
    sub.add_parser("pin")
    sub.add_parser("verify-pin")
    args = ap.parse_args(argv)
    return {
        "price": cmd_price,
        "fetch-ext": cmd_fetch_ext,
        "build": cmd_build,
        "pin": cmd_pin,
        "verify-pin": cmd_verify_pin,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
