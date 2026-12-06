"""quick-261127-3kq Task 2, step 1: new play-by-play pass over the ESPN raw summaries, prior seasons only.

``parse`` reads data/research/ncaaf_v7/raw/<season>/ for 2016-2025 through the common path guard (2026 is refused),
classifies every game by its own season and kickoff through ``iter_prior_season`` (a per-season audit), and writes a
per-season cache of per-team-game counts plus play states for the expected-points (EP) model.

``ep`` fits a multinomial-logistic EP model on TRAIN-window plays only (Eastern date <= the pinned train end), freezes
it, scores EPA for every play of every season, and writes team_game_extra.jsonl (one row per offence team-game).

A row's counts describe that game; the library uses a game's row only as feature history for games decided later
(``admitted``: kickoff + 5 h <= decision time), never for its own game.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(REPO / "src"))

import ncaaf_common_261127 as nc

from model_prediction.features.cfb_pbp_rows import (
    INTERCEPTION_TYPES,
    NON_SCRIMMAGE_TYPES,
    SCRIMMAGE_TYPES,
    is_garbage_time,
    is_success,
    load_raw,
    play_distance,
)

DATA = nc.LAB_DIR / "feature_lab"
CACHE = DATA / "pbp_cache"
TEAM_GAME_EXTRA = DATA / "team_game_extra.jsonl"
EP_MODEL = DATA / "ep_model.json"
PBP_AUDIT = DATA / "pbp_audit.json"
BASELINE_RULE = HERE.parent / "baseline_261127" / "rule_baseline_261127.json"
SEASONS = tuple(range(2016, 2026))
EXPLOSIVE = 20

PASS_TYPES = frozenset(
    {
        "pass",
        "pass reception",
        "pass completion",
        "pass incompletion",
        "passing touchdown",
        "sack",
        *INTERCEPTION_TYPES,
    }
)
RUSH_TYPES = frozenset({"rush", "rushing touchdown"})
FG_TYPES = frozenset(
    {
        "field goal good",
        "field goal missed",
        "blocked field goal",
        "missed field goal return",
        "missed field goal return touchdown",
        "blocked field goal touchdown",
    }
)
PUNT_TYPES = frozenset(
    {"punt", "blocked punt", "punt return", "punt return touchdown", "blocked punt touchdown"}
)
# Plays whose start (down, distance, yards to end zone) is a real offensive state for the EP model.
STATE_TYPES = SCRIMMAGE_TYPES | FG_TYPES | PUNT_TYPES | {"penalty"}
EP_CLASSES = (7.0, 3.0, 2.0, 0.0, -2.0, -3.0, -7.0)
FG_BUCKETS = ((0, 30), (30, 40), (40, 50), (50, 999))
EP_C = 1.0  # fixed L2 strength (sklearn C) of the EP multinomial logistic; not tuned
EP_MAX_TRAIN_PLAYS = 400_000  # fixed-seed subsample cap so the fit stays inside the runtime budget
EP_SEED = 17

COUNT_KEYS = (
    "plays",
    "pass_n",
    "pass_succ",
    "pass_yds",
    "pass_expl",
    "rush_n",
    "rush_succ",
    "rush_yds",
    "rush_expl",
)
OTHER_KEYS = (
    "sacks",
    "tfl",
    "stuffs",
    "ints",
    "fum_own",
    "fum_lost",
    "line_yds",
    "d3_att",
    "d3_conv",
    "d4_att",
    "d4_conv",
    "drives",
    "trips40",
    "pts40",
    "trips20",
    "pts20",
    "punts",
    "punt_yds",
    "start_yte_sum",
    "start_n",
    *(f"fg_att_b{i}" for i in range(len(FG_BUCKETS))),
    *(f"fg_make_b{i}" for i in range(len(FG_BUCKETS))),
)


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def clock_seconds(text: str | None) -> int | None:
    if not text or ":" not in text:
        return None
    m, _, s = text.partition(":")
    mi, se = _int(m), _int(s)
    return None if mi is None or se is None else mi * 60 + se


def line_yards(y: int) -> float:
    """Line-yards proxy: losses 120%, 0-4 yards 100%, 5-10 yards 50%, beyond 10 yards 0%."""
    if y < 0:
        return 1.2 * y
    return float(min(y, 4)) + 0.5 * max(0, min(y, 10) - 4)


_PUNT_RE = re.compile(r"punt for (-?\d+) y", re.IGNORECASE)


def punt_gross(text: Any) -> int | None:
    """Gross punt distance from the play text ("... punt for 45 yds ..."); None when the text has none."""
    m = _PUNT_RE.search(str(text or ""))
    return int(m.group(1)) if m else None


def fg_bucket(distance: int) -> int:
    for i, (lo, hi) in enumerate(FG_BUCKETS):
        if lo <= distance < hi:
            return i
    return len(FG_BUCKETS) - 1


def ep_class(points: int) -> float:
    if points >= 6:
        return 7.0
    if points in (3, 2):
        return float(points)
    return 0.0


def ep_design(down: np.ndarray, dist: np.ndarray, yte: np.ndarray, sec: np.ndarray, diff: np.ndarray, half2):
    """Fixed EP inputs: down dummies, log distance, yards to end zone (and square), goal to go, seconds left in the
    half (and a two-minute flag), clipped score difference, second-half flag."""
    y = yte / 100.0
    return np.column_stack(
        [
            (down == 2).astype(float),
            (down == 3).astype(float),
            (down == 4).astype(float),
            np.log1p(np.clip(dist, 0, 99)),
            y,
            y * y,
            (dist >= yte).astype(float),
            sec / 1800.0,
            (sec < 120).astype(float),
            np.clip(diff, -28, 28) / 14.0,
            half2.astype(float),
        ]
    )


# ================================================================================================ one game
def _competitors(payload: dict[str, Any]) -> tuple[str, str, bool, int] | None:
    comp = ((payload.get("header") or {}).get("competitions") or [{}])[0]
    home = away = None
    for c in comp.get("competitors") or []:
        if c.get("homeAway") == "home":
            home = str(c.get("id"))
        elif c.get("homeAway") == "away":
            away = str(c.get("id"))
    if not home or not away:
        return None
    season_type = _int(((payload.get("header") or {}).get("season") or {}).get("type")) or 0
    return home, away, bool(comp.get("neutralSite")), season_type


def parse_game(meta: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any] | None:
    """Per-team counts and EP play states of one game (the game's own row; never a feature of itself)."""
    teams = _competitors(payload)
    if teams is None:
        return None
    home, away, neutral, season_type = teams
    counts = {
        t: {k: 0.0 for k in (*COUNT_KEYS, *(f"{k}_ng" for k in COUNT_KEYS), *OTHER_KEYS)}
        for t in (home, away)
    }
    unknown: Counter[str] = Counter()
    plays: list[dict[str, Any]] = []
    hs = as_ = 0
    prev_key: tuple[Any, ...] | None = None
    drives = (payload.get("drives") or {}).get("previous") or []
    for d_idx, drive in enumerate(drives):
        drive_team = str((drive.get("team") or {}).get("id") or "") or None
        drive_plays: list[int] = []
        for play in drive.get("plays") or []:
            tt = str((play.get("type") or {}).get("text") or "").strip().lower()
            start = play.get("start") or {}
            period = _int((play.get("period") or {}).get("number"))
            clock = (play.get("clock") or {}).get("displayValue")
            key = (tt, play.get("text"), period, clock, start.get("down"), start.get("distance"))
            if key == prev_key:  # cfb_pbp_rows.iter_game's duplicate-row rule
                continue
            prev_key = key
            if tt not in SCRIMMAGE_TYPES and tt not in NON_SCRIMMAGE_TYPES:
                unknown[tt] += 1
            post_h = max(hs, _int(play.get("homeScore")) or 0)
            post_a = max(as_, _int(play.get("awayScore")) or 0)
            off = str((start.get("team") or {}).get("id") or "") or drive_team
            plays.append(
                {
                    "tt": tt,
                    "off": off,
                    "period": period,
                    "sec": clock_seconds(clock),
                    "down": _int(start.get("down")),
                    "dist": play_distance(start),
                    "yte": _int(start.get("yardsToEndzone")),
                    "yds": 0 if tt in INTERCEPTION_TYPES else (_int(play.get("statYardage")) or 0),
                    "punt_gross": punt_gross(play.get("text")) if tt in PUNT_TYPES else None,
                    "to": bool(play.get("isTurnover")) or tt in INTERCEPTION_TYPES,
                    "pre_h": hs,
                    "pre_a": as_,
                    "dh": post_h - hs,
                    "da": post_a - as_,
                    "drive": d_idx,
                    "drive_team": drive_team,
                }
            )
            drive_plays.append(len(plays) - 1)
            hs, as_ = post_h, post_a
        # drive-level counts for the drive's offence
        if drive_team in counts and drive_plays:
            c = counts[drive_team]
            is_home = drive_team == home
            pts = sum((plays[i]["dh"] if is_home else plays[i]["da"]) for i in drive_plays)
            pts = min(pts, 8)
            states = [
                plays[i]
                for i in drive_plays
                if plays[i]["off"] == drive_team
                and plays[i]["tt"] in STATE_TYPES
                and plays[i]["yte"] is not None
            ]
            c["drives"] += 1
            if states:
                c["start_yte_sum"] += states[0]["yte"]
                c["start_n"] += 1
                if min(p["yte"] for p in states) <= 40:
                    c["trips40"] += 1
                    c["pts40"] += pts
                if min(p["yte"] for p in states) <= 20:
                    c["trips20"] += 1
                    c["pts20"] += pts
    # play-level counts and EP states
    n = len(plays)
    states_out: list[list[float]] = []
    for i, p in enumerate(plays):
        off = p["off"]
        if off not in counts:
            continue
        c = counts[off]
        is_home = off == home
        off_pts = p["dh"] if is_home else p["da"]
        margin = (p["pre_h"] - p["pre_a"]) * (1 if is_home else -1)
        tt = p["tt"]
        if tt in FG_TYPES and p["yte"] is not None:
            b = fg_bucket(p["yte"] + 17)
            c[f"fg_att_b{b}"] += 1
            c[f"fg_make_b{b}"] += 1.0 if tt == "field goal good" else 0.0
        if tt in PUNT_TYPES and p["punt_gross"] is not None:  # statYardage on punts is not the gross distance
            c["punts"] += 1
            c["punt_yds"] += p["punt_gross"]
        scrim = (
            tt in SCRIMMAGE_TYPES and p["down"] in (1, 2, 3, 4) and p["dist"] is not None and p["dist"] > 0
        )
        if scrim:
            td = off_pts >= 6
            ok = is_success(p["down"], p["dist"], p["yds"], touchdown=td, turnover=p["to"])
            garbage = is_garbage_time(p["period"], margin)
            kind = "pass" if tt in PASS_TYPES else ("rush" if tt in RUSH_TYPES else None)
            for suffix in ("", "_ng"):
                if suffix and garbage:
                    continue
                c[f"plays{suffix}"] += 1
                if kind is not None:
                    c[f"{kind}_n{suffix}"] += 1
                    c[f"{kind}_succ{suffix}"] += float(ok)
                    c[f"{kind}_yds{suffix}"] += p["yds"]
                    c[f"{kind}_expl{suffix}"] += float(p["yds"] >= EXPLOSIVE)
            if tt == "sack":
                c["sacks"] += 1
            if kind == "rush":
                c["tfl"] += float(p["yds"] < 0)
                c["stuffs"] += float(p["yds"] <= 0)
                c["line_yds"] += line_yards(p["yds"])
            if tt in INTERCEPTION_TYPES:
                c["ints"] += 1
            elif tt == "fumble recovery (own)":
                c["fum_own"] += 1
            elif p["to"]:
                c["fum_lost"] += 1
            if p["down"] in (3, 4):
                conv = float(td or (not p["to"] and p["yds"] >= p["dist"]))
                c[f"d{p['down']}_att"] += 1
                c[f"d{p['down']}_conv"] += conv
        # EP state: start of a real offensive snap/kick in regulation
        if (
            tt in STATE_TYPES
            and p["down"] in (1, 2, 3, 4)
            and p["dist"] is not None
            and p["yte"] is not None
            and 0 < p["yte"] < 100
            and p["period"] in (1, 2, 3, 4)
            and p["sec"] is not None
        ):
            half = 1 if p["period"] <= 2 else 2
            sec_half = p["sec"] + (900 if p["period"] in (1, 3) else 0)
            label = 0.0
            for k in range(i, n):  # next score within the half, signed to this play's offence
                q = plays[k]
                if q["period"] is None or (1 if q["period"] <= 2 else 2) != half or q["period"] > 4:
                    break
                if q["dh"] > 0 or q["da"] > 0:
                    home_scored = q["dh"] > 0
                    pts = q["dh"] if home_scored else q["da"]
                    sign = 1.0 if home_scored == is_home else -1.0
                    label = sign * ep_class(pts)
                    break
            # immediate result of this play for EPA: the play's own score, signed to the offence
            if p["dh"] > 0 or p["da"] > 0:
                pts = p["dh"] if p["dh"] > 0 else p["da"]
                immediate = (1.0 if (p["dh"] > 0) == is_home else -1.0) * ep_class(pts)
            else:
                immediate = math.nan
            states_out.append(
                [
                    i,
                    1.0 if is_home else 0.0,
                    float(p["down"]),
                    float(p["dist"]),
                    float(p["yte"]),
                    float(sec_half),
                    float(margin),
                    float(half == 2),
                    label,
                    immediate,
                    float(scrim),
                    float(scrim and not is_garbage_time(p["period"], margin)),
                ]
            )
    finals = (hs, as_)
    return {
        "event_id": str(meta["event_id"]),
        "season": int(meta["season"]),
        "kickoff_utc": str(meta["start_utc"]),
        "home_id": home,
        "away_id": away,
        "neutral": neutral,
        "postseason": season_type == 3,
        "home_points": finals[0],
        "away_points": finals[1],
        "counts": counts,
        "states": states_out,
        "unknown": dict(unknown),
    }


# ================================================================================================ parse pass
def parse_season(season: int) -> dict[str, Any]:
    out_json = CACHE / f"{season}.json"
    out_npz = CACHE / f"{season}_states.npz"
    if out_json.exists() and out_npz.exists():
        cached = json.loads(out_json.read_text(encoding="utf-8"))
        return {"season": season, "audit": cached["audit"], "cached": True}
    folder = nc.raw_pbp_dir(season)  # guarded: refuses the current season
    files = sorted(folder.glob("*.json.gz"))
    audit = nc.LoadAudit(
        path=str(folder), sha256="per-file sha256 verified by load_raw", season_source="field"
    )
    games: list[dict[str, Any]] = []
    state_rows: list[list[float]] = []
    game_idx: list[int] = []
    unknown: Counter[str] = Counter()
    failed = 0
    for f in files:
        try:
            meta, payload = load_raw(f)
        except Exception:  # noqa: BLE001 - a corrupt cache file is counted, never guessed
            failed += 1
            continue
        kept = list(nc.iter_prior_season([meta], audit, "season", "start_utc", event_key="event_id"))
        if not kept:
            continue
        g = parse_game(meta, payload)
        if g is None:
            failed += 1
            continue
        unknown.update(g.pop("unknown"))
        st = g.pop("states")
        gi = len(games)
        games.append(g)
        state_rows.extend(st)
        game_idx.extend([gi] * len(st))
    arr = np.asarray(state_rows, dtype=float).reshape(-1, 12)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, states=arr, game=np.asarray(game_idx, dtype=np.int64))
    payload_out = {
        "audit": {
            **audit.to_json(),
            "files": len(files),
            "parse_failed": failed,
            "unknown_types": dict(unknown),
        },
        "games": games,
    }
    out_json.write_text(json.dumps(payload_out, sort_keys=True), encoding="utf-8")
    return {"season": season, "audit": payload_out["audit"], "cached": False}


def cmd_parse(args: argparse.Namespace) -> int:
    seasons = [int(s) for s in args.seasons.split(",")] if args.seasons else list(SEASONS)
    for s in seasons:
        if not nc.is_prior_season(s, f"{s}-09-01T00:00:00Z"):
            raise nc.PriorSeasonGuardError(f"season {s} is not a prior season")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(args.workers, len(seasons))) as pool:
        for res in pool.map(parse_season, seasons):
            a = res["audit"]
            print(
                res["season"],
                {k: a[k] for k in ("files", "rows_kept", "rows_dropped_current_season", "parse_failed")},
                f"{time.time() - t0:.0f}s",
                flush=True,
            )
    return 0


# ================================================================================================ EP model
def train_end_date() -> str:
    return str(json.loads(BASELINE_RULE.read_text(encoding="utf-8"))["split"]["train_end_date"])


def load_season_cache(season: int) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    payload = json.loads((CACHE / f"{season}.json").read_text(encoding="utf-8"))
    z = np.load(CACHE / f"{season}_states.npz")
    return payload, z["states"], z["game"]


def state_matrix(st: np.ndarray) -> np.ndarray:
    return ep_design(st[:, 2], st[:, 3], st[:, 4], st[:, 5], st[:, 6], st[:, 7])


class EPModel:
    """Frozen multinomial logistic over EP_CLASSES (coefficients from the train-window fit only)."""

    def __init__(self, coef: np.ndarray, intercept: np.ndarray, classes: np.ndarray) -> None:
        self.coef, self.intercept, self.classes = coef, intercept, classes

    def ep(self, x: np.ndarray) -> np.ndarray:
        z = x @ self.coef.T + self.intercept
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        return p @ self.classes

    def to_json(self) -> dict[str, Any]:
        return {
            "coef": self.coef.tolist(),
            "intercept": self.intercept.tolist(),
            "classes": self.classes.tolist(),
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> EPModel:
        return cls(np.asarray(d["coef"]), np.asarray(d["intercept"]), np.asarray(d["classes"]))


def fit_ep(x: np.ndarray, y: np.ndarray, seed: int = EP_SEED, cap: int = EP_MAX_TRAIN_PLAYS) -> EPModel:
    from sklearn.linear_model import LogisticRegression

    if len(y) > cap:
        idx = np.random.default_rng(seed).choice(len(y), size=cap, replace=False)
        x, y = x[idx], y[idx]
    m = LogisticRegression(C=EP_C, max_iter=300)
    m.fit(x, y)
    return EPModel(m.coef_, m.intercept_, m.classes_.astype(float))


def epa_for_game(st: np.ndarray, ep: np.ndarray) -> np.ndarray:
    """EPA per state row of ONE game (rows in play order): the play's own score if it scored, else the next state's
    EP (negated on a change of offence), else 0 at the end of the half; minus this state's EP."""
    out = np.zeros(len(st))
    for r in range(len(st)):
        if not math.isnan(st[r, 9]):
            after = st[r, 9]
        elif r + 1 < len(st) and st[r + 1, 7] == st[r, 7]:
            after = ep[r + 1] if st[r + 1, 1] == st[r, 1] else -ep[r + 1]
        else:
            after = 0.0
        out[r] = after - ep[r]
    return out


def train_states(st: np.ndarray, gidx: np.ndarray, game_dates: np.ndarray, tend: str) -> np.ndarray:
    """EP state rows of games whose Eastern date is in the train window (the only rows the EP fit sees)."""
    if not len(st):
        return st
    return st[game_dates[gidx] <= tend]


def cmd_ep(_: argparse.Namespace) -> int:
    t0 = time.time()
    tend = train_end_date()
    xs, ys = [], []
    for s in SEASONS:
        payload, st, gidx = load_season_cache(s)
        dates = np.array([nc.eastern_date(g["kickoff_utc"]) for g in payload["games"]])
        tr = train_states(st, gidx, dates, tend)
        if len(tr):
            xs.append(state_matrix(tr))
            ys.append(tr[:, 8])
    x, y = np.vstack(xs), np.concatenate(ys)
    model = fit_ep(x, y)
    nc.write_json(
        EP_MODEL,
        {
            **model.to_json(),
            "train_end_date": tend,
            "n_train_states": len(y),
            "fit_cap": EP_MAX_TRAIN_PLAYS,
            "C": EP_C,
            "seed": EP_SEED,
            "note": "fit on train-window plays only; frozen for every season",
        },
    )
    print(f"EP fit on {len(y)} train states in {time.time() - t0:.0f}s", flush=True)
    audits: dict[str, Any] = {}
    rows_out: list[dict[str, Any]] = []
    for s in SEASONS:
        payload, st, gidx = load_season_cache(s)
        audits[f"raw_pbp_{s}"] = payload["audit"]
        ep = model.ep(state_matrix(st)) if len(st) else np.zeros(0)
        epa = np.zeros(len(st))
        for gi in np.unique(gidx):
            sel = np.where(gidx == gi)[0]
            epa[sel] = epa_for_game(st[sel], ep[sel])
        for gi, g in enumerate(payload["games"]):
            sel = np.where(gidx == gi)[0]
            for team, opp, is_home in (
                (g["home_id"], g["away_id"], True),
                (g["away_id"], g["home_id"], False),
            ):
                own = sel[(st[sel, 1] == (1.0 if is_home else 0.0)) & (st[sel, 10] == 1.0)]
                own_ng = own[st[own, 11] == 1.0]
                row = {
                    "event_id": g["event_id"],
                    "season": g["season"],
                    "kickoff_utc": g["kickoff_utc"],
                    "team_id": team,
                    "opponent_id": opp,
                    "is_home": is_home,
                    "neutral": g["neutral"],
                    "postseason": g["postseason"],
                    "points_for": g["home_points"] if is_home else g["away_points"],
                    "points_against": g["away_points"] if is_home else g["home_points"],
                    "epa_sum": float(epa[own].sum()),
                    "epa_n": len(own),
                    "epa_sum_ng": float(epa[own_ng].sum()),
                    "epa_n_ng": len(own_ng),
                }
                row.update({f"off_{k}": v for k, v in g["counts"][team].items()})
                rows_out.append(row)
    rows_out.sort(key=lambda r: (r["kickoff_utc"], r["event_id"], not r["is_home"]))
    nc.write_jsonl(TEAM_GAME_EXTRA, rows_out)
    for a in audits.values():
        if a["rows_dropped_current_season"] or a["max_season_kept"] > 2025:
            raise nc.PriorSeasonGuardError("raw pbp audit shows a current-season game")
    nc.write_json(
        PBP_AUDIT,
        {
            "files": audits,
            "team_game_extra_sha256": nc.file_sha256(TEAM_GAME_EXTRA),
            "ep_model_sha256": nc.file_sha256(EP_MODEL),
            "rows": len(rows_out),
        },
    )
    print(f"team_game_extra rows {len(rows_out)} in {time.time() - t0:.0f}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse")
    p.add_argument("--seasons", default="")
    p.add_argument("--workers", type=int, default=4)
    sub.add_parser("ep")
    args = ap.parse_args()
    return {"parse": cmd_parse, "ep": cmd_ep}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
