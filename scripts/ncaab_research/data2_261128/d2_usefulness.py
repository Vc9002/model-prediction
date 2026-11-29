"""Usefulness check for the new NCAAB sources, PRIOR SEASONS ONLY (2022-23 to 2025-26). Research only.

Stages (the order is the protocol):
  build-features  PIT features per event from stored captures and local boxes. No outcome is read.
  coverage        share of events with each feature known at its decision time. No outcome is read.
  pin             write the pre-registration addendum and its sha256 (committed BEFORE `run`).
  run             refuses unless the addendum matches its pinned sha; reads prior-season outcomes once and prints the
                  verdicts. Season 2027 (2026-27) is refused everywhere: no 2026-27 outcome is ever read here.

Decision times: BPI forecast and line movement are pre-game values. The starters feature is TIP-TIME information
(the starting five is fixed at tip), later than the closing line.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import d2_common as c

EVAL_SEASONS = (
    2023,
    2024,
    2025,
    2026,
)  # season_year = ending year; 2027 (2026-27) is never read for outcomes
BOX_ROOT = c.REPO / "data" / "research" / "ncaab_external" / "espn_player_boxes"
FEATURES = c.OUT_DIR / "features.jsonl"
ADDENDUM = Path(__file__).resolve().parent / "addendum_data2_261128_v2.json"
ADDENDUM_SHA = Path(__file__).resolve().parent / "addendum_data2_261128_v2.sha256"
SEED = 261128
N_BOOT = 2000
MIN_PRIOR_GAMES = 5  # a team needs this many gate-ok prior boxes this season before "regular starters" exist
REGULAR_START_SHARE = 0.5  # a regular started at least half of the team's prior games
MIN_HOLDOUT_N = 500  # smaller holdout is labelled INSUFFICIENT-N
ALPHA = 0.05


def _dt(text: str) -> datetime:
    return datetime.strptime(text.replace("Z", "")[:16], "%Y-%m-%dT%H:%M").replace(tzinfo=UTC)


# ---------------------------------------------------------------------------------------------------------------
# Features (no outcomes)
# ---------------------------------------------------------------------------------------------------------------
def load_lines(event_ids: set[str]) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    with c.ESPN_LINES.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            eid = str(rec["event_id"])
            if eid not in event_ids:
                continue
            sel = rec.get("selected") or {}
            out[eid] = {
                "close_home_spread": sel.get("home_spread_line"),
                "open_home_spread": sel.get("open_home_spread_line"),
                "close_total": sel.get("total_line"),
                "open_total": sel.get("open_total_line"),
            }
    return out


def valid_bpi(rows: list[dict[str, Any]], start_utc: str) -> dict[str, Any] | None:
    """Latest stored prediction whose stamp is at or before tip; None when none qualifies (fail closed)."""
    ok = [r for r in rows if r.get("last_modified") and _dt(r["last_modified"]) <= _dt(start_utc)]
    return max(ok, key=lambda r: r["last_modified"]) if ok else None


def load_bpi(event_ids: set[str]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    store = c.JsonlStore("predictor.jsonl")
    for r in store.iter_records():
        if str(r["event_id"]) in event_ids:
            out[str(r["event_id"])].append(r)
    return out


def team_box_summary(side: dict[str, Any]) -> dict[str, Any]:
    """Compact per-team box: athlete -> (minutes, started), None when the box fails the quality gate.

    Gate (same spirit as the player-features audit): exactly five flagged starters with ids, and team minutes within
    5 of 200 + 25 per overtime. Only ids, minutes and flags are read; no score is touched."""
    players = side.get("players") or []
    starters = sorted(str(p["athlete_id"]) for p in players if p.get("starter") and p.get("athlete_id"))
    periods = side.get("periods") or 2
    mins = {
        str(p["athlete_id"]): float(p.get("minutes") or 0.0)
        for p in players
        if p.get("athlete_id") and p.get("minutes")
    }
    total = sum(mins.values())
    expected = 200 + 25 * max(0, int(periods) - 2)
    if len(starters) != 5 or abs(total - expected) > 5:
        return {"starters": starters, "ok_history": False, "minutes": {}}
    return {"starters": starters, "ok_history": True, "minutes": mins}


def missing_regular_minutes(state: dict[str, Any], starters: list[str]) -> tuple[float, int] | None:
    """Prior minutes-per-game of regular starters absent from today's starting five, and how many."""
    games = state["games"]
    if games < MIN_PRIOR_GAMES:
        return None
    regulars = [
        (a, v)
        for a, v in state["players"].items()
        if v["starts"] >= REGULAR_START_SHARE * games and v["starts"] >= 1
    ]
    regulars.sort(key=lambda kv: (-kv[1]["starts"], -kv[1]["minutes"], kv[0]))
    regulars = regulars[:5]
    if not regulars:
        return None
    absent = [(a, v) for a, v in regulars if a not in starters]
    return sum(v["minutes"] / max(1, v["played"]) for _, v in absent), len(absent)


RECENT_GAMES = (
    4  # variant B: "recent regular" = started at least RECENT_MIN_STARTS of the last RECENT_GAMES boxes
)
RECENT_MIN_STARTS = 3


def missing_recent_regulars(recent: list[dict[str, Any]], starters: list[str]) -> tuple[float, int] | None:
    """Variant B (added after the first read, labelled exploratory): who started 3 of the last 4 boxes but not tonight.

    Season-to-date regulars (variant A) include players who have since been injured or demoted, which the market has
    long known; this variant asks about SURPRISE absences. Minutes are the player's mean over those last boxes."""
    if len(recent) < RECENT_GAMES:
        return None
    started: dict[str, int] = defaultdict(int)
    minutes: dict[str, list[float]] = defaultdict(list)
    for g in recent:
        for a in g["starters"]:
            started[a] += 1
        for a, m in g["minutes"].items():
            minutes[a].append(m)
    regulars = [a for a, n in started.items() if n >= RECENT_MIN_STARTS]
    absent = [a for a in regulars if a not in starters]
    return sum(sum(minutes[a]) / len(minutes[a]) for a in absent), len(absent)


def build_starter_features(
    targets: dict[str, dict[str, Any]], seasons: tuple[int, ...]
) -> dict[str, dict[str, Any]]:
    """Per target event: missing-regular-minutes for home and away, computed from boxes of EARLIER ET dates only."""
    by_date: dict[str, list[str]] = defaultdict(list)
    for eid, ev in targets.items():
        by_date[ev["game_date_et"]].append(eid)
    feats: dict[str, dict[str, Any]] = {}
    state: dict[tuple[int, str], dict[str, Any]] = {}
    for day_dir in sorted(p for p in BOX_ROOT.iterdir() if p.is_dir() and p.name[:2] == "20"):
        files = sorted(day_dir.glob("*.json"))
        loaded = []
        for path in files:
            try:
                d = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if d.get("season_year") not in seasons or not d.get("event_id"):
                continue
            sides = {s: team_box_summary(d.get(s) or {}) for s in ("home", "away")}
            ids = {s: str((d.get(s) or {}).get("team_id")) for s in ("home", "away")}
            overlap = bool(set(sides["home"]["starters"]) & set(sides["away"]["starters"]))
            loaded.append((str(d["event_id"]), int(d["season_year"]), sides, ids, overlap))
        # decision first (state holds EARLIER dates only), update second
        for eid, season, sides, ids, overlap in loaded:
            if eid not in targets or overlap:
                continue
            row: dict[str, Any] = {}
            for s in ("home", "away"):
                st = state.get((season, ids[s]), {"games": 0, "players": {}, "recent": []})
                gate_starters = len(sides[s]["starters"]) == 5
                res = missing_regular_minutes(st, sides[s]["starters"]) if gate_starters else None
                row[f"miss_{s}"], row[f"nmiss_{s}"] = res if res else (None, None)
                rres = missing_recent_regulars(st["recent"], sides[s]["starters"]) if gate_starters else None
                row[f"rmiss_{s}"], row[f"nrmiss_{s}"] = rres if rres else (None, None)
                row[f"prior_games_{s}"] = st["games"]
            feats[eid] = row
        for _eid, season, sides, ids, overlap in loaded:
            if overlap:
                continue
            for s in ("home", "away"):
                box = sides[s]
                if not box["ok_history"]:
                    continue
                st = state.setdefault((season, ids[s]), {"games": 0, "players": {}, "recent": []})
                st["games"] += 1
                st["recent"].append({"starters": list(box["starters"]), "minutes": dict(box["minutes"])})
                del st["recent"][:-RECENT_GAMES]
                for a, m in box["minutes"].items():
                    pl = st["players"].setdefault(a, {"starts": 0, "minutes": 0.0, "played": 0})
                    pl["played"] += 1
                    pl["minutes"] += m
                    pl["starts"] += int(a in box["starters"])
    return feats


def build_features(seasons: tuple[int, ...] = (*EVAL_SEASONS, 2027)) -> dict[str, int]:
    """Write features.jsonl: one row per D1-vs-D1 final event (lined for prior seasons; all for 2027)."""
    index = [
        e
        for e in c.iter_event_index(set(seasons))
        if e["state"] == "post" and e["status_name"] == "STATUS_FINAL"
    ]
    lines = load_lines({str(e["event_id"]) for e in index})
    targets = {
        str(e["event_id"]): e for e in index if str(e["event_id"]) in lines or e["season_year"] == 2027
    }
    bpi = load_bpi(set(targets))
    starters = build_starter_features(targets, seasons)
    tmp = FEATURES.with_suffix(".tmp")
    n = 0
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for eid in sorted(targets, key=lambda k: (targets[k]["start_utc"], k)):
            ev = targets[eid]
            ln = lines.get(eid, {})
            rows = bpi.get(eid, [])
            good = valid_bpi(rows, ev["start_utc"])
            rec = {
                "event_id": eid,
                "season_year": ev["season_year"],
                "start_utc": ev["start_utc"],
                "game_date_et": ev["game_date_et"],
                "home_team_id": str(ev["home_team_id"]),
                "away_team_id": str(ev["away_team_id"]),
                "neutral": ev["neutral"],
                **ln,
                "bpi_rows": len(rows),
                "bpi_valid": good is not None,
                "bpi_last_modified": good["last_modified"] if good else None,
                "bpi_mov_home": good["home"].get("teampredmov") if good else None,
                "bpi_winp_home": (good["home"].get("teampredwinpct") / 100.0) if good else None,
                **starters.get(eid, {}),
            }
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
            n += 1
    os.replace(tmp, FEATURES)
    return {"events": n}


def iter_features() -> Any:
    with FEATURES.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


# ---------------------------------------------------------------------------------------------------------------
# Coverage and mapping (no outcomes)
# ---------------------------------------------------------------------------------------------------------------
def coverage() -> dict[str, Any]:
    cov: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in iter_features():
        s = r["season_year"]
        cov[s]["events"] += 1
        cov[s]["bpi_any"] += r["bpi_rows"] > 0
        cov[s]["bpi_valid"] += bool(r["bpi_valid"])
        cov[s]["starters_both"] += r.get("miss_home") is not None and r.get("miss_away") is not None
        cov[s]["move_margin"] += (
            r.get("open_home_spread") is not None and r.get("close_home_spread") is not None
        )
        cov[s]["move_total"] += r.get("open_total") is not None and r.get("close_total") is not None
        cov[s]["all_three"] += bool(
            r["bpi_valid"]
            and r.get("miss_home") is not None
            and r.get("miss_away") is not None
            and r.get("open_home_spread") is not None
        )
    return {s: dict(v) for s, v in sorted(cov.items())}


def mapping_report() -> dict[str, Any]:
    """Predictor team ids (from `$ref` urls) against the scoreboard home/away ids; unmatched events are listed."""
    store = c.JsonlStore("predictor.jsonl")
    n = ok = 0
    unmatched: list[str] = []
    swapped = 0
    for r in store.iter_records():
        n += 1
        same = (
            r["home_ref_team_id"] == r["scoreboard_home_team_id"]
            and r["away_ref_team_id"] == r["scoreboard_away_team_id"]
        )
        flip = (
            r["home_ref_team_id"] == r["scoreboard_away_team_id"]
            and r["away_ref_team_id"] == r["scoreboard_home_team_id"]
        )
        ok += same
        swapped += flip
        if not same:
            unmatched.append(str(r["event_id"]))
    return {
        "rows": n,
        "match_rate": ok / n if n else None,
        "swapped_home_away": swapped,
        "unmatched_events": unmatched[:50],
    }


# ---------------------------------------------------------------------------------------------------------------
# Pre-registration and the one outcome read
# ---------------------------------------------------------------------------------------------------------------
TESTS = (
    # id, target, feature description, primary loss, seasons
    ("T1", "margin", "bpi_mov_home - m_line", "MAE", (2025, 2026)),
    ("T2", "winner", "bpi_mov_home - m_line (logit, with m_line)", "Brier", (2025, 2026)),
    (
        "T3",
        "margin",
        "miss_away - miss_home (regular-starter minutes missing from the starting five)",
        "MAE",
        EVAL_SEASONS,
    ),
    ("T3w", "winner", "miss_away - miss_home (logit, with m_line)", "Brier", EVAL_SEASONS),
    ("T4", "total", "miss_home + miss_away", "MAE", EVAL_SEASONS),
    ("T5", "margin", "open_home_spread - close_home_spread (movement toward home)", "MAE", EVAL_SEASONS),
    ("T6", "total", "close_total - open_total", "MAE", EVAL_SEASONS),
    # Added after the first read (addendum 2, EXPLORATORY, K counted): surprise absences, see missing_recent_regulars.
    ("T3b", "margin", "rmiss_away - rmiss_home (recent regulars missing from the five)", "MAE", EVAL_SEASONS),
    ("T3bw", "winner", "rmiss_away - rmiss_home (logit, with m_line)", "Brier", EVAL_SEASONS),
    ("T4b", "total", "rmiss_home + rmiss_away", "MAE", EVAL_SEASONS),
)


def addendum_payload() -> dict[str, Any]:
    return {
        "id": "ncaab-data2-261128-addendum-2",
        "supersedes": "addendum 1 (sha256 2f63750d1de62508d116540b5c2022088e08428ff7c2d254f69f9ab1d5b91600, commit "
        "270b2a03) was read once with K=7; every result in it is unchanged. T3b, T3bw and T4b were added AFTER that "
        "read as EXPLORATORY: variant A regulars (season-to-date) flagged 58% of team-games, which makes it a poor "
        "stand-in for a surprise absence (found from the feature distribution alone, no outcome was used). K=10; "
        "Holm is over all 10.",
        "goal": "does new pre-game / tip-time information improve prediction of margin, total, winner beyond the "
        "line-anchored baseline (accuracy only, no betting)",
        "seasons_for_outcomes": list(EVAL_SEASONS),
        "refused": "season_year 2027 (2026-27): no outcome read or joined",
        "population": "completed D1-vs-D1 games with a resolved ESPN closing spread and total (espn_lines rule 1)",
        "line_conventions": {"m_line": "-close_home_spread", "total_line": "close_total"},
        "pit": {
            "bpi": "latest stored predictor row with lastModified <= tip; later-stamped rows excluded (fail closed)",
            "starters": "TIP-TIME: this game's starter flags; regulars and minutes from boxes of EARLIER ET dates, same "
            "season, team needs >=5 gate-ok prior boxes; regular = started >=50% of prior games, top 5 by starts then "
            "minutes; miss = sum of prior minutes-per-game of regulars not in tonight's five",
            "movement": "close minus open from espn_lines selected block (both must exist)",
        },
        "tests": [
            {"id": i, "target": t, "feature": f, "primary_loss": loss, "seasons": list(s)}
            for i, t, f, loss, s in TESTS
        ],
        "K": len(TESTS),
        "model": "baseline: target-minus-line = a (intercept only); extension: a + b*X, OLS on train only. Winner: "
        "logit P(home win) = a + b*m_line (baseline) vs + g*X (extension), IRLS on train only. No tuning.",
        "split": "complete-date 60/20/20 on the unique game dates of each test's own rows (same rule as "
        "validation.chronological_split); fit on train; validation gate; holdout read once",
        "uncertainty": f"date-cluster bootstrap, {N_BOOT} resamples, seed {SEED}; one-sided p = share of bootstrap "
        "mean deltas <= 0 (add-one); Holm over K",
        "verdicts": {
            "CONFIRMED": "holdout delta > 0 AND Holm-adjusted p < 0.05 AND validation delta > 0",
            "LEAD": "holdout 95% lower bound > 0 AND validation delta > 0 but Holm fails",
            "NO-GAIN": "anything else",
            "INSUFFICIENT-N": f"holdout n < {MIN_HOLDOUT_N}",
        },
        "delta_definition": "baseline loss minus extension loss (positive = the new information helps)",
        "secondary_reported": ["RMSE", "bias", "log loss", "holdout n", "clustered SE"],
        "code_sha256_d2_usefulness_py": sha_of_file(Path(__file__).resolve()),
    }


def sha_of_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cmd_pin() -> dict[str, str]:
    ADDENDUM.write_text(
        json.dumps(addendum_payload(), indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    sha = sha_of_file(ADDENDUM)
    ADDENDUM_SHA.write_text(sha + "\n", encoding="utf-8", newline="\n")
    return {"sha256": sha}


def verify_pin() -> str:
    if not ADDENDUM.exists() or not ADDENDUM_SHA.exists():
        raise RuntimeError("addendum or sha missing: run `pin` and commit before `run`")
    sha = sha_of_file(ADDENDUM)
    if sha != ADDENDUM_SHA.read_text(encoding="utf-8").strip():
        raise RuntimeError("addendum differs from its pinned sha256")
    pinned_code = json.loads(ADDENDUM.read_text(encoding="utf-8")).get("code_sha256_d2_usefulness_py")
    if pinned_code != sha_of_file(Path(__file__).resolve()):
        raise RuntimeError(
            "d2_usefulness.py changed after the addendum was pinned: re-pin before reading outcomes"
        )
    return sha


def read_outcomes(seasons: tuple[int, ...]) -> dict[str, tuple[int, int]]:
    """home_score, away_score by event id. The ONLY place scores are read; season 2027 is refused."""
    if 2027 in seasons or any(s not in EVAL_SEASONS for s in seasons):
        raise ValueError("outcomes are read for prior seasons only")
    out: dict[str, tuple[int, int]] = {}
    with c.SCOREBOARD.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            for ev in json.loads(line).get("events", []):
                if ev.get("season_year") in seasons and ev.get("state") == "post":
                    hs, aws = ev.get("home_score"), ev.get("away_score")
                    if isinstance(hs, int) and isinstance(aws, int) and not (hs == 0 and aws == 0):
                        out[str(ev["event_id"])] = (hs, aws)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------------------------
def split_dates(dates: list[str]) -> tuple[set[str], set[str], set[str]]:
    ud = sorted(set(dates))
    if len(ud) < 5:
        raise ValueError("need at least five distinct dates")
    tr = max(1, math.floor(len(ud) * 0.60))
    va = max(1, math.floor(len(ud) * 0.20))
    ho_start = min(tr + va, len(ud) - 1)
    return set(ud[:tr]), set(ud[tr:ho_start]), set(ud[ho_start:])


def ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    xm, ym = x.mean(), y.mean()
    var = float(((x - xm) ** 2).sum())
    b = float(((x - xm) * (y - ym)).sum() / var) if var > 0 else 0.0
    return float(ym - b * xm), b


def logit_fit(design: np.ndarray, y: np.ndarray, iters: int = 60) -> np.ndarray:
    beta = np.zeros(design.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-design @ beta))
        w = np.clip(p * (1 - p), 1e-9, None)
        grad = design.T @ (y - p) - 1e-6 * beta
        hess = (design * w[:, None]).T @ design + 1e-6 * np.eye(design.shape[1])
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if float(np.abs(step).max()) < 1e-10:
            break
    return beta


def cluster_boot(delta: np.ndarray, dates: np.ndarray) -> dict[str, float]:
    uniq, inv = np.unique(dates, return_inverse=True)
    sums = np.bincount(inv, weights=delta)
    cnts = np.bincount(inv).astype(float)
    rng = np.random.default_rng(SEED)
    means = np.empty(N_BOOT)
    for i in range(N_BOOT):
        pick = rng.integers(0, len(uniq), len(uniq))
        means[i] = sums[pick].sum() / cnts[pick].sum()
    p = (1 + int((means <= 0).sum())) / (N_BOOT + 1)
    return {
        "mean": float(delta.mean()),
        "lo95": float(np.percentile(means, 2.5)),
        "hi95": float(np.percentile(means, 97.5)),
        "se": float(means.std()),
        "p_one_sided": p,
    }


def holm(pvals: dict[str, float]) -> dict[str, float]:
    order = sorted(pvals, key=lambda k: pvals[k])
    m = len(order)
    adj: dict[str, float] = {}
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        adj[k] = run
    return adj


def feature_x(r: dict[str, Any], test_id: str) -> float | None:
    m_line = -r["close_home_spread"] if r.get("close_home_spread") is not None else None
    if test_id in ("T1", "T2"):
        if not r["bpi_valid"] or m_line is None:
            return None
        return r["bpi_mov_home"] - m_line
    if test_id in ("T3", "T3w"):
        if r.get("miss_home") is None or r.get("miss_away") is None:
            return None
        return r["miss_away"] - r["miss_home"]
    if test_id == "T4":
        if r.get("miss_home") is None or r.get("miss_away") is None:
            return None
        return r["miss_home"] + r["miss_away"]
    if test_id in ("T3b", "T3bw"):
        if r.get("rmiss_home") is None or r.get("rmiss_away") is None:
            return None
        return r["rmiss_away"] - r["rmiss_home"]
    if test_id == "T4b":
        if r.get("rmiss_home") is None or r.get("rmiss_away") is None:
            return None
        return r["rmiss_home"] + r["rmiss_away"]
    if test_id == "T5":
        if r.get("open_home_spread") is None or r.get("close_home_spread") is None:
            return None
        return r["open_home_spread"] - r["close_home_spread"]
    if test_id == "T6":
        if r.get("open_total") is None or r.get("close_total") is None:
            return None
        return r["close_total"] - r["open_total"]
    raise KeyError(test_id)


def run_test(test: tuple, rows: list[dict[str, Any]], outcomes: dict[str, tuple[int, int]]) -> dict[str, Any]:
    tid, target, _desc, loss_name, seasons = test
    data = []
    for r in rows:
        if (
            r["season_year"] not in seasons
            or r["event_id"] not in outcomes
            or r.get("close_home_spread") is None
        ):
            continue
        if r.get("close_total") is None:
            continue
        x = feature_x(r, tid)
        if x is None:
            continue
        hs, aws = outcomes[r["event_id"]]
        data.append(
            (
                r["game_date_et"],
                r["event_id"],
                -r["close_home_spread"],
                r["close_total"],
                x,
                hs - aws,
                hs + aws,
            )
        )
    if not data:
        return {"id": tid, "n": 0, "verdict": "INSUFFICIENT-N"}
    data.sort()
    dates = [d[0] for d in data]
    tr_d, va_d, ho_d = split_dates(dates)
    arr = np.array([[d[2], d[3], d[4], d[5], d[6]] for d in data], dtype=float)
    dts = np.array(dates)
    m_line, tot_line, x, margin, total = arr.T
    parts = {
        "train": np.isin(dts, list(tr_d)),
        "val": np.isin(dts, list(va_d)),
        "holdout": np.isin(dts, list(ho_d)),
    }

    def predict(mask_fit: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Return (baseline prediction, extension prediction) on every row, fitted on mask_fit rows only."""
        if target in ("margin", "total"):
            line = m_line if target == "margin" else tot_line
            y = (margin if target == "margin" else total) - line
            a0 = float(y[mask_fit].mean())
            a1, b1 = ols(x[mask_fit], y[mask_fit])
            return line + a0, line + a1 + b1 * x, {"a0": a0, "a1": a1, "b": b1}
        win = (margin > 0).astype(float)
        d0 = np.column_stack([np.ones_like(m_line), m_line])
        d1 = np.column_stack([np.ones_like(m_line), m_line, x])
        b0 = logit_fit(d0[mask_fit], win[mask_fit])
        b1 = logit_fit(d1[mask_fit], win[mask_fit])
        return (
            1 / (1 + np.exp(-d0 @ b0)),
            1 / (1 + np.exp(-d1 @ b1)),
            {"beta_base": b0.tolist(), "beta_ext": b1.tolist()},
        )

    base, ext, coefs = predict(parts["train"])
    if target in ("margin", "total"):
        y_full = margin if target == "margin" else total
        loss_b, loss_e = np.abs(y_full - base), np.abs(y_full - ext)
    else:
        win = (margin > 0).astype(float)
        loss_b, loss_e = (base - win) ** 2, (ext - win) ** 2
    res: dict[str, Any] = {
        "id": tid,
        "target": target,
        "loss": loss_name,
        "coefs": coefs,
        "n_total": len(data),
    }
    for name in ("train", "val", "holdout"):
        mk = parts[name]
        res[f"n_{name}"] = int(mk.sum())
        res[f"{name}_base_loss"] = float(loss_b[mk].mean())
        res[f"{name}_ext_loss"] = float(loss_e[mk].mean())
        res[f"{name}_delta"] = float((loss_b[mk] - loss_e[mk]).mean())
    mk = parts["holdout"]
    if target in ("margin", "total"):
        y_full = margin if target == "margin" else total
        res["holdout_bias_base"] = float((base - y_full)[mk].mean())
        res["holdout_bias_ext"] = float((ext - y_full)[mk].mean())
        res["holdout_rmse_base"] = float(np.sqrt(((base - y_full)[mk] ** 2).mean()))
        res["holdout_rmse_ext"] = float(np.sqrt(((ext - y_full)[mk] ** 2).mean()))
    else:
        eps = 1e-9
        ll = lambda p, w: float(-(w * np.log(p + eps) + (1 - w) * np.log(1 - p + eps)).mean())
        win = (margin > 0).astype(float)
        res["holdout_logloss_base"] = ll(base[mk], win[mk])
        res["holdout_logloss_ext"] = ll(ext[mk], win[mk])
    res["boot"] = cluster_boot((loss_b - loss_e)[mk], dts[mk])
    return res


def verdicts(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    adj = holm({r["id"]: r["boot"]["p_one_sided"] for r in results if "boot" in r})
    for r in results:
        if "boot" not in r:
            continue
        r["p_holm"] = adj[r["id"]]
        if r["n_holdout"] < MIN_HOLDOUT_N:
            r["verdict"] = "INSUFFICIENT-N"
        elif r["holdout_delta"] > 0 and r["p_holm"] < ALPHA and r["val_delta"] > 0:
            r["verdict"] = "CONFIRMED"
        elif r["boot"]["lo95"] > 0 and r["val_delta"] > 0:
            r["verdict"] = "LEAD"
        else:
            r["verdict"] = "NO-GAIN"
    return results


def cmd_run() -> dict[str, Any]:
    sha = verify_pin()
    rows = [r for r in iter_features() if r["season_year"] in EVAL_SEASONS]
    outcomes = read_outcomes(EVAL_SEASONS)
    results = verdicts([run_test(t, rows, outcomes) for t in TESTS])
    return {"addendum_sha256": sha, "K": len(TESTS), "results": results}


def cmd_manifest(out_dir: Path | None = None) -> dict[str, Any]:
    """Small tracked evidence under outputs/: counts, hashes, request totals, coverage, mapping and a tiny sample."""
    out = out_dir or (c.REPO / "outputs" / "ncaab" / "data2_261128")
    out.mkdir(parents=True, exist_ok=True)
    stores = {}
    for name in (
        "predictor.jsonl",
        "predictor_drift.jsonl",
        "starters_tip.jsonl",
        "skips.jsonl",
        "features.jsonl",
    ):
        path = c.OUT_DIR / name
        if path.exists():
            with path.open(encoding="utf-8") as fh:
                n = sum(1 for _ in fh)
            stores[name] = {"rows": n, "sha256": sha_of_file(path), "bytes": path.stat().st_size}
    runs: dict[str, Any] = {}
    for rec in c.JsonlStore(c.RUNS_FILE).iter_records():
        agg = runs.setdefault(
            rec["command"], {"runs": 0, "requests": 0, "saw_429": False, "status_counts": {}}
        )
        agg["runs"] += 1
        agg["requests"] += rec.get("requests", 0)
        agg["saw_429"] = agg["saw_429"] or bool(rec.get("saw_429"))
        for k, v in (rec.get("status_counts") or {}).items():
            agg["status_counts"][k] = agg["status_counts"].get(k, 0) + v
    manifest = {
        "generated_at_utc": c.utc_now_iso(),
        "stores": stores,
        "runs": runs,
        "coverage": coverage() if FEATURES.exists() else None,
        "mapping": mapping_report(),
    }
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    (out / "manifest.json").write_text(text, encoding="utf-8", newline="\n")
    with (out / "sample.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for name in ("predictor.jsonl", "starters_tip.jsonl"):
            for i, rec in enumerate(c.JsonlStore(name).iter_records()):
                if i >= 12:
                    break
                fh.write(json.dumps({"store": name, **rec}, sort_keys=True) + "\n")
    return {"manifest": str(out / "manifest.json"), "stores": list(stores)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["build-features", "coverage", "mapping", "pin", "run", "manifest"])
    args = ap.parse_args(argv)
    if args.cmd == "build-features":
        out: Any = build_features()
    elif args.cmd == "coverage":
        out = coverage()
    elif args.cmd == "mapping":
        out = mapping_report()
    elif args.cmd == "pin":
        out = cmd_pin()
    elif args.cmd == "manifest":
        out = cmd_manifest()
    else:
        out = cmd_run()
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
