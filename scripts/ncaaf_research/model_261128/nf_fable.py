"""Fable's ideas 1 and 2 for the NCAAF research model: harness for the pre-registered single 2025 read (quick 261129-l0u).

Research only. Nothing here touches src/, config/, ledgers, buyer state or scheduled tasks.

    idea 1  the lagged market-gap rating correction: per team, the shrunk mean of (ESPN close minus model) over its
            EARLIER games of the same season is added to the margin (home minus away) and the total (home plus away).
            This game's own close is never used and only closes of games admitted before decision time T enter.
    idea 2  an out-of-fold stack of the ridge research model with the v5 engine raw margin (margin only), alone and
            combined with idea 1.

Judged on prediction accuracy (paired absolute-error gain of margin and total), never on beating the market.

FORBIDDEN before the pin commit: any 2025 or 2026 outcome, close or v5 replay row. 2026 is never read in this task, with or
without a token (``guard_2025``). Frame-level access (``frame.games``) is unguarded by design, so this module reaches
games only through ``nf_model.universe_games(frame, seasons)``.

    python nf_fable.py table       regenerate the 2018-2024 out-of-sample table from repo code and compare it with Fable's
    python nf_fable.py reproduce   reproduce Fable's walk-forward point values (2021-2024) on the regenerated table
    python nf_fable.py rehearse    run the READ code path (``evaluate``) on 2024 with coefficients fitted on 2018-2023

The 2025 read itself is ``nf_fable_pin.py read`` (pin guard, one-read claim, token).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nf_common  # sets OPENBLAS_NUM_THREADS before numpy loads
import nf_eval
import nf_frame
import nf_lines
import nf_model
import numpy as np
from nf_common import (
    OUT,
    REPO,
    SealedError,
    assert_no_outcome_keys,
    canonical_sha256,
    file_sha256,
    read_json,
    write_json,
)
from nf_lines import Close
from scipy.special import ndtr

SEASON_SET = "fable_ideas_2025_261129"
QUICK = "261129-l0u"
TRAIN_SEASONS: tuple[int, ...] = tuple(range(2018, 2025))
READ_SEASON = 2025
SHRINK_K = 2.0  # shrink count of the lagged gap mean: mean * n / (n + k)
N_BOOT = 2000
SEED = 0
NOT_EVALUATED = "NOT EVALUATED"
LEVEL = 0.90
PCT_LO, PCT_HI = 5.0, 95.0  # the 90% percentile interval

OUTDIR = OUT / "fable_261129"
LAB = REPO / "data" / "research" / "ncaaf_lab_261127" / "inputs"
REPLAY = LAB / "v5_replay_rows.jsonl"
HISTORY = LAB / "history_snapshot.jsonl"
LINES = nf_lines.ESPN_LINES
PRED = OUT / "predictions_2025_2026.jsonl"
MODEL_SPEC = HERE / "model_spec_261128.json"
ARCHIVE = HERE / "fable_261129"
TABLE = OUTDIR / "oos_2018_2024.jsonl"
TABLE_MANIFEST = OUTDIR / "table_manifest.json"
REPRODUCTION = OUTDIR / "reproduction_2018_2024.json"
REHEARSAL = OUTDIR / "rehearsal_2024.json"
REHEARSAL_MD = OUTDIR / "rehearsal_2024.md"
SCRATCH_OOS = Path(
    "C:/Users/Vince/AppData/Local/Temp/claude/3c4e37e4a6ec2934/415fc9dc-34ac-45dd-bc69-b85e0f967b43/scratchpad/ncaaf_v2/oos"
)

SERVING_PARITY_RISK = (
    "the coefficients are fitted on ESPN consensus closes; a served version would use another line source "
    "(pre-kickoff capture from 2026-11-15, ledger decision-time lines, or CFBD /lines); no overlap window outside the "
    "sealed 2026 season exists to test it here; it must be tested on overlap weeks before any serving decision"
)
DISCLOSURES: tuple[str, ...] = (
    (
        "2025 outcomes of the base model were already read once (read_log sealed_2025_2026, 2026-11-28T15:17:15Z, "
        "report_261128.md), Fable cites 2025 holdout aggregates, and every lined window 2016-2025 was read by earlier "
        "studies. This read is pre-registered for ideas 1 and 2 only. It is not a fresh holdout."
    ),
    "The v5 engine's hand-set constants were chosen with sight of 2016-2025, so I2M and I12M are optimistic on 2025.",
    (
        "The base heads are fit on 2017-2023, so 2025 base predictions are two seasons ahead of their head fit, while the "
        "training rows are one season ahead."
    ),
    (
        "The design is exploratory: Fable ran 14 walk-forward tests and 3 slope tables, and chose k = 2 among 1, 2 and 4 "
        "with sight of 2021-2024."
    ),
    "The serving line-source parity risk: " + SERVING_PARITY_RISK + ".",
    (
        "Planning-time outcome-free facts: the lab lines hold 934 rows for 2025 and none for 2026; the lab v5 replay holds "
        "941 rows for 2025 and none for 2026; the predictions file holds 934 rows for 2025 and 837 for 2026; the ledger "
        "holds no NCAAF row before 2026-08-29 (checked with count only)."
    ),
)
SEALED_STATEMENT = "2026 stays sealed for a later confirmation read; no 2026 outcome, close or replay row was read in this task"
ARMS = ("I1M", "I1T", "I2M", "I12M")
TABLE_FIELDS = (  # the 17 fields of Fable's scratchpad table
    "event_id",
    "season",
    "et",
    "week",
    "game_class",
    "neutral",
    "postseason",
    "min_gp",
    "sgn",
    "mu_m",
    "mu_t",
    "margin",
    "total",
    "p_home",
    "sd_m",
    "close_spread",
    "close_total",
)
BASE_FIELDS = (
    "event_id",
    "season",
    "et_date",
    "kickoff_utc",
    "home_id",
    "away_id",
    "mu_margin",
    "mu_total",
    "scale_margin",
    "min_gp",
    "game_class",
    "week",
    "postseason",
)


# ================================================================================================ season guard
def guard_2025(seasons: Iterable[Any], token: object | None) -> None:
    """Every gated loader calls this FIRST. 2026 is refused even with a valid token (it stays sealed in this task);
    2025 needs the token; seasons <= 2024 pass. A missing, bool or non-int season is refused (fail closed)."""
    seasons = list(seasons)
    for s in seasons:
        if isinstance(s, bool) or not isinstance(s, int):
            raise SealedError(f"season {s!r} is missing or not an int; refused (fail closed)")
        if s >= 2026:
            raise SealedError(f"season {s}: 2026 stays sealed in quick {QUICK} whatever the token")
    nf_common.guard_seasons(seasons, token)


# ================================================================================================ loaders (gated)
def _parse_closes(seasons: Iterable[int], path: Path = LINES) -> dict[str, Close]:
    """The ONE close parser (training 2018-2024 and the 2025 read): ``season_year`` is read first and a row of another
    season is skipped before any other field; the margin close is minus ``selected.home_spread_line``. Identical to the
    ``nf_lines.load_closes`` parse (a test pins the equality on 2024)."""
    keep = set(seasons)
    out: dict[str, Close] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r: dict[str, Any] = json.loads(line)
            season = r.get("season_year")
            if isinstance(season, bool) or not isinstance(season, int) or season not in keep:
                continue
            sel = r.get("selected") or {}
            spread, total = sel.get("home_spread_line"), sel.get("total_line")
            if spread is None and total is None:
                continue
            out[str(r["event_id"])] = Close(
                None if spread is None else float(spread), None if total is None else float(total)
            )
    return out


def load_closes_for(seasons: Iterable[int], token: object | None, *, path: Path = LINES) -> dict[str, Close]:
    seasons = list(seasons)
    guard_2025(seasons, token)
    return _parse_closes(seasons, path)


def load_v5_raw(
    seasons: Iterable[int], token: object | None, *, path: Path = REPLAY
) -> tuple[dict[str, dict[str, Any]], int]:
    """event_id -> {event_id, season, raw_margin, raw_total} from the lab v5 replay, plus the count of skipped rows
    (non-finite raw values). The replay rows CARRY OUTCOMES (margin, total): they are never copied."""
    seasons = list(seasons)
    guard_2025(seasons, token)
    keep = set(seasons)
    out: dict[str, dict[str, Any]] = {}
    skipped = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            season = r.get("season")
            if isinstance(season, bool) or not isinstance(season, int) or season not in keep:
                continue
            rm, rt = r.get("raw_margin"), r.get("raw_total")
            if not (isinstance(rm, int | float) and isinstance(rt, int | float)) or not (
                math.isfinite(rm) and math.isfinite(rt)
            ):
                skipped += 1
                continue
            row = {
                "event_id": str(r["event_id"]),
                "season": season,
                "raw_margin": float(rm),
                "raw_total": float(rt),
            }
            assert_no_outcome_keys(row)
            out[row["event_id"]] = row
    return out, skipped


def load_base_predictions_2025(path: Path = PRED) -> list[dict[str, Any]]:
    """Outcome-free 2025 base rows (no token needed). The season key is read first and a row that is not exactly 2025
    (the 2026 rows, any junk) is dropped before another field is read. Rows with a no_call are dropped."""
    out: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            season = r.get("season")
            if isinstance(season, bool) or not isinstance(season, int) or season != READ_SEASON:
                continue
            if r.get("no_call") is not None:
                continue
            row = {
                "event_id": str(r["event_id"]),
                "season": season,
                "et_date": r["et_date"],
                "kickoff_utc": r["kickoff_utc"],
                "home_id": str(r["home_id"]),
                "away_id": str(r["away_id"]),
                "mu_margin": float(r["mu_margin"]),
                "mu_total": float(r["mu_total"]),
                "scale_margin": float(r["scale_margin"]),
                "min_gp": int(r["min_gp"]),
                "game_class": r["game_class"],
                "week": r.get("week"),
                "postseason": bool(r.get("postseason")),
            }
            assert_no_outcome_keys(row)
            out.append(row)
    return out


def validate_base_rows(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Pre-claim sanity of the outcome-free base rows: a failure here is a REFUSED with the read log unchanged."""
    bad: list[str] = []
    seen: set[str] = set()
    for r in rows:
        eid = r.get("event_id")
        if not eid or eid in seen:
            bad.append(f"event_id missing or duplicated: {eid!r}")
        seen.add(str(eid))
        if not r.get("home_id") or not r.get("away_id") or r["home_id"] == r["away_id"]:
            bad.append(f"{eid}: team ids missing or equal")
        try:
            nf_common.utc_dt(r["kickoff_utc"])
        except (ValueError, KeyError, TypeError):
            bad.append(f"{eid}: kickoff_utc does not parse")
        if not r.get("et_date"):
            bad.append(f"{eid}: et_date missing")
        sm = r.get("scale_margin")
        if not isinstance(sm, float) or not math.isfinite(sm) or sm <= 0.0:
            bad.append(f"{eid}: scale_margin not finite and positive")
        for k in ("mu_margin", "mu_total"):
            if not isinstance(r.get(k), float) or not math.isfinite(r[k]):
                bad.append(f"{eid}: {k} not finite")
        if r.get("season") != READ_SEASON:
            bad.append(f"{eid}: season {r.get('season')!r} is not {READ_SEASON}")
    return bad


def load_outcomes_2025(
    frame: Any, event_ids: Iterable[str], token: object | None, *, season: int = READ_SEASON
) -> dict[str, tuple[int, int]]:
    """event_id -> (margin, total) of the final 2025 games in ``event_ids``. Games are reached only through
    ``universe_games(frame, [season], token)``; no other season is ever iterated. ``season`` exists so a test can prove
    the 2026 refusal on this very loader; the read passes the default."""
    guard_2025([season], token)
    want = {str(e) for e in event_ids}
    out: dict[str, tuple[int, int]] = {}
    for g in nf_model.universe_games(frame, [season], token):
        if g.event_id not in want:
            continue
        assert g.season == season and g.home_score is not None and g.away_score is not None
        out[g.event_id] = (g.home_score - g.away_score, g.home_score + g.away_score)
    return out


# ================================================================================================ the lagged term
@cache
def _kick(text: str) -> datetime:
    return nf_common.utc_dt(text)


def admitted_earlier(h: Mapping[str, Any], g: Mapping[str, Any]) -> bool:
    """The pinned admission rule (mirrors the frame's history admission): game ``h`` may inform target ``g`` only when
    it is another game of the same season, its ET date is STRICTLY earlier, and it was final and recorded
    (kickoff + 5 h) by g's decision time (09:00Z of g's ET date)."""
    return bool(
        h["event_id"] != g["event_id"]
        and h["season"] == g["season"]
        and h["et_date"] < g["et_date"]
        and _kick(h["kickoff_utc"]) + nf_frame.ADMIT_LAG <= nf_frame.decision_time(g["et_date"])
    )


Admit = Callable[[Mapping[str, Any], Mapping[str, Any]], bool]


@dataclass(frozen=True, slots=True)
class LagTerm:
    x_m: float
    x_t: float
    n_m_home: int
    n_m_away: int
    n_t_home: int
    n_t_away: int


def _shrunk(values: Sequence[float], k: float) -> float:
    n = len(values)
    return 0.0 if n == 0 else float(sum(values) / n) * n / (n + k)


def lagged_terms(
    rows: Sequence[Mapping[str, Any]],
    closes: Mapping[str, Close],
    *,
    k: float = SHRINK_K,
    admit: Admit = admitted_earlier,
) -> dict[str, LagTerm]:
    """Per event_id: x_m = s_m(home) - s_m(away), x_t = s_t(home) + s_t(away), where s is the shrunk mean (n / (n + k)) of a
    team's gaps over its admitted earlier games of the same season (teams keyed by (season, team_id)).

    margin gap of an earlier game H: (-home_spread_line - mu_margin) for H's home team, its negative for H's away team,
    only when H has a spread close. total gap: (total_line - mu_total) for both teams, only when H has a total close.
    ``rows`` are final games only. A game's own close can never enter: ``admit`` excludes h == g (and its date check
    excludes later games); ``admit`` is a parameter so tests can inject a leaky mutant."""
    by_team: dict[tuple[int, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_team[(r["season"], r["home_id"])].append(r)
        by_team[(r["season"], r["away_id"])].append(r)

    def state(g: Mapping[str, Any], team: str) -> tuple[list[float], list[float]]:
        gm: list[float] = []
        gt: list[float] = []
        for h in by_team.get((g["season"], team), ()):
            if not admit(h, g):
                continue
            c = closes.get(h["event_id"])
            if c is None:
                continue
            if c.home_spread_line is not None:
                gap = -c.home_spread_line - h["mu_margin"]
                gm.append(gap if h["home_id"] == team else -gap)
            if c.total_line is not None:
                gt.append(c.total_line - h["mu_total"])
        return gm, gt

    out: dict[str, LagTerm] = {}
    for g in rows:
        mh, th = state(g, g["home_id"])
        ma, ta = state(g, g["away_id"])
        out[g["event_id"]] = LagTerm(
            _shrunk(mh, k) - _shrunk(ma, k),
            _shrunk(th, k) + _shrunk(ta, k),
            len(mh),
            len(ma),
            len(th),
            len(ta),
        )
    return out


def to_base_rows(table_rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Table rows -> the base-row form shared by training and the read."""
    return [
        {
            "event_id": r["event_id"],
            "season": r["season"],
            "et_date": r["et"],
            "kickoff_utc": r["kickoff_utc"],
            "home_id": r["home_id"],
            "away_id": r["away_id"],
            "mu_margin": r["mu_m"],
            "mu_total": r["mu_t"],
            "scale_margin": r["sd_m"],
            "min_gp": r["min_gp"],
            "game_class": r["game_class"],
            "week": r["week"],
            "postseason": r["postseason"],
        }
        for r in table_rows
    ]


def closes_from_table(table_rows: Iterable[Mapping[str, Any]]) -> dict[str, Close]:
    out: dict[str, Close] = {}
    for r in table_rows:
        if r.get("close_spread") is None and r.get("close_total") is None:
            continue
        out[r["event_id"]] = Close(r.get("close_spread"), r.get("close_total"))
    return out


def chronological_rows(rows: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Canonical game order (also the bootstrap order): ET date, kickoff, event id."""
    return sorted(rows, key=lambda r: (r["et_date"], r["kickoff_utc"], r["event_id"]))


# ================================================================================================ frozen OLS fits
def _design(arm: str, mu: float, v5m: float | None, xm: float, xt: float) -> list[float] | None:
    if arm == "I1M":
        return [xm]
    if arm == "I1T":
        return [xt]
    if v5m is None:
        return None
    if arm == "I2M":
        return [1.0, mu, v5m]
    if arm == "I12M":
        return [1.0, mu, v5m, xm]
    raise ValueError(f"unknown arm {arm!r}")


def fit_frozen(table_rows: Sequence[Mapping[str, Any]], terms: Mapping[str, LagTerm]) -> dict[str, Any]:
    """OLS (``np.linalg.lstsq``, exactly Fable's) of the residual on the arm's design. ``table_rows`` use the table
    naming (mu_m, mu_t, margin, total, v5_raw_margin). Refuses any row of a sealed season."""
    for r in table_rows:
        s = r.get("season")
        if isinstance(s, bool) or not isinstance(s, int) or s >= READ_SEASON:
            raise SealedError(f"fit_frozen refuses season {s!r}: coefficients are fitted on 2018-2024 only")
    coefs: dict[str, Any] = {}
    for arm in ARMS:
        xs: list[list[float]] = []
        ys: list[float] = []
        excluded = 0
        for r in table_rows:
            t = terms[r["event_id"]]
            d = _design(arm, r["mu_m"], r.get("v5_raw_margin"), t.x_m, t.x_t)
            if d is None:
                excluded += 1
                continue
            xs.append(d)
            ys.append((r["total"] - r["mu_t"]) if arm == "I1T" else (r["margin"] - r["mu_m"]))
        beta = np.linalg.lstsq(np.array(xs), np.array(ys), rcond=None)[0]
        coefs[arm] = {
            "coef": [float(b) for b in beta],
            "n": len(ys),
            "excluded_no_v5": excluded,
            "fit_seasons": sorted({int(r["season"]) for r in table_rows}),
        }
    return coefs


# ================================================================================================ statistics
def boot_by_game(gains: Sequence[float]) -> tuple[float, float]:
    """5th and 95th percentile of ``N_BOOT`` bootstrap means resampling games with replacement. A FRESH
    ``default_rng(SEED)`` per call (an interval never depends on call order)."""
    d = np.asarray(gains, dtype=float)
    if len(d) == 0:
        raise ValueError("no games to bootstrap")
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(d), (N_BOOT, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, PCT_LO)), float(np.percentile(m, PCT_HI))


def boot_by_cluster(gains: Sequence[float], keys: Sequence[Any]) -> tuple[float, float, int]:
    """Descriptive: resample clusters (ET dates) with replacement; the mean is the ratio of summed gain to games."""
    groups: dict[Any, list[float]] = defaultdict(list)
    for g, k in zip(gains, keys, strict=True):
        groups[k].append(float(g))
    sums = np.array([sum(v) for v in groups.values()])
    cnts = np.array([len(v) for v in groups.values()])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(sums), (N_BOOT, len(sums)))
    m = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return float(np.percentile(m, PCT_LO)), float(np.percentile(m, PCT_HI)), len(sums)


def verdict(lo: float) -> str:
    """SURVIVES only when the lower bound of the 90% interval is above 0; an interval holding 0, or wholly below it, is
    KILLED."""
    return "SURVIVES" if lo > 0 else "KILLED"


def interval(gains: Sequence[float]) -> dict[str, Any]:
    d = np.asarray(gains, dtype=float)
    lo, hi = boot_by_game(d)
    return {"n": len(d), "point": float(d.mean()), "ci90_by_game": [lo, hi]}


def lower_median(values: Sequence[str]) -> str:
    s = sorted(values)
    return s[(len(s) - 1) // 2]


# ================================================================================================ evaluation
def fable_bucket(r: Mapping[str, Any]) -> str:
    if r["game_class"] == "FBS-FCS":
        return "FBS-FCS"
    g = r["min_gp"]
    return "FBS gp0" if g == 0 else "FBS gp1-2" if g <= 2 else "FBS gp3-5" if g <= 5 else "FBS gp6+"


FABLE_BUCKETS = ("FBS-FCS", "FBS gp0", "FBS gp1-2", "FBS gp3-5", "FBS gp6+")


@dataclass(slots=True)
class GameRow:
    """One scored game: base projection, the four corrected projections and the actuals."""

    event_id: str
    season: int
    et_date: str
    game_class: str
    min_gp: int
    week: Any
    postseason: bool
    scale_margin: float
    margin: float
    total: float
    mu_m: float
    mu_t: float
    p_i1m: float
    p_i1t: float
    p_i2m: float | None
    p_i12m: float | None
    x_m: float
    x_t: float
    close_m: float | None  # margin close = minus the home spread line
    close_t: float | None
    has_lag_m: bool  # an admitted earlier game with a spread close exists for either team
    has_lag_t: bool


def compute_games(
    base_rows: Sequence[Mapping[str, Any]],
    outcomes: Mapping[str, tuple[float, float]],
    closes: Mapping[str, Close],
    v5: Mapping[str, Mapping[str, Any]],
    coefs: Mapping[str, Any],
    *,
    season: int,
    admit: Admit = admitted_earlier,
) -> list[GameRow]:
    rows = [r for r in chronological_rows(base_rows) if r["season"] == season and r["event_id"] in outcomes]
    terms = lagged_terms(rows, closes, admit=admit)
    b = {a: coefs[a]["coef"] for a in ARMS}
    out: list[GameRow] = []
    for r in rows:
        t = terms[r["event_id"]]
        y_m, y_t = outcomes[r["event_id"]]
        raw = v5.get(r["event_id"])
        v5m = None if raw is None else float(raw["raw_margin"])
        c = closes.get(r["event_id"])
        p2 = d2 = None
        if v5m is not None:
            p2 = r["mu_margin"] + float(np.dot(b["I2M"], [1.0, r["mu_margin"], v5m]))
            d2 = r["mu_margin"] + float(np.dot(b["I12M"], [1.0, r["mu_margin"], v5m, t.x_m]))
        out.append(
            GameRow(
                event_id=r["event_id"],
                season=r["season"],
                et_date=r["et_date"],
                game_class=r["game_class"],
                min_gp=r["min_gp"],
                week=r.get("week"),
                postseason=bool(r.get("postseason")),
                scale_margin=r["scale_margin"],
                margin=float(y_m),
                total=float(y_t),
                mu_m=r["mu_margin"],
                mu_t=r["mu_total"],
                p_i1m=r["mu_margin"] + b["I1M"][0] * t.x_m,
                p_i1t=r["mu_total"] + b["I1T"][0] * t.x_t,
                p_i2m=p2,
                p_i12m=d2,
                x_m=t.x_m,
                x_t=t.x_t,
                close_m=None if c is None or c.home_spread_line is None else -c.home_spread_line,
                close_t=None if c is None else c.total_line,
                has_lag_m=(t.n_m_home + t.n_m_away) > 0,
                has_lag_t=(t.n_t_home + t.n_t_away) > 0,
            )
        )
    return out


def gains_for(games: Sequence[GameRow]) -> dict[str, list[tuple[GameRow, float]]]:
    """Per test: (game, paired gain) with gain = |actual - base| - |actual - idea| (positive = the idea is more accurate)."""
    g: dict[str, list[tuple[GameRow, float]]] = {a: [] for a in ARMS}
    for r in games:
        g["I1M"].append((r, abs(r.margin - r.mu_m) - abs(r.margin - r.p_i1m)))
        g["I1T"].append((r, abs(r.total - r.mu_t) - abs(r.total - r.p_i1t)))
        if r.p_i2m is not None and r.p_i12m is not None:
            g["I2M"].append((r, abs(r.margin - r.mu_m) - abs(r.margin - r.p_i2m)))
            g["I12M"].append((r, abs(r.margin - r.mu_m) - abs(r.margin - r.p_i12m)))
    return g


def _test_block(arm: str, pairs: Sequence[tuple[GameRow, float]], n_all: int) -> dict[str, Any]:
    gains = [g for _, g in pairs]
    lo, hi = boot_by_game(gains)
    is_total = arm == "I1T"
    base_err = [abs((r.total - r.mu_t) if is_total else (r.margin - r.mu_m)) for r, _ in pairs]
    idea = {"I1M": "p_i1m", "I1T": "p_i1t", "I2M": "p_i2m", "I12M": "p_i12m"}[arm]
    idea_err = [abs((r.total if is_total else r.margin) - getattr(r, idea)) for r, _ in pairs]
    return {
        "n": len(pairs),
        "n_excluded": n_all - len(pairs),
        "n_no_lag": sum(1 for r, _ in pairs if not (r.has_lag_t if is_total else r.has_lag_m)),
        "base_mae": float(np.mean(base_err)),
        "idea_mae": float(np.mean(idea_err)),
        "point": float(np.mean(gains)),
        "ci90_by_game": [lo, hi],
        "verdict": verdict(lo),
    }


def _bucket_blocks(pairs: Sequence[tuple[GameRow, float]], split_date: str) -> dict[str, Any]:
    """DESCRIPTIVE ONLY, never a verdict."""
    groups: dict[str, Callable[[GameRow], bool]] = {
        "H1 (et_date <= split)": lambda r: r.et_date <= split_date,
        "H2 (et_date > split)": lambda r: r.et_date > split_date,
        "early (min_gp 0-2)": lambda r: r.min_gp <= 2,
        "late (min_gp >= 3)": lambda r: r.min_gp >= 3,
        "FBS-FCS": lambda r: r.game_class == "FBS-FCS",
        "FBS-FBS": lambda r: r.game_class == "FBS-FBS",
        **{f"Fable: {b}": (lambda r, b=b: fable_bucket(_as_map(r)) == b) for b in FABLE_BUCKETS},
    }
    out: dict[str, Any] = {}
    for name, pred in groups.items():
        sel = [g for r, g in pairs if pred(r)]
        out[name] = interval(sel) if len(sel) >= 2 else {"n": len(sel), "point": None, "ci90_by_game": None}
    return out


def _as_map(r: GameRow) -> dict[str, Any]:
    return {"game_class": r.game_class, "min_gp": r.min_gp}


def _eval_row(r: GameRow, pm: float, pt: float, lined: bool) -> dict[str, Any]:
    return {
        "season": r.season,
        "event_id": r.event_id,
        "game_class": r.game_class,
        "min_gp": r.min_gp,
        "week": r.week,
        "postseason": r.postseason,
        "lined": lined,
        "margin": r.margin,
        "total": r.total,
        "proj_margin": pm,
        "proj_total": pt,
        "p_home": float(ndtr(pm / r.scale_margin)),
        "et_date": r.et_date,
    }


def _arm_rows(games: Sequence[GameRow]) -> dict[str, list[dict[str, Any]]]:
    """Accuracy arms. base and I1 on every game; I2 (base total) and I12 (idea-1 total) on the games with a v5 raw value,
    with the base shown on that same subset (base_v5)."""
    arms: dict[str, list[dict[str, Any]]] = {"base": [], "I1": [], "base_v5": [], "I2": [], "I12": []}
    for r in games:
        lined = r.close_m is not None
        arms["base"].append(_eval_row(r, r.mu_m, r.mu_t, lined))
        arms["I1"].append(_eval_row(r, r.p_i1m, r.p_i1t, lined))
        if r.p_i2m is not None and r.p_i12m is not None:
            arms["base_v5"].append(_eval_row(r, r.mu_m, r.mu_t, lined))
            arms["I2"].append(_eval_row(r, r.p_i2m, r.mu_t, lined))
            arms["I12"].append(_eval_row(r, r.p_i12m, r.p_i1t, lined))
    return arms


def secondary_record(
    arms: Mapping[str, Sequence[Mapping[str, Any]]],
    closes_m: Mapping[str, float | None],
    closes_t: Mapping[str, float | None],
) -> dict[str, Any]:
    """Plain record on games with a close, never a criterion. Spread: home when projected margin > cm, away when it is
    below, pass when equal; totals: over above the close, under below, pass when equal; a push when the actual equals the
    line. Flat 1 unit at an assumed 50 cent price: win +1.00, loss -1.00, push 0. ROI = PnL / bets; win rate = W / (W + L)."""

    def tally(results: Iterable[int]) -> dict[str, Any]:
        res = list(results)
        w, lo, p = res.count(1), res.count(-1), res.count(0)
        bets = w + lo + p
        return {
            "bets": bets,
            "wins": w,
            "losses": lo,
            "pushes": p,
            "pnl_units": float(w - lo),
            "roi": None if bets == 0 else float((w - lo) / bets),
            "win_rate": None if (w + lo) == 0 else float(w / (w + lo)),
        }

    out: dict[str, Any] = {}
    for name, rows in arms.items():
        spread: list[int] = []
        totals: list[int] = []
        for r in rows:
            cm, ct = closes_m.get(r["event_id"]), closes_t.get(r["event_id"])
            if cm is not None and r["proj_margin"] != cm:
                home = r["proj_margin"] > cm
                if r["margin"] == cm:
                    spread.append(0)
                else:
                    spread.append(1 if (r["margin"] > cm) == home else -1)
            if ct is not None and r["proj_total"] != ct:
                over = r["proj_total"] > ct
                if r["total"] == ct:
                    totals.append(0)
                else:
                    totals.append(1 if (r["total"] > ct) == over else -1)
        out[name] = {"spread": tally(spread), "total": tally(totals)}
    return out


def evaluate(
    base_rows: Sequence[Mapping[str, Any]],
    outcomes: Mapping[str, tuple[float, float]],
    closes: Mapping[str, Close],
    v5: Mapping[str, Mapping[str, Any]],
    coefs: Mapping[str, Any],
    *,
    season: int,
    token: object | None,
    split_date: str | None = None,
) -> dict[str, Any]:
    """The ONE evaluation used by the rehearsal and the read. The four pinned tests are computed first; every descriptive
    block runs in its own try so a failure there never loses the verdicts (it becomes a NOT EVALUATED cell)."""
    guard_2025([season], token)
    games = compute_games(base_rows, outcomes, closes, v5, coefs, season=season)
    if not games:
        raise ValueError(f"no scored games for season {season}")
    assert all(g.season == season for g in games)
    pairs = gains_for(games)
    split = split_date or lower_median([g.et_date for g in games])
    res: dict[str, Any] = {
        "season": season,
        "seasons_read": sorted({g.season for g in games}),
        "n_games": len(games),
        "n_with_v5": sum(1 for g in games if g.p_i2m is not None),
        "n_lined_margin": sum(1 for g in games if g.close_m is not None),
        "n_lined_total": sum(1 for g in games if g.close_t is not None),
        "split_date": split,
        "tests": {},
        "errors": {},
    }
    t = res["tests"]
    for (
        a
    ) in ARMS:  # each pinned test is built on its own: one empty or failing arm never takes the others down
        try:
            t[a] = _test_block(a, pairs[a], len(games))
        except Exception as exc:  # noqa: BLE001
            res["errors"][f"test_{a}"] = f"{type(exc).__name__}: {exc}"

    def arm_verdict(a: str) -> str:
        return t[a]["verdict"] if a in t else NOT_EVALUATED

    v1 = [arm_verdict("I1M"), arm_verdict("I1T")]
    res["idea_verdicts"] = {
        "idea1": {
            "verdict": "KILLED"
            if "KILLED" in v1
            else ("SURVIVES" if v1 == ["SURVIVES", "SURVIVES"] else NOT_EVALUATED),
            "failing": [a for a, v in zip(("I1M", "I1T"), v1, strict=True) if v != "SURVIVES"],
        },
        "idea2": {"verdict": arm_verdict("I2M"), "decided_by": "I2M"},
        "idea12": {"verdict": arm_verdict("I12M"), "decided_by": "I12M"},
    }

    def block(name: str, fn: Callable[[], Any]) -> None:
        try:
            res[name] = fn()
        except Exception as exc:  # noqa: BLE001 - a descriptive block must never lose the pinned verdicts
            res["errors"][name] = f"{type(exc).__name__}: {exc}"

    block("buckets", lambda: {a: _bucket_blocks(pairs[a], split) for a in ARMS if pairs[a]})
    block(
        "cluster_by_et_date",
        lambda: {
            a: dict(
                zip(
                    ("lo", "hi", "n_clusters"),
                    boot_by_cluster([g for _, g in pairs[a]], [r.et_date for r, _ in pairs[a]]),
                    strict=True,
                )
            )
            for a in ARMS
            if pairs[a]
        },
    )
    arms = _arm_rows(games)
    block("accuracy", lambda: {k: nf_eval.score_rows(v, token=token) for k, v in arms.items()})
    cm_map = {g.event_id: g.close_m for g in games}
    ct_map = {g.event_id: g.close_t for g in games}

    def close_reference() -> dict[str, Any]:
        lm = [g for g in games if g.close_m is not None]
        lt = [g for g in games if g.close_t is not None]
        return {
            "n_margin": len(lm),
            "close_margin_mae": float(np.mean([abs(g.margin - g.close_m) for g in lm])) if lm else None,
            "base_margin_mae_same_games": float(np.mean([abs(g.margin - g.mu_m) for g in lm]))
            if lm
            else None,
            "n_total": len(lt),
            "close_total_mae": float(np.mean([abs(g.total - g.close_t) for g in lt])) if lt else None,
            "base_total_mae_same_games": float(np.mean([abs(g.total - g.mu_t) for g in lt])) if lt else None,
        }

    block("close_reference", close_reference)

    def tripwire() -> dict[str, Any]:
        out: dict[str, Any] = {}
        for arm, attr in (("I1M", "p_i1m"), ("I2M", "p_i2m"), ("I12M", "p_i12m")):
            sel = [g for g in games if g.close_m is not None and getattr(g, attr) is not None]
            if not sel:
                out[arm] = {"n": 0, "leak_suspect": False}
                continue
            a = float(np.mean([abs(g.margin - getattr(g, attr)) for g in sel]))
            c = float(np.mean([abs(g.margin - g.close_m) for g in sel]))
            out[arm] = {"n": len(sel), "arm_margin_mae": a, "close_margin_mae": c, "leak_suspect": a < c}
        out["any_leak_suspect"] = any(v.get("leak_suspect") for v in out.values())
        return out

    block("tripwire", tripwire)
    block("secondary_record", lambda: secondary_record(arms, cm_map, ct_map))
    return res


def result_json(res: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(nf_common.clean(dict(res)), sort_keys=True))


# ================================================================================================ the table
def _archived_configs() -> dict[str, dict[str, Any]]:
    """RC and MC keyword literals of Fable's archived ``oos_table.py`` (parsed, not imported)."""
    tree = ast.parse((ARCHIVE / "oos_table.py.txt").read_text(encoding="utf-8"))
    found: dict[str, dict[str, Any]] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("RC", "MC")
        ):
            call = node.value
            assert isinstance(call, ast.Call)
            found[node.targets[0].id] = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
    return found


def _configs() -> tuple[Any, Any, dict[str, Any], dict[str, Any]]:
    from nf_ratings import RatingConfig

    spec = read_json(MODEL_SPEC)
    rcd = dict(spec["rating_config"])
    mcd = dict(spec["model_config"])
    rc = RatingConfig(**{**rcd, "cap": tuple(rcd["cap"]) if rcd.get("cap") else None})
    mc = nf_model.ModelConfig(**mcd)
    return rc, mc, rcd, mcd


def build_table(frame: Any | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """In-repo successor of Fable's ``oos_table.py``: season t (2018..2024) is predicted by heads and distribution fitted
    on 2017..t-1 only (same calls, same order). Returns the rows and a small facts dict for the manifest."""
    from nf_fit import Engines

    rc, mc, rcd, mcd = _configs()
    archived = _archived_configs()
    rc_mc_equal = archived.get("RC") == rcd and archived.get("MC") == mcd
    if frame is None:
        frame = nf_frame.load_frame()
    closes, lines_sha = nf_lines.load_closes(2024)
    v5, v5_skipped = load_v5_raw(TRAIN_SEASONS, None)
    eng = Engines(frame).get(rc)
    rows: list[dict[str, Any]] = []
    for t in TRAIN_SEASONS:
        res = nf_model.fit_pipeline(
            eng, mc, fit_seasons=tuple(range(2017, t)), predict_seasons=(2016, *range(2017, t + 1))
        )
        games = [
            g for g in nf_model.chronological(nf_model.universe_games(frame, [t])) if g.event_id in res.points
        ]
        pts = [res.points[g.event_id] for g in games]
        d = res.fit.dist
        cov = [nf_model.point_covariates(p, d.cond_scale) for p in pts]
        mu_m = np.array([p.mu_margin for p in pts])
        s_m = np.exp(np.array([c[0] for c in cov]) @ np.array(d.gamma_margin))
        mpmf = nf_model.margin_pmf_matrix(mu_m, s_m, d.family, d.nu_margin, d.key_mult)
        p_home = mpmf[:, nf_model.KEY_OFFSET + 1 :].sum(axis=1)
        for i, g in enumerate(games):
            assert g.season == t and g.home_score is not None and g.away_score is not None
            c = closes.get(g.event_id)
            raw = v5.get(g.event_id)
            rows.append(
                {
                    "event_id": g.event_id,
                    "season": g.season,
                    "et": g.et,
                    "week": g.week,
                    "game_class": g.game_class,
                    "neutral": g.neutral,
                    "postseason": g.postseason,
                    "min_gp": pts[i].min_gp,
                    "sgn": pts[i].sgn,
                    "mu_m": pts[i].mu_margin,
                    "mu_t": pts[i].mu_total,
                    "margin": g.home_score - g.away_score,
                    "total": g.home_score + g.away_score,
                    "p_home": float(p_home[i]),
                    "sd_m": float(s_m[i]),
                    "close_spread": None if c is None else c.home_spread_line,
                    "close_total": None if c is None else c.total_line,
                    "kickoff_utc": g.kickoff_iso,
                    "home_id": str(g.home_id),
                    "away_id": str(g.away_id),
                    "v5_raw_margin": None if raw is None else raw["raw_margin"],
                    "v5_raw_total": None if raw is None else raw["raw_total"],
                }
            )
        print(f"season {t}: {len(games)} games", flush=True)
    facts = {
        "rc_mc_equal": bool(rc_mc_equal),
        "lines_sha_from_load_closes": lines_sha,
        "v5_skipped": v5_skipped,
    }
    return rows, facts


def write_table(rows: Sequence[Mapping[str, Any]], path: Path = TABLE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(nf_common.clean(dict(r)), sort_keys=True) + "\n")


def read_table(path: Path = TABLE) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["season"] > 2024:
                raise SealedError("the training table holds a season above 2024")
            out.append(r)
    return out


def table_content_sha(path: Path = TABLE) -> str:
    return canonical_sha256(read_table(path))


def _scratch_compare(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not SCRATCH_OOS.exists() or not all((SCRATCH_OOS / f"{t}.json").exists() for t in TRAIN_SEASONS):
        return {"scratchpad_equal": "scratchpad unavailable", "scratchpad_mismatches": 0}
    mism = 0
    detail: list[str] = []
    for t in TRAIN_SEASONS:
        theirs = json.loads((SCRATCH_OOS / f"{t}.json").read_text())["rows"]
        mine = [r for r in rows if r["season"] == t]
        if len(theirs) != len(mine):
            mism += abs(len(theirs) - len(mine)) or 1
            detail.append(f"{t}: {len(mine)} rows vs {len(theirs)}")
            continue
        for a, b in zip(mine, theirs, strict=True):
            for f in TABLE_FIELDS:
                x, y = a[f], b[f]
                same = (
                    (x is None and y is None)
                    or (
                        isinstance(x, float | int)
                        and isinstance(y, float | int)
                        and not isinstance(x, bool)
                        and not isinstance(y, bool)
                        and abs(float(x) - float(y)) <= 1e-9
                    )
                    or x == y
                )
                if not same:
                    mism += 1
                    if len(detail) < 10:
                        detail.append(f"{t} {a['event_id']} {f}: {x!r} vs {y!r}")
    return {
        "scratchpad_equal": mism == 0,
        "scratchpad_mismatches": mism,
        "scratchpad_mismatch_detail": detail,
    }


def _id_disagreements(rows: Sequence[Mapping[str, Any]]) -> int:
    """Team ids of the table against history_snapshot (only the id and time keys of table events are used)."""
    want = {r["event_id"]: r for r in rows}
    bad = 0
    seen = 0
    with HISTORY.open(encoding="utf-8") as fh:
        for line in fh:
            h = json.loads(line)
            r = want.get(str(h["event_id"]))
            if r is None:
                continue
            seen += 1
            if str(h["home_id"]) != r["home_id"] or str(h["away_id"]) != r["away_id"]:
                bad += 1
    return bad + (len(want) - seen)  # an event missing from the history snapshot is a disagreement too


def cmd_table(_args: argparse.Namespace) -> int:
    rows, facts = build_table()
    write_table(rows)
    reread = read_table()
    counts: dict[str, int] = defaultdict(int)
    for r in reread:
        counts[str(r["season"])] += 1
    man = {
        "counts_by_season": dict(sorted(counts.items())),
        "table_content_sha256": table_content_sha(),
        "lines_sha256": file_sha256(LINES),
        "replay_sha256": file_sha256(REPLAY),
        "rc_mc_equal": facts["rc_mc_equal"],
        "id_disagreements": _id_disagreements(reread),
        "generator": "nf_fable.build_table",
        "n_rows": len(reread),
        **_scratch_compare(reread),
        "facts": facts,
    }
    write_json(TABLE_MANIFEST, man)
    print(json.dumps({k: v for k, v in man.items() if k != "facts"}, indent=1, sort_keys=True))
    ok = (
        man["rc_mc_equal"]
        and man["id_disagreements"] == 0
        and man["scratchpad_equal"] in (True, "scratchpad unavailable")
    )
    return 0 if ok else 1


# ================================================================================================ reproduction
FABLE_EXPECTED: dict[str, Any] = {
    "source": "fable/an.out (A4m, A4t, A3m) and fable/an2.out (A6), walk-forward seasons 2021-2024",
    "seasons": [2021, 2022, 2023, 2024],
    "n": [887, 896, 910, 919],
    "pooled_n": 3612,
    "I1M": {
        "beta": ["0.662", "0.599", "0.634", "0.624"],
        "gain": ["+0.0660", "+0.1460", "+0.0461", "+0.0992"],
        "pooled": "+0.0893",
    },
    "I1T": {
        "beta": ["0.881", "0.807", "0.831", "0.813"],
        "gain": ["+0.0858", "+0.3188", "+0.1474", "+0.0333"],
        "pooled": "+0.1458",
    },
    "I2M": {
        "beta_2024": ["-0.507", "-0.35", "0.503"],
        "beta_2021": ["-0.531", "-0.326", "0.467"],
        "beta_2022": ["-0.61", "-0.353", "0.5"],
        "beta_2023": ["-0.55", "-0.35", "0.501"],
        "gain": ["+0.1545", "+0.1464", "+0.0982", "+0.0615"],
        "pooled": "+0.1146",
    },
    "I12M": {"gain3": ["+0.210", "+0.267", "+0.135", "+0.169"], "pooled": "+0.1946"},
}


def _fmt_beta(vals: Sequence[float]) -> list[str]:
    out = []
    for v in vals:
        s = f"{round(float(v), 3):g}"
        out.append("0" if s in ("-0", "0") else s)
    return out


def walk_forward(table: Sequence[Mapping[str, Any]], admit: Admit) -> dict[str, Any]:
    """Fable's walk-forward: fit on seasons < s, score s, for s in 2021..2024 (terms via ``lagged_terms``)."""
    base = to_base_rows(table)
    closes = closes_from_table(table)
    terms = lagged_terms(base, closes, admit=admit)
    v5 = {
        r["event_id"]: {"raw_margin": r["v5_raw_margin"]} for r in table if r.get("v5_raw_margin") is not None
    }
    per: dict[str, Any] = {a: {"n": [], "beta": [], "gain": []} for a in ARMS}
    pooled: dict[str, list[float]] = {a: [] for a in ARMS}
    for s in (2021, 2022, 2023, 2024):
        coefs = fit_frozen([r for r in table if r["season"] < s], terms)
        rows = [b for b in base if b["season"] == s]
        outcomes = {r["event_id"]: (r["margin"], r["total"]) for r in table if r["season"] == s}
        games = compute_games(rows, outcomes, closes, v5, coefs, season=s, admit=admit)
        for a, pr in gains_for(games).items():
            g = [x for _, x in pr]
            pooled[a] += g
            per[a]["n"].append(len(g))
            per[a]["beta"].append(coefs[a]["coef"])
            per[a]["gain"].append(float(np.mean(g)))
    for a in ARMS:
        per[a]["pooled_gain"] = float(np.mean(pooled[a]))
        per[a]["pooled_n"] = len(pooled[a])
        per[a]["pooled_ci90_by_game"] = list(boot_by_game(pooled[a]))
    return {"per_arm": per, "terms_n": len(terms)}


def _check_repro(wf: Mapping[str, Any]) -> list[str]:
    exp = FABLE_EXPECTED
    bad: list[str] = []
    pa = wf["per_arm"]
    if pa["I1M"]["n"] != exp["n"]:
        bad.append(f"n per season {pa['I1M']['n']} != {exp['n']}")
    if pa["I1M"]["pooled_n"] != exp["pooled_n"]:
        bad.append(f"pooled n {pa['I1M']['pooled_n']} != {exp['pooled_n']}")
    for arm in ("I1M", "I1T"):
        got_b = [_fmt_beta(b)[0] for b in pa[arm]["beta"]]
        if got_b != exp[arm]["beta"]:
            bad.append(f"{arm} beta {got_b} != {exp[arm]['beta']}")
        got_g = [f"{g:+.4f}" for g in pa[arm]["gain"]]
        if got_g != exp[arm]["gain"]:
            bad.append(f"{arm} gain {got_g} != {exp[arm]['gain']}")
        if f"{pa[arm]['pooled_gain']:+.4f}" != exp[arm]["pooled"]:
            bad.append(f"{arm} pooled {pa[arm]['pooled_gain']:+.4f} != {exp[arm]['pooled']}")
    i2 = pa["I2M"]
    got = [f"{g:+.4f}" for g in i2["gain"]]
    if got != exp["I2M"]["gain"]:
        bad.append(f"I2M gain {got} != {exp['I2M']['gain']}")
    if f"{i2['pooled_gain']:+.4f}" != exp["I2M"]["pooled"]:
        bad.append(f"I2M pooled {i2['pooled_gain']:+.4f} != {exp['I2M']['pooled']}")
    for yr, beta in zip((2021, 2022, 2023, 2024), i2["beta"], strict=True):
        if _fmt_beta(beta) != exp["I2M"][f"beta_{yr}"]:
            bad.append(f"I2M beta {yr} {_fmt_beta(beta)} != {exp['I2M'][f'beta_{yr}']}")
    i12 = pa["I12M"]
    got3 = [f"{g:+.3f}" for g in i12["gain"]]
    if got3 != exp["I12M"]["gain3"]:
        bad.append(f"I12M gain {got3} != {exp['I12M']['gain3']}")
    if f"{i12['pooled_gain']:+.4f}" != exp["I12M"]["pooled"]:
        bad.append(f"I12M pooled {i12['pooled_gain']:+.4f} != {exp['I12M']['pooled']}")
    return bad


def sequential_admit(h: Mapping[str, Any], g: Mapping[str, Any]) -> bool:
    """Fable's order: H counts when it sorts before G by (season, kickoff) (sort-then-accumulate). Diagnostic only."""
    return bool(
        h["event_id"] != g["event_id"]
        and h["season"] == g["season"]
        and _kick(h["kickoff_utc"]) < _kick(g["kickoff_utc"])
    )


def cmd_reproduce(_args: argparse.Namespace) -> int:
    table = read_table()
    wf = walk_forward(table, admitted_earlier)
    mism = _check_repro(wf)
    rep: dict[str, Any] = {
        "expected": FABLE_EXPECTED,
        "got": wf["per_arm"],
        "mismatches": mism,
        "all_points_match": not mism,
        "intervals_note": "Fable's shared rng makes his intervals order-dependent (an.out and an2.out already differ for the same A4m quantity); intervals here are information only",
    }
    if mism:  # diagnose: re-run with Fable's sequential admission (never loosen the pinned rule)
        base = to_base_rows(table)
        closes = closes_from_table(table)
        pinned = lagged_terms(base, closes, admit=admitted_earlier)
        seq = lagged_terms(base, closes, admit=sequential_admit)
        differs = [e for e in pinned if (pinned[e].x_m, pinned[e].x_t) != (seq[e].x_m, seq[e].x_t)]
        wf_seq = walk_forward(table, sequential_admit)
        seq_mism = _check_repro(wf_seq)
        rep["sequential_admit_got"] = wf_seq["per_arm"]
        rep["sequential_admit_mismatches"] = seq_mism
        rep["sequential_admit_points_match"] = not seq_mism
        rep["games_where_x_differs_pinned_vs_sequential"] = len(differs)
        rep["differing_event_ids_head"] = differs[:20]
        rep["explained_by_admission_rule"] = bool(not seq_mism and differs)
    write_json(REPRODUCTION, rep)
    print(
        json.dumps({k: rep[k] for k in rep if k not in ("expected", "got", "sequential_admit_got")}, indent=1)
    )
    return 0 if (rep["all_points_match"] or rep.get("explained_by_admission_rule")) else 1


# ================================================================================================ rehearsal
GATED_LOADER_CALLS: dict[str, Callable[[int], Any]] = {
    "load_closes_for": lambda s: load_closes_for([s], None),
    "load_v5_raw": lambda s: load_v5_raw([s], None),
    "load_outcomes_2025": lambda s: load_outcomes_2025(None, [], None, season=s),
    "evaluate": lambda s: evaluate([], {}, {}, {}, {a: {"coef": [0.0]} for a in ARMS}, season=s, token=None),
    "fit_frozen": lambda s: fit_frozen([{"season": s}], {}),
}


def sealed_refusals() -> dict[str, bool]:
    out: dict[str, bool] = {}
    for name, fn in GATED_LOADER_CALLS.items():
        for s in (2025, 2026):
            try:
                fn(s)
                out[f"{name}|{s}"] = False
            except SealedError:
                out[f"{name}|{s}"] = True
            except Exception:  # noqa: BLE001 - any other failure means the refusal did not come from the guard
                out[f"{name}|{s}"] = False
    return out


FABLE_2024_ROW = {
    "I1M": {"n": 919, "beta": "0.624", "gain": "+0.0992"},
    "I1T": {"beta": "0.813", "gain": "+0.0333"},
    "I2M": {"gain": "+0.0615", "beta": ["-0.507", "-0.35", "0.503"]},
    "I12M": {"gain3": "+0.169"},
}


def rehearse_result() -> dict[str, Any]:
    """The READ path on 2024: coefficients fitted on 2018-2023 table rows, ``evaluate`` with closes from the lab lines
    file (the same parser the read uses), v5 from the table. No frame, no refit of the base model, no token."""
    table = read_table()
    base = to_base_rows(table)
    terms = lagged_terms(base, closes_from_table(table))
    coefs = fit_frozen([r for r in table if r["season"] <= 2023], terms)
    s24 = [b for b in base if b["season"] == 2024]
    outcomes = {r["event_id"]: (r["margin"], r["total"]) for r in table if r["season"] == 2024}
    v5 = {
        r["event_id"]: {"raw_margin": r["v5_raw_margin"]} for r in table if r.get("v5_raw_margin") is not None
    }
    closes = load_closes_for([2024], None)
    res = evaluate(s24, outcomes, closes, v5, coefs, season=2024, token=None)
    t = res["tests"]
    match = (
        t["I1M"]["n"] == FABLE_2024_ROW["I1M"]["n"]
        and _fmt_beta(coefs["I1M"]["coef"])[0] == FABLE_2024_ROW["I1M"]["beta"]
        and f"{t['I1M']['point']:+.4f}" == FABLE_2024_ROW["I1M"]["gain"]
        and _fmt_beta(coefs["I1T"]["coef"])[0] == FABLE_2024_ROW["I1T"]["beta"]
        and f"{t['I1T']['point']:+.4f}" == FABLE_2024_ROW["I1T"]["gain"]
        and f"{t['I2M']['point']:+.4f}" == FABLE_2024_ROW["I2M"]["gain"]
        and _fmt_beta(coefs["I2M"]["coef"]) == FABLE_2024_ROW["I2M"]["beta"]
        and f"{t['I12M']['point']:+.3f}" == FABLE_2024_ROW["I12M"]["gain3"]
    )
    return {
        "season_set": "REHEARSAL",
        "season": 2024,
        "n_games": res["n_games"],
        "n_with_v5": res["n_with_v5"],
        "seasons_read": res["seasons_read"],
        "fit_seasons": sorted({r["season"] for r in table if r["season"] <= 2023}),
        "tests": t,
        "idea_verdicts": res["idea_verdicts"],
        "coefs": coefs,
        "accuracy": res.get("accuracy"),
        "buckets": res.get("buckets"),
        "cluster_by_et_date": res.get("cluster_by_et_date"),
        "close_reference": res.get("close_reference"),
        "tripwire": res.get("tripwire"),
        "secondary_record": res.get("secondary_record"),
        "split_date": res["split_date"],
        "matches_fable_2024_row": bool(match),
        "fable_2024_row": FABLE_2024_ROW,
        "sealed_refusals_without_token": sealed_refusals(),
        "errors": res["errors"],
    }


def cmd_rehearse(_args: argparse.Namespace) -> int:
    import nf_fable_report

    rep = result_json(rehearse_result())
    write_json(REHEARSAL, rep)
    REHEARSAL_MD.write_text(
        nf_fable_report.render(rep, label="REHEARSAL 2024"), encoding="utf-8", newline="\n"
    )
    print(
        json.dumps(
            {
                "matches_fable_2024_row": rep["matches_fable_2024_row"],
                "refusals_all_true": all(rep["sealed_refusals_without_token"].values()),
                "errors": rep["errors"],
                "tests": {a: [v["point"], v["ci90_by_game"], v["verdict"]] for a, v in rep["tests"].items()},
            },
            indent=1,
        )
    )
    ok = (
        rep["matches_fable_2024_row"]
        and all(rep["sealed_refusals_without_token"].values())
        and not rep["errors"]
    )
    return 0 if ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("table", "reproduce", "rehearse"))
    args = ap.parse_args(argv)
    return {"table": cmd_table, "reproduce": cmd_reproduce, "rehearse": cmd_rehearse}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
