"""nba-ml-v10: a trained, team-level NBA machine-learning model (SHADOW ONLY, quick 261202-ijd).

Predicts home margin, game total and P(home win) from point-in-time team-level features. The headline
model takes no market line as an input. It is a research challenger to ``nba-anchor-v10`` and its
hand-built v9-family engines, judged on prediction accuracy only (margin and total error, winner-correct
rate, Brier, log loss, calibration). It is never routed, never registered and never promoted from here:
no other module under ``src/`` imports it (a test pins that), and ``config/production.yaml`` does not
mention it. Promotion is a separate operator decision through ``model_promotion``.

Team-level by design: the player-availability data cannot be replayed point in time for the live era
(no scheduled job captures current-season box scores; the injury index ends 2026-02-22), so an
availability feature would fail closed on every live-era game. The census is in
``outputs/nba/ml_v10_challenger/manifest.json`` and the report.

``day_features`` is the single feature path. Fit, validation, holdout, live era, forward test and the
serving-style factory all call it, so training and serving features agree by construction. A feature
for a game on ET date D uses only games that started before ET midnight of D and only seasons Y-2..Y;
any later record raises ``PITViolationError`` and incomplete or thin history returns a ``NoCall``.

The report is ``outputs/nba/ml_v10_challenger/REPORT.md``.
"""

from __future__ import annotations

import base64
import copy
import functools
import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit, ndtr

from ..domain import EASTERN, iso_utc, parse_utc
from ..features.base import GameRecord
from ..features.elo_ratings import EloBook, build_elo
from ..features.schedule_load import team_schedule_load
from ..features.trends import TrendEngine

_logger = logging.getLogger(__name__)

NBA_ML_V10_VERSION = "nba-ml-v10"
REFERENCE_MODEL = "nba-anchor-v10"
REFERENCE_ENGINES = ("nba-spread-margin-v9-1", "nba-total-margin-v9-1")

# The window: a target in season Y sees seasons Y-2..Y of history (three seasons).
WINDOW_PRIOR_SEASONS = 2
# Elo constants equal ELO_CONFIG["nba"] today. They are passed explicitly so a config edit cannot move the model.
ELO_K = 20.0
ELO_HOME_ADVANTAGE = 70.0
ELO_OFFSEASON_REGRESSION = 0.35
ELO_OFFSEASON_GAP_DAYS = 90
# The v9.1 artifact's trend settings.
TREND_OFFSEASON_GAP_DAYS = 60.0
TREND_OFFSEASON_RETENTION = 0.40
# League baselines: trailing regular-season games in the window.
TOTAL_BASELINE_GAMES = 300
HOME_MARGIN_TRAILING_GAMES = 1230
MIN_WINDOW_REGULAR_GAMES = 300

REGULAR_SEASON = "regular-season"
POSTSEASON_TYPES = frozenset({"post-season", "playoffs", "play-in-season"})

NO_CALL_WINDOW_INCOMPLETE = "NO_CALL_HISTORY_WINDOW_INCOMPLETE"
NO_CALL_THIN_HISTORY = "NO_CALL_THIN_HISTORY"
NO_CALL_TEAM_UNSEEN = "NO_CALL_TEAM_UNSEEN"
NO_CALL_REASONS = (NO_CALL_WINDOW_INCOMPLETE, NO_CALL_THIN_HISTORY, NO_CALL_TEAM_UNSEEN)

FEATURE_NAMES: tuple[str, ...] = (
    "elo_diff",
    "home_off_hl10",
    "home_def_hl10",
    "away_off_hl10",
    "away_def_hl10",
    "home_off_hl25",
    "home_def_hl25",
    "away_off_hl25",
    "away_def_hl25",
    "home_off_momentum",
    "home_def_momentum",
    "away_off_momentum",
    "away_def_momentum",
    "home_win_rate_hl10",
    "away_win_rate_hl10",
    "home_cs_games",
    "away_cs_games",
    "home_season_margin_pg",
    "away_season_margin_pg",
    "home_prev_margin_pg",
    "away_prev_margin_pg",
    "home_rest_days",
    "away_rest_days",
    "home_b2b",
    "away_b2b",
    "home_games_last_7",
    "away_games_last_7",
    "league_total_baseline",
    "league_home_margin_trailing",
    "postseason",
    "days_into_season",
)
# The line-aware variant adds the market line as inputs. It is labelled and never the headline model.
LINE_AWARE_FEATURE_NAMES: tuple[str, ...] = (*FEATURE_NAMES, "line_margin", "line_total_rel")
BASELINE_FEATURE = "league_total_baseline"


class PITViolationError(ValueError):
    """A history record starts at or after ET midnight of the as-of date."""


@dataclass(frozen=True)
class TargetGame:
    """A game to price. It has no score fields, so an outcome cannot reach the features."""

    event_id: str
    event_start_utc: str
    home_team: str
    away_team: str
    season_type: str
    season_year: int | None = None

    @property
    def start(self) -> datetime:
        return parse_utc(self.event_start_utc)


def target_from_record(record: GameRecord) -> TargetGame:
    """A training target is a completed record with its scores dropped."""
    return TargetGame(
        event_id=record.event_id,
        event_start_utc=record.event_start_utc,
        home_team=record.home_team,
        away_team=record.away_team,
        season_type=record.season_type,
        season_year=record.season_year,
    )


@dataclass(frozen=True)
class FeatureRow:
    event_id: str
    date: str
    season_year: int
    values: tuple[float, ...]
    league_total_baseline: float
    history_games: int
    window_games: int
    history_max_start_utc: str | None
    window_min_season: int


@dataclass(frozen=True)
class NoCall:
    event_id: str
    date: str
    reason: str


def season_of(start: datetime, season_year: int | None = None) -> int:
    """Season = its ``season_year`` when present, else the date rule (ET month >= 8 gives year + 1)."""
    if season_year is not None:
        return int(season_year)
    local = start.astimezone(EASTERN)
    return local.year + 1 if local.month >= 8 else local.year


def et_date_of(start: datetime) -> str:
    return start.astimezone(EASTERN).date().isoformat()


def et_midnight(as_of_date: str) -> datetime:
    return datetime.combine(date.fromisoformat(as_of_date), time.min, tzinfo=EASTERN)


def _elo_for_window(window: Sequence[GameRecord]) -> EloBook:
    return build_elo(
        window,
        "nba",
        offseason_regression=ELO_OFFSEASON_REGRESSION,
        offseason_gap_days=ELO_OFFSEASON_GAP_DAYS,
        home_advantage=ELO_HOME_ADVANTAGE,
        k=ELO_K,
    )


def _guard_history(history: Sequence[GameRecord], as_of_date: str) -> tuple[list[GameRecord], list[datetime]]:
    """Sorted history and its starts; raise ``PITViolationError`` on any record at or after the cutoff."""
    cutoff = et_midnight(as_of_date)
    keyed = sorted(((g.start, g) for g in history), key=lambda pair: pair[0])
    if keyed and keyed[-1][0] >= cutoff:
        late = keyed[-1][1]
        raise PITViolationError(
            f"history record {late.event_id} starts {late.event_start_utc}, at or after the ET-midnight "
            f"cutoff {cutoff.isoformat()} for {as_of_date}"
        )
    return [g for _, g in keyed], [s for s, _ in keyed]


@dataclass(frozen=True)
class _SeasonContext:
    window: list[GameRecord]
    window_seasons: list[int]
    elo: EloBook
    trend: TrendEngine
    league_baseline: float
    total_baseline: float
    home_margin_trailing: float
    team_games: dict[str, list[GameRecord]]
    team_margins: dict[str, list[tuple[int, bool, float]]]  # (season, is_regular, margin for the team)
    first_season_date: dict[int, date]


def _season_context(sorted_history: list[GameRecord], seasons: list[int], season: int) -> _SeasonContext:
    min_season = season - WINDOW_PRIOR_SEASONS
    window = [g for g, s in zip(sorted_history, seasons, strict=True) if s >= min_season]
    window_seasons = [s for s in seasons if s >= min_season]
    regular = [g for g in window if g.season_type == REGULAR_SEASON]
    last_totals = regular[-TOTAL_BASELINE_GAMES:]
    last_margins = regular[-HOME_MARGIN_TRAILING_GAMES:]
    total_baseline = sum(g.total for g in last_totals) / len(last_totals) if last_totals else 0.0
    home_margin = sum(g.margin for g in last_margins) / len(last_margins) if last_margins else 0.0
    team_games: dict[str, list[GameRecord]] = {}
    team_margins: dict[str, list[tuple[int, bool, float]]] = {}
    first_season_date: dict[int, date] = {}
    for g, s in zip(window, window_seasons, strict=True):
        is_regular = g.season_type == REGULAR_SEASON
        for team, margin in ((g.home_team, float(g.margin)), (g.away_team, float(-g.margin))):
            team_games.setdefault(team, []).append(g)
            team_margins.setdefault(team, []).append((s, is_regular, margin))
        first_season_date.setdefault(s, g.start.astimezone(EASTERN).date())
    trend = TrendEngine(
        window,
        offseason_gap_days=TREND_OFFSEASON_GAP_DAYS,
        offseason_retention=TREND_OFFSEASON_RETENTION,
        isolate_postseason=True,
    )
    return _SeasonContext(
        window=window,
        window_seasons=window_seasons,
        elo=_elo_for_window(window),
        trend=trend,
        league_baseline=trend.league_baseline,
        total_baseline=total_baseline,
        home_margin_trailing=home_margin,
        team_games=team_games,
        team_margins=team_margins,
        first_season_date=first_season_date,
    )


def _mean_margin(rows: list[tuple[int, bool, float]], season: int, regular_only: bool) -> float:
    picked = [m for s, is_regular, m in rows if s == season and (is_regular or not regular_only)]
    return sum(picked) / len(picked) if picked else 0.0


def _vector(ctx: _SeasonContext, target: TargetGame, season: int, as_of_date: str) -> tuple[float, ...]:
    home, away = target.home_team, target.away_team
    lb = ctx.league_baseline
    ht, at = ctx.trend.team_trend(home), ctx.trend.team_trend(away)
    start = target.start
    hs = team_schedule_load(ctx.team_games.get(home, []), home, start)
    aws = team_schedule_load(ctx.team_games.get(away, []), away, start)
    first = ctx.first_season_date.get(season)
    days_into = float((date.fromisoformat(as_of_date) - first).days) if first is not None else 0.0
    h_rows, a_rows = ctx.team_margins.get(home, []), ctx.team_margins.get(away, [])
    values = (
        ctx.elo.rating(home) - ctx.elo.rating(away),
        ht.offense["hl10"] - lb,
        ht.defense["hl10"] - lb,
        at.offense["hl10"] - lb,
        at.defense["hl10"] - lb,
        ht.offense["hl25"] - lb,
        ht.defense["hl25"] - lb,
        at.offense["hl25"] - lb,
        at.defense["hl25"] - lb,
        ht.offensive_momentum,
        ht.defensive_momentum,
        at.offensive_momentum,
        at.defensive_momentum,
        ht.win_rate_hl10,
        at.win_rate_hl10,
        float(ht.current_season_games_played),
        float(at.current_season_games_played),
        _mean_margin(h_rows, season, regular_only=False),
        _mean_margin(a_rows, season, regular_only=False),
        _mean_margin(h_rows, season - 1, regular_only=True),
        _mean_margin(a_rows, season - 1, regular_only=True),
        float(hs.rest_days_capped),
        float(aws.rest_days_capped),
        1.0 if hs.back_to_back else 0.0,
        1.0 if aws.back_to_back else 0.0,
        float(hs.games_last_7_days),
        float(aws.games_last_7_days),
        ctx.total_baseline,
        ctx.home_margin_trailing,
        1.0 if target.season_type in POSTSEASON_TYPES else 0.0,
        days_into,
    )
    if len(values) != len(FEATURE_NAMES):
        raise AssertionError("feature vector length does not match FEATURE_NAMES")
    return values


def day_features(
    history: Sequence[GameRecord], targets: Sequence[TargetGame], as_of_date: str
) -> tuple[list[FeatureRow], list[NoCall]]:
    """Point-in-time features for the games of ET date ``as_of_date``. The single feature path.

    ``history`` must hold only games that started before ET midnight of ``as_of_date``; a later record
    raises ``PITViolationError``. NoCall precedence per target: window incomplete, thin history, team unseen.
    """
    sorted_history, starts = _guard_history(history, as_of_date)
    seasons = [season_of(s, g.season_year) for s, g in zip(starts, sorted_history, strict=True)]
    min_season = min(seasons) if seasons else None
    max_start = iso_utc(starts[-1]) if starts else None
    rows: list[FeatureRow] = []
    no_calls: list[NoCall] = []
    contexts: dict[int, _SeasonContext] = {}
    for target in targets:
        target_date = et_date_of(target.start)
        if target_date != as_of_date:
            raise ValueError(f"target {target.event_id} is on ET date {target_date}, not {as_of_date}")
        season = season_of(target.start, target.season_year)
        if min_season is None or min_season > season - (WINDOW_PRIOR_SEASONS + 1):
            no_calls.append(NoCall(target.event_id, as_of_date, NO_CALL_WINDOW_INCOMPLETE))
            continue
        ctx = contexts.get(season)
        if ctx is None:
            ctx = contexts[season] = _season_context(sorted_history, seasons, season)
        regular_n = sum(1 for g in ctx.window if g.season_type == REGULAR_SEASON)
        if regular_n < MIN_WINDOW_REGULAR_GAMES:
            no_calls.append(NoCall(target.event_id, as_of_date, NO_CALL_THIN_HISTORY))
            continue
        if target.home_team not in ctx.team_games or target.away_team not in ctx.team_games:
            no_calls.append(NoCall(target.event_id, as_of_date, NO_CALL_TEAM_UNSEEN))
            continue
        rows.append(
            FeatureRow(
                event_id=target.event_id,
                date=as_of_date,
                season_year=season,
                values=_vector(ctx, target, season, as_of_date),
                league_total_baseline=ctx.total_baseline,
                history_games=len(sorted_history),
                window_games=len(ctx.window),
                history_max_start_utc=max_start,
                window_min_season=min(ctx.window_seasons),
            )
        )
    return rows, no_calls


def postgame_elo_diffs(
    history: Sequence[GameRecord], records: Sequence[GameRecord], as_of_date: str
) -> dict[str, float | None]:
    """Canary only (never a feature): ``elo_diff`` after applying each target game's own result.

    It shares the Elo build of ``day_features`` (one window per season) and applies each result on a copy
    of the day's book.
    """
    sorted_history, starts = _guard_history(history, as_of_date)
    seasons = [season_of(s, g.season_year) for s, g in zip(starts, sorted_history, strict=True)]
    books: dict[int, EloBook | None] = {}
    out: dict[str, float | None] = {}
    for record in records:
        season = season_of(record.start, record.season_year)
        if season not in books:
            window = [
                g for g, s in zip(sorted_history, seasons, strict=True) if s >= season - WINDOW_PRIOR_SEASONS
            ]
            books[season] = _elo_for_window(window) if window else None
        base = books[season]
        if base is None:
            out[record.event_id] = None
            continue
        book = copy.deepcopy(base)
        book.update(record)
        out[record.event_id] = book.rating(record.home_team) - book.rating(record.away_team)
    return out


# --------------------------------------------------------------------------------------------- heads
# Each head is a plain dict so the frozen artifact is plain JSON. Families:
#   R  ridge / logistic on standardised features: scaler_mean, scaler_scale, coef, intercept, kind
#   X  XGBoost booster restored from universal-binary-JSON bytes: booster (b64 or sidecar), kind
#   D  win head only: P(home) = Phi(margin / s) from the margin head of the same set
FAMILIES = ("R", "X", "D")
KIND_REG = "reg"
KIND_PROB = "prob"
PROB_CLIP = 1e-6
SPREAD_SIGMA_V10 = 13.792  # nba-anchor-v10's spread sigma: P(home) of the close at contract line 0
GOLDEN_TOL = 1e-6


@functools.lru_cache(maxsize=64)
def _restore_booster(b64: str) -> Any:
    import xgboost as xgb

    booster = xgb.Booster()
    booster.load_model(bytearray(base64.b64decode(b64)))
    booster.set_param({"nthread": 1})
    return booster


def booster_b64(booster: Any) -> str:
    return base64.b64encode(bytes(booster.save_raw("ubj"))).decode("ascii")


def head_predict(head: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    """Output of an R or X head: a margin or total_rel (reg) or a probability (prob)."""
    family = head["family"]
    if family == "R":
        z = (x - np.asarray(head["scaler_mean"], dtype=float)) / np.asarray(head["scaler_scale"], dtype=float)
        raw = z @ np.asarray(head["coef"], dtype=float) + float(head["intercept"])
        return expit(raw) if head["kind"] == KIND_PROB else raw
    if family == "X":
        import xgboost as xgb

        b64 = head["booster"].get("b64")
        if b64 is None:
            raise ValueError("an X head must carry its booster inline (sidecars are resolved at load)")
        return np.asarray(_restore_booster(b64).predict(xgb.DMatrix(np.asarray(x, dtype=float))), dtype=float)
    raise ValueError(f"head_predict does not evaluate family {family!r}")


def evaluate_heads(
    heads: Mapping[str, Mapping[str, Any]], x: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(margin, total_rel, p_home) for a feature matrix. The D win head uses the margin head's output."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    margin = head_predict(heads["margin"], x)
    total_rel = head_predict(heads["total"], x)
    win = heads["win"]
    p = ndtr(margin / float(win["s"])) if win["family"] == "D" else head_predict(win, x)
    return margin, total_rel, np.clip(p, PROB_CLIP, 1.0 - PROB_CLIP)


def anchored_outputs(
    anchored: Mapping[str, Any], margin: float, total: float, line_margin: float, line_total: float
) -> dict[str, float]:
    """The shadow variant nba-ml-anchor-v10: close + lambda * (ML mean - close), Normal at sigma."""
    sp, tt = anchored["spread"], anchored["total"]
    a_margin = line_margin + float(sp["lambda_served"]) * (margin - line_margin)
    a_total = line_total + float(tt["lambda_served"]) * (total - line_total)
    p = float(ndtr(a_margin / float(sp["sigma"])))
    return {
        "anchored_margin": a_margin,
        "anchored_total": a_total,
        "anchored_p_home": min(max(p, PROB_CLIP), 1.0 - PROB_CLIP),
    }


@dataclass(frozen=True)
class MLPrediction:
    event_id: str
    margin: float
    total: float
    p_home: float
    model_version: str
    features: tuple[float, ...]
    # Labelled variants, present only when the close (or decision-time line) is passed in.
    la_margin: float | None = None
    la_total: float | None = None
    la_p_home: float | None = None
    anchored_margin: float | None = None
    anchored_total: float | None = None
    anchored_p_home: float | None = None


class NBAMLV10Model:
    """The frozen nba-ml-v10 heads behind the single feature path. Shadow only, never served."""

    def __init__(self, artifact: Mapping[str, Any]) -> None:
        if artifact.get("model_version") != NBA_ML_V10_VERSION:
            raise ValueError(f"not an {NBA_ML_V10_VERSION} artifact")
        if artifact.get("status") != "research_shadow" or artifact.get("not_served") is not True:
            raise ValueError("the artifact must be research_shadow and not_served")
        if tuple(artifact["feature_spec"]["feature_names"]) != FEATURE_NAMES:
            raise ValueError("artifact feature names differ from the module")
        self.artifact = artifact
        self.version = NBA_ML_V10_VERSION
        self.headline: dict[str, Any] = artifact["heads"]["headline"]
        self.line_aware: dict[str, Any] = artifact["heads"]["line_aware"]
        self.anchored: dict[str, Any] = artifact["anchored"]

    def outputs_from_vector(
        self, values: Sequence[float], line_margin: float | None = None, line_total: float | None = None
    ) -> dict[str, float | None]:
        """Every output for one feature vector. predict() and the golden check both go through here."""
        x = np.asarray([values], dtype=float)
        margin, total_rel, p = evaluate_heads(self.headline, x)
        base = float(values[FEATURE_NAMES.index(BASELINE_FEATURE)])
        out: dict[str, float | None] = {
            "margin": float(margin[0]),
            "total": base + float(total_rel[0]),
            "p_home": float(p[0]),
            "la_margin": None,
            "la_total": None,
            "la_p_home": None,
            "anchored_margin": None,
            "anchored_total": None,
            "anchored_p_home": None,
        }
        if line_margin is not None and line_total is not None:
            xl = np.asarray([[*values, float(line_margin), float(line_total) - base]], dtype=float)
            lm, lt, lp = evaluate_heads(self.line_aware, xl)
            out.update(
                {"la_margin": float(lm[0]), "la_total": base + float(lt[0]), "la_p_home": float(lp[0])}
            )
            out.update(
                anchored_outputs(
                    self.anchored, float(margin[0]), base + float(total_rel[0]), line_margin, line_total
                )
            )
        return out

    def predict(
        self,
        history: Sequence[GameRecord],
        targets: Sequence[TargetGame],
        as_of_date: str,
        lines: Mapping[str, tuple[float, float]] | None = None,
    ) -> tuple[list[MLPrediction], list[NoCall]]:
        """Price the games of ET date ``as_of_date``; ``lines`` maps event_id to (margin line, total line)."""
        rows, no_calls = day_features(history, targets, as_of_date)
        preds: list[MLPrediction] = []
        for row in rows:
            line = (lines or {}).get(row.event_id)
            out = self.outputs_from_vector(row.values, *(line if line is not None else (None, None)))
            preds.append(
                MLPrediction(
                    event_id=row.event_id,
                    margin=float(out["margin"] or 0.0),
                    total=float(out["total"] or 0.0),
                    p_home=float(out["p_home"] or 0.0),
                    model_version=self.version,
                    features=row.values,
                    la_margin=out["la_margin"],
                    la_total=out["la_total"],
                    la_p_home=out["la_p_home"],
                    anchored_margin=out["anchored_margin"],
                    anchored_total=out["anchored_total"],
                    anchored_p_home=out["anchored_p_home"],
                )
            )
        return preds, no_calls


def artifact_digest(payload: Mapping[str, Any]) -> str:
    """Canonical artifact hash (same recipe as production_registry.compute_artifact_hash)."""
    canonical = {k: v for k, v in payload.items() if k != "artifact_hash"}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _resolve_sidecars(artifact: dict[str, Any], base_dir: Path) -> None:
    """Replace each X head's sidecar reference by its inline bytes after verifying the sha256."""
    for group in artifact["heads"].values():
        for head in group.values():
            booster = head.get("booster")
            if head.get("family") == "X" and booster is not None and "sidecar" in booster:
                raw = (base_dir / booster["sidecar"]).read_bytes()
                if hashlib.sha256(raw).hexdigest() != booster["sha256"]:
                    raise ValueError(f"sidecar {booster['sidecar']} sha256 does not match the artifact")
                head["booster"] = {"b64": base64.b64encode(raw).decode("ascii")}


DEFAULT_ARTIFACT_RELATIVE = Path("config") / "models" / "research" / "nba-ml-v10.json"


def nba_ml_v10_model(path: Path | str | None = None) -> NBAMLV10Model:
    """Load the frozen artifact; fail closed on a hash, sidecar or golden-prediction mismatch."""
    if path is None:
        path = Path(__file__).resolve().parents[3] / DEFAULT_ARTIFACT_RELATIVE
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = str(payload.get("artifact_hash") or "")
    actual = artifact_digest(payload)
    if expected != actual:
        raise ValueError(f"{path}: artifact_hash {expected[:12]} does not match content hash {actual[:12]}")
    working = copy.deepcopy(payload)
    _resolve_sidecars(working, path.parent / NBA_ML_V10_VERSION)
    model = NBAMLV10Model(working)
    golden = working["golden"]
    for row, want in zip(golden["rows"], golden["expected"], strict=True):
        got = model.outputs_from_vector(row["values"], row.get("line_margin"), row.get("line_total"))
        for key, value in want.items():
            if value is None:
                if got[key] is not None:
                    raise ValueError(f"golden mismatch for {row['event_id']} {key}: expected None")
                continue
            actual_value = got[key]
            if actual_value is None or abs(actual_value - float(value)) > GOLDEN_TOL:
                raise ValueError(f"golden mismatch for {row['event_id']} {key}: {actual_value} vs {value}")
    return model
