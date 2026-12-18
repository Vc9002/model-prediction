"""Production engine and live slate scorer for ``nba-ml-v13``.

Pure-Python + numpy runtime implementation consuming hash-verified Train-only parameters
from ``config/models/nba-ml-v13.json`` and ``config/models/research/nba-ml-v13-engine.json``:
  - 6 pure-basketball features (zero market inputs):
      ``m_v10``, ``m_c9``, ``m_c10``, ``m_90``, ``m_exavail``, ``warm_elo_mid_logit``
  - 3 multi-horizon player-layer states (``365d``, ``1095d``, ``90d``) with boxed-only
    ``ROSTER_WINDOW`` indexing (preventing opening-night false ``NO_CALL_ROSTER_THIN``),
    C9 rotation-tier minutes redistribution, and asymmetric injury fallback.
  - Warm Margin-of-Victory Elo (``k=16``, ``home_advantage=75``, ``offseason_regression=0.50``,
    ``gap_days=90``) over 30 NBA franchises since 2016-10-25.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import pickle
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from ..config import PROJECT_ROOT
from ..data_sources import nba_injury_live
from ..data_sources.nba_injury_report import TEAM_TRICODES
from ..domain import EASTERN, parse_utc
from ..feature_capture import build_snapshot as build_capture_snapshot
from ..feature_capture import flatten_features
from ..features.base import GameRecord
from ..features.elo_ratings import DEFAULT_ELO, EloBook, _apply_offseason_regression, elo_logit
from ..features.nba_player_ratings import (
    ROSTER_WINDOW,
    SHARE_WINDOW,
    BoxPrior,
    Candidate,
    GameBox,
    MinutesModel,
    PlayerLayerState,
    RatingParams,
    TeamProjection,
    TeamReport,
    _role_mpg,
    by_date,
    load_serving_box_games,
    season_year_of,
)
from ..features.nba_player_ratings import decision_time as injury_decision_time
from ..learned_forward import (
    LearnedForwardCandidate,
    _feature_hash,
    _teams,
    extract_espn_moneyline_odds,
)
from ..nba_v10_forward import (
    ForwardConfig,
    _AtTime,
    _capture_boxes,
    _game_box,
    _schedule_after_holdout,
    input_fingerprint,
    live_injury_index,
)
from ..production_registry import compute_artifact_hash
from ..runtime_paths import RuntimePaths
from .nba_total_v14 import TEAM_ALIASES, _project_team_c9

_logger = logging.getLogger(__name__)

NBA_ML_V13_VERSION = "nba-ml-v13"
NBA_ML_V13_PRODUCTION_ARTIFACT = Path("config") / "models" / "nba-ml-v13.json"
NBA_ML_V13_ENGINE_ARTIFACT = Path("config") / "models" / "research" / "nba-ml-v13-engine.json"
_STATE_SCHEMA = "nba-ml-v13-state-v1"

NBA_FRANCHISES: frozenset[str] = frozenset(
    {
        "Atlanta Hawks",
        "Boston Celtics",
        "Brooklyn Nets",
        "Charlotte Hornets",
        "Chicago Bulls",
        "Cleveland Cavaliers",
        "Dallas Mavericks",
        "Denver Nuggets",
        "Detroit Pistons",
        "Golden State Warriors",
        "Houston Rockets",
        "Indiana Pacers",
        "LA Clippers",
        "Los Angeles Lakers",
        "Memphis Grizzlies",
        "Miami Heat",
        "Milwaukee Bucks",
        "Minnesota Timberwolves",
        "New Orleans Pelicans",
        "New York Knicks",
        "Oklahoma City Thunder",
        "Orlando Magic",
        "Philadelphia 76ers",
        "Phoenix Suns",
        "Portland Trail Blazers",
        "Sacramento Kings",
        "San Antonio Spurs",
        "Toronto Raptors",
        "Utah Jazz",
        "Washington Wizards",
    }
)

_BASELINE_ROLLING_GAMES = 300
_BASELINE_PRIOR_GAMES = 30.0


class _AdaptiveV13MLPlayerState(PlayerLayerState):
    """PlayerLayerState matching training's AdaptiveV13 + boxed-only ROSTER_WINDOW."""

    def __init__(
        self,
        params: RatingParams,
        prior: BoxPrior | None,
        minutes_model: MinutesModel,
        *,
        fringe_rates: Sequence[float] | None = None,
        pace_decay: float = 0.90,
        pace_pseudo: float = 5.0,
        isolate_pace_by_season: bool = False,
    ) -> None:
        super().__init__(params, prior, minutes_model, fringe_rates=fringe_rates)
        self.pace_decay = float(pace_decay)
        self.pace_pseudo = float(pace_pseudo)
        self.isolate_pace_by_season = bool(isolate_pace_by_season)
        self._season_pace: dict[tuple[str, int], list[float]] = defaultdict(list)

    def _baselines(self, day: str) -> tuple[float, float]:
        if not self.league:
            return 0.0, 0.0
        season = season_year_of(day)
        current_rows = [(s, p, e) for (s, p, e) in self.league if s == season][-_BASELINE_ROLLING_GAMES:]
        prev_rows = [(s, p, e) for (s, p, e) in self.league if s != season][-_BASELINE_ROLLING_GAMES:]
        if not prev_rows:
            return float(np.mean([r[2] for r in current_rows])), float(np.mean([r[1] for r in current_rows]))
        prev_eff = float(np.mean([r[2] for r in prev_rows]))
        prev_pace = float(np.mean([r[1] for r in prev_rows]))
        if not current_rows:
            return prev_eff, prev_pace
        cur_eff = float(np.mean([r[2] for r in current_rows]))
        cur_pace = float(np.mean([r[1] for r in current_rows]))
        w = float(len(current_rows)) / (float(len(current_rows)) + _BASELINE_PRIOR_GAMES)
        return w * cur_eff + (1.0 - w) * prev_eff, w * cur_pace + (1.0 - w) * prev_pace

    def _add_game(self, g: Any, growth: float, prior_z: np.ndarray | None) -> None:
        super()._add_game(g, growth, prior_z)
        if not g.players:
            return
        poss = g.possessions()
        if poss is not None:
            dev = poss - self.pace_base
            self._season_pace[(g.home_id, g.season_year)].append(dev)
            self._season_pace[(g.away_id, g.season_year)].append(dev)

    def candidates(self, team_id: str, season_year: int) -> list[Candidate]:
        """Index ``ROSTER_WINDOW`` over boxed games so unboxed playoffs cannot clear rosters."""
        log = self.team_log.get(team_id, [])
        boxed_positions = [i for i, e in enumerate(log) if e.has_box]
        if not boxed_positions:
            return []
        cutoff_idx = boxed_positions[-ROSTER_WINDOW] if len(boxed_positions) > ROSTER_WINDOW else 0
        share_cut = boxed_positions[-SHARE_WINDOW] if len(boxed_positions) > SHARE_WINDOW else 0
        current_boxed = sum(1 for e in log if e.has_box and e.season_year == season_year)
        n = len(log)

        out: list[Candidate] = []
        for pid in sorted(self.team_members.get(team_id, ())):
            tr = self.tracks[pid]
            if tr.team_index < cutoff_idx:
                continue
            if current_boxed >= 3 and tr.season_year != season_year:
                continue
            w_start = max(share_cut, tr.stint_start)
            boxed_in_w = [i for i in range(w_start, n) if log[i].has_box]
            if not boxed_in_w:
                continue
            played_set = set(tr.played_idx or ())
            played = sum(1 for i in boxed_in_w if i in played_set)
            share = played / len(boxed_in_w)
            mpg = _role_mpg(list(tr.recent or ()))
            out.append(Candidate(pid, tr.name, mpg, share))
        return out


@dataclass
class _MLV13DayState:
    day: str
    artifact_hash: str
    fingerprint: str
    elo_book: EloBook
    elo_last_day: datetime | None
    st365: _AdaptiveV13MLPlayerState
    stc10: _AdaptiveV13MLPlayerState
    st90: _AdaptiveV13MLPlayerState
    team_ids: dict[str, str]


def _load_verified_json(path: Path, expected_version: str) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"missing artifact {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError(f"unreadable artifact {path}: {exc}") from exc
    if payload.get("model_version") != expected_version:
        raise ValueError(f"artifact model_version mismatch in {path}: expected {expected_version}")
    if payload.get("artifact_hash") != compute_artifact_hash(payload):
        raise ValueError(f"artifact_hash mismatch in {path}")
    return payload


def load_v13_artifacts(
    repo_root: Path | None = None,
    *,
    production_path: Path | None = None,
    engine_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and fail-closed verify ``nba-ml-v13`` production + engine artifacts."""
    root = Path(repo_root) if repo_root is not None else PROJECT_ROOT
    prod_file = (
        Path(production_path) if production_path is not None else root / NBA_ML_V13_PRODUCTION_ARTIFACT
    )
    eng_file = Path(engine_path) if engine_path is not None else root / NBA_ML_V13_ENGINE_ARTIFACT
    prod = _load_verified_json(prod_file, NBA_ML_V13_VERSION)
    eng = _load_verified_json(eng_file, "nba-ml-v13-engine")
    expected_eng_hash = str((prod.get("underlying_artifact_hash") or {}).get("moneyline") or "")
    if expected_eng_hash != str(eng["artifact_hash"]):
        raise ValueError(
            f"nba-ml-v13 engine hash mismatch: production expects {expected_eng_hash}, got {eng['artifact_hash']}"
        )
    return prod, eng


def _freeze_state(ds: _MLV13DayState) -> _MLV13DayState:
    for st in (ds.st365, ds.stc10, ds.st90):
        st._S = {}
        st._b = {}
        st._warm = {}
        st.team_pace = dict(st.team_pace)  # type: ignore[assignment]
        st._season_pace = dict(st._season_pace)  # type: ignore[assignment]
    return ds


def _parse_iso_day(day: str) -> datetime:
    return parse_utc(f"{day}T12:00:00Z")


def _load_or_build_day_state(cfg: ForwardConfig, day: str, engine_art: Mapping[str, Any]) -> _MLV13DayState:
    fp = hashlib.sha256(
        f"{_STATE_SCHEMA}|{input_fingerprint(cfg, day)}|{engine_art['artifact_hash']}".encode()
    ).hexdigest()
    cache_path = cfg.runtime_root / "research" / "nba_ml_v13" / "state_cache" / f"{day}.pkl"
    try:
        with cache_path.open("rb") as handle:
            cached = pickle.load(handle)
        if getattr(cached, "fingerprint", None) == fp:
            return cached
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, KeyError, TypeError):
        pass

    raw_games = load_serving_box_games(cfg.repo_data / "research" / "nba_v10" / "player" / "box_games.jsonl")
    schedule = _schedule_after_holdout(cfg.repo_data, day)
    boxes = _capture_boxes(cfg.repo_data, cfg.out_root, schedule)
    raw_games.extend(_game_box(row, boxes.get(row["event_id"])) for row in schedule)
    games = [
        g
        for g in raw_games
        if g.date < day
        and g.season_type != "preseason"
        and g.home_name in NBA_FRANCHISES
        and g.away_name in NBA_FRANCHISES
    ]
    games.sort(key=lambda g: (g.date, g.start_utc, g.event_id))

    mm = MinutesModel.from_dict(engine_art["minutes_model"])
    bp_all = engine_art["box_prior"]
    fr = [float(x) for x in bp_all["365"]["fringe_rates"]]
    st365 = _AdaptiveV13MLPlayerState(
        RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
        BoxPrior.from_dict(bp_all["365"]),
        mm,
        fringe_rates=fr,
        pace_decay=0.90,
        isolate_pace_by_season=False,
    )
    stc10 = _AdaptiveV13MLPlayerState(
        RatingParams(1095.0, (30.0,), (30.0,), prior_minutes=400.0),
        BoxPrior.from_dict(bp_all["c10"]),
        mm,
        fringe_rates=fr,
        pace_decay=0.90,
        isolate_pace_by_season=False,
    )
    st90 = _AdaptiveV13MLPlayerState(
        RatingParams(90.0, (30.0,), (45.0,), prior_minutes=250.0),
        BoxPrior.from_dict(bp_all["90"]),
        mm,
        fringe_rates=fr,
        pace_decay=0.78,
        isolate_pace_by_season=True,
    )

    elo_cfg = engine_art["elo_settings"]
    elo_book = EloBook(
        ratings={},
        k=float(elo_cfg["k"]),
        home_advantage=float(elo_cfg["home_advantage"]),
        default_prior=DEFAULT_ELO,
    )
    off_reg = float(elo_cfg["offseason_regression"])
    gap_days = int(elo_cfg.get("gap_days", 90))
    last_elo_day: datetime | None = None

    for d, day_games in by_date(games):
        if d >= day:
            break
        dt = _parse_iso_day(d)
        if last_elo_day is not None and (dt - last_elo_day).days > gap_days:
            _apply_offseason_regression(elo_book, off_reg)
        last_elo_day = dt

        for st in (st365, stc10, st90):
            st.begin_day(d, solve=False)
            st.add_games(day_games)
        for g in day_games:
            if g.home_score is None or g.away_score is None or g.home_score == g.away_score:
                continue
            elo_book.update(
                GameRecord(
                    event_id=str(g.event_id),
                    event_start_utc=g.start_utc,
                    league="NBA",
                    away_team=g.away_name,
                    home_team=g.home_name,
                    away_score=int(g.away_score),
                    home_score=int(g.home_score),
                    season_type=g.season_type,
                    season_year=int(g.season_year),
                )
            )

    day_dt = _parse_iso_day(day)
    if last_elo_day is not None and (day_dt - last_elo_day).days > gap_days:
        _apply_offseason_regression(elo_book, off_reg)
    last_elo_day = day_dt
    for st in (st365, stc10, st90):
        st.begin_day(day, solve=True)

    team_ids: dict[str, str] = {}
    for g in games:
        team_ids[g.home_name] = g.home_id
        team_ids[g.away_name] = g.away_id
    for alias, canon in TEAM_ALIASES.items():
        if canon in team_ids and alias not in team_ids:
            team_ids[alias] = team_ids[canon]

    ds = _freeze_state(
        _MLV13DayState(
            day=day,
            artifact_hash=str(engine_art["artifact_hash"]),
            fingerprint=fp,
            elo_book=elo_book,
            elo_last_day=last_elo_day,
            st365=st365,
            stc10=stc10,
            st90=st90,
            team_ids=team_ids,
        )
    )
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        for old in cache_path.parent.glob("*.pkl"):
            if old.name != cache_path.name:
                old.unlink(missing_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        with tmp.open("wb") as handle:
            pickle.dump(ds, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, cache_path)
    except OSError:
        _logger.warning("nba-ml-v13 state cache write failed", exc_info=True)
    return ds


def _team_proj_or_fallback(
    st: _AdaptiveV13MLPlayerState,
    team_id: str,
    season_year: int,
    rep: TeamReport | None,
    c9: Mapping[str, float] | None = None,
) -> tuple[TeamProjection, bool]:
    """Return ``(TeamProjection, used_rep)`` with asymmetric exavail fallback."""
    if rep is not None and rep.players is not None:
        proj = (
            _project_team_c9(st, team_id, season_year, rep, c9)
            if c9 is not None
            else st.project_team(team_id, season_year, rep)
        )
        if proj.reason is None:
            return proj, True
    ex = (
        _project_team_c9(st, team_id, season_year, None, c9)
        if c9 is not None
        else st.project_team(team_id, season_year)
    )
    return ex, False


def score_v13_ml_home(artifact: Mapping[str, Any], features: Mapping[str, float]) -> float:
    """Compute exact L2 logistic ``P(home_win)`` from verified ``nba-ml-v13`` parameters."""
    params = artifact["parameters"]
    names = list(artifact["features"])
    means = list(params["scaler_mean"])
    scales = list(params["scaler_scale"])
    coefs = list(params["coef"])
    z = float(params["intercept"])
    for idx, name in enumerate(names):
        scale = float(scales[idx])
        if scale <= 0.0:
            continue
        val = float(features[name])
        if not math.isfinite(val):
            raise ValueError(f"non-finite feature {name}")
        z += ((val - float(means[idx])) / scale) * float(coefs[idx])
    if not math.isfinite(z):
        raise ValueError("non-finite nba-ml-v13 logit")
    z = max(-50.0, min(50.0, z))
    return float(1.0 / (1.0 + math.exp(-z)))


def build_nba_ml_v13_slate(
    *,
    game_date: str,
    client: Any,
    observed_at: datetime,
    data_root: Path | None = None,
    repo_root: Path | None = None,
    production_path: Path | None = None,
    engine_path: Path | None = None,
) -> tuple[list[LearnedForwardCandidate], list[dict[str, str]], int]:
    """Score tonight's NBA moneyline slate with ``nba-ml-v13`` using PIT state strictly before today."""
    root = Path(repo_root) if repo_root is not None else PROJECT_ROOT
    prod_art, eng_art = load_v13_artifacts(root, production_path=production_path, engine_path=engine_path)
    paths = RuntimePaths.resolve(repo_root=root)
    if data_root is not None:
        rt_root = Path(data_root)
        cfg = ForwardConfig.default(rt_root, root, rt_root / "research")
    else:
        cfg = ForwardConfig.default(paths.runtime_root, root, paths.research_root)

    events = list(client.scoreboard("NBA", game_date).get("events", []))
    ds = _load_or_build_day_state(cfg, game_date, eng_art)

    report_dates = sorted({game_date, (date.fromisoformat(game_date) - timedelta(days=1)).isoformat()})
    try:
        injuries = _AtTime(
            live_injury_index(
                nba_injury_live.load_reports(cfg.injury_root, report_dates),
                nba_injury_live.load_rows(cfg.injury_root, report_dates),
                observed_at,
            ),
            observed_at,
        )
    except OSError:
        _logger.warning(
            "nba-ml-v13 live injuries unreadable for %s; exavail fallback", game_date, exc_info=True
        )
        injuries = None

    c9 = dict((eng_art.get("player_settings") or {}).get("c9_params") or {})
    candidates: list[LearnedForwardCandidate] = []
    skipped: list[dict[str, str]] = []
    for event in events:
        event_id = str(event.get("id") or "unknown")
        try:
            start = parse_utc(str(event["date"]))
            if start <= observed_at:
                raise ValueError("event_started")
            away_team, home_team = _teams(event)
            home_canon = TEAM_ALIASES.get(home_team, home_team)
            away_canon = TEAM_ALIASES.get(away_team, away_team)
            game_day = start.astimezone(EASTERN).date().isoformat()

            elo_p = float(ds.elo_book.expected_home_win(home_canon, away_canon))
            warm_elo_mid_logit = float(elo_logit(elo_p))
            elo_margin_fb = warm_elo_mid_logit * 6.5

            home_id = ds.team_ids.get(home_canon) or ds.team_ids.get(home_team)
            away_id = ds.team_ids.get(away_canon) or ds.team_ids.get(away_team)
            home_tc = TEAM_TRICODES.get(home_canon) or TEAM_TRICODES.get(home_team)
            away_tc = TEAM_TRICODES.get(away_canon) or TEAM_TRICODES.get(away_team)
            season_year = season_year_of(game_day)

            unavailable: list[str] = []
            if home_id and away_id:
                cov = bool(injuries is not None and home_tc and away_tc and injuries.covers(game_day))
                gbox = GameBox(
                    event_id=event_id,
                    date=game_day,
                    start_utc=str(event["date"]),
                    season_year=season_year,
                    season_type="regular-season",
                    home_id=home_id,
                    away_id=away_id,
                    home_name=home_canon,
                    away_name=away_canon,
                    home_score=0,
                    away_score=0,
                    players=None,
                )
                when = min(observed_at, injury_decision_time(gbox))
                rep_h = (
                    injuries.team_report(game_day, away_tc, home_tc, home_tc, when)
                    if (cov and injuries is not None and away_tc and home_tc)
                    else None
                )
                rep_a = (
                    injuries.team_report(game_day, away_tc, home_tc, away_tc, when)
                    if (cov and injuries is not None and away_tc and home_tc)
                    else None
                )
                ex_h = ds.st365.project_team(home_id, season_year)
                ex_a = ds.st365.project_team(away_id, season_year)
                p365_h, h_inj_ok = _team_proj_or_fallback(ds.st365, home_id, season_year, rep_h)
                p365_a, a_inj_ok = _team_proj_or_fallback(ds.st365, away_id, season_year, rep_a)
                pc9_h, _ = _team_proj_or_fallback(ds.st365, home_id, season_year, rep_h, c9=c9)
                pc9_a, _ = _team_proj_or_fallback(ds.st365, away_id, season_year, rep_a, c9=c9)
                pc10_h, _ = _team_proj_or_fallback(ds.stc10, home_id, season_year, rep_h, c9=c9)
                pc10_a, _ = _team_proj_or_fallback(ds.stc10, away_id, season_year, rep_a, c9=c9)
                p90_h, _ = _team_proj_or_fallback(ds.st90, home_id, season_year, rep_h, c9=c9)
                p90_a, _ = _team_proj_or_fallback(ds.st90, away_id, season_year, rep_a, c9=c9)

                if not h_inj_ok:
                    unavailable.append("home_injury_unavailable")
                if not a_inj_ok:
                    unavailable.append("away_injury_unavailable")

                pl_ok = p365_h.reason is None and p365_a.reason is None
                if not pl_ok:
                    unavailable.append("player_ratings_fallback")
                m_ex = (
                    float(ex_h.strength - ex_a.strength)
                    if (ex_h.reason is None and ex_a.reason is None)
                    else elo_margin_fb
                )
                m_v10 = float(p365_h.strength - p365_a.strength) if pl_ok else elo_margin_fb
                m_c9 = (
                    float(pc9_h.strength - pc9_a.strength)
                    if (pc9_h.reason is None and pc9_a.reason is None)
                    else m_v10
                )
                m_c10 = (
                    float(pc10_h.strength - pc10_a.strength)
                    if (pc10_h.reason is None and pc10_a.reason is None)
                    else m_c9
                )
                m_90 = (
                    float(p90_h.strength - p90_a.strength)
                    if (p90_h.reason is None and p90_a.reason is None)
                    else m_c9
                )
            else:
                unavailable.append("team_id_fallback")
                m_ex = elo_margin_fb
                m_v10 = elo_margin_fb
                m_c9 = elo_margin_fb
                m_c10 = elo_margin_fb
                m_90 = elo_margin_fb

            features = {
                "m_v10": m_v10,
                "m_c9": m_c9,
                "m_c10": m_c10,
                "m_90": m_90,
                "m_exavail": m_ex,
                "warm_elo_mid_logit": warm_elo_mid_logit,
            }
            home_probability = score_v13_ml_home(prod_art, features)
            selection = "home" if home_probability >= 0.5 else "away"
            model_probability = home_probability if selection == "home" else (1.0 - home_probability)
            basis = {
                **features,
                "elo_probability": elo_p,
                "engine": NBA_ML_V13_VERSION,
                "home_probability": home_probability,
            }
            snap_hash = _feature_hash("nba", game_date, event_id, basis)
            candidates.append(
                LearnedForwardCandidate(
                    event_id=event_id,
                    event_start_utc=str(event["date"]),
                    away_team=away_team,
                    home_team=home_team,
                    market_type="moneyline",
                    selection=selection,
                    model_probability=float(model_probability),
                    home_probability=float(home_probability),
                    confidence_threshold=0.50,
                    call=True,
                    action="CALL",
                    reason="CALL_LEARNED_CONFIDENCE",
                    model_version=NBA_ML_V13_VERSION,
                    model_artifact_hash=str(prod_art["artifact_hash"]),
                    model_qualified=True,
                    feature_basis=basis,
                    feature_snapshot_hash=snap_hash,
                    unavailable_features=tuple(unavailable),
                    consensus_odds=extract_espn_moneyline_odds(event),
                    # The ledger validates a pick's snapshot by schema; a bare dict matches none and
                    # every row is refused. Not an exact replay (the scorer's state is not stored).
                    model_input_snapshot=build_capture_snapshot(
                        sport="nba",
                        market_type="moneyline",
                        model_version=NBA_ML_V13_VERSION,
                        event_id=event_id,
                        event_start_utc=str(event["date"]),
                        home_team=home_team,
                        away_team=away_team,
                        selection=selection,
                        line=None,
                        probability=float(model_probability),
                        observed_at_utc=observed_at.isoformat(),
                        artifact_hash=str(prod_art["artifact_hash"]),
                        features=flatten_features(
                            basis, {"game_date": game_date, "unavailable_features": list(unavailable)}
                        ),
                    ),
                )
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            skipped.append({"event_id": event_id, "reason": str(error)[:200]})
    return candidates, skipped, len(events)
