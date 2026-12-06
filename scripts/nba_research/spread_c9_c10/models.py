"""C9 (role-aware minutes redistribution) and C10 (ridge/prior tuning) on top of nba-player-v10.

Research-only module: never modifies production/v10 files under src/ or config/.
All model parameters are fitted strictly on train dates (< 2025-11-03).
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from model_prediction.data_sources.nba_injury_report import NOT_SUBMITTED, TEAM_TRICODES
from model_prediction.features.nba_player_ratings import (
    MIN_CANDIDATES,
    NO_CALL_INJURY_NAME_AMBIGUOUS,
    TEAM_MINUTES,
    BoxPrior,
    GameBox,
    InjuryReportIndex,
    MinutesModel,
    PlayerLayerState,
    RatingParams,
    TeamProjection,
    TeamReport,
    by_date,
    decision_time,
    match_report,
    parse_utc,
)
from model_prediction.nba_v10_forward import _valid_reports

# Candidate rotation tiers used by C9 redistribution.
STARTER_RATE_THRESHOLD = 0.50
ROTATION_MPG_THRESHOLD = 12.0


@dataclass(frozen=True)
class C9Params:
    """Train-fitted parameters for role-aware minutes redistribution (C9).

    When expected played minutes fall below 240:
    - Healthy rotation-bench players (starter_rate < 0.5, mpg >= 12) receive `rot_weight`
      relative priority to step into vacated minutes (starter promotion / 6th-man expansion).
    - Healthy core starters (starter_rate >= 0.5) receive `starter_weight` relative priority.
    - Deep-bench players (0 < mpg < 12) receive `deep_weight` relative priority.
    - Each active player's projected minutes are capped at `min(max_player_min, max_upscale * mpg)`.
    - Remaining unabsorbed minutes go to replacement level, weighted by `replacement_scale`.
    """

    rot_weight: float = 1.8
    starter_weight: float = 1.0
    deep_weight: float = 0.4
    max_upscale: float = 1.55
    max_player_min: float = 39.0
    replacement_scale: float = 1.0

    def to_dict(self) -> dict[str, float]:
        return {
            "rot_weight": self.rot_weight,
            "starter_weight": self.starter_weight,
            "deep_weight": self.deep_weight,
            "max_upscale": self.max_upscale,
            "max_player_min": self.max_player_min,
            "replacement_scale": self.replacement_scale,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> C9Params:
        return cls(
            rot_weight=float(d["rot_weight"]),
            starter_weight=float(d["starter_weight"]),
            deep_weight=float(d["deep_weight"]),
            max_upscale=float(d["max_upscale"]),
            max_player_min=float(d["max_player_min"]),
            replacement_scale=float(d["replacement_scale"]),
        )


def _starter_rate(state: PlayerLayerState, player_id: str) -> float:
    tr = state.tracks.get(player_id)
    if tr is None or not tr.recent:
        return 0.0
    return sum(1 for _, st in tr.recent if st) / len(tr.recent)


def _redistribute_minutes(
    mpg_map: Mapping[str, float],
    p_play_map: Mapping[str, float],
    starter_rate_map: Mapping[str, float],
    params: C9Params,
) -> tuple[dict[str, float], float]:
    """Redistribute expected team minutes toward 240 using rotation-tier headroom."""
    expected = {pid: p_play_map[pid] * mpg_map[pid] for pid in mpg_map}
    total = sum(expected.values())
    if total <= 0.0:
        return {pid: 0.0 for pid in mpg_map}, TEAM_MINUTES

    if total > TEAM_MINUTES:
        factor = TEAM_MINUTES / total
        return {pid: e * factor for pid, e in expected.items()}, 0.0

    deficit = TEAM_MINUTES - total
    # Capacity & priority weight per candidate.
    headroom: dict[str, float] = {}
    weights: dict[str, float] = {}
    for pid, mpg in mpg_map.items():
        if mpg <= 0.0 or p_play_map[pid] <= 0.0:
            headroom[pid] = 0.0
            weights[pid] = 0.0
            continue
        cap = min(params.max_player_min, params.max_upscale * mpg)
        # Weight upside by play probability so OUT/Doubtful players do not absorb minutes.
        avail_cap = expected[pid] + p_play_map[pid] * max(0.0, cap - mpg)
        room = max(0.0, avail_cap - expected[pid])
        headroom[pid] = room
        sr = starter_rate_map.get(pid, 0.0)
        if sr >= STARTER_RATE_THRESHOLD:
            tier_w = params.starter_weight
        elif mpg >= ROTATION_MPG_THRESHOLD:
            tier_w = params.rot_weight
        else:
            tier_w = params.deep_weight
        weights[pid] = room * tier_w

    minutes = dict(expected)
    remaining = deficit
    # Water-filling allocation respecting each player's headroom cap.
    for _ in range(4):
        if remaining <= 1e-9:
            break
        active = [pid for pid in mpg_map if headroom[pid] > 1e-9 and weights[pid] > 0.0]
        if not active:
            break
        w_sum = sum(weights[pid] for pid in active)
        if w_sum <= 0.0:
            break
        added_total = 0.0
        for pid in active:
            add = min(headroom[pid], remaining * (weights[pid] / w_sum))
            minutes[pid] += add
            headroom[pid] -= add
            added_total += add
        remaining -= added_total
        if added_total <= 1e-9:
            break

    replacement = max(0.0, TEAM_MINUTES - sum(minutes.values())) * params.replacement_scale
    return minutes, replacement


DEFAULT_C9_PARAMS = C9Params()


def project_team_c9(
    state: PlayerLayerState,
    team_id: str,
    season_year: int,
    report: TeamReport | None = None,
    c9_params: C9Params = DEFAULT_C9_PARAMS,
    *,
    which_m: int = 0,
    which_t: int = 0,
) -> TeamProjection:
    """Role-aware C9 team projection without mutating `PlayerLayerState`."""
    assert state.minutes_model is not None
    reason = state.team_status_reason(team_id, season_year)
    if reason is not None:
        return TeamProjection(reason)
    cands = state.candidates(team_id, season_year)
    if sum(1 for c in cands if c.mpg > 0) < MIN_CANDIDATES:
        return TeamProjection("NO_CALL_ROSTER_THIN")

    statuses: dict[str, str] = {}
    unmatched = 0
    if report is not None:
        if report.players is None:
            return TeamProjection(report.reason)
        matched, unmatched = match_report({c.player_id: c.name for c in cands}, report.players)
        if matched is None:
            return TeamProjection(NO_CALL_INJURY_NAME_AMBIGUOUS)
        statuses = matched

    default = "unknown" if report is None else "unlisted"
    mpg_map = {c.player_id: c.mpg for c in cands}
    p_play_map = {
        c.player_id: state.minutes_model.play_probability(statuses.get(c.player_id, default), c.bucket)
        for c in cands
    }
    sr_map = {c.player_id: _starter_rate(state, c.player_id) for c in cands}
    minutes, replacement = _redistribute_minutes(mpg_map, p_play_map, sr_map, c9_params)

    strength = sum(m / 48.0 * state.rating(pid, "m", which_m) for pid, m in minutes.items())
    impact = sum(m / 48.0 * state.rating(pid, "t", which_t) for pid, m in minutes.items())
    strength += replacement / 48.0 * state.replacement_rating("m")
    impact += replacement / 48.0 * state.replacement_rating("t")
    return TeamProjection(None, strength, impact, replacement, len(cands), unmatched, minutes)


def _variant_from_projections(home: TeamProjection, away: TeamProjection) -> dict[str, Any]:
    reason = home.reason or away.reason
    if reason is not None:
        return {"reason": reason}
    return {
        "reason": None,
        "S_home": home.strength,
        "S_away": away.strength,
        "U_home": home.total_impact,
        "U_away": away.total_impact,
        "repl_home": home.replacement_minutes,
        "repl_away": away.replacement_minutes,
        "unmatched": home.unmatched_report_rows + away.unmatched_report_rows,
    }


def game_features_c9(
    state: PlayerLayerState,
    game: GameBox,
    injuries: InjuryReportIndex | None,
    c9_params: C9Params,
    *,
    with_oracle: bool = False,
) -> dict[str, Any]:
    """Compute game feature row for both baseline v10 and C9 variants."""
    if state.today != game.date:
        raise ValueError(f"state is at {state.today}, game {game.event_id} is on {game.date}")
    assert state.prior is not None
    h_b2b, h_34 = state.rest_flags(game.home_id, game.date)
    a_b2b, a_34 = state.rest_flags(game.away_id, game.date)
    row: dict[str, Any] = {
        "event_id": game.event_id,
        "date": game.date,
        "season_year": game.season_year,
        "season_type": game.season_type,
        "playoff": game.playoff,
        "home_id": game.home_id,
        "away_id": game.away_id,
        "home_b2b": h_b2b,
        "away_b2b": a_b2b,
        "home_3in4": h_34,
        "away_3in4": a_34,
        "eff_base": state.eff_base,
        "pace_base": state.pace_base,
        "poss_hat": state.pace_base + state.pace_dev(game.home_id) + state.pace_dev(game.away_id),
        "total_const": state.prior.total_const,
        "variants": {},
    }
    variants = row["variants"]
    variants["v10_exavail"] = _variant_from_projections(
        state.project_team(game.home_id, game.season_year),
        state.project_team(game.away_id, game.season_year),
    )
    variants["c9_exavail"] = _variant_from_projections(
        project_team_c9(state, game.home_id, game.season_year, None, c9_params),
        project_team_c9(state, game.away_id, game.season_year, None, c9_params),
    )
    if injuries is not None and injuries.covers(game.date):
        when = decision_time(game)
        rep_h = injuries.team_report(game.date, game.away_name, game.home_name, game.home_name, when)
        rep_a = injuries.team_report(game.date, game.away_name, game.home_name, game.away_name, when)
        variants["v10_avail"] = _variant_from_projections(
            state.project_team(game.home_id, game.season_year, rep_h),
            state.project_team(game.away_id, game.season_year, rep_a),
        )
        variants["c9_avail"] = _variant_from_projections(
            project_team_c9(state, game.home_id, game.season_year, rep_h, c9_params),
            project_team_c9(state, game.away_id, game.season_year, rep_a, c9_params),
        )
    if with_oracle and game.players:
        variants["oracle"] = {
            "reason": None,
            "S_home": state.oracle_strength(game, True, "m"),
            "S_away": state.oracle_strength(game, False, "m"),
            "U_home": state.oracle_strength(game, True, "t"),
            "U_away": state.oracle_strength(game, False, "t"),
        }
    return row


def fit_box_prior(
    games: Sequence[GameBox],
    half_life_days: float,
    minutes_model: MinutesModel,
    fringe_rates: Sequence[float],
    prior_minutes: float,
    start_date: str,
    end_date: str,
) -> BoxPrior:
    """Fit BoxPrior strictly on [start_date, end_date) without touching validation/holdout."""
    state = PlayerLayerState(
        RatingParams(half_life_days, prior_minutes=prior_minutes),
        None,
        minutes_model,
        fringe_rates=fringe_rates,
    )
    rows: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    for day, day_games in by_date(games):
        if day >= end_date:
            break
        live = day >= start_date
        state.begin_day(day, solve=False)
        if live:
            for g in day_games:
                poss = g.possessions()
                if not g.players or poss is None:
                    continue
                eff = 100.0 * (g.home_score + g.away_score) / poss - 2.0 * state.eff_base
                rows.append(
                    (
                        state.box_aggregate(g, True),
                        state.box_aggregate(g, False),
                        g.home_score - g.away_score,
                        eff,
                    )
                )
        state.add_games(day_games)

    zh = np.array([r[0] for r in rows])
    za = np.array([r[1] for r in rows])
    ym = np.array([r[2] for r in rows], float)
    yt = np.array([r[3] for r in rows], float)
    Xm = np.column_stack([np.ones(len(rows)), zh - za])
    Xt = np.column_stack([np.ones(len(rows)), zh + za])
    cm = np.linalg.lstsq(Xm, ym, rcond=None)[0]
    ct = np.linalg.lstsq(Xt, yt, rcond=None)[0]
    return BoxPrior(
        gamma=tuple(float(c) for c in cm[1:]),
        delta=tuple(float(c) for c in ct[1:]),
        hca=float(cm[0]),
        total_const=float(ct[0]),
        fringe_rates=tuple(float(x) for x in fringe_rates),
    )


def build_2026_27_injury_index(
    rows_dir: Path,
    runtime_injury_root: Path,
    end_date_exclusive: str = "2026-12-04",
) -> InjuryReportIndex:
    """Build a unified PIT InjuryReportIndex for 2026-10-20 .. < end_date_exclusive.

    - Dates <= 2026-11-20 come from `rows_dir/2026-10.jsonl.gz` and `2026-11.jsonl.gz`,
      keyed by full team display name (`Away@Home`), observed at `observed_at_utc`.
    - Dates 2026-11-21 .. < end_date_exclusive come from `runtime_injury_root/<date>/`,
      using `_valid_reports` (fetched_at_utc <= decision) and `TEAM_TRICODES` mapped to
      canonical ESPN display names so `InjuryReportIndex.team_report` matches cleanly.
    """
    reports_map: dict[str, dict[str, set[tuple[str, str]]]] = defaultdict(lambda: defaultdict(set))
    content: dict[tuple[str, str, str], list[list[str]] | None] = {}
    tricode_names: dict[str, str] = {k: v for k, v in TEAM_TRICODES.items()}
    # Match ESPN display names for LA teams if needed.
    espn_alias = {"Los Angeles Clippers": "LA Clippers"}

    def _canon(name: str) -> str:
        return espn_alias.get(name, name)

    for fname in ("2026-10.jsonl.gz", "2026-11.jsonl.gz"):
        p = rows_dir / fname
        if not p.exists():
            continue
        with gzip.open(p, "rt", encoding="utf-8") as handle:
            for raw in handle:
                r = json.loads(raw)
                gd = str(r.get("game_date") or "")
                obs = str(r.get("observed_at_utc") or "")
                if not gd or not obs or gd >= end_date_exclusive or gd < "2026-10-20":
                    continue
                if not r.get("team_tricode") or not r.get("away_tricode") or not r.get("home_tricode"):
                    continue
                t_name = _canon(str(r["team"]))
                tricode_names[str(r["team_tricode"])] = t_name
                reports_map[gd][obs].add((str(r["away_tricode"]), str(r["home_tricode"])))
                key = (gd, obs, t_name)
                if key not in content:
                    content[key] = []
                if r.get("status") == NOT_SUBMITTED:
                    content[key] = None
                elif content[key] is not None:
                    content[key].append([str(r["player_name"]), str(r["status"])])

    # Runtime captured injury reports from 2026-11-21 up to < end_date_exclusive.
    if runtime_injury_root.exists():
        for day_dir in sorted(runtime_injury_root.iterdir()):
            if not day_dir.is_dir() or day_dir.name >= end_date_exclusive or day_dir.name < "2026-11-21":
                continue
            rep_path = day_dir / "reports.jsonl"
            row_path = day_dir / "rows.jsonl"
            if not rep_path.exists() or not row_path.exists():
                continue
            rep_objs = [json.loads(x) for x in rep_path.read_text(encoding="utf-8").splitlines() if x.strip()]
            # Include all valid reports observed during that day; InjuryReportIndex checks obs <= decision_utc.
            end_dt = parse_utc(f"{end_date_exclusive}T00:00:00Z")
            valid = _valid_reports(rep_objs, end_dt)
            with row_path.open(encoding="utf-8") as handle:
                for raw in handle:
                    if not raw.strip():
                        continue
                    r = json.loads(raw)
                    key_rep = (str(r.get("report_filename")), str(r.get("fetched_at_utc")))
                    if key_rep not in valid:
                        continue
                    gd = str(r.get("game_date") or "")
                    if not gd or gd >= end_date_exclusive:
                        continue
                    if not r.get("team_tricode") or not r.get("away_tricode") or not r.get("home_tricode"):
                        continue
                    obs = key_rep[1]
                    t_name = _canon(str(r.get("team") or tricode_names.get(str(r["team_tricode"]), "")))
                    tricode_names[str(r["team_tricode"])] = t_name
                    reports_map[gd][obs].add((str(r["away_tricode"]), str(r["home_tricode"])))
                    ckey = (gd, obs, t_name)
                    if ckey not in content:
                        content[ckey] = []
                    if r.get("status") == NOT_SUBMITTED:
                        content[ckey] = None
                    elif content[ckey] is not None:
                        content[ckey].append([str(r["player_name"]), str(r["status"])])

    by_date_team: dict[str, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
    for (gd, obs, team), players in sorted(
        content.items(), key=lambda kv: (kv[0][0], parse_utc(kv[0][1]), kv[0][2])
    ):
        entry = None if players is None else sorted(players)
        history = by_date_team[gd][team]
        if history and history[-1][1] == entry:
            continue
        history.append([obs, entry])

    def _matchup(away: str, home: str) -> str:
        return f"{tricode_names.get(away, away)}@{tricode_names.get(home, home)}"

    index_rows = [
        {
            "game_date": gd,
            "reports": [
                [obs, sorted(_matchup(a, h) for a, h in m)] for obs, m in sorted(reports_map[gd].items())
            ],
            "teams": dict(by_date_team[gd]),
        }
        for gd in sorted(reports_map)
    ]
    return InjuryReportIndex(index_rows)


def select_majority_side(
    p_long: float,
    ask_long: float,
    ask_short: float,
    *,
    fee_coeff: float = 0.06,
    tie_p_long: float | None = None,
) -> tuple[bool, float, float, float, float]:
    """Select the model-favored (> 50%) side, matching `nba_anchor_v10.price_market`.

    Returns `(pick_long, chosen_p, chosen_ask, chosen_fee, chosen_net_edge)`.
    When `p_long == 0.5` within 1e-12, breaks the tie using `tie_p_long`.
    """
    if abs(p_long - 0.5) < 1e-12:
        ref = p_long if tie_p_long is None else tie_p_long
        pick_long = ref >= 0.5
    else:
        pick_long = p_long > 0.5
    if pick_long:
        chosen_p = p_long
        chosen_ask = ask_long
    else:
        chosen_p = 1.0 - p_long
        chosen_ask = ask_short
    chosen_fee = fee_coeff * chosen_ask * (1.0 - chosen_ask)
    chosen_edge = chosen_p - chosen_ask - chosen_fee
    return pick_long, chosen_p, chosen_ask, chosen_fee, chosen_edge


def iter_walk_custom(
    games: Sequence[GameBox],
    state: PlayerLayerState,
    *,
    start: str,
    end: str,
    on_day: Any,
) -> None:
    """PIT day-by-day walk without the HOLDOUT_START block (for 2026-27 research replay < 2026-12-04)."""
    for day, day_games in by_date(games):
        if day >= end:
            break
        live = day >= start
        state.begin_day(day, solve=live)
        if live:
            on_day(day, day_games, state)
        state.add_games(day_games)
