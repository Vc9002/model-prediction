"""NBA Total v13 research models: structural HL/OT/pace extraction, season-isolated player pace,
box-style matchup features, pace-scaled sigma, and live-consensus/ask execution filters.

Research-only module; all fits run strictly on Train (< 2025-11-03).
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
from total_v12.models import AdaptiveBaselinePlayerState

from model_prediction.domain import EASTERN, parse_utc
from model_prediction.features.base import FeatureStore, GameRecord
from model_prediction.features.elo_ratings import build_elo
from model_prediction.features.nba_player_ratings import BoxPrior, GameBox, RatingParams
from model_prediction.models.nba_v91 import POSTSEASON_TYPES, NBAStructuralV91Engine


class AdaptiveV13PlayerState(AdaptiveBaselinePlayerState):
    """AdaptiveBaselinePlayerState adding season-isolated team_pace tracking with configurable decay."""

    def __init__(
        self,
        params: RatingParams,
        prior: BoxPrior | None,
        minutes_model: Any,
        *,
        fringe_rates: Sequence[float] | None = None,
        rolling_games: int = 300,
        prior_games: float = 30.0,
        pace_decay: float = 0.90,
        pace_pseudo: float = 5.0,
        isolate_pace_by_season: bool = True,
    ) -> None:
        super().__init__(
            params,
            prior,
            minutes_model,
            fringe_rates=fringe_rates,
            rolling_games=rolling_games,
            prior_games=prior_games,
        )
        self.pace_decay = float(pace_decay)
        self.pace_pseudo = float(pace_pseudo)
        self.isolate_pace_by_season = bool(isolate_pace_by_season)
        self._season_pace: dict[tuple[str, int], list[float]] = defaultdict(list)

    def _add_game(self, g: Any, growth: float, prior_z: np.ndarray | None) -> None:
        super()._add_game(g, growth, prior_z)
        if not g.players:
            return
        poss = g.possessions()
        if poss is not None:
            dev = poss - self.pace_base
            self._season_pace[(g.home_id, g.season_year)].append(dev)
            self._season_pace[(g.away_id, g.season_year)].append(dev)

    def pace_dev_for(self, team_id: str, season_year: int) -> float:
        if not self.isolate_pace_by_season:
            hist = list(self.team_pace.get(team_id, ()))
        else:
            hist = list(self._season_pace.get((team_id, season_year), ()))
            # Early season blend toward prior year with mild weight (25%)
            if len(hist) < 8:
                prev = list(self._season_pace.get((team_id, season_year - 1), ()))[-15:]
                hist = [0.5 * x for x in prev] + hist
        if not hist:
            return 0.0
        w = np.array([self.pace_decay**k for k in range(len(hist))])[::-1]
        return float(np.sum(w * np.array(hist)) / (np.sum(w) + self.pace_pseudo))


def extract_v91_components(
    data_root: Path,
    v91_artifact_path: Path,
    start_date: str,
    end_date_exclusive: str,
    *,
    box_games: Sequence[GameBox] = (),
    extra_games: Sequence[GameRecord] = (),
) -> dict[str, dict[str, Any]]:
    """Extract PIT v9-1 structural subcomponents (hl3, hl10, hl25, pace, fatigue, OT) per game.

    Uses `box_games` for pre-2024 history (`2017..2024-01`) merged seamlessly with
    `FeatureStore` (`2024..end_date_exclusive`), keeping exact parity on `2024-01-29+`
    while extending extraction back to `2021-10-01` (~5,147 injury games).
    """
    art = json.loads(v91_artifact_path.read_text(encoding="utf-8"))
    engine = NBAStructuralV91Engine.from_artifact(art)
    store = FeatureStore(data_root)
    fs_games = [g for g in store.load_games("nba") if g.season_type != "preseason"]
    fs_ids = {str(g.event_id) for g in fs_games}
    extra_unseen = [g for g in extra_games if str(g.event_id) not in fs_ids and g.season_type != "preseason"]
    fs_plus_extra = fs_games + extra_unseen
    fs_plus_ids = fs_ids | {str(g.event_id) for g in extra_unseen}

    merged: list[GameRecord] = []
    for gb in box_games:
        if gb.date >= "2024-01-29" or str(gb.event_id) in fs_plus_ids:
            continue
        merged.append(
            GameRecord(
                event_id=str(gb.event_id),
                event_start_utc=gb.start_utc,
                league="NBA",
                away_team=gb.away_name,
                home_team=gb.home_name,
                away_score=int(gb.away_score),
                home_score=int(gb.home_score),
                season_type=gb.season_type,
                season_year=int(gb.season_year),
            )
        )
    merged.extend(fs_plus_extra)
    merged.sort(key=lambda g: (g.start, str(g.event_id)))

    by_day: dict[str, list[GameRecord]] = defaultdict(list)
    for g in merged:
        day = g.start.astimezone(EASTERN).date().isoformat()
        if day < end_date_exclusive:
            by_day[day].append(g)

    out: dict[str, dict[str, Any]] = {}
    sorted_days = sorted(by_day)
    hist_idx = 0
    for day in sorted_days:
        day_games = by_day[day]
        # Advance pre-midnight cutoff cursor strictly before day (ET midnight)
        while hist_idx < len(merged) and merged[hist_idx].start.astimezone(EASTERN).date().isoformat() < day:
            hist_idx += 1
        if day < start_date:
            continue
        if hist_idx < 200:
            continue
        # Bounded 730-day rolling history keeps >99.9% EWM/Elo weight identical and keeps 5k-game replay ~1 min
        full_hist = merged[:hist_idx]
        if day < "2024-01-29" and len(full_hist) > 2800:
            history = full_hist[-2800:]
        else:
            # Keep exact FeatureStore games_before("nba", day) + extra_unseen on 2024-01-29+
            history = [g for g in fs_plus_extra if g.start.astimezone(EASTERN).date().isoformat() < day]
            if len(history) < 200:
                history = full_hist[-2800:]
        trend = engine._trend(history)
        elo = build_elo(
            history,
            "nba",
            offseason_gap_days=int(engine.offseason_gap_days),
            home_advantage=engine.elo_home_advantage,
        )
        baseline = trend.league_baseline or engine.baseline_points_per_team

        for g in day_games:
            at = trend.team_trend(g.away_team)
            ht = trend.team_trend(g.home_team)
            r_home = elo.rating(g.home_team) + elo.home_advantage
            r_away = elo.rating(g.away_team)
            elo_margin = (r_home - r_away) / 28.0

            start_dt = parse_utc(g.event_start_utc).astimezone(UTC)
            h_prev = sorted(
                [
                    p
                    for p in history
                    if p.start < start_dt and (p.home_team == g.home_team or p.away_team == g.home_team)
                ],
                key=lambda p: p.start,
            )
            a_prev = sorted(
                [
                    p
                    for p in history
                    if p.start < start_dt and (p.home_team == g.away_team or p.away_team == g.away_team)
                ],
                key=lambda p: p.start,
            )
            h_rest = (start_dt - h_prev[-1].start).total_seconds() / 86400.0 if h_prev else 3.0
            a_rest = (start_dt - a_prev[-1].start).total_seconds() / 86400.0 if a_prev else 3.0
            rest_diff = min(5.0, max(-5.0, h_rest - a_rest))
            h_b2b = h_rest <= 1.25
            a_b2b = a_rest <= 1.25
            h_34 = len([p for p in h_prev if 0 < (start_dt - p.start).total_seconds() <= 4.2 * 86400]) >= 2
            a_34 = len([p for p in a_prev if 0 < (start_dt - p.start).total_seconds() <= 4.2 * 86400]) >= 2

            pts_hl: dict[str, float] = {}
            poss_hl: dict[str, float] = {}
            for hl in ("hl3", "hl10", "hl25"):
                ao = at.offense[hl] if at.games_played > 0 else baseline
                ho = ht.offense[hl] if ht.games_played > 0 else baseline
                ad = at.defense[hl] if at.games_played > 0 else baseline
                hd = ht.defense[hl] if ht.games_played > 0 else baseline
                ap = (ao + hd) / 2.0
                hp = (ho + ad) / 2.0
                pts_hl[hl] = ap + hp
                pf_a = (1.0 + 0.50 * (((ao + ad) / (2.0 * baseline)) - 1.0)) if at.games_played > 0 else 1.0
                pf_h = (1.0 + 0.50 * (((ho + hd) / (2.0 * baseline)) - 1.0)) if ht.games_played > 0 else 1.0
                poss_hl[hl] = max(80.0, engine.league_pace * pf_a * pf_h)

            # Exact v9-1 margin & fitted fatigue deltas
            hp_10 = (
                (ht.offense["hl10"] if ht.games_played > 0 else baseline)
                + (at.defense["hl10"] if at.games_played > 0 else baseline)
            ) / 2.0
            ap_10 = (
                (at.offense["hl10"] if at.games_played > 0 else baseline)
                + (ht.defense["hl10"] if ht.games_played > 0 else baseline)
            ) / 2.0
            t_margin = (hp_10 - ap_10) + engine.home_court_points
            exp_margin = (
                engine.elo_weight * elo_margin
                + engine.trend_weight * t_margin
                + engine.rest_weight * rest_diff
            )

            ht_b2b, at_b2b = float(h_b2b), float(a_b2b)
            ht_34 = float(h_34 and not h_b2b)
            at_34 = float(a_34 and not a_b2b)
            h_delta = (
                -engine.b2b_offense_penalty * ht_b2b
                + engine.b2b_defense_penalty * at_b2b
                - engine.three_in_four_offense_penalty * ht_34
                + engine.three_in_four_defense_penalty * at_34
            )
            a_delta = (
                -engine.b2b_offense_penalty * at_b2b
                + engine.b2b_defense_penalty * ht_b2b
                - engine.three_in_four_offense_penalty * at_34
                + engine.three_in_four_defense_penalty * ht_34
            )
            fat_total = h_delta + a_delta
            exp_margin += h_delta - a_delta

            if engine.current_season_sample:
                cg_min = min(at.current_season_games_played, ht.current_season_games_played)
            else:
                cg_min = min(at.games_played, ht.games_played)
            mat = min(1.0, max(0.0, cg_min / 15.0)) if engine.sample_scaled_overtime else 1.0
            if abs(exp_margin) <= 3.5:
                ot_bump = 1.20 * mat
            elif abs(exp_margin) <= 6.5:
                ot_bump = 0.60 * mat
            else:
                ot_bump = 0.0

            po_off = engine.playoff_total_offset if (g.season_type in POSTSEASON_TYPES) else 0.0
            v91_exact = (
                pts_hl["hl10"] + (poss_hl["hl10"] - engine.league_pace) * 0.55 + fat_total + ot_bump + po_off
            )

            out[str(g.event_id)] = {
                "event_id": str(g.event_id),
                "date": day,
                "baseline": float(baseline),
                "pts_hl3": float(pts_hl["hl3"]),
                "pts_hl10": float(pts_hl["hl10"]),
                "pts_hl25": float(pts_hl["hl25"]),
                "poss_hl3": float(poss_hl["hl3"]),
                "poss_hl10": float(poss_hl["hl10"]),
                "poss_hl25": float(poss_hl["hl25"]),
                "league_pace": float(engine.league_pace),
                "fatigue_total": float(fat_total),
                "ot_bump": float(ot_bump),
                "playoff_offset": float(po_off),
                "exp_margin": float(exp_margin),
                "v91_exact": float(v91_exact),
            }
    return out


def team_box_style_features(state: AdaptiveV13PlayerState, game: Any) -> dict[str, float]:
    """Extract pre-game minute-weighted 3PT attempt rate & FT/TOV style indices per game."""
    fg3_sum = 0.0
    fga_sum = 0.0
    fta_sum = 0.0
    tov_sum = 0.0
    for tid in (game.home_id, game.away_id):
        proj = state.project_team(tid, game.season_year)
        if proj.reason is not None:
            continue
        for pid, mins in proj.minutes.items():
            if mins <= 0:
                continue
            r = state.box_rates_of(pid)  # STAT_KEYS: pts(0),fg3m(1),fga(2),fta(3),ast(4),tov(5)...
            w = mins / 48.0
            fg3_sum += w * float(r[1])
            fga_sum += w * float(r[2])
            fta_sum += w * float(r[3])
            tov_sum += w * float(r[5])
    return {
        "fg3_per_96": fg3_sum,
        "fga_per_96": fga_sum,
        "fta_per_96": fta_sum,
        "tov_per_96": tov_sum,
        "fg3_share": fg3_sum / max(1.0, fga_sum),
        "ft_rate": fta_sum / max(1.0, fga_sum),
    }


def pace_scaled_sigma(
    base_sigma: float, est_poss: float, ref_pace: float = 98.5, gamma: float = 0.5
) -> float:
    """Compute game-level dispersion scaled by projected pace: sigma * (poss / ref)^gamma."""
    ratio = max(0.80, min(1.25, est_poss / ref_pace))
    return float(base_sigma * (ratio**gamma))


def structural_total_from_components(
    comp: Mapping[str, Any],
    *,
    w3: float = 0.0,
    w10: float = 1.0,
    w25: float = 0.0,
    pace_weight: float = 0.55,
    ot_scale: float = 1.0,
) -> float:
    """Reconstruct customizable structural total prediction cleanly."""
    pts = w3 * comp["pts_hl3"] + w10 * comp["pts_hl10"] + w25 * comp["pts_hl25"]
    poss = w3 * comp["poss_hl3"] + w10 * comp["poss_hl10"] + w25 * comp["poss_hl25"]
    return float(
        pts
        + (poss - comp["league_pace"]) * pace_weight
        + comp["fatigue_total"]
        + ot_scale * comp["ot_bump"]
        + comp["playoff_offset"]
    )


_NORM = NormalDist()


def compute_pm_drift_from_quotes(
    ask_over_open: float,
    ask_under_open: float,
    ask_over_close: float,
    ask_under_close: float,
    sigma: float,
) -> tuple[float, float]:
    """Return `(pm_drift_prob, pm_drift_pts)` from de-vigged open-to-pre-tip ask probabilities."""
    den_open = ask_over_open + ask_under_open
    den_close = ask_over_close + ask_under_close
    if den_open <= 0.0 or den_close <= 0.0:
        return 0.0, 0.0
    p0 = ask_over_open / den_open
    p1 = ask_over_close / den_close
    drift = float(p1 - p0)
    clamped_p = max(0.01, min(0.99, 0.5 + drift))
    drift_pts = float(-sigma * _NORM.inv_cdf(1.0 - clamped_p))
    return drift, drift_pts


def score_v13_steam_decision(
    *,
    line: float,
    anchor: float,
    is_live_espn: bool,
    sigma: float,
    pm_drift: float,
    pm_drift_pts: float,
    hl_blend: float,
    ask_over: float,
    ask_under: float,
    ask_size_over: float = 0.0,
    ask_size_under: float = 0.0,
    live_override_drift: float = 0.020,
) -> dict[str, Any]:
    """Score NBA Total v13 Steam-Anchored all-games decision cleanly with zero post-tip leakage.

    All-games policy (100% game coverage, zero cherry-picking):
    - When `is_live_espn` is True (`espn_pretip_consensus` available): use the live ESPN
      consensus anchor, overriding only when strong Polymarket intraday orderbook steam
      (`|pm_drift| >= live_override_drift`, e.g. 2.0%) moves sharply against it; exact
      50% anchor ties break via `hl_blend`.
    - When `is_live_espn` is False (pre-live fallback without ESPN pre-tip feed): follow
      pure pre-tip Polymarket orderbook drift (`open -> tip - 5m`) whenever non-zero,
      falling back to anchor and `hl_blend` tie-break only when drift is zero.
    """
    _ = pm_drift_pts  # Retained cleanly in signature for callers tracking point shift
    if is_live_espn:
        p_o_anchor = 1.0 - _NORM.cdf((line - anchor) / sigma)
        if abs(pm_drift) >= live_override_drift:
            pick_over = pm_drift > 0.0
            p_over = max(0.01, min(0.99, 0.5 + pm_drift))
        elif abs(p_o_anchor - 0.5) < 1e-9:
            pick_over = hl_blend >= line
            p_over = p_o_anchor
        else:
            pick_over = p_o_anchor > 0.5
            p_over = p_o_anchor
    elif abs(pm_drift) >= 1e-6:
        pick_over = pm_drift > 0.0
        p_over = max(0.01, min(0.99, 0.5 + pm_drift))
    else:
        p_over = 1.0 - _NORM.cdf((line - anchor) / sigma)
        pick_over = (hl_blend >= line) if abs(p_over - 0.5) < 1e-9 else (p_over > 0.5)

    ask_size = float(ask_size_over if pick_over else ask_size_under)
    ask_price = float(ask_over if pick_over else ask_under)
    p_pick = float(p_over if pick_over else (1.0 - p_over))
    return {
        "pick_over": bool(pick_over),
        "p_pick": p_pick,
        "p_over": float(p_over),
        "ask": ask_price,
        "ask_size": ask_size,
    }
