"""NCAAB total v12: 6-family ensemble + dual causal league_level tracker + heteroscedastic scale.

Loads ``config/models/research/ncaab-total-v12.json`` (SHA-256 ``artifact_hash`` verified),
extracts 86 ``V7_TOTAL_FEATURE_NAMES`` (``early_prior_anchor=True``) via ``NCAABTotalModelV7``,
computes 7 domain total interactions, runs pure-JSON Stage 1 + dual-speed causal tracker +
Stage 2 6-family direct ``y - L`` ensemble + heteroscedastic Student-t scale.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..config import PROJECT_ROOT
from ..domain import parse_utc
from ..features.base import GameRecord
from ..features.ncaab_player_availability import ncaab_season_year
from ..features.ncaab_scoreboard_stats import NCAABScoreboardStats
from .basketball import GamePrediction, GamePredictionBase, UpcomingGame
from .ncaab_spread_v6 import load_verified_artifact
from .ncaab_spread_v8 import _et_day_str
from .ncaab_spread_v11 import _apply_std, eval_gbdt_row
from .ncaab_spread_v12 import eval_mlp_row_unscaled
from .ncaab_total_v6 import ARTIFACT_PATH as V6_TOTAL_ARTIFACT_PATH
from .ncaab_total_v6 import NCAABTotalModelV6
from .ncaab_total_v7 import V7_TOTAL_FEATURE_NAMES, NCAABTotalModelV7
from .ncaab_total_v9 import league_level, over_under_probs

NCAAB_TOTAL_V12_VERSION = "ncaab-total-v12"
V12_TOTAL_ARTIFACT_PATH = PROJECT_ROOT / "config" / "models" / "research" / "ncaab-total-v12.json"

_TIDX = {name: i for i, name in enumerate(V7_TOTAL_FEATURE_NAMES)}
_N_ENG = 7
_N_VOL = 10


def _tnz(arr: np.ndarray, name: str) -> float:
    val = float(arr[_TIDX[name]])
    return 0.0 if math.isnan(val) else val


def total_domain_features(x_arr: np.ndarray) -> np.ndarray:
    """Compute the 7 total basketball domain & risk interaction features."""
    ests = [
        _tnz(x_arr, "v1_l3_total"),
        _tnz(x_arr, "v2_h8_total"),
        _tnz(x_arr, "v6t_mean_total"),
        _tnz(x_arr, "v4_k6_total"),
        _tnz(x_arr, "v9_total"),
    ]
    mean_est = sum(ests) / len(ests)
    est_std = math.sqrt(sum((e - mean_est) ** 2 for e in ests) / len(ests))
    short_long = _tnz(x_arr, "v2_h4_total") - _tnz(x_arr, "v2_h15_total")
    efg_sum = _tnz(x_arr, "n1_efg_o_sum") + _tnz(x_arr, "n2_efg_d_sum")
    tov_sum = _tnz(x_arr, "n1_tov_o_sum") + _tnz(x_arr, "n2_tov_d_sum")
    par3_sum = _tnz(x_arr, "n3_par3_o_sum") + _tnz(x_arr, "n3_par3_d_sum")
    ot_risk = _tnz(x_arr, "close_game_p") * math.exp(-_tnz(x_arr, "abs_v1_margin") / 6.0)
    fatigue_sum = _tnz(x_arr, "n11_games_last7_sum") + 0.001 * _tnz(x_arr, "n11_travel_km_sum")
    return np.array([est_std, short_long, efg_sum, tov_sum, par3_sum, ot_risk, fatigue_sum], dtype=float)


def _validate_v12_total_artifact(artifact: Mapping[str, Any]) -> None:
    if tuple(artifact.get("feature_names", ())) != V7_TOTAL_FEATURE_NAMES:
        raise ValueError("ncaab-total-v12 feature_names must match V7_TOTAL_FEATURE_NAMES")
    n1 = len(V7_TOTAL_FEATURE_NAMES) + _N_ENG
    n2 = n1 + 14
    s1 = artifact.get("stage1")
    s2 = artifact.get("stage2")
    vol = artifact.get("volatility")
    if not isinstance(s1, Mapping) or not isinstance(s2, Mapping) or not isinstance(vol, Mapping):
        raise TypeError("ncaab-total-v12 artifact missing 'stage1', 'stage2', or 'volatility'")
    if len(s1.get("ridge_coef", ())) != n1 or len(s1.get("med", ())) != n1:
        raise ValueError(f"ncaab-total-v12 stage1 vectors must have length {n1}")
    if len(s2.get("ridge_coef", ())) != n2 or len(s2.get("med", ())) != n2:
        raise ValueError(f"ncaab-total-v12 stage2 vectors must have length {n2}")
    if len(vol.get("ridge_coef", ())) != _N_VOL or len(vol.get("med", ())) != _N_VOL:
        raise ValueError(f"ncaab-total-v12 volatility vectors must have length {_N_VOL}")


class NCAABTotalModelV12:
    """NCAAB v12 two-stage total ensemble with dual-speed tracker and heteroscedastic scale."""

    def __init__(self, artifact: Mapping[str, Any], **extractor_kwargs: Any) -> None:
        _validate_v12_total_artifact(artifact)
        self._artifact = dict(artifact)
        self.version = str(artifact.get("model_version") or NCAAB_TOTAL_V12_VERSION)
        self.league = "NCAAB"
        self.sport = "ncaab"
        self.model_artifact_hash = artifact.get("artifact_hash")

        s1 = artifact["stage1"]
        self._s1_wr = float(s1["weights"]["ridge"])
        self._s1_wx = float(s1["weights"]["xgb"])
        self._s1_wh = float(s1["weights"]["hgb"])
        self._s1_wm = float(s1["weights"]["mlp"])
        self._s1_med = np.asarray(s1["med"], dtype=float)
        self._s1_mean = np.asarray(s1["mean"], dtype=float)
        self._s1_sd = np.where(
            np.asarray(s1["sd"], dtype=float) < 1e-9, 1.0, np.asarray(s1["sd"], dtype=float)
        )
        self._s1_rcoef = np.asarray(s1["ridge_coef"], dtype=float)
        self._s1_rintercept = float(s1["ridge_intercept"])
        self._s1_xgb = dict(s1["xgb"])
        self._s1_hgb = dict(s1["hgb"])
        self._s1_mlp = dict(s1["mlp"])

        s2 = artifact["stage2"]
        self._s2_wr = float(s2["weights"]["ridge"])
        self._s2_wx = float(s2["weights"]["xgb"])
        self._s2_wxh = float(s2["weights"]["xgb_huber"])
        self._s2_wh = float(s2["weights"]["hgb"])
        self._s2_wet = float(s2["weights"]["extratrees"])
        self._s2_wm = float(s2["weights"]["mlp"])
        self._s2_med = np.asarray(s2["med"], dtype=float)
        self._s2_mean = np.asarray(s2["mean"], dtype=float)
        self._s2_sd = np.where(
            np.asarray(s2["sd"], dtype=float) < 1e-9, 1.0, np.asarray(s2["sd"], dtype=float)
        )
        self._s2_rcoef = np.asarray(s2["ridge_coef"], dtype=float)
        self._s2_rintercept = float(s2["ridge_intercept"])
        self._s2_xgb = dict(s2["xgb"])
        self._s2_xh = dict(s2["xgb_huber"])
        self._s2_hgb = dict(s2["hgb"])
        self._s2_et = dict(s2["extratrees"])
        self._s2_mlp = dict(s2["mlp"])

        vol = artifact["volatility"]
        self._vol_wr = float(vol["weights"]["ridge"])
        self._vol_wh = float(vol["weights"]["hgb"])
        self._vol_center = float(vol["center"])
        self._vol_cmin = float(vol["clip_min"])
        self._vol_cmax = float(vol["clip_max"])
        self._vol_med = np.asarray(vol["med"], dtype=float)
        self._vol_mean = np.asarray(vol["mean"], dtype=float)
        self._vol_sd = np.where(
            np.asarray(vol["sd"], dtype=float) < 1e-9, 1.0, np.asarray(vol["sd"], dtype=float)
        )
        self._vol_rcoef = np.asarray(vol["ridge_coef"], dtype=float)
        self._vol_rinter = float(vol["ridge_intercept"])
        self._vol_hgb = dict(vol["hgb"])

        self._tracker_k_slow = float(artifact.get("tracker_k_slow", 400.0))
        self._tracker_k_fast = float(artifact.get("tracker_k_fast", 150.0))
        self._tracker_w_slow = float(artifact.get("tracker_w_slow", 0.70))
        self._scale = float(artifact["scale"])
        self._free_scale = float(artifact.get("free_scale", self._scale))
        self._df = float(artifact.get("student_t_df", 18.0))

        stats_root = extractor_kwargs.get("stats_root")
        self._core = NCAABTotalModelV7(
            version=self.version,
            early_prior_anchor=bool(artifact.get("early_prior_anchor", True)),
            **extractor_kwargs,
        )
        fallback = NCAABTotalModelV6.from_artifact(load_verified_artifact(V6_TOTAL_ARTIFACT_PATH))
        if stats_root is not None:
            fallback._stats = NCAABScoreboardStats(stats_root)
        self._core._fallback = fallback
        self._core._team_confs_fallback = fallback.team_conferences
        self.team_conferences = fallback.team_conferences

    @classmethod
    def from_artifact(cls, artifact: Mapping[str, Any], **extractor_kwargs: Any) -> NCAABTotalModelV12:
        return cls(artifact, **extractor_kwargs)

    @property
    def feeds(self) -> Any:
        return self._core._feeds

    def compute_dynamic_units(self, edge: float, min_edge: float | None = None) -> float:
        return self._core.compute_dynamic_units(edge, min_edge=min_edge)

    def extract_features(
        self,
        history: Sequence[GameRecord],
        upcoming: Sequence[UpcomingGame],
    ) -> dict[str, tuple[float, np.ndarray, float, float, float]]:
        return self._core.extract_features(history, upcoming)

    def raw_total_components(
        self, pack: tuple[float, np.ndarray, float, float, float]
    ) -> tuple[float, float, np.ndarray, np.ndarray]:
        """Return ``(raw_no_tracker, s1_r_minus_x, x_eng, x_s1)``."""
        anchor, x_raw, _early_w, _par3, n_min = pack
        x_arr = np.asarray(x_raw, dtype=float)
        x_eng = total_domain_features(x_arr)
        x_s1 = np.concatenate([x_arr, x_eng])

        z1 = _apply_std(x_s1, self._s1_med, self._s1_mean, self._s1_sd)
        r_pred = self._s1_rintercept + float(np.dot(self._s1_rcoef, z1))
        x1_in = np.concatenate([x_s1, [float(anchor), max(float(n_min), 0.0)]])
        x_pred = eval_gbdt_row(self._s1_xgb, x1_in)
        h_pred = eval_gbdt_row(self._s1_hgb, z1)
        m_pred = eval_mlp_row_unscaled(self._s1_mlp, z1)
        raw_nt = float(anchor) + (
            self._s1_wr * r_pred + self._s1_wx * x_pred + self._s1_wh * h_pred + self._s1_wm * m_pred
        )
        return raw_nt, r_pred - x_pred, x_eng, x_s1

    def raw_total_without_tracker(self, pack: tuple[float, np.ndarray, float, float, float]) -> float:
        raw_nt, _, _, _ = self.raw_total_components(pack)
        return raw_nt

    def predict_from_pack(
        self,
        pack: tuple[float, np.ndarray, float, float, float],
        line: float | None,
        level_slow: float = 0.0,
        level_fast: float = 0.0,
        *,
        neutral: bool = False,
    ) -> tuple[float, float, float]:
        """Return ``(stage2_mean, raw_model_mean, vol_multiplier)``."""
        anchor, x_raw, _early_w, _par3, n_min = pack
        x_arr = np.asarray(x_raw, dtype=float)
        raw_nt, s1_dis, x_eng, x_s1 = self.raw_total_components(pack)
        level = self._tracker_w_slow * float(level_slow) + (1.0 - self._tracker_w_slow) * float(level_fast)
        raw = raw_nt + level
        if line is None:
            return raw, raw, 1.0

        lt = float(line)
        n_clamped = max(float(n_min), 0.0)
        neut_f = 1.0 if neutral else 0.0
        ew = math.exp(-n_clamped / 8.0)
        gap = raw - lt

        x2 = np.concatenate(
            [
                [
                    lt,
                    math.log(max(lt, 80.0)),
                    gap,
                    float(anchor) - lt,
                    _tnz(x_arr, "v2_h8_total") - lt,
                    _tnz(x_arr, "v4_k6_total") - lt,
                    _tnz(x_arr, "v9_total") - lt,
                    math.tanh(gap / 15.0),
                    abs(gap),
                    s1_dis,
                    float(level_fast) - float(level_slow),
                    n_clamped,
                    ew,
                    neut_f,
                ],
                x_s1,
            ]
        )
        z2 = _apply_std(x2, self._s2_med, self._s2_mean, self._s2_sd)
        delta = (
            self._s2_wr * (self._s2_rintercept + float(np.dot(self._s2_rcoef, z2)))
            + self._s2_wx * eval_gbdt_row(self._s2_xgb, x2)
            + self._s2_wxh * eval_gbdt_row(self._s2_xh, x2)
            + self._s2_wh * eval_gbdt_row(self._s2_hgb, z2)
            + self._s2_wet * eval_gbdt_row(self._s2_et, z2)
            + self._s2_wm * eval_mlp_row_unscaled(self._s2_mlp, z2)
        )

        x_vol = np.array(
            [
                lt,
                abs(gap),
                math.log1p(n_clamped),
                neut_f,
                float(x_eng[0]),
                float(x_eng[4]),
                _tnz(x_arr, "n9_margin_sd_sum"),
                _tnz(x_arr, "close_game_p"),
                _tnz(x_arr, "n5_slow_share"),
                _tnz(x_arr, "n5_tempo_absdiff"),
            ],
            dtype=float,
        )
        zv = _apply_std(x_vol, self._vol_med, self._vol_mean, self._vol_sd)
        log_v = (
            self._vol_wr * (self._vol_rinter + float(np.dot(self._vol_rcoef, zv)))
            + self._vol_wh * eval_gbdt_row(self._vol_hgb, zv)
            - self._vol_center
        )
        vol_mult = math.exp(min(max(log_v, self._vol_cmin), self._vol_cmax))
        return lt + delta, raw, vol_mult

    def season_levels(
        self, history: Sequence[GameRecord], upcoming: Sequence[UpcomingGame]
    ) -> dict[str, tuple[float, float]]:
        """Causal same-season slow/fast league-level residuals from strictly prior ET days."""
        if not upcoming:
            return {}
        seen = {g.event_id for g in self._core._archive.games}
        completed = [*self._core._archive.games, *(g for g in history if g.event_id not in seen)]
        by_season: dict[int, list[GameRecord]] = defaultdict(list)
        for game in completed:
            if game.away_score is not None and game.home_score is not None:
                by_season[ncaab_season_year(game.start)].append(game)

        target_by_season: dict[int, list[UpcomingGame]] = defaultdict(list)
        for game in upcoming:
            target_by_season[ncaab_season_year(parse_utc(game.event_start_utc))].append(game)

        levels: dict[str, tuple[float, float]] = {}
        for season, targets in target_by_season.items():
            target_days = [_et_day_str(parse_utc(u.event_start_utc)) for u in targets]
            last_target_day = max(target_days)
            prior_games = [g for g in by_season.get(season, ()) if _et_day_str(g.start) < last_target_day]
            pseudo = [
                UpcomingGame(
                    event_id=str(g.event_id),
                    event_start_utc=g.event_start_utc,
                    away_team=g.away_team,
                    home_team=g.home_team,
                    league="NCAAB",
                )
                for g in prior_games
            ]
            packs = self.extract_features(history, pseudo)
            days: list[str] = []
            resids: list[float] = []
            for g in prior_games:
                pack = packs.get(str(g.event_id))
                if pack is None:
                    continue
                actual = float(g.home_score + g.away_score)  # type: ignore[operator]
                days.append(_et_day_str(g.start))
                resids.append(actual - self.raw_total_without_tracker(pack))
            for u, day in zip(targets, target_days, strict=True):
                levels[str(u.event_id)] = (
                    league_level(day, days, resids, self._tracker_k_slow),
                    league_level(day, days, resids, self._tracker_k_fast),
                )
        return levels

    def predict_totals(
        self, history: Sequence[GameRecord], upcoming: Sequence[UpcomingGame]
    ) -> list[GamePrediction]:
        if not upcoming:
            return []
        packs = self.extract_features(history, upcoming)
        missing = [g for g in upcoming if str(g.event_id) not in packs]
        fallback = self._core._get_fallback().predict_totals(history, missing) if missing else []
        fallback_by_id = {p.event_id: p for p in fallback}
        levels = self.season_levels(history, [g for g in upcoming if str(g.event_id) in packs])

        out: list[GamePrediction] = []
        free_eff_sd = self._free_scale * math.sqrt(self._df / (self._df - 2.0))
        for game in upcoming:
            eid = str(game.event_id)
            pack = packs.get(eid)
            if pack is None:
                fb = fallback_by_id.get(game.event_id)
                if fb is not None:
                    out.append(fb)
                continue
            anchor, _x_raw, _early_w, par3_sum, n_min = pack
            lv_slow, lv_fast = levels.get(eid, (0.0, 0.0))
            level = self._tracker_w_slow * lv_slow + (1.0 - self._tracker_w_slow) * lv_fast
            line = None if game.total_line is None else float(game.total_line)
            mean, raw_mean, vol_mult = self.predict_from_pack(
                pack, line, lv_slow, lv_fast, neutral=bool(game.neutral_site)
            )
            scale = self._free_scale if line is None else max(self._scale * vol_mult, 6.0)
            eff_sd = free_eff_sd if line is None else scale * math.sqrt(self._df / (self._df - 2.0))
            over, under, push = (
                (0.5, 0.5, 0.0) if line is None else over_under_probs(mean, scale, line, self._df)
            )
            sample = max(0, round(n_min))

            base: GamePredictionBase = {
                "event_id": game.event_id,
                "event_start_utc": game.event_start_utc,
                "league": self.league,
                "away_team": game.away_team,
                "home_team": game.home_team,
                "uncertainty": round(max(0.03, min(0.20, 0.20 - 0.025 * sample)), 4),
                "model_version": self.version,
                "feature_basis": {
                    "anchor_total": round(float(anchor), 3),
                    "league_level_tracker": round(level, 3),
                    "raw_model_total": round(raw_mean, 3),
                    "expected_total": round(mean, 3),
                    "par3_sum": round(float(par3_sum), 3),
                    "vol_multiplier": round(vol_mult, 4),
                    "effective_total_sd": round(eff_sd, 3),
                    "total_scale": round(scale, 4),
                    "student_t_df": self._df,
                    "current_season_sample": sample,
                    "history_games": len(history),
                    "total_engine": "v12",
                },
            }
            inputs: dict[str, object] = {
                "mean": round(mean, 3),
                "raw_model_mean": round(raw_mean, 3),
                "sd": round(eff_sd, 3),
                "scale": round(scale, 4),
                "student_t_df": self._df,
                "line": line,
            }
            out.append(
                GamePrediction(
                    market_type="total",
                    line=game.total_line,
                    inference_inputs=inputs,
                    probabilities={
                        "over": round(over, 6),
                        "under": round(under, 6),
                        "push": round(push, 6),
                    },
                    rationale=f"v12 direct total {mean:.1f} (raw {raw_mean:.1f}, tracker {level:+.2f}), scale {scale:.2f}.",
                    **base,
                )
            )
        return out

    predict_games = predict_totals


def ncaab_total_v12_model(
    artifact_path: Path | str = V12_TOTAL_ARTIFACT_PATH, **extractor_kwargs: Any
) -> NCAABTotalModelV12:
    """Load the hash-verified ``ncaab-total-v12`` model."""
    return NCAABTotalModelV12(load_verified_artifact(Path(artifact_path)), **extractor_kwargs)
