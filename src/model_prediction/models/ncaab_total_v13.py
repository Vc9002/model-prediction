"""NCAAB total v13: V12 domain interactions + era-invariant V13 OT/clash/volatility + 6-family ensemble.

Loads ``config/models/research/ncaab-total-v13.json`` (SHA-256 ``artifact_hash`` verified),
extracts 86 ``V7_TOTAL_FEATURE_NAMES`` + ``V13_TOTAL_TOP_NAMES`` (17 era-invariant OT, 2P%,
fast recency, matchup clash, and scoring/pace SD signals) + ``V12``'s 7 domain interactions +
heteroscedastic Student-t scale.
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
from ..features.ncaab_v13_features import (
    V13_TOTAL_EXTRA_NAMES,
    V13_TOTAL_TOP_NAMES,
    V13_VOL_EXTRA_NAMES,
    extract_v13_total_addon,
)
from .basketball import GamePrediction, UpcomingGame
from .ncaab_spread_v6 import load_verified_artifact
from .ncaab_spread_v8 import _et_day_str
from .ncaab_spread_v11 import _apply_std, eval_gbdt_row
from .ncaab_spread_v12 import eval_mlp_row_unscaled
from .ncaab_total_v6 import ARTIFACT_PATH as V6_TOTAL_ARTIFACT_PATH
from .ncaab_total_v6 import NCAABTotalModelV6
from .ncaab_total_v7 import V7_TOTAL_FEATURE_NAMES, NCAABTotalModelV7
from .ncaab_total_v9 import league_level, over_under_probs
from .ncaab_total_v12 import total_domain_features

NCAAB_TOTAL_V13_VERSION = "ncaab-total-v13"
V13_TOTAL_ARTIFACT_PATH = PROJECT_ROOT / "config" / "models" / "research" / "ncaab-total-v13.json"

_TIDX = {name: i for i, name in enumerate(V7_TOTAL_FEATURE_NAMES)}
_TOP_TOT_IDX = [V13_TOTAL_EXTRA_NAMES.index(nm) for nm in V13_TOTAL_TOP_NAMES]


def _tnz(arr: np.ndarray, name: str) -> float:
    val = float(arr[_TIDX[name]])
    return 0.0 if math.isnan(val) else val


def _validate_v13_total_artifact(artifact: Mapping[str, Any]) -> None:
    if tuple(artifact.get("feature_names", ())) != V7_TOTAL_FEATURE_NAMES:
        raise ValueError("ncaab-total-v13 feature_names mismatch")
    if tuple(artifact.get("v13_top_names", ())) != V13_TOTAL_TOP_NAMES:
        raise ValueError("ncaab-total-v13 v13_top_names mismatch")
    if tuple(artifact.get("v13_vol_names", ())) != V13_VOL_EXTRA_NAMES:
        raise ValueError("ncaab-total-v13 v13_vol_names mismatch")
    n1 = len(V7_TOTAL_FEATURE_NAMES) + 7 + len(V13_TOTAL_TOP_NAMES)
    n2 = 14 + n1
    nv = 4 + len(V13_VOL_EXTRA_NAMES)
    if len(artifact["stage1"]["ridge_coef"]) != n1:
        raise ValueError(f"ncaab-total-v13 stage1 width must be {n1}")
    if len(artifact["stage2"]["ridge_coef"]) != n2 or len(artifact["stage2"]["elastic_coef"]) != n2:
        raise ValueError(f"ncaab-total-v13 stage2 width must be {n2}")
    if len(artifact["volatility"]["ridge_coef"]) != nv:
        raise ValueError(f"ncaab-total-v13 volatility width must be {nv}")


class NCAABTotalModelV13:
    """NCAAB v13 two-stage total ensemble with era-invariant V13 features & heteroscedastic uncertainty."""

    def __init__(self, artifact: Mapping[str, Any], **extractor_kwargs: Any) -> None:
        _validate_v13_total_artifact(artifact)
        self._artifact = dict(artifact)
        self.version = str(artifact.get("model_version") or NCAAB_TOTAL_V13_VERSION)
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
        self._s1_rinter = float(s1["ridge_intercept"])
        self._s1_xgb = dict(s1["xgb"])
        self._s1_hgb = dict(s1["hgb"])
        self._s1_mlp = dict(s1["mlp"])

        s2 = artifact["stage2"]
        self._s2_wet = float(s2["weights"]["extratrees"])
        self._s2_wx = float(s2["weights"]["xgb"])
        self._s2_wr = float(s2["weights"]["ridge"])
        self._s2_wel = float(s2["weights"]["elastic"])
        self._s2_med = np.asarray(s2["med"], dtype=float)
        self._s2_mean = np.asarray(s2["mean"], dtype=float)
        self._s2_sd = np.where(
            np.asarray(s2["sd"], dtype=float) < 1e-9, 1.0, np.asarray(s2["sd"], dtype=float)
        )
        self._s2_rcoef = np.asarray(s2["ridge_coef"], dtype=float)
        self._s2_rinter = float(s2["ridge_intercept"])
        self._s2_elcoef = np.asarray(s2["elastic_coef"], dtype=float)
        self._s2_elinter = float(s2["elastic_intercept"])
        self._s2_xgb = dict(s2["xgb"])
        self._s2_et = dict(s2["extratrees"])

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
    def from_artifact(cls, artifact: Mapping[str, Any], **extractor_kwargs: Any) -> NCAABTotalModelV13:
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
    ) -> dict[str, tuple[tuple[float, np.ndarray, float, float, float], np.ndarray, np.ndarray]]:
        return extract_v13_total_addon(self._core, history, upcoming)

    def raw_total_components(
        self,
        pack: tuple[float, np.ndarray, float, float, float],
        x_v13: np.ndarray,
    ) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
        anchor, x_raw, _early_w, _par3, n_min = pack
        x_arr = np.asarray(x_raw, dtype=float)
        x_eng = total_domain_features(x_arr)
        x_top = np.asarray(x_v13, dtype=float)[_TOP_TOT_IDX]
        x_s1 = np.concatenate([x_arr, x_eng, x_top])
        z1 = _apply_std(x_s1, self._s1_med, self._s1_mean, self._s1_sd)
        r_pred = self._s1_rinter + float(np.dot(self._s1_rcoef, z1))
        x1_in = np.concatenate([x_s1, [float(anchor), max(float(n_min), 0.0)]])
        x_pred = eval_gbdt_row(self._s1_xgb, x1_in)
        h_pred = eval_gbdt_row(self._s1_hgb, z1)
        m_pred = eval_mlp_row_unscaled(self._s1_mlp, z1)
        raw_nt = float(anchor) + (
            self._s1_wr * r_pred + self._s1_wx * x_pred + self._s1_wh * h_pred + self._s1_wm * m_pred
        )
        return raw_nt, r_pred - x_pred, x_arr, x_eng, x_top

    def predict_from_pack(
        self,
        pack: tuple[float, np.ndarray, float, float, float],
        x_v13: np.ndarray,
        x_vol_ext: np.ndarray,
        line: float | None,
        level_slow: float = 0.0,
        level_fast: float = 0.0,
        *,
        neutral: bool = False,
    ) -> tuple[float, float, float]:
        anchor, _, _ew, _p3, n_min = pack
        raw_nt, s1_dis, x_arr, x_eng, x_top = self.raw_total_components(pack, x_v13)
        level = self._tracker_w_slow * float(level_slow) + (1.0 - self._tracker_w_slow) * float(level_fast)
        raw = raw_nt + level
        if line is None:
            return raw, raw, 1.0

        lt = float(line)
        n_clamped = max(float(n_min), 0.0)
        neut_f = 1.0 if neutral else 0.0
        ew = math.exp(-n_clamped / 8.0)
        gap = raw - lt
        x_b0 = np.where(np.isnan(x_arr), 0.0, x_arr)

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
                x_b0,
                x_eng,
                x_top,
            ]
        )
        z2 = _apply_std(x2, self._s2_med, self._s2_mean, self._s2_sd)
        et_delta = eval_gbdt_row(self._s2_et, z2)
        x_delta = eval_gbdt_row(self._s2_xgb, x2)
        r_delta = self._s2_rinter + float(np.dot(self._s2_rcoef, z2))
        el_delta = self._s2_elinter + float(np.dot(self._s2_elcoef, z2))
        delta = (
            self._s2_wet * et_delta + self._s2_wx * x_delta + self._s2_wr * r_delta + self._s2_wel * el_delta
        )

        xv = np.concatenate(
            [[lt, abs(gap), math.log1p(n_clamped), neut_f], np.asarray(x_vol_ext, dtype=float)]
        )
        zv = _apply_std(xv, self._vol_med, self._vol_mean, self._vol_sd)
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
            season_games = by_season.get(season, [])
            target_days = [_et_day_str(parse_utc(u.event_start_utc)) for u in targets]
            last_target_day = max(target_days)
            prior = [
                g
                for g in season_games
                if _et_day_str(g.start) < last_target_day
                and g.home_team in self.team_conferences
                and g.away_team in self.team_conferences
            ]
            if not prior:
                for u in targets:
                    levels[str(u.event_id)] = (0.0, 0.0)
                continue
            as_up = [
                UpcomingGame(
                    event_id=str(g.event_id),
                    event_start_utc=g.event_start_utc,
                    away_team=g.away_team,
                    home_team=g.home_team,
                    league="NCAAB",
                )
                for g in prior
            ]
            packs = self.extract_features(history, as_up)
            days: list[str] = []
            resids: list[float] = []
            for g in prior:
                tup = packs.get(str(g.event_id))
                if tup is None:
                    continue
                pack, x_v13, _ = tup
                raw_nt, _, _, _, _ = self.raw_total_components(pack, x_v13)
                actual = float(g.home_score) + float(g.away_score)
                days.append(_et_day_str(g.start))
                resids.append(actual - raw_nt)
            for u, day in zip(targets, target_days, strict=True):
                levels[str(u.event_id)] = (
                    league_level(day, days, resids, self._tracker_k_slow),
                    league_level(day, days, resids, self._tracker_k_fast),
                )
        return levels

    def predict_games(
        self, history: Sequence[GameRecord], upcoming: Sequence[UpcomingGame]
    ) -> list[GamePrediction]:
        if not upcoming:
            return []
        packs = self.extract_features(history, upcoming)
        missing = [g for g in upcoming if str(g.event_id) not in packs]
        fallback = self._core._get_fallback().predict_games(history, missing) if missing else []
        fb_by_id = {p.event_id: p for p in fallback}

        levels = self.season_levels(history, [g for g in upcoming if str(g.event_id) in packs])
        out: list[GamePrediction] = []
        for game in upcoming:
            eid = str(game.event_id)
            tup = packs.get(eid)
            if tup is None:
                fb = fb_by_id.get(game.event_id)
                if fb is not None:
                    out.append(fb)
                continue

            pack, x_v13, x_vol_ext = tup
            line = getattr(game, "total_line", None)
            line_f = None if line is None else float(line)
            l_slow, l_fast = levels.get(eid, (0.0, 0.0))
            mean, raw_mean, vol_mult = self.predict_from_pack(
                pack,
                x_v13,
                x_vol_ext,
                line_f,
                l_slow,
                l_fast,
                neutral=bool(getattr(game, "neutral_site", False)),
            )
            base_scale = self._scale if line_f is not None else self._free_scale
            scale = max(base_scale * vol_mult, 6.0)
            eff_sd = scale * math.sqrt(self._df / (self._df - 2.0))
            anchor, _, _, _, n_min = pack
            n_min_i = round(float(n_min))
            uncertainty = round(max(0.03, min(0.20, 0.20 - 0.025 * min(n_min_i, 6))), 4)

            if line_f is not None:
                over, under, push = over_under_probs(mean, scale, line_f, df=self._df)
                probs = {
                    "over": round(over, 6),
                    "under": round(under, 6),
                    "over_cover": round(over, 6),
                    "under_cover": round(under, 6),
                    "push": round(push, 6),
                }
            else:
                probs = {"over": 0.5, "under": 0.5, "over_cover": 0.5, "under_cover": 0.5, "push": 0.0}

            out.append(
                GamePrediction(
                    event_id=game.event_id,
                    event_start_utc=game.event_start_utc,
                    league=self.league,
                    away_team=game.away_team,
                    home_team=game.home_team,
                    uncertainty=uncertainty,
                    model_version=self.version,
                    market_type="total",
                    line=line,
                    feature_basis={
                        "anchor_total": round(float(anchor), 3),
                        "raw_model_total": round(raw_mean, 3),
                        "tracker_slow": round(l_slow, 3),
                        "tracker_fast": round(l_fast, 3),
                        "expected_total": round(mean, 3),
                        "vol_multiplier": round(vol_mult, 4),
                        "effective_total_sd": round(eff_sd, 3),
                        "total_scale": round(scale, 4),
                        "student_t_df": self._df,
                        "current_season_sample": n_min_i,
                        "history_games": len(history),
                        "total_engine": "v13",
                    },
                    inference_inputs={
                        "mean": round(mean, 3),
                        "raw_model_mean": round(raw_mean, 3),
                        "sd": round(eff_sd, 3),
                        "scale": round(scale, 4),
                        "vol_multiplier": round(vol_mult, 4),
                        "student_t_df": self._df,
                        "line": line_f,
                    },
                    probabilities=probs,
                    rationale=f"v13 total {mean:.2f} (raw {raw_mean:.2f}, vol {vol_mult:.3f}), scale {scale:.2f}",
                )
            )
        return out

    predict_totals = predict_games


def ncaab_total_v13_model(
    artifact_path: Path | str = V13_TOTAL_ARTIFACT_PATH, **extractor_kwargs: Any
) -> NCAABTotalModelV13:
    """Load the hash-verified ``ncaab-total-v13`` model."""
    return NCAABTotalModelV13(load_verified_artifact(Path(artifact_path)), **extractor_kwargs)
