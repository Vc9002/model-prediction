"""NCAAB total v11: two-stage Ridge+XGB+HistGBR direct (y-L) + causal league_level tracker.

Loads ``config/models/research/ncaab-total-v11.json`` (SHA-256 ``artifact_hash`` verified),
extracts 86 ``V7_TOTAL_FEATURE_NAMES`` (``early_prior_anchor=True``) via ``NCAABTotalModelV7``,
applies pure-JSON Stage 1 (``0.60 * Ridge + 0.40 * XGB(d3)`` + causal ``league_level`` tracker)
and Stage 2 direct ``L + delta(X, L)`` (``0.45 * Ridge + 0.35 * XGB(d2) + 0.20 * HistGBR(d3)``),
paired with OOF-calibrated Student-t(18) scales and non-D1 ``ncaab-total-v6`` fallback.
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
from .ncaab_total_v6 import ARTIFACT_PATH as V6_TOTAL_ARTIFACT_PATH
from .ncaab_total_v6 import NCAABTotalModelV6
from .ncaab_total_v7 import V7_TOTAL_FEATURE_NAMES, NCAABTotalModelV7
from .ncaab_total_v9 import league_level, over_under_probs

NCAAB_TOTAL_V11_VERSION = "ncaab-total-v11"
V11_TOTAL_ARTIFACT_PATH = PROJECT_ROOT / "config" / "models" / "research" / "ncaab-total-v11.json"


def _validate_v11_total_artifact(artifact: Mapping[str, Any]) -> None:
    if tuple(artifact.get("feature_names", ())) != V7_TOTAL_FEATURE_NAMES:
        raise ValueError("ncaab-total-v11 feature_names must match V7_TOTAL_FEATURE_NAMES")
    n1 = len(V7_TOTAL_FEATURE_NAMES)
    n2 = n1 + 8
    s1 = artifact.get("stage1")
    s2 = artifact.get("stage2")
    if not isinstance(s1, Mapping) or not isinstance(s2, Mapping):
        raise TypeError("ncaab-total-v11 artifact missing 'stage1' or 'stage2'")
    if len(s1.get("ridge_coef", ())) != n1 or len(s1.get("med", ())) != n1:
        raise ValueError(f"ncaab-total-v11 stage1 vectors must have length {n1}")
    if len(s2.get("ridge_coef", ())) != n2 or len(s2.get("med", ())) != n2:
        raise ValueError(f"ncaab-total-v11 stage2 vectors must have length {n2}")
    if (
        not s1.get("xgb", {}).get("trees")
        or not s2.get("xgb", {}).get("trees")
        or not s2.get("hgb", {}).get("trees")
    ):
        raise ValueError("ncaab-total-v11 serialized tree ensembles cannot be empty")


class NCAABTotalModelV11:
    """NCAAB v11 two-stage total ensemble backed by a hash-verified JSON artifact."""

    def __init__(self, artifact: Mapping[str, Any], **extractor_kwargs: Any) -> None:
        _validate_v11_total_artifact(artifact)
        self._artifact = dict(artifact)
        self.version = str(artifact.get("model_version") or NCAAB_TOTAL_V11_VERSION)
        self.league = "NCAAB"
        self.sport = "ncaab"
        self.model_artifact_hash = artifact.get("artifact_hash")

        s1 = artifact["stage1"]
        self._s1_wr = float(s1["weights"]["ridge"])
        self._s1_wx = float(s1["weights"]["xgb"])
        self._s1_med = np.asarray(s1["med"], dtype=float)
        self._s1_mean = np.asarray(s1["mean"], dtype=float)
        self._s1_sd = np.where(
            np.asarray(s1["sd"], dtype=float) < 1e-9, 1.0, np.asarray(s1["sd"], dtype=float)
        )
        self._s1_rcoef = np.asarray(s1["ridge_coef"], dtype=float)
        self._s1_rintercept = float(s1["ridge_intercept"])
        self._s1_xgb = dict(s1["xgb"])

        s2 = artifact["stage2"]
        self._s2_wr = float(s2["weights"]["ridge"])
        self._s2_wx = float(s2["weights"]["xgb"])
        self._s2_wh = float(s2["weights"]["hgb"])
        self._s2_med = np.asarray(s2["med"], dtype=float)
        self._s2_mean = np.asarray(s2["mean"], dtype=float)
        self._s2_sd = np.where(
            np.asarray(s2["sd"], dtype=float) < 1e-9, 1.0, np.asarray(s2["sd"], dtype=float)
        )
        self._s2_rcoef = np.asarray(s2["ridge_coef"], dtype=float)
        self._s2_rintercept = float(s2["ridge_intercept"])
        self._s2_xgb = dict(s2["xgb"])
        self._s2_hgb = dict(s2["hgb"])

        self._tracker_k = float(artifact.get("tracker_k", 400.0))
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
    def from_artifact(cls, artifact: Mapping[str, Any], **extractor_kwargs: Any) -> NCAABTotalModelV11:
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

    def raw_total_without_tracker(self, pack: tuple[float, np.ndarray, float, float, float]) -> float:
        """Stage 1 market-free total before causal league-level residual adjustment."""
        anchor, x_raw, _early_w, _par3, n_min = pack
        x_arr = np.asarray(x_raw, dtype=float)
        z1 = _apply_std(x_arr, self._s1_med, self._s1_mean, self._s1_sd)
        r_pred = self._s1_rintercept + float(np.dot(self._s1_rcoef, z1))
        x1_in = np.concatenate([x_arr, [float(anchor), max(float(n_min), 0.0)]])
        x_pred = eval_gbdt_row(self._s1_xgb, x1_in)
        return float(anchor) + self._s1_wr * r_pred + self._s1_wx * x_pred

    def predict_from_pack(
        self,
        pack: tuple[float, np.ndarray, float, float, float],
        line: float | None,
        level: float = 0.0,
        *,
        neutral: bool = False,
    ) -> tuple[float, float]:
        """Return ``(stage2_mean, raw_model_mean)`` for an extracted feature pack."""
        anchor, x_raw, _early_w, _par3, n_min = pack
        raw = self.raw_total_without_tracker(pack) + float(level)
        if line is None:
            return raw, raw

        lt = float(line)
        x_arr = np.asarray(x_raw, dtype=float)
        neut_f = 1.0 if neutral else 0.0
        x2 = np.concatenate(
            [
                [
                    lt,
                    abs(lt),
                    raw - lt,
                    float(anchor) - lt,
                    abs(raw - lt),
                    max(float(n_min), 0.0),
                    neut_f,
                    0.0,
                ],
                x_arr,
            ]
        )
        z2 = _apply_std(x2, self._s2_med, self._s2_mean, self._s2_sd)
        r_delta = self._s2_rintercept + float(np.dot(self._s2_rcoef, z2))
        x_delta = eval_gbdt_row(self._s2_xgb, x2)
        h_delta = eval_gbdt_row(self._s2_hgb, z2)
        delta = self._s2_wr * r_delta + self._s2_wx * x_delta + self._s2_wh * h_delta
        return lt + delta, raw

    def season_levels(
        self, history: Sequence[GameRecord], upcoming: Sequence[UpcomingGame]
    ) -> dict[str, float]:
        """Causal same-season league-level tracker residual from strictly prior ET days."""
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

        levels: dict[str, float] = {}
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
                levels[str(u.event_id)] = league_level(day, days, resids, self._tracker_k)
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
        line_eff_sd = self._scale * math.sqrt(self._df / (self._df - 2.0))
        for game in upcoming:
            eid = str(game.event_id)
            pack = packs.get(eid)
            if pack is None:
                fb = fallback_by_id.get(game.event_id)
                if fb is not None:
                    out.append(fb)
                continue
            anchor, _x_raw, _early_w, par3_sum, n_min = pack
            level = float(levels.get(eid, 0.0))
            line = None if game.total_line is None else float(game.total_line)
            mean, raw_mean = self.predict_from_pack(pack, line, level, neutral=bool(game.neutral_site))
            scale = self._free_scale if line is None else self._scale
            eff_sd = free_eff_sd if line is None else line_eff_sd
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
                    "effective_total_sd": round(eff_sd, 3),
                    "total_scale": round(scale, 4),
                    "student_t_df": self._df,
                    "current_season_sample": sample,
                    "history_games": len(history),
                    "total_engine": "v11",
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
                    rationale=(
                        f"v11 direct total {mean:.1f} (raw {raw_mean:.1f}, "
                        f"tracker {level:+.2f}), scale {scale:.2f}."
                    ),
                    **base,
                )
            )
        return out

    predict_games = predict_totals


def ncaab_total_v11_model(
    artifact_path: Path | str = V11_TOTAL_ARTIFACT_PATH, **extractor_kwargs: Any
) -> NCAABTotalModelV11:
    """Load the hash-verified ``ncaab-total-v11`` model."""
    return NCAABTotalModelV11(load_verified_artifact(Path(artifact_path)), **extractor_kwargs)
