"""NCAAB total v10 (research/challenger): search_v10 greedy-10 ensemble + causal tracker + OOF line layer.

Loads ``config/models/research/ncaab-total-v10.json`` (SHA-256 ``artifact_hash`` verified),
extracts the 86 ``ncaab-total-v7`` features (``early_prior_anchor=True``), evaluates the collapsed
ridge/early-interaction weights + pure-JSON ExtraTrees + pure-NumPy MLP(16, 8) + causal strictly
prior-day ``league_level`` tracker, and outputs line-aware total mean + Student-t(18) O/U probs.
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
from .ncaab_spread_v10 import eval_forest_row
from .ncaab_total_v6 import ARTIFACT_PATH as V6_TOTAL_ARTIFACT_PATH
from .ncaab_total_v6 import NCAABTotalModelV6
from .ncaab_total_v7 import V7_TOTAL_FEATURE_NAMES, NCAABTotalModelV7
from .ncaab_total_v9 import league_level, over_under_probs

NCAAB_TOTAL_V10_VERSION = "ncaab-total-v10"
V10_TOTAL_ARTIFACT_PATH = PROJECT_ROOT / "config" / "models" / "research" / "ncaab-total-v10.json"


def eval_mlp_row(
    coefs: Sequence[np.ndarray],
    intercepts: Sequence[np.ndarray],
    z: np.ndarray,
) -> float:
    """Evaluate a pure-NumPy ReLU MLPRegressor forward pass scaled by ``10.0``."""
    h = np.asarray(z, dtype=float)
    n_layers = len(coefs)
    for idx, (w, b) in enumerate(zip(coefs, intercepts, strict=True)):
        h = h @ w + b
        if idx < n_layers - 1:
            h = np.maximum(0.0, h)
    return 10.0 * float(h[0])


def _validate_v10_total_artifact(artifact: Mapping[str, Any]) -> None:
    if tuple(artifact.get("feature_names", ())) != V7_TOTAL_FEATURE_NAMES:
        raise ValueError("ncaab-total-v10 artifact feature_names must match V7_TOTAL_FEATURE_NAMES")
    n_feat = len(V7_TOTAL_FEATURE_NAMES)
    for key in ("impute_medians", "early_impute_medians", "linear_coef", "early_coef"):
        if len(artifact.get(key, ())) != n_feat:
            raise ValueError(f"ncaab-total-v10 artifact '{key}' must have length {n_feat}")
    for key in ("extratrees", "mlp"):
        block = artifact.get(key)
        if not isinstance(block, Mapping):
            raise TypeError(f"ncaab-total-v10 artifact missing '{key}' block")
        if len(block.get("med", ())) != n_feat:
            raise ValueError(f"ncaab-total-v10 '{key}.med' must have length {n_feat}")
        if len(block.get("mean", ())) != n_feat + 2 or len(block.get("sd", ())) != n_feat + 2:
            raise ValueError(f"ncaab-total-v10 '{key}' standardization vectors must have length {n_feat + 2}")
    if not artifact["extratrees"].get("trees"):
        raise ValueError("ncaab-total-v10 'extratrees.trees' cannot be empty")
    if not artifact["mlp"].get("coefs") or len(artifact["mlp"]["coefs"]) != len(
        artifact["mlp"].get("intercepts", ())
    ):
        raise ValueError("ncaab-total-v10 'mlp' weights/intercepts are invalid")


class NCAABTotalModelV10:
    """NCAAB v10 total ensemble paired with causal league tracker and line-aware Student-t(18) pricing."""

    def __init__(self, artifact: Mapping[str, Any], **extractor_kwargs: Any) -> None:
        _validate_v10_total_artifact(artifact)
        self._artifact = dict(artifact)
        self.version = str(artifact.get("model_version") or NCAAB_TOTAL_V10_VERSION)
        self.league = "NCAAB"
        self.sport = "ncaab"
        self.model_artifact_hash = artifact.get("artifact_hash")

        self._impute_medians = np.asarray(artifact["impute_medians"], dtype=float)
        self._early_impute_medians = np.asarray(artifact["early_impute_medians"], dtype=float)
        self._base_weight = float(artifact["base_weight"])
        self._intercept = float(artifact["intercept"])
        self._linear_coef = np.asarray(artifact["linear_coef"], dtype=float)
        self._early_coef = np.asarray(artifact["early_coef"], dtype=float)

        et = artifact["extratrees"]
        self._et_weight = float(et["weight"])
        self._et_med = np.asarray(et["med"], dtype=float)
        self._et_mean = np.asarray(et["mean"], dtype=float)
        self._et_sd = np.where(
            np.asarray(et["sd"], dtype=float) < 1e-9, 1.0, np.asarray(et["sd"], dtype=float)
        )
        self._et_trees: list[dict[str, Any]] = list(et["trees"])

        mlp = artifact["mlp"]
        self._mlp_weight = float(mlp["weight"])
        self._mlp_med = np.asarray(mlp["med"], dtype=float)
        self._mlp_mean = np.asarray(mlp["mean"], dtype=float)
        self._mlp_sd = np.where(
            np.asarray(mlp["sd"], dtype=float) < 1e-9, 1.0, np.asarray(mlp["sd"], dtype=float)
        )
        self._mlp_coefs = [np.asarray(mat, dtype=float) for mat in mlp["coefs"]]
        self._mlp_intercepts = [np.asarray(vec, dtype=float) for vec in mlp["intercepts"]]

        self._tracker_k = float(artifact.get("tracker_k", 400.0))
        self._line_w = float(artifact["line_params"]["w"])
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
    def from_artifact(cls, artifact: Mapping[str, Any], **extractor_kwargs: Any) -> NCAABTotalModelV10:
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
        """Predict raw game total before causal league-level residual adjustment."""
        anchor, x_raw, early_w, _par3, n_min = pack
        x_arr = np.asarray(x_raw, dtype=float)
        x_imp = np.where(np.isnan(x_arr), self._impute_medians, x_arr)
        early_raw = float(early_w) * x_arr
        early_imp = np.where(np.isnan(early_raw), self._early_impute_medians, early_raw)
        ridge_part = (
            self._base_weight * float(anchor)
            + self._intercept
            + float(np.dot(self._linear_coef, x_imp))
            + float(np.dot(self._early_coef, early_imp))
        )

        extra = np.array([float(anchor), max(float(n_min), 0.0)], dtype=float)
        x_et = np.where(np.isnan(x_arr), self._et_med, x_arr)
        z_et = np.clip((np.concatenate([x_et, extra]) - self._et_mean) / self._et_sd, -8.0, 8.0)
        et_part = self._et_weight * eval_forest_row(self._et_trees, z_et)

        x_mlp = np.where(np.isnan(x_arr), self._mlp_med, x_arr)
        z_mlp = np.clip((np.concatenate([x_mlp, extra]) - self._mlp_mean) / self._mlp_sd, -8.0, 8.0)
        mlp_part = self._mlp_weight * eval_mlp_row(self._mlp_coefs, self._mlp_intercepts, z_mlp)
        return ridge_part + et_part + mlp_part

    def predict_from_pack(
        self,
        pack: tuple[float, np.ndarray, float, float, float],
        line: float | None,
        level: float = 0.0,
    ) -> tuple[float, float]:
        """Return ``(line_aware_mean, raw_model_mean)`` for an extracted feature pack."""
        raw = self.raw_total_without_tracker(pack) + float(level)
        if line is None:
            return raw, raw
        lt = float(line)
        return lt + self._line_w * (raw - lt), raw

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
            mean, raw_mean = self.predict_from_pack(pack, line, level)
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
                    "line_layer_w": round(self._line_w, 6) if line is not None else None,
                    "current_season_sample": sample,
                    "history_games": len(history),
                    "total_engine": "v10",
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
                        f"v10 total {mean:.1f} (raw {raw_mean:.1f}, "
                        f"tracker {level:+.2f}, w={self._line_w:.3f}), scale {scale:.2f}."
                    ),
                    **base,
                )
            )
        return out

    predict_games = predict_totals


def ncaab_total_v10_model(
    artifact_path: Path | str = V10_TOTAL_ARTIFACT_PATH, **extractor_kwargs: Any
) -> NCAABTotalModelV10:
    """Load the hash-verified ``ncaab-total-v10`` research/challenger model."""
    return NCAABTotalModelV10(load_verified_artifact(Path(artifact_path)), **extractor_kwargs)
