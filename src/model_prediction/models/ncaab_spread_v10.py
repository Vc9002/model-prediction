"""NCAAB spread v10 (research/challenger): search_v10 greedy-10 ensemble + antisymmetric RF + OOF line layer.

Loads ``config/models/research/ncaab-spread-v10.json`` (SHA-256 ``artifact_hash`` verified),
extracts the canonical 63 ``ncaab-spread-v8`` features and exact ``n_min`` game counts via
``NCAABSpreadModelV8``, evaluates the collapsed ridge/late weights + antisymmetrized ElasticNet
and pure-JSON RandomForest leaves, and outputs:
- ``moneyline``: market-free Student-t(18) tie-free win probabilities (never depends on spread line)
- ``spread``: OOF-calibrated line-aware spread mean (``L + w * (raw - L)``) and Student-t(18) scale
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..config import PROJECT_ROOT
from ..features.base import GameRecord
from ..features.ncaab_scoreboard_stats import NCAABScoreboardStats
from .basketball import GamePrediction, GamePredictionBase, UpcomingGame
from .ncaab_spread_v6 import (
    ARTIFACT_PATH as V6_ARTIFACT_PATH,
)
from .ncaab_spread_v6 import (
    NCAABSpreadModelV6,
    load_verified_artifact,
)
from .ncaab_spread_v8 import V8_FEATURE_NAMES, NCAABSpreadModelV8
from .ncaab_spread_v9 import cover_probabilities, home_win_probability
from .ncaab_v7_serving import V7Margin

NCAAB_SPREAD_V10_VERSION = "ncaab-spread-v10"
V10_SPREAD_ARTIFACT_PATH = PROJECT_ROOT / "config" / "models" / "research" / "ncaab-spread-v10.json"


def eval_forest_row(trees: Sequence[Mapping[str, Any]], z: np.ndarray) -> float:
    """Evaluate a pure-JSON tree ensemble on a single 1D standardized feature vector."""
    if not trees:
        return 0.0
    total = 0.0
    for tr in trees:
        feat = tr["feature"]
        thr = tr["threshold"]
        left = tr["children_left"]
        right = tr["children_right"]
        val = tr["value"]
        node = 0
        while left[node] != -1:
            node = left[node] if float(z[feat[node]]) <= float(thr[node]) else right[node]
        total += float(val[node])
    return total / float(len(trees))


def _validate_v10_spread_artifact(artifact: Mapping[str, Any]) -> None:
    if tuple(artifact.get("feature_names", ())) != V8_FEATURE_NAMES:
        raise ValueError("ncaab-spread-v10 artifact feature_names must match V8_FEATURE_NAMES")
    n_feat = len(V8_FEATURE_NAMES)
    if len(artifact.get("linear_coef", ())) != n_feat or len(artifact.get("late_coef", ())) != n_feat:
        raise ValueError("ncaab-spread-v10 linear_coef and late_coef lengths must match V8_FEATURE_NAMES")
    for key in ("enet", "forest"):
        block = artifact.get(key)
        if not isinstance(block, Mapping):
            raise TypeError(f"ncaab-spread-v10 artifact missing '{key}' block")
        if len(block.get("med", ())) != n_feat:
            raise ValueError(f"ncaab-spread-v10 '{key}.med' length must equal {n_feat}")
        if len(block.get("mean", ())) != n_feat + 2 or len(block.get("sd", ())) != n_feat + 2:
            raise ValueError(
                f"ncaab-spread-v10 '{key}' standardization vectors must have length {n_feat + 2}"
            )
    if len(artifact["enet"].get("coef", ())) != n_feat + 2:
        raise ValueError("ncaab-spread-v10 'enet.coef' length mismatch")
    if not artifact["forest"].get("trees"):
        raise ValueError("ncaab-spread-v10 'forest.trees' cannot be empty")


class NCAABSpreadModelV10:
    FEATURE_VARIANT = "v8_base"

    """NCAAB v10 spread/moneyline ensemble backed by a hash-verified JSON artifact."""

    def __init__(self, artifact: Mapping[str, Any], **extractor_kwargs: Any) -> None:
        _validate_v10_spread_artifact(artifact)
        self._artifact = dict(artifact)
        self.version = str(artifact.get("model_version") or NCAAB_SPREAD_V10_VERSION)
        self.league = "NCAAB"
        self.sport = "ncaab"
        self.model_artifact_hash = artifact.get("artifact_hash")

        self._linear_coef = np.asarray(artifact["linear_coef"], dtype=float)
        self._late_coef = np.asarray(artifact["late_coef"], dtype=float)

        enet = artifact["enet"]
        self._enet_weight = float(enet["weight"])
        self._enet_med = np.asarray(enet["med"], dtype=float)
        self._enet_mean = np.asarray(enet["mean"], dtype=float)
        self._enet_sd = np.where(
            np.asarray(enet["sd"], dtype=float) < 1e-9, 1.0, np.asarray(enet["sd"], dtype=float)
        )
        self._enet_coef = np.asarray(enet["coef"], dtype=float)

        forest = artifact["forest"]
        self._forest_weight = float(forest["weight"])
        self._forest_med = np.asarray(forest["med"], dtype=float)
        self._forest_mean = np.asarray(forest["mean"], dtype=float)
        self._forest_sd = np.where(
            np.asarray(forest["sd"], dtype=float) < 1e-9, 1.0, np.asarray(forest["sd"], dtype=float)
        )
        self._forest_trees: list[dict[str, Any]] = list(forest["trees"])

        self._df = float(artifact.get("student_t_df", 18.0))
        self._free_scale_mult = float(artifact["scale"]["multipliers"][0])
        self._line_w = float(artifact["line_layer"]["w"][0])
        self._line_scale_mult = float(artifact["line_scale"]["multipliers"][0])

        stats_root = extractor_kwargs.get("stats_root")
        fallback = NCAABSpreadModelV6.from_artifact(
            load_verified_artifact(V6_ARTIFACT_PATH), version=self.version, margin_engine="v6"
        )
        if stats_root is not None:
            fallback._stats = NCAABScoreboardStats(stats_root)
        self._v8 = NCAABSpreadModelV8(version=self.version, fallback_v6=fallback, **extractor_kwargs)
        self.team_priors = self._v8.team_priors

    @property
    def feeds(self) -> Any:
        return self._v8._feeds

    @property
    def v7_serving(self) -> Any:
        return self._v8._v7_serving

    def compute_dynamic_units(self, edge: float, min_edge: float | None = None) -> float:
        return self._v8.compute_dynamic_units(edge, min_edge=min_edge)

    def extract_features(
        self,
        history: Sequence[GameRecord],
        upcoming: Sequence[UpcomingGame],
        *,
        v7_overrides: Mapping[str, V7Margin] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, V7Margin]]:
        return self._v8.extract_features(history, upcoming, v7_overrides=v7_overrides)

    def predict_raw_margin(self, x: np.ndarray, v7: V7Margin, n_min: float) -> float:
        """Predict market-free margin with exact H<->A swap antisymmetry on neutral sites."""
        x_arr = np.asarray(x, dtype=float)
        x_zero = np.nan_to_num(x_arr, nan=0.0)
        n_clamped = max(float(n_min), 0.0)
        late_w = min(n_clamped, 20.0) / 20.0
        v7_mean = float(v7.mean)

        linear_part = float(np.dot(self._linear_coef, x_zero) + late_w * np.dot(self._late_coef, x_zero))

        # Antisymmetrize both ElasticNet and RandomForest so H<->A swaps on neutral courts stay exact.
        x_e_pos = np.where(np.isnan(x_arr), self._enet_med, x_arr)
        x_e_neg = np.where(np.isnan(x_arr), self._enet_med, -x_arr)
        ze_pos = np.clip(
            (np.concatenate([x_e_pos, [v7_mean, n_clamped]]) - self._enet_mean) / self._enet_sd, -8.0, 8.0
        )
        ze_neg = np.clip(
            (np.concatenate([x_e_neg, [-v7_mean, n_clamped]]) - self._enet_mean) / self._enet_sd, -8.0, 8.0
        )
        enet_part = self._enet_weight * 0.5 * float(np.dot(self._enet_coef, ze_pos - ze_neg))

        x_f_pos = np.where(np.isnan(x_arr), self._forest_med, x_arr)
        x_f_neg = np.where(np.isnan(x_arr), self._forest_med, -x_arr)
        zf_pos = np.clip(
            (np.concatenate([x_f_pos, [v7_mean, n_clamped]]) - self._forest_mean) / self._forest_sd, -8.0, 8.0
        )
        zf_neg = np.clip(
            (np.concatenate([x_f_neg, [-v7_mean, n_clamped]]) - self._forest_mean) / self._forest_sd,
            -8.0,
            8.0,
        )
        forest_part = (
            self._forest_weight
            * 0.5
            * (eval_forest_row(self._forest_trees, zf_pos) - eval_forest_row(self._forest_trees, zf_neg))
        )
        return v7_mean + linear_part + enet_part + forest_part

    def predict_spreads(
        self,
        history: Sequence[GameRecord],
        upcoming: Sequence[UpcomingGame],
        *,
        precomputed: tuple[Mapping[str, Any], Mapping[str, Any]] | None = None,
    ) -> list[GamePrediction]:
        if not upcoming:
            return []
        if precomputed is not None:
            feats, v7_by_id = precomputed
        else:
            feats, v7_by_id = self.extract_features(history, upcoming)
        missing = [g for g in upcoming if str(g.event_id) not in feats or str(g.event_id) not in v7_by_id]
        fallback = self._v8._fallback.predict_spreads(history, missing) if missing else []
        fallback_by_key = {(p.event_id, p.market_type): p for p in fallback}

        out: list[GamePrediction] = []
        for game in upcoming:
            eid = str(game.event_id)
            if eid not in feats or eid not in v7_by_id:
                out.extend(
                    fallback_by_key[key]
                    for key in ((game.event_id, "moneyline"), (game.event_id, "spread"))
                    if key in fallback_by_key
                )
                continue

            v7 = v7_by_id[eid]
            n_min = float(self._v8._last_n_min_by_id.get(eid, float(v7.sample)))
            raw_mean = self.predict_raw_margin(feats[eid], v7, n_min)
            v7_scale = max(float(v7.scale), 1e-6)
            free_scale = max(self._free_scale_mult * v7_scale, 3.0)
            free_eff_sd = free_scale * math.sqrt(self._df / (self._df - 2.0))
            sample = int(v7.sample)
            line = None if game.spread_away_line is None else float(game.spread_away_line)

            base_basis = {
                "v7_mean": round(float(v7.mean), 3),
                "v10_residual": round(raw_mean - float(v7.mean), 3),
                "raw_model_margin": round(raw_mean, 3),
                "v8_n_min": round(n_min),
                "current_season_sample": sample,
                "neutral_site": bool(game.neutral_site),
                "history_games": len(history),
                "student_t_df": self._df,
                "margin_engine": "v10",
            }
            base: GamePredictionBase = {
                "event_id": game.event_id,
                "event_start_utc": game.event_start_utc,
                "league": self.league,
                "away_team": game.away_team,
                "home_team": game.home_team,
                "uncertainty": round(max(0.03, min(0.20, 0.20 - 0.025 * sample)), 4),
                "model_version": self.version,
                "feature_basis": {
                    **base_basis,
                    "expected_margin": round(raw_mean, 3),
                    "effective_margin_sd": round(free_eff_sd, 3),
                    "margin_scale": round(free_scale, 4),
                },
            }
            ml_inputs: dict[str, object] = {
                "mean": round(raw_mean, 3),
                "raw_model_mean": round(raw_mean, 3),
                "sd": round(free_eff_sd, 3),
                "scale": round(free_scale, 4),
                "student_t_df": self._df,
                "line": None,
            }
            p_home = max(0.0001, min(0.9999, home_win_probability(raw_mean, free_scale, self._df)))
            out.append(
                GamePrediction(
                    market_type="moneyline",
                    line=None,
                    inference_inputs=ml_inputs,
                    probabilities={"home": round(p_home, 6), "away": round(1.0 - p_home, 6)},
                    rationale=f"v10 market-free margin {raw_mean:+.2f}, scale {free_scale:.2f}",
                    **base,
                )
            )

            if line is None:
                continue

            line_mean = line + self._line_w * (raw_mean - line)
            line_scale = max(self._line_scale_mult * v7_scale, 3.0)
            line_eff_sd = line_scale * math.sqrt(self._df / (self._df - 2.0))
            spread_base: GamePredictionBase = {
                **base,
                "feature_basis": {
                    **base_basis,
                    "expected_margin": round(line_mean, 3),
                    "effective_margin_sd": round(line_eff_sd, 3),
                    "margin_scale": round(line_scale, 4),
                    "line_layer_w": round(self._line_w, 6),
                },
            }
            spread_inputs: dict[str, object] = {
                "mean": round(line_mean, 3),
                "raw_model_mean": round(raw_mean, 3),
                "sd": round(line_eff_sd, 3),
                "scale": round(line_scale, 4),
                "student_t_df": self._df,
                "line": line,
            }
            home, away, push = cover_probabilities(line_mean, line_scale, line, self._df)
            out.append(
                GamePrediction(
                    market_type="spread",
                    line=game.spread_away_line,
                    inference_inputs=spread_inputs,
                    probabilities={
                        "away": round(away, 6),
                        "home": round(home, 6),
                        "away_cover": round(away, 6),
                        "home_cover": round(home, 6),
                        "push": round(push, 6),
                    },
                    rationale=(
                        f"v10 line-aware margin {line_mean:+.2f} "
                        f"(raw {raw_mean:+.2f}, w={self._line_w:.3f}), scale {line_scale:.2f}."
                    ),
                    **spread_base,
                )
            )
        return out

    predict_games = predict_spreads


def ncaab_spread_v10_model(
    artifact_path: Path | str = V10_SPREAD_ARTIFACT_PATH, **extractor_kwargs: Any
) -> NCAABSpreadModelV10:
    """Load the hash-verified ``ncaab-spread-v10`` research/challenger model."""
    return NCAABSpreadModelV10(load_verified_artifact(Path(artifact_path)), **extractor_kwargs)
