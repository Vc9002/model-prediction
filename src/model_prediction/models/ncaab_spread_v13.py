"""NCAAB spread v13: causal V13 box/recency/venue/rotation features + Stage 1/2 antisymmetric ensemble.

Loads ``config/models/research/ncaab-spread-v13.json`` (SHA-256 ``artifact_hash`` verified),
extracts canonical ``V8_FEATURE_NAMES`` (63) plus ``V13_SPREAD_EXTRA_NAMES`` (39) via
``extract_v13_spread_addon``, runs Stage 1 (Ridge + HistGBR over all 102 features) and
Stage 2 (ElasticNet + Ridge + XGB + ExtraTrees over V8 + ``V13_SPREAD_TOP_NAMES`` + Stage 1 gap)
under exact neutral-court H<->A antisymmetry.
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
from ..features.ncaab_v13_features import (
    V13_SPREAD_EXTRA_NAMES,
    V13_SPREAD_TOP_NAMES,
    extract_v13_spread_addon,
)
from .basketball import GamePrediction, GamePredictionBase, UpcomingGame
from .ncaab_spread_v6 import ARTIFACT_PATH as V6_ARTIFACT_PATH
from .ncaab_spread_v6 import NCAABSpreadModelV6, load_verified_artifact
from .ncaab_spread_v8 import V8_FEATURE_NAMES, NCAABSpreadModelV8
from .ncaab_spread_v9 import cover_probabilities, home_win_probability
from .ncaab_spread_v11 import _apply_std, eval_gbdt_row
from .ncaab_v7_serving import V7Margin

NCAAB_SPREAD_V13_VERSION = "ncaab-spread-v13"
V13_SPREAD_ARTIFACT_PATH = PROJECT_ROOT / "config" / "models" / "research" / "ncaab-spread-v13.json"

_TOP_SPREAD_IDX = [V13_SPREAD_EXTRA_NAMES.index(nm) for nm in V13_SPREAD_TOP_NAMES]


def _validate_v13_spread_artifact(artifact: Mapping[str, Any]) -> None:
    if tuple(artifact.get("feature_names", ())) != V8_FEATURE_NAMES:
        raise ValueError("ncaab-spread-v13 feature_names must match V8_FEATURE_NAMES")
    if tuple(artifact.get("v13_extra_names", ())) != V13_SPREAD_EXTRA_NAMES:
        raise ValueError("ncaab-spread-v13 v13_extra_names mismatch")
    if tuple(artifact.get("v13_top_names", ())) != V13_SPREAD_TOP_NAMES:
        raise ValueError("ncaab-spread-v13 v13_top_names mismatch")
    n1 = len(V8_FEATURE_NAMES) + len(V13_SPREAD_EXTRA_NAMES)
    n2 = 8 + len(V8_FEATURE_NAMES) + len(V13_SPREAD_TOP_NAMES)
    s1 = artifact.get("stage1")
    s2 = artifact.get("stage2")
    if not isinstance(s1, Mapping) or not isinstance(s2, Mapping):
        raise TypeError("ncaab-spread-v13 missing 'stage1' or 'stage2'")
    if len(s1.get("ridge_coef", ())) != n1 or len(s1.get("med", ())) != n1:
        raise ValueError(f"ncaab-spread-v13 stage1 vectors must have length {n1}")
    if len(s2.get("ridge_coef", ())) != n2 or len(s2.get("elastic_coef", ())) != n2:
        raise ValueError(f"ncaab-spread-v13 stage2 vectors must have length {n2}")


class NCAABSpreadModelV13:
    FEATURE_VARIANT = "v13_addon"

    """NCAAB v13 two-stage antisymmetric spread model with V13 causal features."""

    def __init__(self, artifact: Mapping[str, Any], **extractor_kwargs: Any) -> None:
        _validate_v13_spread_artifact(artifact)
        self._artifact = dict(artifact)
        self.version = str(artifact.get("model_version") or NCAAB_SPREAD_V13_VERSION)
        self.league = "NCAAB"
        self.sport = "ncaab"
        self.model_artifact_hash = artifact.get("artifact_hash")

        s1 = artifact["stage1"]
        self._s1_wr = float(s1["weights"]["ridge"])
        self._s1_wh = float(s1["weights"]["hgb"])
        self._s1_med = np.asarray(s1["med"], dtype=float)
        self._s1_mean = np.asarray(s1["mean"], dtype=float)
        self._s1_sd = np.where(
            np.asarray(s1["sd"], dtype=float) < 1e-9, 1.0, np.asarray(s1["sd"], dtype=float)
        )
        self._s1_rcoef = np.asarray(s1["ridge_coef"], dtype=float)
        self._s1_hgb = dict(s1["hgb"])

        s2 = artifact["stage2"]
        self._s2_wel = float(s2["weights"]["elastic"])
        self._s2_wr = float(s2["weights"]["ridge"])
        self._s2_wx = float(s2["weights"]["xgb"])
        self._s2_wet = float(s2["weights"]["extratrees"])
        self._s2_med = np.asarray(s2["med"], dtype=float)
        self._s2_mean = np.asarray(s2["mean"], dtype=float)
        self._s2_sd = np.where(
            np.asarray(s2["sd"], dtype=float) < 1e-9, 1.0, np.asarray(s2["sd"], dtype=float)
        )
        self._s2_elcoef = np.asarray(s2["elastic_coef"], dtype=float)
        self._s2_rcoef = np.asarray(s2["ridge_coef"], dtype=float)
        self._s2_xgb = dict(s2["xgb"])
        self._s2_et = dict(s2["extratrees"])

        self._df = float(artifact.get("student_t_df", 18.0))
        self._free_scale_mult = float(artifact["scale"]["multipliers"][0])
        self._line_scale_mult = float(artifact["line_scale"]["multipliers"][0])

        stats_root = extractor_kwargs.get("stats_root")
        fallback = NCAABSpreadModelV6.from_artifact(
            load_verified_artifact(V6_ARTIFACT_PATH), version=self.version, margin_engine="v6"
        )
        if stats_root is not None:
            fallback._stats = NCAABScoreboardStats(stats_root)
        self._v8 = NCAABSpreadModelV8(version=self.version, fallback_v6=fallback, **extractor_kwargs)
        self.team_priors = self._v8.team_priors
        self.student_t_df = self._df
        self.use_student_t_spreads = True

    @property
    def feeds(self) -> Any:
        return self._v8._feeds

    @property
    def v7_serving(self) -> Any:
        return self._v8._v7_serving

    @property
    def last_margin_engine_summary(self) -> dict[str, Any]:
        return self._v8.last_margin_engine_summary

    def compute_dynamic_units(self, edge: float, min_edge: float | None = None) -> float:
        return self._v8.compute_dynamic_units(edge, min_edge=min_edge)

    def extract_features(
        self,
        history: Sequence[GameRecord],
        upcoming: Sequence[UpcomingGame],
        *,
        v7_overrides: Mapping[str, V7Margin] | None = None,
    ) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], dict[str, V7Margin]]:
        feats_ext, v7_by_id, _ = extract_v13_spread_addon(
            self._v8, history, upcoming, v7_overrides=v7_overrides
        )
        return feats_ext, v7_by_id

    def predict_raw_margin(self, x_v8: np.ndarray, x_v13: np.ndarray, v7: V7Margin) -> float:
        """Stage 1 antisymmetric market-free home margin."""
        x_s1 = np.concatenate([np.asarray(x_v8, dtype=float), np.asarray(x_v13, dtype=float)])
        z_pos = _apply_std(x_s1, self._s1_med, self._s1_mean, self._s1_sd)
        z_neg = _apply_std(-x_s1, self._s1_med, self._s1_mean, self._s1_sd)
        r_diff = 0.5 * float(np.dot(self._s1_rcoef, z_pos - z_neg))
        h_diff = 0.5 * (eval_gbdt_row(self._s1_hgb, z_pos) - eval_gbdt_row(self._s1_hgb, z_neg))
        return float(v7.mean) + self._s1_wr * r_diff + self._s1_wh * h_diff

    def predict_line_margin(
        self,
        x_v8: np.ndarray,
        x_v13: np.ndarray,
        v7: V7Margin,
        n_min: float,
        neutral: bool,
        line: float,
        raw_mean: float,
    ) -> float:
        """Stage 2 market-anchored antisymmetric ``L + delta(X, L)`` margin."""
        x_b = np.asarray(x_v8, dtype=float)
        x_top = np.asarray(x_v13, dtype=float)[_TOP_SPREAD_IDX]
        n_clamped = max(float(n_min), 0.0)
        v7_sc = max(float(v7.scale), 3.0)
        neut_f = 1.0 if neutral else 0.0
        gap = raw_mean - line
        gap_v7 = float(v7.mean) - line
        abs_line = abs(line)
        abs_gap = abs(gap)

        x2_pos = np.concatenate(
            [[line, abs_line, gap, gap_v7, abs_gap, n_clamped, neut_f, v7_sc], x_b, x_top]
        )
        x2_neg = np.concatenate(
            [[-line, abs_line, -gap, -gap_v7, abs_gap, n_clamped, neut_f, v7_sc], -x_b, -x_top]
        )
        z2_pos = _apply_std(x2_pos, self._s2_med, self._s2_mean, self._s2_sd)
        z2_neg = _apply_std(x2_neg, self._s2_med, self._s2_mean, self._s2_sd)
        z2_diff = 0.5 * (z2_pos - z2_neg)

        el_delta = float(np.dot(self._s2_elcoef, z2_diff))
        r_delta = float(np.dot(self._s2_rcoef, z2_diff))
        x_delta = 0.5 * (eval_gbdt_row(self._s2_xgb, x2_pos) - eval_gbdt_row(self._s2_xgb, x2_neg))
        et_delta = 0.5 * (eval_gbdt_row(self._s2_et, z2_pos) - eval_gbdt_row(self._s2_et, z2_neg))
        return (
            line
            + self._s2_wel * el_delta
            + self._s2_wr * r_delta
            + self._s2_wx * x_delta
            + self._s2_wet * et_delta
        )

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

            x_v8, x_v13, _ = feats[eid]
            v7 = v7_by_id[eid]
            n_min = float(self._v8._last_n_min_by_id.get(eid, float(v7.sample)))
            raw_mean = self.predict_raw_margin(x_v8, x_v13, v7)
            v7_scale = max(float(v7.scale), 3.0)
            free_scale = max(self._free_scale_mult * v7_scale, 3.0)
            free_eff_sd = free_scale * math.sqrt(self._df / (self._df - 2.0))
            sample = int(v7.sample)
            line = None if game.spread_away_line is None else float(game.spread_away_line)

            base_basis = {
                "v7_mean": round(float(v7.mean), 3),
                "v13_residual": round(raw_mean - float(v7.mean), 3),
                "raw_model_margin": round(raw_mean, 3),
                "v8_n_min": round(n_min),
                "current_season_sample": sample,
                "neutral_site": bool(game.neutral_site),
                "history_games": len(history),
                "student_t_df": self._df,
                "margin_engine": "v13",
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
            p_home = max(0.0001, min(0.9999, home_win_probability(raw_mean, free_scale, self._df)))
            out.append(
                GamePrediction(
                    market_type="moneyline",
                    line=None,
                    inference_inputs={
                        "mean": round(raw_mean, 3),
                        "raw_model_mean": round(raw_mean, 3),
                        "sd": round(free_eff_sd, 3),
                        "scale": round(free_scale, 4),
                        "student_t_df": self._df,
                        "line": None,
                    },
                    probabilities={"home": round(p_home, 6), "away": round(1.0 - p_home, 6)},
                    rationale=f"v13 market-free margin {raw_mean:+.2f}, scale {free_scale:.2f}",
                    **base,
                )
            )

            if line is None:
                continue

            line_mean = self.predict_line_margin(
                x_v8, x_v13, v7, n_min, bool(game.neutral_site), line, raw_mean
            )
            line_scale = max(self._line_scale_mult * v7_scale, 3.0)
            line_eff_sd = line_scale * math.sqrt(self._df / (self._df - 2.0))
            spread_base: GamePredictionBase = {
                **base,
                "feature_basis": {
                    **base_basis,
                    "expected_margin": round(line_mean, 3),
                    "line_residual_pred": round(line_mean - line, 3),
                    "effective_margin_sd": round(line_eff_sd, 3),
                    "margin_scale": round(line_scale, 4),
                },
            }
            home, away, push = cover_probabilities(line_mean, line_scale, line, self._df)
            out.append(
                GamePrediction(
                    market_type="spread",
                    line=game.spread_away_line,
                    inference_inputs={
                        "mean": round(line_mean, 3),
                        "raw_model_mean": round(raw_mean, 3),
                        "sd": round(line_eff_sd, 3),
                        "scale": round(line_scale, 4),
                        "student_t_df": self._df,
                        "line": line,
                    },
                    probabilities={
                        "away": round(away, 6),
                        "home": round(home, 6),
                        "away_cover": round(away, 6),
                        "home_cover": round(home, 6),
                        "push": round(push, 6),
                    },
                    rationale=f"v13 direct spread {line_mean:+.2f} (raw {raw_mean:+.2f}), scale {line_scale:.2f}.",
                    **spread_base,
                )
            )
        return out

    predict_games = predict_spreads


def ncaab_spread_v13_model(
    artifact_path: Path | str = V13_SPREAD_ARTIFACT_PATH, **extractor_kwargs: Any
) -> NCAABSpreadModelV13:
    """Load the hash-verified ``ncaab-spread-v13`` model."""
    return NCAABSpreadModelV13(load_verified_artifact(Path(artifact_path)), **extractor_kwargs)
