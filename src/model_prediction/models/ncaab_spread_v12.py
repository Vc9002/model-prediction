"""NCAAB spread v12: antisymmetric Stage 1 (Ridge+XGB+XGB_Huber+MLP) + market-anchored Stage 2.

Loads ``config/models/research/ncaab-spread-v12.json`` (SHA-256 ``artifact_hash`` verified),
extracts canonical ``V8_FEATURE_NAMES`` (63) and exact ``n_min`` via ``NCAABSpreadModelV8``,
computes 5 antisymmetric domain interactions for Stage 1 (powers Moneyline cleanly), and combines
low-variance linear gap shrinkage with Ridge + XGB + HistGBR in Stage 2 under exact H<->A antisymmetry.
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
from .ncaab_spread_v11 import _apply_std, eval_gbdt_row
from .ncaab_v7_serving import V7Margin

NCAAB_SPREAD_V12_VERSION = "ncaab-spread-v12"
V12_SPREAD_ARTIFACT_PATH = PROJECT_ROOT / "config" / "models" / "research" / "ncaab-spread-v12.json"

_IDX = {name: i for i, name in enumerate(V8_FEATURE_NAMES)}
_N_ENG = 5


def eval_mlp_row_unscaled(spec: Mapping[str, Any], row: np.ndarray) -> float:
    """Evaluate a pure-NumPy ReLU MLPRegressor forward pass on one standardized 1D vector."""
    h = np.asarray(row, dtype=float)
    coefs = spec["coefs"]
    intercepts = spec["intercepts"]
    n_layers = len(coefs)
    for idx, (w_raw, b_raw) in enumerate(zip(coefs, intercepts, strict=True)):
        h = h @ np.asarray(w_raw, dtype=float) + np.asarray(b_raw, dtype=float)
        if idx < n_layers - 1:
            h = np.maximum(0.0, h)
    return float(h[0])


def _nz(arr: np.ndarray, name: str) -> float:
    val = float(arr[_IDX[name]])
    return 0.0 if math.isnan(val) else val


def spread_domain_features(x_arr: np.ndarray, n_min: float) -> np.ndarray:
    """Compute the 5 strictly odd (H<->A antisymmetric) basketball domain features."""
    eff_net = (
        (_nz(x_arr, "n1_efg_o_diff") - _nz(x_arr, "n2_efg_d_diff"))
        - 0.8 * (_nz(x_arr, "n1_tov_o_diff") - _nz(x_arr, "n2_tov_d_diff"))
        + 0.5 * (_nz(x_arr, "n1_orb_o_diff") - _nz(x_arr, "n2_orb_d_diff"))
        + 0.3 * (_nz(x_arr, "n1_ftr_o_diff") - _nz(x_arr, "n2_ftr_d_diff"))
    )
    momentum = _nz(x_arr, "v1_l3_vs_v7") + 0.7 * _nz(x_arr, "v2_h8_vs_v1_l3")
    early_cont = math.exp(-max(float(n_min), 0.0) / 8.0) * _nz(x_arr, "n8_continuity_same_team_diff")
    avail_shock = (
        _nz(x_arr, "n7_avail_top7_prev1_diff")
        + _nz(x_arr, "n7_top1_out_prev1_diff")
        + _nz(x_arr, "avail_x_usage_diff")
    )
    fatigue_net = (
        _nz(x_arr, "n11_games_last7_diff")
        + 0.001 * _nz(x_arr, "n11_travel_km_diff")
        + 0.3 * _nz(x_arr, "n11_tz_change_diff")
    )
    return np.array([eff_net, momentum, early_cont, avail_shock, fatigue_net], dtype=float)


def _validate_v12_spread_artifact(artifact: Mapping[str, Any]) -> None:
    if tuple(artifact.get("feature_names", ())) != V8_FEATURE_NAMES:
        raise ValueError("ncaab-spread-v12 feature_names must match V8_FEATURE_NAMES")
    n1 = len(V8_FEATURE_NAMES) + _N_ENG
    n2 = len(V8_FEATURE_NAMES) + 8
    s1 = artifact.get("stage1")
    s2 = artifact.get("stage2")
    if not isinstance(s1, Mapping) or not isinstance(s2, Mapping):
        raise TypeError("ncaab-spread-v12 artifact missing 'stage1' or 'stage2'")
    if len(s1.get("ridge_coef", ())) != n1 or len(s1.get("med", ())) != n1:
        raise ValueError(f"ncaab-spread-v12 stage1 vectors must have length {n1}")
    if len(s2.get("ridge_coef", ())) != n2 or len(s2.get("med", ())) != n2:
        raise ValueError(f"ncaab-spread-v12 stage2 vectors must have length {n2}")


class NCAABSpreadModelV12:
    FEATURE_VARIANT = "v8_base"

    """NCAAB v12 two-stage antisymmetric spread/moneyline ensemble."""

    def __init__(self, artifact: Mapping[str, Any], **extractor_kwargs: Any) -> None:
        _validate_v12_spread_artifact(artifact)
        self._artifact = dict(artifact)
        self.version = str(artifact.get("model_version") or NCAAB_SPREAD_V12_VERSION)
        self.league = "NCAAB"
        self.sport = "ncaab"
        self.model_artifact_hash = artifact.get("artifact_hash")

        s1 = artifact["stage1"]
        self._s1_wr = float(s1["weights"]["ridge"])
        self._s1_wx = float(s1["weights"]["xgb"])
        self._s1_wxh = float(s1["weights"]["xgb_huber"])
        self._s1_wm = float(s1["weights"]["mlp"])
        self._s1_med = np.asarray(s1["med"], dtype=float)
        self._s1_mean = np.asarray(s1["mean"], dtype=float)
        self._s1_sd = np.where(
            np.asarray(s1["sd"], dtype=float) < 1e-9, 1.0, np.asarray(s1["sd"], dtype=float)
        )
        self._s1_rcoef = np.asarray(s1["ridge_coef"], dtype=float)
        self._s1_xgb = dict(s1["xgb"])
        self._s1_xh = dict(s1["xgb_huber"])
        self._s1_mlp = dict(s1["mlp"])

        s2 = artifact["stage2"]
        self._s2_wl = float(s2["weights"]["linear_gap"])
        self._s2_wr = float(s2["weights"]["ridge"])
        self._s2_wx = float(s2["weights"]["xgb"])
        self._s2_wh = float(s2["weights"]["hgb"])
        self._gap_shrink_w = float(s2["gap_shrink_w"])
        self._s2_med = np.asarray(s2["med"], dtype=float)
        self._s2_mean = np.asarray(s2["mean"], dtype=float)
        self._s2_sd = np.where(
            np.asarray(s2["sd"], dtype=float) < 1e-9, 1.0, np.asarray(s2["sd"], dtype=float)
        )
        self._s2_rcoef = np.asarray(s2["ridge_coef"], dtype=float)
        self._s2_xgb = dict(s2["xgb"])
        self._s2_hgb = dict(s2["hgb"])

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
    ) -> tuple[dict[str, np.ndarray], dict[str, V7Margin]]:
        return self._v8.extract_features(history, upcoming, v7_overrides=v7_overrides)

    def predict_raw_margin(self, x: np.ndarray, v7: V7Margin, n_min: float) -> float:
        """Stage 1 antisymmetric market-free home margin."""
        x_arr = np.asarray(x, dtype=float)
        n_clamped = max(float(n_min), 0.0)
        x_eng = spread_domain_features(x_arr, n_clamped)
        x_s1 = np.concatenate([x_arr, x_eng])
        v7_mean = float(v7.mean)

        z_pos = _apply_std(x_s1, self._s1_med, self._s1_mean, self._s1_sd)
        z_neg = _apply_std(-x_s1, self._s1_med, self._s1_mean, self._s1_sd)
        r_diff = 0.5 * float(np.dot(self._s1_rcoef, z_pos - z_neg))
        mlp_diff = 0.5 * (
            eval_mlp_row_unscaled(self._s1_mlp, z_pos) - eval_mlp_row_unscaled(self._s1_mlp, z_neg)
        )

        x1_pos = np.concatenate([x_s1, [v7_mean, n_clamped]])
        x1_neg = np.concatenate([-x_s1, [-v7_mean, n_clamped]])
        x_diff = 0.5 * (eval_gbdt_row(self._s1_xgb, x1_pos) - eval_gbdt_row(self._s1_xgb, x1_neg))
        xh_diff = 0.5 * (eval_gbdt_row(self._s1_xh, x1_pos) - eval_gbdt_row(self._s1_xh, x1_neg))
        return (
            v7_mean
            + self._s1_wr * r_diff
            + self._s1_wx * x_diff
            + self._s1_wxh * xh_diff
            + self._s1_wm * mlp_diff
        )

    def predict_line_margin(
        self,
        x_arr: np.ndarray,
        v7: V7Margin,
        n_min: float,
        neutral: bool,
        line: float,
        raw_mean: float,
    ) -> float:
        """Stage 2 market-anchored antisymmetric ``L + delta(X, L)`` margin."""
        n_clamped = max(float(n_min), 0.0)
        v7_mean = float(v7.mean)
        v7_sc = max(float(v7.scale), 1e-6)
        neut_f = 1.0 if neutral else 0.0

        gap = raw_mean - line
        gap_v7 = v7_mean - line
        abs_line = abs(line)
        abs_gap = abs(gap)

        x2_pos = np.concatenate([[line, abs_line, gap, gap_v7, abs_gap, n_clamped, neut_f, v7_sc], x_arr])
        x2_neg = np.concatenate([[-line, abs_line, -gap, -gap_v7, abs_gap, n_clamped, neut_f, v7_sc], -x_arr])
        z2_pos = _apply_std(x2_pos, self._s2_med, self._s2_mean, self._s2_sd)
        z2_neg = _apply_std(x2_neg, self._s2_med, self._s2_mean, self._s2_sd)

        l_delta = self._gap_shrink_w * gap
        r_delta = 0.5 * float(np.dot(self._s2_rcoef, z2_pos - z2_neg))
        x_delta = 0.5 * (eval_gbdt_row(self._s2_xgb, x2_pos) - eval_gbdt_row(self._s2_xgb, x2_neg))
        h_delta = 0.5 * (eval_gbdt_row(self._s2_hgb, z2_pos) - eval_gbdt_row(self._s2_hgb, z2_neg))
        return (
            line
            + self._s2_wl * l_delta
            + self._s2_wr * r_delta
            + self._s2_wx * x_delta
            + self._s2_wh * h_delta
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

            v7 = v7_by_id[eid]
            n_min = float(self._v8._last_n_min_by_id.get(eid, float(v7.sample)))
            x_arr = np.asarray(feats[eid], dtype=float)
            raw_mean = self.predict_raw_margin(x_arr, v7, n_min)
            v7_scale = max(float(v7.scale), 1e-6)
            free_scale = max(self._free_scale_mult * v7_scale, 3.0)
            free_eff_sd = free_scale * math.sqrt(self._df / (self._df - 2.0))
            sample = int(v7.sample)
            line = None if game.spread_away_line is None else float(game.spread_away_line)

            base_basis = {
                "v7_mean": round(float(v7.mean), 3),
                "v12_residual": round(raw_mean - float(v7.mean), 3),
                "raw_model_margin": round(raw_mean, 3),
                "v8_n_min": round(n_min),
                "current_season_sample": sample,
                "neutral_site": bool(game.neutral_site),
                "history_games": len(history),
                "student_t_df": self._df,
                "margin_engine": "v12",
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
                    rationale=f"v12 market-free margin {raw_mean:+.2f}, scale {free_scale:.2f}",
                    **base,
                )
            )

            if line is None:
                continue

            line_mean = self.predict_line_margin(x_arr, v7, n_min, bool(game.neutral_site), line, raw_mean)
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
                    rationale=f"v12 direct spread {line_mean:+.2f} (raw {raw_mean:+.2f}), scale {line_scale:.2f}.",
                    **spread_base,
                )
            )
        return out

    predict_games = predict_spreads


def ncaab_spread_v12_model(
    artifact_path: Path | str = V12_SPREAD_ARTIFACT_PATH, **extractor_kwargs: Any
) -> NCAABSpreadModelV12:
    """Load the hash-verified ``ncaab-spread-v12`` model."""
    return NCAABSpreadModelV12(load_verified_artifact(Path(artifact_path)), **extractor_kwargs)
