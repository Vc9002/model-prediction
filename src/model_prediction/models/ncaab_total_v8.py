"""Dedicated NCAAB Game Total (Over/Under) Model v8.

Combines a 100% locally-servable market-free basketball projection engine (Stage 1:
``SeasonTotalV7State`` 86-feature Ridge) with a calibrated market-residual engine (Stage 2:
strongly regularized Ridge predicting ``actual_total - line_total`` over 32 orthogonal
basketball efficiency, foul/FT allowance, pace-mismatch, shooting-luck, and venue
inefficiency signals identified strictly on seasons <= 2025):

- **Two-Stage Separation:**
  - When ``game.total_line`` is present: Stage 1 computes the market-free projection
    ``mu_mf``; Stage 2 predicts the expected residual above/below closing ``line_total``
    and computes heavy-tailed Student-t (``df = 18.0``) push-exact Over/Under
    probabilities, while exposing both ``mean`` and ``raw_model_mean`` (``mu_mf``).
  - When ``game.total_line is None``: serves Stage 1 market-free ``mu_mf`` seamlessly.
  - Non-D1 fallback: delegates gracefully to ``NCAABTotalModelV6``.
- **Exact Neutral-Site H<->A Symmetry:** Every feature in both Stage 1 and Stage 2 is
  home/away symmetric or neutral-gated, guaranteeing identical ``expected_total``,
  ``scale``, and ``over``/``under`` probabilities when swapping teams on neutral courts.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..features.base import GameRecord
from .base import GamePrediction, GamePredictionBase
from .basketball import UpcomingGame
from .ncaab_spread_v6 import _is_integer_line, _student_t_cdf, load_verified_artifact
from .ncaab_spread_v8 import DEFAULT_BOXSCORES_ROOT, DEFAULT_PLAYER_BOXES_ROOT
from .ncaab_total_v6 import ARTIFACT_PATH as V6_TOTAL_ARTIFACT_PATH
from .ncaab_total_v6 import NCAABTotalModelV6
from .ncaab_total_v7 import (
    DEFAULT_STATS_ROOT,
    V7_TOTAL_FEATURE_NAMES,
    NCAABTotalModelV7,
)

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
V8_TOTAL_ARTIFACT_PATH = _REPO_ROOT / "config" / "models" / "research" / "ncaab-total-v8.json"
NCAAB_TOTAL_V8_VERSION = "ncaab-total-v8"

# Precompute Stage-1 feature index map for zero-lookup O(1) Stage-2 extraction
_FIDX = {name: i for i, name in enumerate(V7_TOTAL_FEATURE_NAMES)}

V8_STAGE2_FEATURE_NAMES: tuple[str, ...] = (
    "mf_minus_lt",
    "v6t_minus_lt",
    "v6th60_minus_lt",
    "v4k12_minus_lt",
    "v1l3_minus_lt",
    "v2h8_minus_lt",
    "v6t_h60_total",
    "v4k12_diff_anc",
    "raw_avg_diff_anc",
    "line_total",
    "n2_ftr_d_sum",
    "n3_ftpts_d_sum",
    "n2_efg_d_sum",
    "n1_efg_o_sum",
    "n1_tov_o_sum",
    "n2_tov_d_sum",
    "n1_orb_o_sum",
    "n3_par3_o_sum",
    "n4_pf_sum",
    "n4_stl_sum",
    "n4_blk_sum",
    "v7r_3p_m500_total",
    "v7r_3p_m100_total",
    "v7r_ft_m300_total",
    "n5_slow_share",
    "n5_tempo_absdiff",
    "neutral",
    "n10_conf_game",
    "early_w",
    "abs_v1_margin",
    "v2_trend_slope",
    "n11_games_last7_sum",
)


def build_stage2_vector(anchor: float, x1_raw: np.ndarray, mu_mf: float, total_line: float) -> np.ndarray:
    """Build exact 32-element Stage-2 market-residual feature vector from Stage-1 raw output."""
    lt = float(total_line)

    def _dlt(col: str) -> float:
        v = float(x1_raw[_FIDX[col]])
        return (v - lt) if not math.isnan(v) else float("nan")

    def _g(col: str) -> float:
        return float(x1_raw[_FIDX[col]])

    return np.array(
        [
            mu_mf - lt,
            _dlt("v6t_mean_total"),
            _dlt("v6t_h60_total"),
            _dlt("v4_k12_total"),
            _dlt("v1_l3_total"),
            _dlt("v2_h8_total"),
            _g("v6t_h60_total"),
            _g("v4_k12_total_diff_anc"),
            _g("raw_avg_total_diff_anc"),
            lt,
            _g("n2_ftr_d_sum"),
            _g("n3_ftpts_d_sum"),
            _g("n2_efg_d_sum"),
            _g("n1_efg_o_sum"),
            _g("n1_tov_o_sum"),
            _g("n2_tov_d_sum"),
            _g("n1_orb_o_sum"),
            _g("n3_par3_o_sum"),
            _g("n4_pf_sum"),
            _g("n4_stl_sum"),
            _g("n4_blk_sum"),
            _g("v7r_3p_m500_total"),
            _g("v7r_3p_m100_total"),
            _g("v7r_ft_m300_total"),
            _g("n5_slow_share"),
            _g("n5_tempo_absdiff"),
            _g("neutral"),
            _g("n10_conf_game"),
            _g("early_w"),
            _g("abs_v1_margin"),
            _g("v2_trend_slope"),
            _g("n11_games_last7_sum"),
        ],
        dtype=float,
    )


class NCAABTotalModelV8:
    """NCAAB Over/Under Total Model v8 (Two-Stage Market-Free + Market-Residual Student-t)."""

    def __init__(
        self,
        *,
        s1_feature_names: Sequence[str] = V7_TOTAL_FEATURE_NAMES,
        s1_feature_means: Sequence[float] | None = None,
        s1_feature_scales: Sequence[float] | None = None,
        s1_ridge_weights: Sequence[float] | None = None,
        s1_intercept: float = 0.0,
        s2_feature_names: Sequence[str] = V8_STAGE2_FEATURE_NAMES,
        s2_feature_means: Sequence[float] | None = None,
        s2_feature_scales: Sequence[float] | None = None,
        s2_ridge_weights: Sequence[float] | None = None,
        s2_intercept: float = 0.0,
        scale_b0: float = math.log(15.6),
        scale_b_ew: float = 0.04,
        scale_b_pace: float = 0.05,
        scale_multiplier: float = 1.0,
        student_t_df: float = 18.0,
        min_edge: float = 0.035,
        max_edge: float = 0.12,
        base_units: float = 1.0,
        max_units: float = 2.0,
        dynamic_sizing_enabled: bool = True,
        version: str = NCAAB_TOTAL_V8_VERSION,
        archive_path: Path | str | None = None,
        stats_root: Path | str | None = None,
        boxscores_roots: Sequence[Path | str] | None = None,
        player_boxes_roots: Sequence[Path | str] | None = None,
        arenas_path: Path | str | None = None,
        fallback_v6: NCAABTotalModelV6 | None = None,
    ) -> None:
        if tuple(s1_feature_names) != V7_TOTAL_FEATURE_NAMES:
            raise ValueError("s1_feature_names mismatch")
        if tuple(s2_feature_names) != V8_STAGE2_FEATURE_NAMES:
            raise ValueError("s2_feature_names mismatch")

        n1, n2 = len(V7_TOTAL_FEATURE_NAMES), len(V8_STAGE2_FEATURE_NAMES)
        self.s1_means = (
            np.zeros(n1) if s1_feature_means is None else np.asarray(s1_feature_means, dtype=float)
        )
        self.s1_scales = (
            np.ones(n1) if s1_feature_scales is None else np.asarray(s1_feature_scales, dtype=float)
        )
        self.s1_weights = (
            np.zeros(n1) if s1_ridge_weights is None else np.asarray(s1_ridge_weights, dtype=float)
        )
        self.s1_coef = self.s1_weights / self.s1_scales
        self.s1_intercept = float(s1_intercept)

        self.s2_means = (
            np.zeros(n2) if s2_feature_means is None else np.asarray(s2_feature_means, dtype=float)
        )
        self.s2_scales = (
            np.ones(n2) if s2_feature_scales is None else np.asarray(s2_feature_scales, dtype=float)
        )
        self.s2_weights = (
            np.zeros(n2) if s2_ridge_weights is None else np.asarray(s2_ridge_weights, dtype=float)
        )
        self.s2_coef = self.s2_weights / self.s2_scales
        self.s2_intercept = float(s2_intercept)

        if np.any(self.s1_scales <= 0.0) or np.any(self.s2_scales <= 0.0):
            raise ValueError("feature scales must be strictly positive")

        self.version = version
        self.league = "NCAAB"
        self.sport = "ncaab"
        self.scale_b0 = float(scale_b0)
        self.scale_b_ew = float(scale_b_ew)
        self.scale_b_pace = float(scale_b_pace)
        self.scale_multiplier = float(scale_multiplier)
        self.student_t_df = float(student_t_df)
        self.min_edge = float(min_edge)
        self.max_edge = float(max_edge)
        self.base_units = float(base_units)
        self.max_units = float(max_units)
        self.dynamic_sizing_enabled = bool(dynamic_sizing_enabled)
        self.model_artifact_hash: str | None = None

        self._s1_engine = NCAABTotalModelV7(
            feature_names=s1_feature_names,
            feature_means=self.s1_means,
            feature_scales=self.s1_scales,
            ridge_weights=self.s1_weights,
            intercept=self.s1_intercept,
            early_prior_anchor=False,
            version=version,
            archive_path=archive_path,
            stats_root=stats_root if stats_root is not None else DEFAULT_STATS_ROOT,
            boxscores_roots=boxscores_roots or (DEFAULT_BOXSCORES_ROOT,),
            player_boxes_roots=player_boxes_roots or (DEFAULT_PLAYER_BOXES_ROOT,),
            arenas_path=arenas_path,
            fallback_v6=fallback_v6,
        )
        self._fallback = fallback_v6

    @property
    def _feeds(self):
        return self._s1_engine._feeds

    @classmethod
    def from_artifact(
        cls,
        artifact: Mapping[str, Any],
        *,
        archive_path: Path | str | None = None,
        stats_root: Path | str | None = None,
        boxscores_roots: Sequence[Path | str] | None = None,
        player_boxes_roots: Sequence[Path | str] | None = None,
        arenas_path: Path | str | None = None,
        fallback_v6: NCAABTotalModelV6 | None = None,
    ) -> NCAABTotalModelV8:
        p = artifact.get("parameters", artifact)
        model = cls(
            s1_feature_names=p["s1_feature_names"],
            s1_feature_means=p["s1_feature_means"],
            s1_feature_scales=p["s1_feature_scales"],
            s1_ridge_weights=p["s1_ridge_weights"],
            s1_intercept=float(p["s1_intercept"]),
            s2_feature_names=p["s2_feature_names"],
            s2_feature_means=p["s2_feature_means"],
            s2_feature_scales=p["s2_feature_scales"],
            s2_ridge_weights=p["s2_ridge_weights"],
            s2_intercept=float(p["s2_intercept"]),
            scale_b0=float(p["scale_b0"]),
            scale_b_ew=float(p["scale_b_ew"]),
            scale_b_pace=float(p["scale_b_pace"]),
            scale_multiplier=float(p["scale_multiplier"]),
            student_t_df=float(p.get("student_t_df", 18.0)),
            min_edge=float(p.get("min_edge", 0.035)),
            max_edge=float(p.get("max_edge", 0.12)),
            base_units=float(p.get("base_units", 1.0)),
            max_units=float(p.get("max_units", 2.0)),
            dynamic_sizing_enabled=bool(p.get("dynamic_sizing_enabled", True)),
            version=str(artifact.get("model_version", NCAAB_TOTAL_V8_VERSION)),
            archive_path=archive_path,
            stats_root=stats_root,
            boxscores_roots=boxscores_roots,
            player_boxes_roots=player_boxes_roots,
            arenas_path=arenas_path,
            fallback_v6=fallback_v6,
        )
        if "artifact_hash" in artifact:
            model.model_artifact_hash = str(artifact["artifact_hash"])
        return model

    def _get_fallback(self) -> NCAABTotalModelV6:
        if self._fallback is None:
            self._fallback = NCAABTotalModelV6.from_artifact(load_verified_artifact(V6_TOTAL_ARTIFACT_PATH))
        return self._fallback

    def _compute_scale(self, ref_total: float, early_w: float) -> float:
        pace_z = (ref_total - 142.0) / 14.0
        raw_s = math.exp(self.scale_b0 + self.scale_b_ew * early_w + self.scale_b_pace * pace_z)
        return min(26.0, max(10.0, raw_s * self.scale_multiplier))

    def predict_one_from_s1(
        self,
        anchor: float,
        x1_raw: np.ndarray,
        early_w: float,
        total_line: float | None,
    ) -> tuple[float, float, float]:
        """Return ``(expected_total, mu_market_free, scale)`` identically across batch & live paths."""
        x1_f = np.where(np.isnan(x1_raw), self.s1_means, x1_raw)
        mu_mf = float(anchor + self.s1_intercept + np.dot(self.s1_coef, x1_f - self.s1_means))
        if total_line is None:
            sc_mf = self._compute_scale(mu_mf, early_w)
            return mu_mf, mu_mf, sc_mf
        lt = float(total_line)
        x2_raw = build_stage2_vector(anchor, x1_raw, mu_mf, lt)
        x2_f = np.where(np.isnan(x2_raw), self.s2_means, x2_raw)
        delta_lt = self.s2_intercept + float(np.dot(self.s2_coef, x2_f - self.s2_means))
        expected_total = float(lt + delta_lt)
        sc = self._compute_scale(lt, early_w)
        return expected_total, mu_mf, sc

    def predict_totals(
        self,
        history: Sequence[GameRecord],
        upcoming: Sequence[UpcomingGame],
    ) -> list[GamePrediction]:
        if not upcoming:
            return []

        feats_by_id = self._s1_engine.extract_features(history, upcoming)
        missing = [g for g in upcoming if str(g.event_id) not in feats_by_id]
        fb_preds = self._get_fallback().predict_totals(history, missing) if missing else []
        fb_by_id = {str(p.event_id): p for p in fb_preds}

        out: list[GamePrediction] = []
        for game in upcoming:
            eid = str(game.event_id)
            pack = feats_by_id.get(eid)
            if pack is None:
                fb = fb_by_id.get(eid)
                if fb is not None:
                    out.append(fb)
                continue

            anchor, x1_raw, early_w, _, n_min = pack
            expected_total, mu_mf, scale = self.predict_one_from_s1(anchor, x1_raw, early_w, game.total_line)
            effective_sd = scale * math.sqrt(self.student_t_df / (self.student_t_df - 2.0))
            sample = int(n_min)
            uncertainty = max(0.03, min(0.20, 0.20 - 0.02 * sample))

            target = game.total_line if game.total_line is not None else expected_total
            if game.total_line is not None and _is_integer_line(game.total_line):
                over_p = 1.0 - _student_t_cdf(
                    float(target) + 0.5, expected_total, scale, df=self.student_t_df
                )
                under_p = _student_t_cdf(float(target) - 0.5, expected_total, scale, df=self.student_t_df)
            else:
                over_p = 1.0 - _student_t_cdf(float(target), expected_total, scale, df=self.student_t_df)
                under_p = 1.0 - over_p
            push_p = max(0.0, 1.0 - over_p - under_p)

            base: GamePredictionBase = {
                "event_id": game.event_id,
                "event_start_utc": game.event_start_utc,
                "league": self.league,
                "away_team": game.away_team,
                "home_team": game.home_team,
                "uncertainty": round(uncertainty, 4),
                "model_version": self.version,
                "feature_basis": {
                    "anchor_total": round(anchor, 2),
                    "raw_model_total": round(mu_mf, 2),
                    "expected_total": round(expected_total, 2),
                    "market_line": game.total_line,
                    "market_residual": round(expected_total - float(game.total_line), 3)
                    if game.total_line is not None
                    else 0.0,
                    "scale": round(scale, 3),
                    "effective_total_sd": round(effective_sd, 2),
                    "student_t_df": self.student_t_df,
                    "early_w": round(early_w, 4),
                    "current_season_sample": sample,
                    "neutral_site": bool(game.neutral_site),
                    "history_games": len(history),
                },
            }
            out.append(
                GamePrediction(
                    market_type="total",
                    line=game.total_line,
                    inference_inputs={
                        "mean": round(expected_total, 2),
                        "sd": round(effective_sd, 2),
                        "scale": round(scale, 3),
                        "student_t_df": self.student_t_df,
                        "line": game.total_line,
                        "raw_model_mean": round(mu_mf, 2),
                    },
                    probabilities={
                        "over": round(max(0.0001, min(0.9999, over_p)), 6),
                        "under": round(max(0.0001, min(0.9999, under_p)), 6),
                        "push": round(push_p, 6),
                    },
                    rationale=(
                        f"Total {expected_total:.1f} (raw {mu_mf:.1f}, line {game.total_line}, "
                        f"t-df={self.student_t_df:.0f}, sc {scale:.1f})."
                    ),
                    **base,
                )
            )
        return out

    predict_games = predict_totals

    def compute_dynamic_units(
        self, edge: float, min_edge: float = 0.02, max_edge: float | None = None
    ) -> float:
        if not self.dynamic_sizing_enabled:
            return round(self.base_units, 2)
        top = self.max_edge if max_edge is None else max_edge
        if edge <= min_edge or top <= min_edge:
            return round(self.base_units, 2)
        scaled = self.base_units + (edge - min_edge) * (self.max_units - self.base_units) / (top - min_edge)
        return round(min(self.max_units, max(self.base_units, scaled)), 2)


def ncaab_total_v8_model() -> NCAABTotalModelV8:
    """Factory loading the hash-verified ``ncaab-total-v8`` research artifact."""
    artifact = load_verified_artifact(V8_TOTAL_ARTIFACT_PATH)
    return NCAABTotalModelV8.from_artifact(artifact)
