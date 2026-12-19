"""Dedicated NCAAB Moneyline Model v13: NLL-optimized Student-t latent margin over V13 causal features.

Loads ``config/models/research/ncaab-moneyline-v13.json`` (SHA-256 ``artifact_hash`` verified),
uses V13 Stage-1 MSE + Huber-24 margin models + NLL-learned antisymmetric ML mean refinement over
star availability shock, Pythagorean/close-game luck, conference prior gap, and defensive rebounding,
and outputs Student-t moneyline probabilities directly calibrated for binary LogLoss.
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
    V13_ML_MU_EXTRA_NAMES,
    V13_SPREAD_EXTRA_NAMES,
    extract_v13_spread_addon,
)
from .basketball import GamePrediction, UpcomingGame
from .ncaab_spread_v6 import ARTIFACT_PATH as V6_ARTIFACT_PATH
from .ncaab_spread_v6 import NCAABSpreadModelV6, load_verified_artifact
from .ncaab_spread_v8 import V8_FEATURE_NAMES, NCAABSpreadModelV8
from .ncaab_spread_v9 import home_win_probability
from .ncaab_spread_v11 import _apply_std, eval_gbdt_row
from .ncaab_v7_serving import V7Margin

NCAAB_MONEYLINE_V13_VERSION = "ncaab-moneyline-v13"
V13_MONEYLINE_ARTIFACT_PATH = PROJECT_ROOT / "config" / "models" / "research" / "ncaab-moneyline-v13.json"

_ML_EXTRA_IDX = [V13_SPREAD_EXTRA_NAMES.index(nm) for nm in V13_ML_MU_EXTRA_NAMES]


def _validate_v13_moneyline_artifact(artifact: Mapping[str, Any]) -> None:
    if tuple(artifact.get("feature_names", ())) != V8_FEATURE_NAMES:
        raise ValueError("ncaab-moneyline-v13 feature_names mismatch")
    if tuple(artifact.get("v13_extra_names", ())) != V13_SPREAD_EXTRA_NAMES:
        raise ValueError("ncaab-moneyline-v13 v13_extra_names mismatch")
    if tuple(artifact.get("mu_extra_names", ())) != V13_ML_MU_EXTRA_NAMES:
        raise ValueError("ncaab-moneyline-v13 mu_extra_names mismatch")
    n1 = len(V8_FEATURE_NAMES) + len(V13_SPREAD_EXTRA_NAMES)
    n_mu = 1 + len(V13_ML_MU_EXTRA_NAMES)
    if len(artifact["stage1"]["ridge_coef"]) != n1:
        raise ValueError(f"ncaab-moneyline-v13 stage1 width must be {n1}")
    if len(artifact["ml_head"]["mu_coef"]) != n_mu:
        raise ValueError(f"ncaab-moneyline-v13 mu_coef width must be {n_mu}")


class NCAABMoneylineModelV13:
    FEATURE_VARIANT = "v13_addon"

    """Dedicated NCAAB Moneyline Model v13 (`market='moneyline'` only)."""

    def __init__(self, artifact: Mapping[str, Any], **extractor_kwargs: Any) -> None:
        _validate_v13_moneyline_artifact(artifact)
        self._artifact = dict(artifact)
        self.version = str(artifact.get("model_version") or NCAAB_MONEYLINE_V13_VERSION)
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

        hub = artifact["huber_stage1"]
        self._hub_wr = float(hub["weights"]["ridge"])
        self._hub_wx = float(hub["weights"]["xgb"])
        self._hub_rcoef = np.asarray(hub["ridge_coef"], dtype=float)
        self._hub_xgb = dict(hub["xgb"])

        mh = artifact["ml_head"]
        self._mu_med = np.asarray(mh["med"], dtype=float)
        self._mu_mean = np.asarray(mh["mean"], dtype=float)
        self._mu_sd = np.where(
            np.asarray(mh["sd"], dtype=float) < 1e-9, 1.0, np.asarray(mh["sd"], dtype=float)
        )
        self._mu_coef = np.asarray(mh["mu_coef"], dtype=float)
        self._scale_mult = float(mh["scale_multiplier"])
        self._df = float(mh["student_t_df"])

        stats_root = extractor_kwargs.get("stats_root")
        fallback = NCAABSpreadModelV6.from_artifact(
            load_verified_artifact(V6_ARTIFACT_PATH), version=self.version, margin_engine="v6"
        )
        if stats_root is not None:
            fallback._stats = NCAABScoreboardStats(stats_root)
        self._v8 = NCAABSpreadModelV8(version=self.version, fallback_v6=fallback, **extractor_kwargs)
        self.team_priors = self._v8.team_priors
        self.student_t_df = self._df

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
    ) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], dict[str, V7Margin]]:
        feats_ext, v7_by_id, _ = extract_v13_spread_addon(
            self._v8, history, upcoming, v7_overrides=v7_overrides
        )
        return feats_ext, v7_by_id

    def predict_ml_margin(
        self, x_v8: np.ndarray, x_v13: np.ndarray, v7: V7Margin, *, neutral: bool
    ) -> tuple[float, float, float]:
        """Return ``(ml_margin, mf_13, mf_hub)`` strictly H<->A antisymmetric."""
        x_s1 = np.concatenate([np.asarray(x_v8, dtype=float), np.asarray(x_v13, dtype=float)])
        z_pos = _apply_std(x_s1, self._s1_med, self._s1_mean, self._s1_sd)
        z_neg = _apply_std(-x_s1, self._s1_med, self._s1_mean, self._s1_sd)

        r_mse = 0.5 * float(np.dot(self._s1_rcoef, z_pos - z_neg))
        h_mse = 0.5 * (eval_gbdt_row(self._s1_hgb, z_pos) - eval_gbdt_row(self._s1_hgb, z_neg))
        mf_13 = float(v7.mean) + self._s1_wr * r_mse + self._s1_wh * h_mse

        neut_f = 1.0 if neutral else 0.0
        xh_pos = np.concatenate([x_s1, [neut_f]])
        xh_neg = np.concatenate([-x_s1, [neut_f]])
        r_hub = 0.5 * float(np.dot(self._hub_rcoef, z_pos - z_neg))
        x_hub = 0.5 * (eval_gbdt_row(self._hub_xgb, xh_pos) - eval_gbdt_row(self._hub_xgb, xh_neg))
        mf_hub = max(-24.0, min(24.0, float(v7.mean))) + self._hub_wr * r_hub + self._hub_wx * x_hub

        extras = np.asarray(x_v13, dtype=float)[_ML_EXTRA_IDX]
        zmu_raw = np.concatenate([[mf_hub - mf_13], extras])
        zm_pos = _apply_std(zmu_raw, self._mu_med, self._mu_mean, self._mu_sd)
        zm_neg = _apply_std(-zmu_raw, self._mu_med, self._mu_mean, self._mu_sd)
        ml_shift = float(np.dot(self._mu_coef, 0.5 * (zm_pos - zm_neg)))
        return mf_13 + ml_shift, mf_13, mf_hub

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
        fb_ml = {p.event_id: p for p in fallback if p.market_type == "moneyline"}

        out: list[GamePrediction] = []
        for game in upcoming:
            eid = str(game.event_id)
            if eid not in feats or eid not in v7_by_id:
                fb = fb_ml.get(game.event_id)
                if fb is not None:
                    out.append(fb)
                continue

            x_v8, x_v13, _ = feats[eid]
            v7 = v7_by_id[eid]
            n_min = float(self._v8._last_n_min_by_id.get(eid, float(v7.sample)))
            ml_margin, mf_13, mf_hub = self.predict_ml_margin(
                x_v8, x_v13, v7, neutral=bool(game.neutral_site)
            )
            scale = max(self._scale_mult * max(float(v7.scale), 3.0), 3.0)
            eff_sd = scale * math.sqrt(self._df / (self._df - 2.0))
            p_home = max(0.0001, min(0.9999, home_win_probability(ml_margin, scale, self._df)))
            sample = int(v7.sample)

            out.append(
                GamePrediction(
                    event_id=game.event_id,
                    event_start_utc=game.event_start_utc,
                    league=self.league,
                    away_team=game.away_team,
                    home_team=game.home_team,
                    uncertainty=round(max(0.03, min(0.20, 0.20 - 0.025 * sample)), 4),
                    model_version=self.version,
                    market_type="moneyline",
                    line=None,
                    feature_basis={
                        "v7_mean": round(float(v7.mean), 3),
                        "raw_model_margin": round(mf_13, 3),
                        "huber_margin": round(mf_hub, 3),
                        "expected_margin": round(ml_margin, 3),
                        "effective_margin_sd": round(eff_sd, 3),
                        "margin_scale": round(scale, 4),
                        "student_t_df": self._df,
                        "v8_n_min": round(n_min),
                        "current_season_sample": sample,
                        "neutral_site": bool(game.neutral_site),
                        "history_games": len(history),
                        "margin_engine": "ml-v13",
                    },
                    inference_inputs={
                        "mean": round(ml_margin, 3),
                        "raw_model_mean": round(mf_13, 3),
                        "sd": round(eff_sd, 3),
                        "scale": round(scale, 4),
                        "student_t_df": self._df,
                        "line": None,
                    },
                    probabilities={"home": round(p_home, 6), "away": round(1.0 - p_home, 6)},
                    rationale=f"ml-v13 latent margin {ml_margin:+.2f} (s1 {mf_13:+.2f}), scale {scale:.2f}",
                )
            )
        return out

    predict_games = predict_spreads


def ncaab_moneyline_v13_model(
    artifact_path: Path | str = V13_MONEYLINE_ARTIFACT_PATH, **extractor_kwargs: Any
) -> NCAABMoneylineModelV13:
    """Load the hash-verified ``ncaab-moneyline-v13`` model."""
    return NCAABMoneylineModelV13(load_verified_artifact(Path(artifact_path)), **extractor_kwargs)
