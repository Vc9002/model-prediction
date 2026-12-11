"""NCAAB spread and coherent moneyline model v9 (research only, not registered, not served).

Composition, not a new feature set:

- Features: ``NCAABSpreadModelV8.extract_features`` (the 63 canonical features over the v7 mean and scale).
- Market-free mean ``raw_model_mean``: v7 mean plus a no-intercept RMS-scaled ridge refitted through
  2025-26, optionally with the four shape terms below if they survived ``eval_spread_v9.py diag``.
- Line-aware mean ``mean = L + w * (raw_model_mean - L)`` when a spread line exists, where ``L`` is the
  expected home margin of the market (equal to ``UpcomingGame.spread_away_line``).
- Student-t scale = v7 scale times a multiplier fitted on out-of-fold residuals of the same path.

The same head also serves the two controls the artifact carries (served v8 with a line layer, and the v8
recipe refitted through 2025-26), so every comparison column goes through one math path. Games without v8
features fall back to ``ncaab-spread-v6``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..features.base import GameRecord
from ..features.ncaab_scoreboard_stats import NCAABScoreboardStats
from .base import GamePrediction, GamePredictionBase
from .basketball import UpcomingGame
from .ncaab_spread_v6 import ARTIFACT_PATH as V6_ARTIFACT_PATH
from .ncaab_spread_v6 import (
    NCAABSpreadModelV6,
    _is_integer_line,
    _student_t_cdf,
    load_verified_artifact,
)
from .ncaab_spread_v8 import V8_ARTIFACT_PATH, V8_FEATURE_NAMES, NCAABSpreadModelV8
from .ncaab_v7_serving import V7Margin

_REPO_ROOT = Path(__file__).resolve().parents[3]
V9_SPREAD_ARTIFACT_PATH = _REPO_ROOT / "config" / "models" / "research" / "ncaab-spread-v9.json"
NCAAB_SPREAD_V9_VERSION = "ncaab-spread-v9"

SHAPE_FEATURE_NAMES: tuple[str, ...] = ("v7_tail_12", "v7_tail_20", "neutral_x_v7", "early_x_v7")
SHAPE_KNOTS = (12.0, 20.0)
EARLY_GAMES = 8.0  # ``early_w = 1 / (1 + n_min / 8)``, the v8 extractor's own definition
NMIN_BUCKET_CUTS = (3, 8)  # games played by the less-played team: 0-2 | 3-7 | 8+


def n_min_bucket(n_min: float) -> int:
    return int(sum(n_min >= cut for cut in NMIN_BUCKET_CUTS))


def shape_vector(v7_mean: float, neutral: bool, n_min: float) -> np.ndarray:
    """The four shape terms. Each is odd in the v7 margin, so a neutral-site swap still negates."""
    tails = [math.copysign(max(abs(v7_mean) - knot, 0.0), v7_mean) for knot in SHAPE_KNOTS]
    early_w = 1.0 / (1.0 + max(float(n_min), 0.0) / EARLY_GAMES)
    return np.array([*tails, v7_mean if neutral else 0.0, early_w * v7_mean], dtype=float)


def design_vector(x: np.ndarray, v7_mean: float, neutral: bool, n_min: float, shape: bool) -> np.ndarray:
    return np.concatenate([x, shape_vector(v7_mean, neutral, n_min)]) if shape else np.asarray(x, dtype=float)


def _by_bucket(values: Sequence[float], form: str, n_min: float) -> float:
    if form == "nmin_bucket":
        return float(values[n_min_bucket(n_min)])
    if form in ("single", "constant"):
        return float(values[0])
    raise ValueError(f"unknown form {form!r}")


def scale_multiplier(spec: Mapping[str, Any], n_min: float) -> float:
    return _by_bucket(spec["multipliers"], str(spec["form"]), n_min)


def line_aware_mean(layer: Mapping[str, Any], raw: float, line: float, n_min: float) -> float:
    return float(line) + _by_bucket(layer["w"], str(layer["form"]), n_min) * (raw - float(line))


def home_win_probability(mean: float, scale: float, df: float) -> float:
    """Tie-free home win probability, as v8 computes it."""
    p_pos = 1.0 - _student_t_cdf(0.5, mean, scale, df=df)
    p_neg = _student_t_cdf(-0.5, mean, scale, df=df)
    return p_pos / max(p_pos + p_neg, 1e-12)


def cover_probabilities(mean: float, scale: float, line: float, df: float) -> tuple[float, float, float]:
    """``(home_cover, away_cover, push)``; ``line`` is the expected home margin (the away team's handicap)."""
    if _is_integer_line(line):
        away = _student_t_cdf(line - 0.5, mean, scale, df=df)
        home = 1.0 - _student_t_cdf(line + 0.5, mean, scale, df=df)
    else:
        away = _student_t_cdf(line, mean, scale, df=df)
        home = 1.0 - away
    return home, away, max(0.0, 1.0 - away - home)


@dataclass(frozen=True)
class MarginForecast:
    raw_model_mean: float
    mean: float
    scale: float
    df: float


@dataclass(frozen=True)
class MarginHead:
    """One residual ridge over v7 plus its two scales and its line layer."""

    coef: np.ndarray  # effective coefficient (ridge weight / feature RMS)
    shape: bool
    free_scale: Mapping[str, Any]
    line_layer: Mapping[str, Any]
    line_scale: Mapping[str, Any]

    @classmethod
    def from_spec(
        cls,
        *,
        feature_rms: Sequence[float],
        ridge_weights: Sequence[float],
        shape: bool,
        free_scale: Mapping[str, Any],
        line_layer: Mapping[str, Any],
        line_scale: Mapping[str, Any],
    ) -> MarginHead:
        n = len(V8_FEATURE_NAMES) + (len(SHAPE_FEATURE_NAMES) if shape else 0)
        rms = np.asarray(feature_rms, dtype=float)
        weights = np.asarray(ridge_weights, dtype=float)
        if rms.shape != (n,) or weights.shape != (n,) or np.any(rms <= 0.0):
            raise ValueError(f"expected {n} positive feature_rms and {n} ridge_weights")
        return cls(weights / rms, bool(shape), dict(free_scale), dict(line_layer), dict(line_scale))

    def raw_mean(self, x: np.ndarray, v7_mean: float, neutral: bool, n_min: float) -> float:
        return float(v7_mean + np.dot(self.coef, design_vector(x, v7_mean, neutral, n_min, self.shape)))

    def forecast(
        self, x: np.ndarray, v7: V7Margin, neutral: bool, line: float | None, n_min: float | None = None
    ) -> MarginForecast:
        """Market-free when ``line`` is None, line-aware otherwise; the single math path."""
        n = float(v7.sample if n_min is None else n_min)
        raw = self.raw_mean(x, v7.mean, neutral, n)
        if line is None:
            mean, spec = raw, self.free_scale
        else:
            mean, spec = line_aware_mean(self.line_layer, raw, line, n), self.line_scale
        return MarginForecast(raw, mean, float(v7.scale) * scale_multiplier(spec, n), float(spec["df"]))


def v9_head(artifact: Mapping[str, Any]) -> MarginHead:
    shape = tuple(artifact["shape_features"])
    if tuple(artifact["feature_names"]) != V8_FEATURE_NAMES or shape not in ((), SHAPE_FEATURE_NAMES):
        raise ValueError("feature names mismatch against the canonical v8 / v9 lists")
    return MarginHead.from_spec(
        feature_rms=artifact["feature_rms"],
        ridge_weights=artifact["ridge_weights"],
        shape=bool(shape),
        free_scale=artifact["scale"],
        line_layer=artifact["line_layer"],
        line_scale=artifact["line_scale"],
    )


def control_heads(
    artifact: Mapping[str, Any], v8_artifact_path: Path | str = V8_ARTIFACT_PATH
) -> dict[str, MarginHead]:
    """``v8`` (served, frozen) and ``v8R`` (same recipe refitted through 2025-26), each with a line layer."""
    served = load_verified_artifact(Path(v8_artifact_path))
    spec = artifact["controls"]["v8"]
    if served["artifact_hash"] != spec["artifact_hash"]:
        raise ValueError("served v8 artifact hash differs from the one this v9 artifact was fitted against")
    refit = artifact["controls"]["v8R"]
    return {
        "v8": MarginHead.from_spec(
            feature_rms=served["feature_rms"],
            ridge_weights=served["ridge_weights"],
            shape=False,
            free_scale={
                "form": "single",
                "multipliers": [served["scale_multiplier"]],
                "df": served["student_t_df"],
            },
            line_layer=spec["line_layer"],
            line_scale=spec["line_scale"],
        ),
        "v8R": MarginHead.from_spec(
            feature_rms=refit["feature_rms"],
            ridge_weights=refit["ridge_weights"],
            shape=False,
            free_scale=refit["scale"],
            line_layer=refit["line_layer"],
            line_scale=refit["line_scale"],
        ),
    }


class NCAABSpreadModelV9:
    """v8's extractor, a refitted head, a closing-line layer and coherent Student-t probabilities."""

    def __init__(self, artifact: Mapping[str, Any], **extractor_kwargs: Any) -> None:
        self.head = v9_head(artifact)
        # Fail closed: the live v7 ``sample`` is not the game count these forms would have been fitted on
        # (equal on only 31% of probe games), and ``diag`` kept none of them.
        specs = (self.head.free_scale, self.head.line_layer, self.head.line_scale)
        if self.head.shape or any(s["form"] == "nmin_bucket" for s in specs):
            raise ValueError("n_min-dependent forms cannot be served from the live v7 sample")
        self.version = str(artifact["model_version"])
        self.league = "NCAAB"
        self.sport = "ncaab"
        self.model_artifact_hash = artifact.get("artifact_hash")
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

    def extract_features(
        self,
        history: Sequence[GameRecord],
        upcoming: Sequence[UpcomingGame],
        *,
        v7_overrides: Mapping[str, V7Margin] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, V7Margin]]:
        return self._v8.extract_features(history, upcoming, v7_overrides=v7_overrides)

    def predict_spreads(
        self, history: Sequence[GameRecord], upcoming: Sequence[UpcomingGame]
    ) -> list[GamePrediction]:
        if not upcoming:
            return []
        feats, v7_by_id = self.extract_features(history, upcoming)
        missing = [g for g in upcoming if str(g.event_id) not in feats]
        fallback = self._v8._fallback.predict_spreads(history, missing) if missing else []
        fallback_by_key = {(p.event_id, p.market_type): p for p in fallback}

        out: list[GamePrediction] = []
        for game in upcoming:
            eid = str(game.event_id)
            if eid not in feats:
                out.extend(
                    fallback_by_key[key]
                    for key in ((game.event_id, "moneyline"), (game.event_id, "spread"))
                    if key in fallback_by_key
                )
                continue
            v7 = v7_by_id[eid]
            line = None if game.spread_away_line is None else float(game.spread_away_line)
            f = self.head.forecast(feats[eid], v7, bool(game.neutral_site), line)
            effective_sd = f.scale * math.sqrt(f.df / (f.df - 2.0))
            sample = int(v7.sample)
            base: GamePredictionBase = {
                "event_id": game.event_id,
                "event_start_utc": game.event_start_utc,
                "league": self.league,
                "away_team": game.away_team,
                "home_team": game.home_team,
                "uncertainty": round(max(0.03, min(0.20, 0.20 - 0.025 * sample)), 4),
                "model_version": self.version,
                "feature_basis": {
                    "v7_mean": round(v7.mean, 3),
                    "v9_residual": round(f.raw_model_mean - v7.mean, 3),
                    "raw_model_margin": round(f.raw_model_mean, 3),
                    "expected_margin": round(f.mean, 3),
                    "effective_margin_sd": round(effective_sd, 3),
                    "margin_scale": round(f.scale, 4),
                    "student_t_df": f.df,
                    "neutral_site": bool(game.neutral_site),
                    "current_season_sample": sample,
                    "history_games": len(history),
                    "margin_engine": "v9",
                },
            }
            inputs: dict[str, object] = {
                "mean": round(f.mean, 3),
                "raw_model_mean": round(f.raw_model_mean, 3),
                "sd": round(effective_sd, 3),
                "scale": round(f.scale, 4),
                "student_t_df": f.df,
                "line": line,
            }
            p_home = max(0.0001, min(0.9999, home_win_probability(f.mean, f.scale, f.df)))
            out.append(
                GamePrediction(
                    market_type="moneyline",
                    line=None,
                    inference_inputs=inputs,
                    probabilities={"home": round(p_home, 6), "away": round(1.0 - p_home, 6)},
                    rationale=f"v9 margin {f.mean:+.2f} (line-free {f.raw_model_mean:+.2f})",
                    **base,
                )
            )
            if line is None:
                continue
            home, away, push = cover_probabilities(f.mean, f.scale, line, f.df)
            out.append(
                GamePrediction(
                    market_type="spread",
                    line=game.spread_away_line,
                    inference_inputs=inputs,
                    probabilities={
                        "away": round(away, 6),
                        "home": round(home, 6),
                        "away_cover": round(away, 6),
                        "home_cover": round(home, 6),
                        "push": round(push, 6),
                    },
                    rationale=f"v9 margin {f.mean:+.2f} (home), scale {f.scale:.2f}.",
                    **base,
                )
            )
        return out

    predict_games = predict_spreads


def ncaab_spread_v9_model(
    artifact_path: Path | str = V9_SPREAD_ARTIFACT_PATH, **extractor_kwargs: Any
) -> NCAABSpreadModelV9:
    """Load the hash-verified research artifact."""
    return NCAABSpreadModelV9(load_verified_artifact(Path(artifact_path)), **extractor_kwargs)
