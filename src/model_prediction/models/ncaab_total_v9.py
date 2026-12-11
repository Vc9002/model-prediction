"""NCAAB game total model v9 (research only: paper challenger at most, never the serving champion).

Composition, not a new feature set:

- Market-free mean: the v7 extractor and v7 ridge core (``NCAABTotalModelV7``), plus whichever extras
  passed the pre-fixed kill rules in ``scripts/ncaab_research/eval_total_v9.py diag`` (in-season league
  level tracker, early prior anchor, boosted residual). The artifact says which are on.
- Line-aware mean: the closing-line layer that ``diag`` kept (constant weight, weight linear in
  ``early_w``, or a v8-style residual ridge).
- One constant Student-t scale fitted on out-of-fold negative log likelihood only.

``raw_model_mean`` never depends on the line; ``mean`` does when a line is given. Non-D1 games fall back to
``ncaab-total-v6``. All prediction math lives here so the batch evaluation and live paths cannot differ.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..domain import parse_utc
from ..features.base import GameRecord
from ..features.ncaab_player_availability import ncaab_season_year
from .base import GamePrediction, GamePredictionBase
from .basketball import UpcomingGame
from .ncaab_spread_v6 import _is_integer_line, _student_t_cdf, load_verified_artifact
from .ncaab_spread_v8 import _et_day_str
from .ncaab_total_v7 import V7_TOTAL_FEATURE_NAMES, NCAABTotalModelV7
from .ncaab_total_v8 import V8_STAGE2_FEATURE_NAMES, build_stage2_vector

_REPO_ROOT = Path(__file__).resolve().parents[3]
V9_TOTAL_ARTIFACT_PATH = _REPO_ROOT / "config" / "models" / "research" / "ncaab-total-v9.json"
NCAAB_TOTAL_V9_VERSION = "ncaab-total-v9"
STUDENT_T_DF = 18.0
LINE_FORMS = ("constant", "early_linear", "residual_ridge")

PackT = tuple[float, np.ndarray, float, float, float]  # anchor, features, early_w, par3_sum, n_min


def league_level(target_day: str, days: Sequence[str], residuals: Sequence[float], k: float) -> float:
    """This season's mean (actual - market-free mean), shrunk by n/(n+k).

    Only games whose Eastern day is strictly before ``target_day`` count: a same-day earlier tip is excluded.
    """
    prior = [float(r) for d, r in zip(days, residuals, strict=True) if d < target_day]
    return sum(prior) / (len(prior) + float(k)) if prior else 0.0


def early_linear_weight(params: Mapping[str, Any], early_w: float | np.ndarray) -> Any:
    """Line-layer weight on the model: ``clip(a + b * early_w, 0, 1)``; ``early_w = 1/(1 + n_min/8)``."""
    return np.clip(float(params["a"]) + float(params["b"]) * early_w, 0.0, 1.0)


def line_aware_mean(
    form: str,
    params: Mapping[str, Any],
    mu_mf: float,
    total_line: float,
    anchor: float,
    x_raw: np.ndarray,
    early_w: float,
) -> float:
    """Combine the market-free mean with the line under the artifact's line form."""
    lt = float(total_line)
    if form == "constant":
        return lt + float(params["w"]) * (mu_mf - lt)
    if form == "early_linear":
        return lt + float(early_linear_weight(params, early_w)) * (mu_mf - lt)
    if form == "residual_ridge":
        x2 = build_stage2_vector(anchor, x_raw, mu_mf, lt)
        means = np.asarray(params["feature_means"], dtype=float)
        scales = np.asarray(params["feature_scales"], dtype=float)
        coef = np.asarray(params["ridge_weights"], dtype=float)
        x2 = np.where(np.isnan(x2), means, x2)
        return lt + float(params["intercept"]) + float(np.dot(coef / scales, x2 - means))
    raise ValueError(f"unknown line form {form!r}")


def over_under_probs(mean: float, scale: float, total_line: float, df: float) -> tuple[float, float, float]:
    """``(over, under, push)``; an integer line gives the exact-total mass to neither side."""
    lt = float(total_line)
    if _is_integer_line(lt):
        over = 1.0 - _student_t_cdf(lt + 0.5, mean, scale, df=df)
        under = _student_t_cdf(lt - 0.5, mean, scale, df=df)
    else:
        over = 1.0 - _student_t_cdf(lt, mean, scale, df=df)
        under = 1.0 - over
    return over, under, max(0.0, 1.0 - over - under)


class NCAABTotalModelV9:
    """v7 ridge core, surviving extras, one line layer and one Student-t scale."""

    def __init__(
        self,
        *,
        feature_means: Sequence[float] | None = None,
        feature_scales: Sequence[float] | None = None,
        ridge_weights: Sequence[float] | None = None,
        intercept: float = 0.0,
        line_form: str = "constant",
        line_params: Mapping[str, Any] | None = None,
        scale: float = 17.0,
        student_t_df: float = STUDENT_T_DF,
        tracker_k: float | None = None,
        early_prior_anchor: bool = False,
        hgb_trees: Mapping[str, Any] | None = None,
        hgb_weight: float = 0.0,
        version: str = NCAAB_TOTAL_V9_VERSION,
        **extractor_kwargs: Any,
    ) -> None:
        if line_form not in LINE_FORMS:
            raise ValueError(f"unknown line form {line_form!r}")
        if scale <= 0.0:
            raise ValueError("scale must be strictly positive")
        self.line_form = line_form
        self.line_params = dict(line_params or {"w": 0.0})
        if (
            line_form == "residual_ridge"
            and tuple(self.line_params["feature_names"]) != V8_STAGE2_FEATURE_NAMES
        ):
            raise ValueError("residual ridge feature_names mismatch")
        self.scale = float(scale)
        self.student_t_df = float(student_t_df)
        self.tracker_k = None if tracker_k is None else float(tracker_k)
        self.version = version
        self.league = "NCAAB"
        self.sport = "ncaab"
        self.model_artifact_hash: str | None = None
        self._core = NCAABTotalModelV7(
            feature_means=feature_means,
            feature_scales=feature_scales,
            ridge_weights=ridge_weights,
            intercept=intercept,
            early_prior_anchor=early_prior_anchor,
            hgb_trees=hgb_trees,
            hgb_weight=hgb_weight,
            version=version,
            **extractor_kwargs,
        )

    @classmethod
    def from_artifact(cls, artifact: Mapping[str, Any], **extractor_kwargs: Any) -> NCAABTotalModelV9:
        if tuple(artifact["feature_names"]) != V7_TOTAL_FEATURE_NAMES:
            raise ValueError("feature_names mismatch against V7_TOTAL_FEATURE_NAMES")
        model = cls(
            feature_means=artifact["feature_means"],
            feature_scales=artifact["feature_scales"],
            ridge_weights=artifact["ridge_weights"],
            intercept=float(artifact["intercept"]),
            line_form=str(artifact["line_form"]),
            line_params=artifact["line_params"],
            scale=float(artifact["scale"]),
            student_t_df=float(artifact["student_t_df"]),
            tracker_k=artifact["tracker_k"],
            early_prior_anchor=bool(artifact["early_prior_anchor"]),
            hgb_trees=artifact["hgb_trees"],
            hgb_weight=float(artifact["hgb_weight"]),
            version=str(artifact["model_version"]),
            **extractor_kwargs,
        )
        if "artifact_hash" in artifact:
            model.model_artifact_hash = str(artifact["artifact_hash"])
        return model

    @property
    def feeds(self) -> Any:
        return self._core._feeds

    def extract_features(
        self, history: Sequence[GameRecord], upcoming: Sequence[UpcomingGame]
    ) -> dict[str, PackT]:
        return self._core.extract_features(history, upcoming)

    def core_mean(self, pack: PackT) -> float:
        anchor, x_raw, early_w, par3_sum, _ = pack
        return self._core.predict_mu_and_scale(anchor, x_raw, early_w, par3_sum)[0]

    def predict_from_pack(
        self, pack: PackT, total_line: float | None, level: float = 0.0
    ) -> tuple[float, float]:
        """``(mean, raw_model_mean)``; the single math path for batch evaluation and live serving."""
        anchor, x_raw, early_w, _, _ = pack
        raw = self.core_mean(pack) + level
        if total_line is None:
            return raw, raw
        mean = line_aware_mean(self.line_form, self.line_params, raw, total_line, anchor, x_raw, early_w)
        return mean, raw

    def _neutral(self, game: GameRecord) -> bool:
        stats = self.feeds.get_stats(game.event_id)
        return bool(stats.neutral_site) if stats is not None else False

    def season_levels(
        self, history: Sequence[GameRecord], upcoming: Sequence[UpcomingGame]
    ) -> dict[str, float]:
        """Tracker level per upcoming event id (empty when the tracker is off)."""
        if self.tracker_k is None or not upcoming:
            return {}
        archived = {g.event_id for g in self._core._archive.games}
        merged = list(self._core._archive.games) + [g for g in history if g.event_id not in archived]
        targets: dict[int, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for u in upcoming:
            start = parse_utc(u.event_start_utc)
            targets[ncaab_season_year(start)][_et_day_str(start)].append(str(u.event_id))

        out: dict[str, float] = {}
        for season, by_day in targets.items():
            last_day = max(by_day)
            done = [
                g for g in merged if ncaab_season_year(g.start) == season and _et_day_str(g.start) < last_day
            ]
            past = [
                UpcomingGame(
                    event_id=g.event_id,
                    event_start_utc=g.event_start_utc,
                    away_team=g.away_team,
                    home_team=g.home_team,
                    league="NCAAB",
                    neutral_site=self._neutral(g),
                )
                for g in done
            ]
            packs = self.extract_features(history, past)
            days: list[str] = []
            resid: list[float] = []
            for g in done:
                pack = packs.get(str(g.event_id))
                if pack is not None:
                    days.append(_et_day_str(g.start))
                    resid.append(g.home_score + g.away_score - self.core_mean(pack))
            for day, ids in by_day.items():
                level = league_level(day, days, resid, self.tracker_k)
                out.update(dict.fromkeys(ids, level))
        return out

    def predict_totals(
        self, history: Sequence[GameRecord], upcoming: Sequence[UpcomingGame]
    ) -> list[GamePrediction]:
        if not upcoming:
            return []
        packs = self.extract_features(history, upcoming)
        missing = [g for g in upcoming if str(g.event_id) not in packs]
        fallback = self._core._get_fallback().predict_totals(history, missing) if missing else []
        fallback_by_id = {str(p.event_id): p for p in fallback}
        levels = self.season_levels(history, upcoming)

        out: list[GamePrediction] = []
        effective_sd = self.scale * math.sqrt(self.student_t_df / (self.student_t_df - 2.0))
        for game in upcoming:
            eid = str(game.event_id)
            pack = packs.get(eid)
            if pack is None:
                if eid in fallback_by_id:
                    out.append(fallback_by_id[eid])
                continue
            level = levels.get(eid, 0.0)
            mean, raw = self.predict_from_pack(pack, game.total_line, level)
            target = game.total_line if game.total_line is not None else mean
            over, under, push = over_under_probs(mean, self.scale, target, self.student_t_df)
            if game.total_line is None:  # the model's own mean is not a line: no push mass
                under, push = 1.0 - over, 0.0
            sample = int(pack[4])
            base: GamePredictionBase = {
                "event_id": game.event_id,
                "event_start_utc": game.event_start_utc,
                "league": self.league,
                "away_team": game.away_team,
                "home_team": game.home_team,
                "uncertainty": round(max(0.03, min(0.20, 0.20 - 0.02 * sample)), 4),
                "model_version": self.version,
                "feature_basis": {
                    "anchor_total": round(pack[0], 2),
                    "raw_model_total": round(raw, 2),
                    "expected_total": round(mean, 2),
                    "league_level": round(level, 3),
                    "line_form": self.line_form,
                    "scale": round(self.scale, 3),
                    "effective_total_sd": round(effective_sd, 2),
                    "student_t_df": self.student_t_df,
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
                        "mean": round(mean, 2),
                        "sd": round(effective_sd, 2),
                        "scale": round(self.scale, 3),
                        "student_t_df": self.student_t_df,
                        "line": game.total_line,
                        "raw_model_mean": round(raw, 2),
                    },
                    probabilities={
                        "over": round(max(0.0001, min(0.9999, over)), 6),
                        "under": round(max(0.0001, min(0.9999, under)), 6),
                        "push": round(push, 6),
                    },
                    rationale=f"Total {mean:.1f} (line-free {raw:.1f}, t scale {self.scale:.1f}).",
                    **base,
                )
            )
        return out

    predict_games = predict_totals


def ncaab_total_v9_model(**extractor_kwargs: Any) -> NCAABTotalModelV9:
    """Load the hash-verified research artifact."""
    return NCAABTotalModelV9.from_artifact(load_verified_artifact(V9_TOTAL_ARTIFACT_PATH), **extractor_kwargs)
