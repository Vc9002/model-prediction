"""NCAAB total v6.1: a SHADOW challenger that corrects the level and dispersion of ncaab-total-v6.

Shadow only. Never routed, never registered, never imported by serving code. Base model and rollback
target are both ``ncaab-total-v6`` (unchanged). The correction is a pure function of v6's own stored
projection (expected total, effective SD, current-season sample, line), so it can be fitted point in
time, replayed from stored ledger rows, and tested without a serving lane.

``correct_total`` is the single correction used by the fit, the replay, the holdout and the settled
re-check; ``NCAABTotalModelV61`` applies the same function to live v6 predictions, so train and serve
share one code path. The method, the fitted parameters and the result are in
``outputs/ncaab/total_v6_1_challenger/REPORT.md``.

Accuracy is the only frame: the correction is judged on total MAE, bias, RMSE, the density log score
of the total and the Brier / log loss / calibration of the stated over-under probability.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .base import GamePrediction
from .basketball import UpcomingGame
from .ncaab_spread_v6 import load_verified_artifact
from .ncaab_total_v6 import ARTIFACT_PATH as V6_ARTIFACT_PATH
from .ncaab_total_v6 import NCAABTotalModelV6, _normal_cdf

_logger = logging.getLogger(__name__)

NCAAB_TOTAL_V6_1_VERSION = "ncaab-total-v6.1"
BASE_MODEL_ID = "ncaab-total-v6"
V6_WIDENING = 0.40  # the constant in ncaab_total_v6.py's effective_total_sd credibility widening
DEFAULT_BUCKET_EDGES: tuple[int, ...] = (5, 10, 20)  # lower bounds of buckets 1..3: 0-4, 5-9, 10-19, 20+
ARTIFACT_PATH = (
    Path(__file__).resolve().parents[3] / "config" / "models" / "research" / "ncaab-total-v6.1.json"
)


@dataclass(frozen=True)
class TotalCorrectionParams:
    """Frozen correction parameters; ``a``, ``k`` and ``w`` hold one value per sample bucket."""

    credibility_constant: float
    bucket_edges: tuple[int, ...]
    a: tuple[float, ...]
    k: tuple[float, ...]
    w: tuple[float, ...]
    k_ou: float | None = None
    v6_widening: float = V6_WIDENING

    def __post_init__(self) -> None:
        n = len(self.bucket_edges) + 1
        if not (len(self.a) == len(self.k) == len(self.w) == n):
            raise ValueError(
                f"a, k, w need one value per bucket ({n}); got {len(self.a)}/{len(self.k)}/{len(self.w)}"
            )
        if list(self.bucket_edges) != sorted(set(self.bucket_edges)):
            raise ValueError(f"bucket_edges must be strictly increasing: {self.bucket_edges}")

    @classmethod
    def identity(
        cls,
        credibility_constant: float,
        bucket_edges: tuple[int, ...] = DEFAULT_BUCKET_EDGES,
        v6_widening: float = V6_WIDENING,
    ) -> TotalCorrectionParams:
        n = len(bucket_edges) + 1
        return cls(
            credibility_constant=credibility_constant,
            bucket_edges=bucket_edges,
            a=(0.0,) * n,
            k=(1.0,) * n,
            w=(v6_widening,) * n,
            k_ou=None,
            v6_widening=v6_widening,
        )

    def with_scalars(
        self, *, a: float | None = None, k: float | None = None, w: float | None = None
    ) -> TotalCorrectionParams:
        n = len(self.bucket_edges) + 1
        return replace(
            self,
            a=self.a if a is None else (a,) * n,
            k=self.k if k is None else (k,) * n,
            w=self.w if w is None else (w,) * n,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "credibility_constant": self.credibility_constant,
            "bucket_edges": list(self.bucket_edges),
            "a": list(self.a),
            "k": list(self.k),
            "w": list(self.w),
            "k_ou": self.k_ou,
            "v6_widening": self.v6_widening,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TotalCorrectionParams:
        k_ou = payload.get("k_ou")
        return cls(
            credibility_constant=float(payload["credibility_constant"]),
            bucket_edges=tuple(int(e) for e in payload["bucket_edges"]),
            a=tuple(float(x) for x in payload["a"]),
            k=tuple(float(x) for x in payload["k"]),
            w=tuple(float(x) for x in payload["w"]),
            k_ou=None if k_ou is None else float(k_ou),
            v6_widening=float(payload.get("v6_widening", V6_WIDENING)),
        )


@dataclass(frozen=True)
class CorrectedTotal:
    mean: float
    density_sd: float
    ou_sd: float
    p_over: float
    p_under: float
    p_push: float


def bucket_index(sample: float, edges: Sequence[int]) -> int:
    """Index of the sample bucket: the number of edges at or below the sample."""
    return sum(1 for edge in edges if sample >= edge)


def credibility(sample: float, credibility_constant: float) -> tuple[float, float]:
    """(z, drag): z = s / (s + K) and drag = K / (s + K), computed from the sample, never from v6's z."""
    denom = float(sample) + credibility_constant
    return float(sample) / denom, credibility_constant / denom


def over_under_probabilities(line: float | None, mean: float, sd: float) -> tuple[float, float, float]:
    """(over, under, push) under Normal(mean, sd) with v6's push rule and clipping."""
    target = mean if line is None else float(line)
    if line is not None and float(line).is_integer():
        over = 1.0 - _normal_cdf(target + 0.5, mean, sd)
        under = _normal_cdf(target - 0.5, mean, sd)
    else:
        over = 1.0 - _normal_cdf(target, mean, sd)
        under = 1.0 - over
    push = max(0.0, 1.0 - over - under)
    return (
        max(0.0001, min(0.9999, over)),
        max(0.0001, min(0.9999, under)),
        push,
    )


def correct_total(
    expected_total: float,
    effective_total_sd: float,
    current_season_sample: float,
    line: float | None,
    params: TotalCorrectionParams,
) -> CorrectedTotal:
    """Apply the pinned level and dispersion correction to one v6 projection.

    mean       mu' = E + z * a_b          (the level acts on v6's raw total through z)
    density    S'  = S_base * k * (1 + w * drag),  S_base = S / (1 + 0.40 * drag)
    over-under S_ou = S' (no k_ou) or S * k_ou
    With identity parameters (a = 0, k = 1, w = 0.40, k_ou None) this returns v6's own probability.
    """
    z, drag = credibility(current_season_sample, params.credibility_constant)
    b = bucket_index(current_season_sample, params.bucket_edges)
    mean = float(expected_total) + z * params.a[b]
    s_base = float(effective_total_sd) / (1.0 + params.v6_widening * drag)
    density_sd = s_base * params.k[b] * (1.0 + params.w[b] * drag)
    ou_sd = density_sd if params.k_ou is None else float(effective_total_sd) * params.k_ou
    over, under, push = over_under_probabilities(line, mean, ou_sd)
    return CorrectedTotal(
        mean=mean, density_sd=density_sd, ou_sd=ou_sd, p_over=over, p_under=under, p_push=push
    )


class NCAABTotalModelV61:
    """Shadow wrapper: v6's predictions with ``correct_total`` applied, returned as ncaab-total-v6.1."""

    def __init__(
        self,
        base: NCAABTotalModelV6,
        params: TotalCorrectionParams,
        version: str = NCAAB_TOTAL_V6_1_VERSION,
        artifact_hash: str = "",
    ) -> None:
        self.base = base
        self.params = params
        self.version = version
        self.model_artifact_hash = artifact_hash
        self.league = base.league
        self.sport = base.sport

    def predict_totals(
        self, history: Sequence[Any], upcoming: Sequence[UpcomingGame]
    ) -> list[GamePrediction]:
        out: list[GamePrediction] = []
        for pred in self.base.predict_totals(history, upcoming):
            inputs = dict(pred.inference_inputs or {})
            base_mean = float(inputs["mean"])  # type: ignore[arg-type]
            base_sd = float(inputs["sd"])  # type: ignore[arg-type]
            sample = int(pred.feature_basis["current_season_sample"])  # type: ignore[call-overload]
            corrected = correct_total(base_mean, base_sd, sample, pred.line, self.params)
            inputs.update(
                {
                    "base_mean": round(base_mean, 2),
                    "base_sd": round(base_sd, 2),
                    "mean": round(corrected.mean, 2),
                    "sd": round(corrected.density_sd, 2),
                    "ou_sd": round(corrected.ou_sd, 2),
                }
            )
            out.append(
                replace(
                    pred,
                    model_version=self.version,
                    inference_inputs=inputs,
                    probabilities={
                        "over": round(corrected.p_over, 6),
                        "under": round(corrected.p_under, 6),
                        "push": round(corrected.p_push, 6),
                    },
                    rationale=(
                        f"v6.1 total {corrected.mean:.1f} (v6 {base_mean:.1f}), "
                        f"density sd {corrected.density_sd:.1f}, over-under sd {corrected.ou_sd:.1f}."
                    ),
                )
            )
        return out

    predict_games = predict_totals


def ncaab_total_v6_1_model(
    artifact_path: Path | str = ARTIFACT_PATH,
    base_artifact_path: Path | str = V6_ARTIFACT_PATH,
) -> NCAABTotalModelV61:
    """Shadow factory. Fails closed on any hash mismatch: the v6.1 artifact, the v6 artifact, or the
    v6 hash that the v6.1 artifact was fitted against. Never called by serving code."""
    artifact = load_verified_artifact(artifact_path)
    base_artifact = load_verified_artifact(base_artifact_path)
    if str(artifact.get("base_model")) != BASE_MODEL_ID:
        raise ValueError(
            f"{artifact_path}: base_model {artifact.get('base_model')!r} is not {BASE_MODEL_ID!r}"
        )
    if str(artifact.get("base_artifact_hash")) != str(base_artifact["artifact_hash"]):
        raise ValueError(
            f"{artifact_path}: base_artifact_hash {str(artifact.get('base_artifact_hash'))[:12]} does not match "
            f"the v6 artifact {str(base_artifact['artifact_hash'])[:12]}"
        )
    params = TotalCorrectionParams.from_dict(artifact["params"])
    if params.credibility_constant != float(base_artifact["credibility_constant"]):
        raise ValueError(f"{artifact_path}: credibility_constant differs from the v6 artifact")
    base = NCAABTotalModelV6.from_artifact(base_artifact)
    base.model_artifact_hash = str(base_artifact["artifact_hash"])
    return NCAABTotalModelV61(
        base,
        params,
        version=str(artifact.get("model_version", NCAAB_TOTAL_V6_1_VERSION)),
        artifact_hash=str(artifact["artifact_hash"]),
    )


__all__ = [
    "BASE_MODEL_ID",
    "DEFAULT_BUCKET_EDGES",
    "NCAAB_TOTAL_V6_1_VERSION",
    "V6_WIDENING",
    "CorrectedTotal",
    "NCAABTotalModelV61",
    "TotalCorrectionParams",
    "bucket_index",
    "correct_total",
    "credibility",
    "ncaab_total_v6_1_model",
    "over_under_probabilities",
]
