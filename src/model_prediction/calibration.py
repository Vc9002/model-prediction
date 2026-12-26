from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class CalibrationMetadata:
    calibration_method: str
    calibration_version: str
    base_model_version: str
    training_window_start: str | None
    training_window_end: str | None
    sample_size: int
    artifact_hash: str


class Calibrator(Protocol):
    metadata: CalibrationMetadata

    def transform(self, probability: float) -> float: ...


class IdentityCalibrator:
    def __init__(self, base_model_version: str, version: str = "identity-v1") -> None:
        raw = {
            "method": "identity",
            "version": version,
            "base_model_version": base_model_version,
        }
        artifact_hash = hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()
        self.metadata = CalibrationMetadata(
            "identity", version, base_model_version, None, None, 0, artifact_hash
        )

    def transform(self, probability: float) -> float:
        if not math.isfinite(probability):
            return 0.5
        return max(0.0, min(1.0, probability))


class FixedPlattCalibrator:
    """Immutable research calibrator loaded from a versioned JSON artifact."""

    def __init__(self, artifact_path: str | Path) -> None:
        raw = json.loads(Path(artifact_path).read_text(encoding="utf-8"))
        canonical = {key: value for key, value in raw.items() if key != "artifact_hash"}
        actual_hash = hashlib.sha256(
            json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if actual_hash != raw["artifact_hash"]:
            raise ValueError("calibration artifact hash mismatch")
        if raw["calibration_method"] != "platt":
            raise ValueError("fixed calibrator requires platt method")
        self.intercept = float(raw["intercept"])
        self.slope = float(raw["slope"])
        self.metadata = CalibrationMetadata(
            "platt",
            raw["calibration_version"],
            raw["base_model_version"],
            raw["training_window_start"],
            raw["training_window_end"],
            int(raw["sample_size"]),
            raw["artifact_hash"],
        )

    def transform(self, probability: float) -> float:
        if not math.isfinite(probability):
            return 0.5
        clamped_input = max(0.0, min(1.0, probability))
        clipped = min(1 - 1e-12, max(1e-12, clamped_input))
        logit = math.log(clipped / (1 - clipped))
        z = -(self.intercept + self.slope * logit)
        z_clamped = max(-50.0, min(50.0, z))
        prob = 1 / (1 + math.exp(z_clamped))
        return min(1.0 - 1e-12, max(1e-12, prob))


class TrainablePlattCalibrator:
    """Platt scaling fit on a rolling holdout of settled outcomes."""

    def __init__(self, intercept: float, slope: float, metadata: CalibrationMetadata) -> None:
        self.intercept = intercept
        self.slope = slope
        self.metadata = metadata

    @classmethod
    def fit(
        cls,
        probabilities: Sequence[float],
        outcomes: Sequence[int],
        base_model_version: str,
        version: str = "platt-rolling-v1",
        minimum_sample: int = 100,
    ) -> TrainablePlattCalibrator | IdentityCalibrator:
        if len(probabilities) != len(outcomes):
            raise ValueError("probabilities and outcomes must have equal length")
        if len(probabilities) < minimum_sample:
            return IdentityCalibrator(base_model_version, f"{version}-identity-fallback")
        clipped = [min(1 - 1e-9, max(1e-9, p)) for p in probabilities]
        intercept, slope = _logistic_calibration(clipped, list(outcomes))
        if intercept is None or slope is None:
            return IdentityCalibrator(base_model_version, f"{version}-identity-fallback")
        raw = {
            "method": "platt",
            "version": version,
            "base_model_version": base_model_version,
            "intercept": intercept,
            "slope": slope,
            "sample_size": len(probabilities),
        }
        artifact_hash = hashlib.sha256(
            json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        metadata = CalibrationMetadata(
            "platt", version, base_model_version, None, None, len(probabilities), artifact_hash
        )
        return cls(intercept, slope, metadata)

    def transform(self, probability: float) -> float:
        if not math.isfinite(probability):
            return 0.5
        clamped_input = max(0.0, min(1.0, probability))
        clipped = min(1 - 1e-12, max(1e-12, clamped_input))
        logit = math.log(clipped / (1 - clipped))
        z = -(self.intercept + self.slope * logit)
        z_clamped = max(-50.0, min(50.0, z))
        prob = 1 / (1 + math.exp(z_clamped))
        return min(1.0 - 1e-12, max(1e-12, prob))


class IsotonicCalibrator:
    """Isotonic regression via pool-adjacent-violators, with linear interpolation."""

    def __init__(self, thresholds: list[float], values: list[float], metadata: CalibrationMetadata) -> None:
        self.thresholds = thresholds
        self.values = values
        self.metadata = metadata

    @classmethod
    def fit(
        cls,
        probabilities: Sequence[float],
        outcomes: Sequence[int],
        base_model_version: str,
        version: str = "isotonic-rolling-v1",
        minimum_sample: int = 200,
    ) -> IsotonicCalibrator | IdentityCalibrator:
        if len(probabilities) != len(outcomes):
            raise ValueError("probabilities and outcomes must have equal length")
        if len(probabilities) < minimum_sample:
            return IdentityCalibrator(base_model_version, f"{version}-identity-fallback")
        pairs = sorted(zip(probabilities, outcomes, strict=True))
        # Pool adjacent violators.
        blocks: list[list[float]] = [[float(y), 1.0, p] for p, y in pairs]  # [sum, weight, x]
        merged: list[list[float]] = []
        for block in blocks:
            merged.append(block)
            while len(merged) > 1 and merged[-2][0] / merged[-2][1] > merged[-1][0] / merged[-1][1]:
                last = merged.pop()
                merged[-1][0] += last[0]
                merged[-1][1] += last[1]
                merged[-1][2] = last[2]  # right edge of the pooled block
        thresholds = [block[2] for block in merged]
        values = [block[0] / block[1] for block in merged]
        raw = {
            "method": "isotonic",
            "version": version,
            "base_model_version": base_model_version,
            "sample_size": len(probabilities),
            "blocks": len(merged),
        }
        artifact_hash = hashlib.sha256(
            json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        metadata = CalibrationMetadata(
            "isotonic", version, base_model_version, None, None, len(probabilities), artifact_hash
        )
        return cls(thresholds, values, metadata)

    def transform(self, probability: float) -> float:
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            return 0.5
        if not self.thresholds:
            return min(1.0 - 1e-12, max(1e-12, probability))
        if probability <= self.thresholds[0]:
            val = self.values[0]
        elif probability >= self.thresholds[-1]:
            val = self.values[-1]
        else:
            val = self.values[-1]
            for index in range(1, len(self.thresholds)):
                if probability <= self.thresholds[index]:
                    left, right = self.thresholds[index - 1], self.thresholds[index]
                    weight = (probability - left) / (right - left) if right > left else 0.0
                    val = self.values[index - 1] + weight * (self.values[index] - self.values[index - 1])
                    break
        return min(1.0 - 1e-12, max(1e-12, val))


class TemperatureCalibrator:
    """Temperature scaling: p_cal = sigmoid(logit(p) / T).

    T < 1 SHARPENS (amplifies logits, fixes underconfidence, measured
    slope > 1); T > 1 SOFTENS (shrinks logits, fixes overconfidence,
    measured slope < 1). Fitted by grid search minimizing log-loss on the
    provided (validation) predictions. Follows the same
    fit/fail-closed-to-identity contract as the Platt and isotonic
    calibrators. First validated use: WNBA v4 (2026-08-17 holdout test --
    Brier 0.214138 -> 0.212096, the first challenger of the v9 cycle to
    clear the -0.002 magnitude bar).
    """

    TEMPERATURE_GRID = (0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.7, 2.0, 2.5, 3.0)

    def __init__(self, temperature: float, metadata: CalibrationMetadata) -> None:
        self.temperature = temperature
        self.metadata = metadata

    @classmethod
    def fit(
        cls,
        probabilities: Sequence[float],
        outcomes: Sequence[int],
        base_model_version: str,
        version: str = "temperature-rolling-v1",
        minimum_sample: int = 100,
    ) -> TemperatureCalibrator | IdentityCalibrator:
        if len(probabilities) != len(outcomes):
            raise ValueError("probabilities and outcomes must have equal length")
        if len(probabilities) < minimum_sample:
            return IdentityCalibrator(base_model_version, f"{version}-identity-fallback")
        clipped = [min(1 - 1e-9, max(1e-9, p)) for p in probabilities]
        logits = [math.log(p / (1 - p)) for p in clipped]
        best_t, best_loss = 1.0, float("inf")
        for t in cls.TEMPERATURE_GRID:
            loss = 0.0
            for z, y in zip(logits, outcomes, strict=True):
                p = min(1 - 1e-9, max(1e-9, 1.0 / (1.0 + math.exp(-z / t))))
                loss += -(y * math.log(p) + (1 - y) * math.log(1 - p))
            if loss < best_loss:
                best_loss, best_t = loss, t
        raw = {
            "method": "temperature",
            "version": version,
            "base_model_version": base_model_version,
            "temperature": best_t,
            "sample_size": len(probabilities),
        }
        artifact_hash = hashlib.sha256(
            json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        metadata = CalibrationMetadata(
            "temperature", version, base_model_version, None, None, len(probabilities), artifact_hash
        )
        return cls(best_t, metadata)

    def transform(self, probability: float) -> float:
        if not math.isfinite(probability):
            return 0.5
        clamped_input = max(0.0, min(1.0, probability))
        clipped = min(1 - 1e-12, max(1e-12, clamped_input))
        logit = math.log(clipped / (1 - clipped))
        z = -logit / self.temperature
        z_clamped = max(-50.0, min(50.0, z))
        prob = 1 / (1 + math.exp(z_clamped))
        return min(1.0 - 1e-12, max(1e-12, prob))


class BetaCalibrator:
    """Canonical Beta calibration (Kull, Silva Filho, Flach 2017).

    Maps probability p to calibrated probability p_cal via bivariate logistic regression:
        z = a * ln(p) - b * ln(1 - p) + c
        p_cal = 1 / (1 + exp(-z))

    Parameters a > 0, b > 0, c in Real.
    Identity mapping: a = 1, b = 1, c = 0 gives p_cal == p.
    """

    def __init__(self, a: float, b: float, c: float, metadata: CalibrationMetadata) -> None:
        self.a = float(a)
        self.b = float(b)
        self.c = float(c)
        self.metadata = metadata

    @classmethod
    def fit(
        cls,
        probabilities: Sequence[float],
        outcomes: Sequence[int],
        base_model_version: str,
        version: str = "beta-kull-v1",
        minimum_sample: int = 50,
    ) -> BetaCalibrator | IdentityCalibrator:
        if len(probabilities) != len(outcomes):
            raise ValueError("probabilities and outcomes must have equal length")
        if len(probabilities) < minimum_sample:
            return IdentityCalibrator(base_model_version, f"{version}-identity-fallback")

        from scipy.optimize import minimize

        clipped = [min(1.0 - 1e-9, max(1e-9, float(p))) for p in probabilities]
        outcomes_f = [float(y) for y in outcomes]
        n = len(clipped)

        log_p = [math.log(p) for p in clipped]
        log_1mp = [math.log(1.0 - p) for p in clipped]
        samples = list(zip(log_p, log_1mp, outcomes_f, strict=True))
        exp, log, p_max = math.exp, math.log, 1.0 - 1e-12

        # The optimizer calls this hundreds of times over every row, so the clamps are plain comparisons, not
        # min/max calls. ``not z < 50.0`` sends NaN where ``min(50.0, z)`` did. Keep the result bit-for-bit:
        # numpy's exp and log round differently, which would move the fitted parameters.
        def loss(params: Any) -> float:
            a, b, c = float(params[0]), float(params[1]), float(params[2])
            if a <= 0 or b <= 0:
                return 1e12
            total_ll = 0.0
            for lp, l1mp, y in samples:
                z = a * lp - b * l1mp + c
                if not z < 50.0:
                    z = 50.0
                elif not z > -50.0:
                    z = -50.0
                p_cal = 1.0 / (1.0 + exp(-z))
                if not p_cal > 1e-12:
                    p_cal = 1e-12
                elif not p_cal < p_max:
                    p_cal = p_max
                if y == 1.0:
                    total_ll -= log(p_cal)
                elif y == 0.0:
                    total_ll -= log(1.0 - p_cal)
                else:
                    total_ll += -(y * log(p_cal) + (1.0 - y) * log(1.0 - p_cal))
            reg = 1e-4 * ((a - 1.0) ** 2 + (b - 1.0) ** 2 + c**2)
            return float((total_ll / n) + reg)

        result = minimize(
            loss,
            x0=np.array([1.0, 1.0, 0.0]),
            method="L-BFGS-B",
            bounds=[(1e-4, 50.0), (1e-4, 50.0), (-50.0, 50.0)],
        )
        if not result.success:
            result = minimize(
                loss,
                x0=np.array([1.0, 1.0, 0.0]),
                method="Nelder-Mead",
                options={"maxiter": 500},
            )

        a, b, c = float(result.x[0]), float(result.x[1]), float(result.x[2])
        raw = {
            "method": "beta_kull",
            "version": version,
            "base_model_version": base_model_version,
            "a": round(a, 6),
            "b": round(b, 6),
            "c": round(c, 6),
            "sample_size": len(probabilities),
        }
        artifact_hash = hashlib.sha256(
            json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        metadata = CalibrationMetadata(
            "beta", version, base_model_version, None, None, len(probabilities), artifact_hash
        )
        return cls(a, b, c, metadata)

    def transform(self, probability: float) -> float:
        if not math.isfinite(probability):
            return 0.5
        clamped_input = max(0.0, min(1.0, float(probability)))
        p = min(1.0 - 1e-12, max(1e-12, clamped_input))
        z = self.a * math.log(p) - self.b * math.log1p(-p) + self.c
        z_clamped = max(-50.0, min(50.0, z))
        prob = 1.0 / (1.0 + math.exp(-z_clamped))
        return min(1.0 - 1e-12, max(1e-12, prob))


def run_calibration_tournament(
    probabilities: Sequence[float],
    outcomes: Sequence[int],
    base_model_version: str,
    n_splits: int = 5,
    minimum_sample: int = 50,
    temporal: bool = True,
    best_oof_when_none_valid: bool = False,
) -> dict[str, Any]:
    """Run an Out-Of-Fold tournament across 5 calibration methods:
    1. Identity
    2. Temperature
    3. Platt
    4. Beta (Kull et al. 2017)
    5. Isotonic

    Evaluates out-of-fold log loss, Brier score, ECE, calibration slope and intercept,
    and returns the winning calibrator fit on the full dataset. When temporal=True,
    uses an expanding-window time-series split to eliminate future lookahead bias.
    """
    n = len(probabilities)
    if n < minimum_sample:
        champ = IdentityCalibrator(base_model_version, "tournament-identity-fallback")
        return {
            "status": "insufficient_sample",
            "sample_size": n,
            "champion_method": "identity",
            "champion_calibrator": champ,
            "methods": {},
        }

    probs_arr = np.array(probabilities, dtype=float)
    outs_arr = np.array(outcomes, dtype=int)

    oof_preds: dict[str, list[float]] = {
        "identity": [float(p) for p in probabilities],
        "temperature": [float(p) for p in probabilities],
        "platt": [float(p) for p in probabilities],
        "beta": [float(p) for p in probabilities],
        "isotonic": [float(p) for p in probabilities],
    }

    if temporal and n >= minimum_sample:
        # Time-series expanding window: evaluate on chunk k using strictly prior chunks 0..k-1
        warmup = max(minimum_sample // 2, n // (n_splits + 1))
        remaining = n - warmup
        step = max(1, remaining // n_splits)
        for fold in range(n_splits):
            val_start = warmup + fold * step
            val_end = n if fold == n_splits - 1 else warmup + (fold + 1) * step
            if val_start >= n:
                break
            val_idx = list(range(val_start, val_end))
            train_idx = list(range(val_start))

            train_p = probs_arr[train_idx].tolist()
            train_y = outs_arr[train_idx].tolist()
            val_p = probs_arr[val_idx]

            # 1. Temperature
            cal_temp = TemperatureCalibrator.fit(train_p, train_y, base_model_version)
            for i, idx in enumerate(val_idx):
                oof_preds["temperature"][idx] = cal_temp.transform(val_p[i])

            # 2. Platt
            cal_platt = TrainablePlattCalibrator.fit(train_p, train_y, base_model_version)
            for i, idx in enumerate(val_idx):
                oof_preds["platt"][idx] = cal_platt.transform(val_p[i])

            # 3. Beta (Kull et al. 2017)
            cal_beta = BetaCalibrator.fit(train_p, train_y, base_model_version)
            for i, idx in enumerate(val_idx):
                oof_preds["beta"][idx] = cal_beta.transform(val_p[i])

            # 4. Isotonic
            cal_iso = IsotonicCalibrator.fit(train_p, train_y, base_model_version)
            for i, idx in enumerate(val_idx):
                oof_preds["isotonic"][idx] = cal_iso.transform(val_p[i])
    else:
        fold_size = n // n_splits
        for fold in range(n_splits):
            val_start = fold * fold_size
            val_end = n if fold == n_splits - 1 else (fold + 1) * fold_size
            val_idx = list(range(val_start, val_end))
            train_idx = [i for i in range(n) if i not in val_idx]

            train_p = probs_arr[train_idx].tolist()
            train_y = outs_arr[train_idx].tolist()
            val_p = probs_arr[val_idx]

            # 1. Temperature
            cal_temp = TemperatureCalibrator.fit(train_p, train_y, base_model_version)
            for i, idx in enumerate(val_idx):
                oof_preds["temperature"][idx] = cal_temp.transform(val_p[i])

            # 2. Platt
            cal_platt = TrainablePlattCalibrator.fit(train_p, train_y, base_model_version)
            for i, idx in enumerate(val_idx):
                oof_preds["platt"][idx] = cal_platt.transform(val_p[i])

            # 3. Beta (Kull et al. 2017)
            cal_beta = BetaCalibrator.fit(train_p, train_y, base_model_version)
            for i, idx in enumerate(val_idx):
                oof_preds["beta"][idx] = cal_beta.transform(val_p[i])

            # 4. Isotonic
            cal_iso = IsotonicCalibrator.fit(train_p, train_y, base_model_version)
            for i, idx in enumerate(val_idx):
                oof_preds["isotonic"][idx] = cal_iso.transform(val_p[i])

    # Evaluate all methods on full OOF predictions
    scorecard: dict[str, dict[str, Any]] = {}
    undefined_fit: set[str] = set()  # the scorecard reports an undefined slope or intercept as ideal
    for method, preds in oof_preds.items():
        metrics: dict[str, Any] = calibration_metrics(preds, outcomes)
        if metrics.get("calibration_slope") is None or metrics.get("calibration_intercept") is None:
            undefined_fit.add(method)
        scorecard[method] = {
            "oof_log_loss": float(metrics["log_loss"]) if metrics.get("status") == "ok" else 1.0,
            "oof_brier_score": float(metrics["brier_score"]) if metrics.get("status") == "ok" else 0.25,
            "oof_ece": float(metrics["expected_calibration_error"]) if metrics.get("status") == "ok" else 0.1,
            "calibration_slope": float(metrics["calibration_slope"])
            if metrics.get("calibration_slope") is not None
            else 1.0,
            "calibration_intercept": float(metrics["calibration_intercept"])
            if metrics.get("calibration_intercept") is not None
            else 0.0,
        }

    # Pick champion method: minimum OOF log loss among valid non-pathological methods.
    # A candidate calibrator is rejected if its calibration slope or intercept deviates
    # excessively from ideal (slope dev > 0.5 or intercept dev > 0.5 or ECE > 0.15) to prevent
    # overfitting on small slices. If all candidate calibrators fail this check, fallback to identity,
    # unless the caller asks for the lowest out-of-fold log loss instead: when identity fails the check
    # too, defaulting to it keeps an overstated probability unshrunk.
    valid_candidates = []
    for method, sc in scorecard.items():
        slope_dev = abs(sc["calibration_slope"] - 1.0)
        intercept_dev = abs(sc["calibration_intercept"])
        if slope_dev <= 0.5 and intercept_dev <= 0.5 and sc["oof_ece"] <= 0.15:
            valid_candidates.append(method)

    if not valid_candidates:
        valid_candidates = ["identity"]
        if best_oof_when_none_valid:
            valid_candidates = [m for m in scorecard if m not in undefined_fit] or ["identity"]

    champion_method = min(valid_candidates, key=lambda m: scorecard[m]["oof_log_loss"])
    # When identity fails the slope/intercept/ECE filter (e.g. an intercept shift on a small slice),
    # valid_candidates omits it; still refuse any calibrator that degrades OOF log loss vs raw.
    if (
        not best_oof_when_none_valid
        and champion_method != "identity"
        and scorecard[champion_method]["oof_log_loss"] >= scorecard["identity"]["oof_log_loss"]
    ):
        champion_method = "identity"

    # Fit final champion on full data
    champion_calibrator: Calibrator
    if champion_method == "identity":
        champion_calibrator = IdentityCalibrator(base_model_version)
    elif champion_method == "temperature":
        champion_calibrator = TemperatureCalibrator.fit(probabilities, outcomes, base_model_version)
    elif champion_method == "platt":
        champion_calibrator = TrainablePlattCalibrator.fit(probabilities, outcomes, base_model_version)
    elif champion_method == "beta":
        champion_calibrator = BetaCalibrator.fit(probabilities, outcomes, base_model_version)
    else:
        champion_calibrator = IsotonicCalibrator.fit(probabilities, outcomes, base_model_version)

    return {
        "status": "ok",
        "sample_size": n,
        "champion_method": champion_method,
        "champion_calibrator": champion_calibrator,
        "scorecard": scorecard,
    }


def calibration_metrics(
    probabilities: Sequence[float], outcomes: Sequence[int], minimum_sample: int = 30
) -> dict[str, object]:
    if len(probabilities) != len(outcomes):
        raise ValueError("probabilities and outcomes must have equal length")
    if len(probabilities) < minimum_sample:
        return {"status": "insufficient_sample", "sample_size": len(probabilities)}
    clipped = [min(1 - 1e-12, max(1e-12, p)) for p in probabilities]
    if any(outcome not in {0, 1} for outcome in outcomes):
        raise ValueError("outcomes must be binary")
    brier = sum((p - y) ** 2 for p, y in zip(clipped, outcomes, strict=True)) / len(clipped)
    log_loss = -sum(
        y * math.log(p) + (1 - y) * math.log(1 - p) for p, y in zip(clipped, outcomes, strict=True)
    ) / len(clipped)
    buckets = []
    ece = 0.0
    for lower_index in range(10):
        lower, upper = lower_index / 10, (lower_index + 1) / 10
        members = [
            (p, y)
            for p, y in zip(clipped, outcomes, strict=True)
            if lower <= p < upper or (upper == 1 and p == 1)
        ]
        if not members:
            continue
        mean_p = sum(p for p, _ in members) / len(members)
        mean_y = sum(y for _, y in members) / len(members)
        ece += len(members) / len(clipped) * abs(mean_p - mean_y)
        buckets.append(
            {
                "lower": lower,
                "upper": upper,
                "count": len(members),
                "mean_p": mean_p,
                "hit_rate": mean_y,
            }
        )
    intercept, slope = _logistic_calibration(clipped, outcomes)
    # Three-way Brier decomposition of the BINNED forecast (Murphy 1973):
    # uncertainty - resolution + reliability. The three terms reconstruct
    # the Brier score of the binned (discretized) forecast exactly; the raw
    # Brier additionally carries within-bucket prediction spread and
    # within-bucket p-y covariance, which the textbook decomposition
    # deliberately excludes (it treats each bin as one forecast at mean_p).
    # Resolution = how well the model separates easy from hard games;
    # reliability = calibration error; uncertainty is irreducible (base-rate
    # entropy). A model can improve resolution while degrading reliability —
    # accuracy alone hides that; this decomposition is the diagnostic the
    # LR-vs-XGB decision needs.
    base_rate = sum(outcomes) / len(outcomes)
    uncertainty = base_rate * (1.0 - base_rate)
    reliability = 0.0
    resolution = 0.0
    for bucket in buckets:
        weight = bucket["count"] / len(clipped)
        reliability += weight * (bucket["mean_p"] - bucket["hit_rate"]) ** 2
        resolution += weight * (bucket["hit_rate"] - base_rate) ** 2
    return {
        "status": "ok",
        "sample_size": len(clipped),
        "brier_score": brier,
        "log_loss": log_loss,
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "expected_calibration_error": ece,
        "brier_reliability": reliability,
        "brier_resolution": resolution,
        "brier_uncertainty": uncertainty,
        "reliability_buckets": buckets,
    }


def _logistic_calibration(
    probabilities: Sequence[float], outcomes: Sequence[int]
) -> tuple[float | None, float | None]:
    x = [math.log(p / (1 - p)) for p in probabilities]
    a, b = 0.0, 1.0
    for _ in range(25):
        # Exponents beyond +-50 are 0/1 at double precision, but IRLS can
        # diverge toward them when the outcomes disagree hard with the
        # probabilities (e.g. a 0.85 model losing most of its bets), and
        # math.exp overflows past ~709. Clamp instead of crashing; the
        # divergent a/b are still reported as the (useless) fit they are.
        fitted = [1 / (1 + math.exp(-max(-50.0, min(50.0, a + b * value)))) for value in x]
        waa = sum(p * (1 - p) for p in fitted)
        wab = sum(p * (1 - p) * value for p, value in zip(fitted, x, strict=True))
        wbb = sum(p * (1 - p) * value * value for p, value in zip(fitted, x, strict=True))
        ga = sum(y - p for y, p in zip(outcomes, fitted, strict=True))
        gb = sum((y - p) * value for y, p, value in zip(outcomes, fitted, x, strict=True))
        determinant = waa * wbb - wab * wab
        if abs(determinant) < 1e-12:
            return None, None
        da = (ga * wbb - gb * wab) / determinant
        db = (gb * waa - ga * wab) / determinant
        a += da
        b += db
        if abs(da) + abs(db) < 1e-8:
            break
    return a, b


def load_calibrator_artifact(path: str | Path) -> Calibrator:
    """Load a calibrated model artifact from disk and return the instantiated Calibrator."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Calibrator artifact not found at {p}")
    payload = json.loads(p.read_text(encoding="utf-8"))
    method = str(payload.get("champion_method") or payload.get("method") or "identity").lower()
    model_version = str(payload.get("model_version", "unknown"))
    params = payload.get("parameters", {})
    art_hash = hashlib.sha256(p.read_bytes()).hexdigest()
    sample_size = int(payload.get("sample_size", 0))

    metadata = CalibrationMetadata(
        calibration_method=method,
        calibration_version=f"{method}-artifact-v1",
        base_model_version=model_version,
        training_window_start=None,
        training_window_end=payload.get("calibrated_at_utc"),
        sample_size=sample_size,
        artifact_hash=art_hash,
    )

    if method == "identity":
        return IdentityCalibrator(base_model_version=model_version)
    if method == "temperature":
        return TemperatureCalibrator(temperature=float(params["temperature"]), metadata=metadata)
    if method == "platt":
        return TrainablePlattCalibrator(
            intercept=float(params["intercept"]), slope=float(params["slope"]), metadata=metadata
        )
    if method == "beta":
        return BetaCalibrator(
            a=float(params["a"]), b=float(params["b"]), c=float(params["c"]), metadata=metadata
        )
    if method == "isotonic":
        thresholds = [float(t) for t in params.get("thresholds", [])]
        values = [float(v) for v in params.get("values", [])]
        return IsotonicCalibrator(thresholds=thresholds, values=values, metadata=metadata)

    raise ValueError(f"Unsupported calibrator method: {method}")
