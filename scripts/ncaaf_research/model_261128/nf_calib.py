"""Single-input probability calibrators: none, Platt, beta, isotonic (quick 261128-64i, T2).

Every calibrator maps the model's own probability to a probability and is monotone non-decreasing in it (Platt and
beta are constrained to non-negative slopes, isotonic is a pooled-adjacent-violators fit), so applying one preserves
the ordering of probabilities. Fitting data comes from the validation season only; the caller supplies it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import nf_common  # noqa: F401  (sets OPENBLAS_NUM_THREADS before numpy loads)
import numpy as np
from scipy.optimize import minimize

EPS = 1e-4
KINDS = ("none", "platt", "beta", "isotonic")  # simplest first: ties are broken toward the earlier kind
BETA_BOUNDS = ((0.0, 20.0), (0.0, 20.0), (-10.0, 10.0))  # (a, b, c) box of the beta fit
BOUND_TOL = 1e-6


class CalibrationRejected(ValueError):
    """A non-``none`` calibrator failed the constant-probability sanity check in strict mode.

    ``report`` is the full selection report of the rejected choice (scores, constants, bound hits), so the caller can
    record why a map was refused instead of losing the numbers with the exception.
    """

    def __init__(self, message: str, report: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.report: dict[str, Any] = report or {}


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1.0 - p))


def _expit(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = _clip(p)
    return float(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)).mean())


@dataclass(slots=True)
class Calibrator:
    """A monotone map of the model's own probability.

    ``fit_range`` is [min, max] of the raw probabilities of the rows the map was fitted on. A map fitted on a
    one-sided or narrow sample extrapolates outside that range, so a caller that applies it elsewhere should check
    ``in_fitted_range`` (``None`` = unknown, which counts as outside).
    """

    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    fit_range: list[float] | None = None

    def in_fitted_range(self, p: Any) -> Any:
        """True where the raw probability lies inside the range this map was fitted on (False when unknown)."""
        arr = np.asarray(p, dtype=float)
        if self.fit_range is None:
            return np.zeros(arr.shape, dtype=bool) if arr.ndim else False
        lo, hi = self.fit_range
        inside = (arr >= lo) & (arr <= hi)
        return inside if arr.ndim else bool(inside)

    def bound_hits(self) -> list[str]:
        """Parameters sitting on a fit bound (a one-sided map: the data pushed a parameter to its limit)."""
        hits: list[str] = []
        if self.kind == "beta":
            for name, (lo, hi) in zip("abc", BETA_BOUNDS, strict=True):
                v = float(self.params[name])
                if v <= lo + BOUND_TOL:
                    hits.append(f"{name}={v:.6g} at lower bound {lo:g}")
                elif v >= hi - BOUND_TOL:
                    hits.append(f"{name}={v:.6g} at upper bound {hi:g}")
        elif self.kind == "platt" and float(self.params["a"]) <= 1e-6 + BOUND_TOL:
            hits.append(f"a={float(self.params['a']):.6g} at the non-negative slope floor")
        return hits

    def apply(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self.kind == "none":
            return p.copy()
        q = _clip(p)
        if self.kind == "platt":
            return _expit(self.params["a"] * _logit(q) + self.params["b"])
        if self.kind == "beta":
            z = self.params["a"] * np.log(q) - self.params["b"] * np.log(1.0 - q) + self.params["c"]
            return _expit(z)
        if self.kind == "isotonic":
            xs, ys = np.array(self.params["x"]), np.array(self.params["y"])
            return np.clip(np.interp(q, xs, ys), EPS, 1.0 - EPS)
        raise ValueError(f"unknown calibrator kind {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind, "params": self.params}
        if self.fit_range is not None:
            out["fit_range"] = list(self.fit_range)
        return out


def calibrator_from_dict(d: dict[str, Any]) -> Calibrator:
    fr = d.get("fit_range")
    return Calibrator(d["kind"], dict(d.get("params", {})), None if fr is None else [float(v) for v in fr])


def _fit_platt(p: np.ndarray, y: np.ndarray) -> Calibrator:
    x = _logit(_clip(p))
    design = np.column_stack([x, np.ones_like(x)])
    beta = np.array([1.0, 0.0])
    for _ in range(60):
        mu = _expit(design @ beta)
        w = np.clip(mu * (1.0 - mu), 1e-9, None)
        grad = design.T @ (y - mu) - 1e-6 * (beta - np.array([1.0, 0.0]))
        hess = design.T @ (design * w[:, None]) + 1e-6 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    a = float(beta[0])
    if a <= 1e-6:
        # A non-positive slope would reverse the ordering. With the slope clamped the unconstrained intercept no
        # longer belongs to the fit (it was solved for a negative slope), so refit it: a flat map's best intercept
        # is the logit of the base rate.
        return Calibrator("platt", {"a": 1e-6, "b": float(_logit(_clip(np.array([y.mean()])))[0])})
    return Calibrator("platt", {"a": a, "b": float(beta[1])})


def _fit_beta(p: np.ndarray, y: np.ndarray) -> Calibrator:
    q = _clip(p)
    lp, lq = np.log(q), np.log(1.0 - q)

    def obj(v: np.ndarray) -> float:
        z = v[0] * lp - v[1] * lq + v[2]
        mu = np.clip(_expit(z), EPS, 1.0 - EPS)
        return float(-(y * np.log(mu) + (1.0 - y) * np.log(1.0 - mu)).mean())

    res = minimize(obj, np.array([1.0, 1.0, 0.0]), method="L-BFGS-B", bounds=list(BETA_BOUNDS))
    return Calibrator("beta", {"a": float(res.x[0]), "b": float(res.x[1]), "c": float(res.x[2])})


def _fit_isotonic(p: np.ndarray, y: np.ndarray) -> Calibrator:
    """Pooled adjacent violators on the probability-sorted sample; stored as block (mean p, mean y) breakpoints."""
    order = np.argsort(p, kind="stable")
    xs, ys = np.asarray(p, dtype=float)[order], np.asarray(y, dtype=float)[order]
    blocks: list[list[float]] = []  # [sum_x, sum_y, count]
    for x, v in zip(xs, ys, strict=True):
        blocks.append([float(x), float(v), 1.0])
        while len(blocks) > 1 and blocks[-2][1] / blocks[-2][2] >= blocks[-1][1] / blocks[-1][2]:
            top = blocks.pop()
            blocks[-1][0] += top[0]
            blocks[-1][1] += top[1]
            blocks[-1][2] += top[2]
    bx = [b[0] / b[2] for b in blocks]
    by = [b[1] / b[2] for b in blocks]
    return Calibrator("isotonic", {"x": bx, "y": by})


def fit_calibrator(kind: str, p: Sequence[float], y: Sequence[float]) -> Calibrator:
    pa, ya = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    if kind == "none":
        cal = Calibrator("none")
    elif kind == "platt":
        cal = _fit_platt(pa, ya)
    elif kind == "beta":
        cal = _fit_beta(pa, ya)
    elif kind == "isotonic":
        cal = _fit_isotonic(pa, ya)
    else:
        raise ValueError(f"unknown calibrator kind {kind!r}")
    if len(pa):
        cal.fit_range = [float(pa.min()), float(pa.max())]
    return cal


def constant_cross_fit_log_loss(y: np.ndarray, folds: np.ndarray) -> float:
    """Log loss of predicting each fold's rows with the base rate of the other folds (no model at all)."""
    pred = np.empty(len(y))
    for f in sorted(set(folds.tolist())):
        test = folds == f
        pred[test] = float(y[~test].mean()) if (~test).any() else 0.5
    return log_loss(pred, y)


def baseline_check(score: float, const_cross_fit: float) -> dict[str, bool]:
    """A cross-fitted log loss against the two no-model baselines: the cross-fitted base rate and a flat 0.5 (ln 2).

    A flat 0.5 needs no fitting at all, so a map that loses to either one has no claim to carry information:
    ``beats_constant`` requires beating both (the cross-fitted base rate can sit above ln 2 on a near-even target).
    """
    beats_cf = bool(score < const_cross_fit)
    beats_ln2 = bool(score < math.log(2.0))
    return {
        "beats_cross_fit_constant": beats_cf,
        "beats_ln2": beats_ln2,
        "beats_constant": beats_cf and beats_ln2,
    }


def select_calibrator(
    p: Sequence[float],
    y: Sequence[float],
    folds: Sequence[int],
    kinds: Sequence[str] = KINDS,
    min_gain: float = 0.0005,
    strict: bool = False,
) -> tuple[Calibrator, dict[str, Any]]:
    """Pick the kind with the lowest fold-cross-fitted log loss (folds = e.g. week ids), fit it on all rows.

    A kind other than "none" is kept only when it beats "none" by at least ``min_gain`` log loss per row.

    Sanity checks reported for the chosen map (they never silently change the choice): its cross-fitted log loss
    against the cross-fitted constant base rate AND ln 2 (``baseline_check``; ``beats_constant`` needs both), the
    parameters sitting on a fit bound, and the raw-probability range of the fit rows. With ``strict`` a chosen
    non-"none" map that does not beat both raises ``CalibrationRejected``.
    """
    pa, ya, fa = np.asarray(p, dtype=float), np.asarray(y, dtype=float), np.asarray(folds)
    scores: dict[str, float] = {}
    for kind in kinds:
        pred = np.empty(len(pa))
        for f in sorted(set(fa.tolist())):
            test = fa == f
            cal = fit_calibrator(kind, pa[~test], ya[~test]) if (~test).any() else Calibrator("none")
            pred[test] = cal.apply(pa[test])
        scores[kind] = log_loss(pred, ya)
    best = min(kinds, key=lambda k: (scores[k], kinds.index(k)))
    base = scores.get("none", math.inf)
    if best != "none" and base - scores[best] < min_gain:
        best = "none"
    cal = fit_calibrator(best, pa, ya)
    const = constant_cross_fit_log_loss(ya, fa)
    check = baseline_check(scores[best], const)
    report = {
        "cross_fit_log_loss": scores,
        "chosen": best,
        "min_gain": min_gain,
        "constant_cross_fit_log_loss": const,
        "ln2": math.log(2.0),
        **check,
        "bound_hits": cal.bound_hits(),
        "fit_range": cal.fit_range,
    }
    if strict and best != "none" and not check["beats_constant"]:
        raise CalibrationRejected(
            f"{best} calibrator cross-fit log loss {scores[best]:.5f} does not beat the constants "
            f"(cross-fit base rate {const:.5f}, ln 2 {math.log(2.0):.5f})",
            report,
        )
    return cal, report


def select_calibrator_strict(
    p: Sequence[float],
    y: Sequence[float],
    folds: Sequence[int],
    kinds: Sequence[str] = KINDS,
    min_gain: float = 0.0005,
) -> tuple[Calibrator, dict[str, Any]]:
    """``select_calibrator`` with the strict baseline check enforced (pinned D3 rule, 2026-11-28).

    A chosen non-"none" map that does not beat BOTH the cross-fitted base rate and ln 2 is rejected and the head gets
    "none": never the next-best kind (that would be a second selection rule invented after the result). "none" is
    never rejected, the raw probability stays the primary output; the report says whether it beats the constants.
    The report always carries ``strict_rejected`` (None when nothing was rejected) with the rejected kind's numbers.
    """
    try:
        cal, report = select_calibrator(p, y, folds, kinds, min_gain, strict=True)
    except CalibrationRejected as exc:
        rejected = dict(exc.report)
        none_cal = fit_calibrator("none", p, y)
        none_score = rejected["cross_fit_log_loss"]["none"]
        report = {
            **rejected,
            "chosen": "none",
            **baseline_check(none_score, rejected["constant_cross_fit_log_loss"]),
            "bound_hits": none_cal.bound_hits(),
            "fit_range": none_cal.fit_range,
            "strict_rejected": {
                "kind": rejected["chosen"],
                "cross_fit_log_loss": rejected["cross_fit_log_loss"][rejected["chosen"]],
                "beats_cross_fit_constant": rejected["beats_cross_fit_constant"],
                "beats_ln2": rejected["beats_ln2"],
                "bound_hits": rejected["bound_hits"],
                "fit_range": rejected["fit_range"],
            },
        }
        return none_cal, report
    report["strict_rejected"] = None
    return cal, report
