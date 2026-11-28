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
    kind: str
    params: dict[str, Any] = field(default_factory=dict)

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
        return {"kind": self.kind, "params": self.params}


def calibrator_from_dict(d: dict[str, Any]) -> Calibrator:
    return Calibrator(d["kind"], dict(d.get("params", {})))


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
    a = max(float(beta[0]), 1e-6)  # a non-positive slope would reverse the ordering
    return Calibrator("platt", {"a": a, "b": float(beta[1])})


def _fit_beta(p: np.ndarray, y: np.ndarray) -> Calibrator:
    q = _clip(p)
    lp, lq = np.log(q), np.log(1.0 - q)

    def obj(v: np.ndarray) -> float:
        z = v[0] * lp - v[1] * lq + v[2]
        mu = np.clip(_expit(z), EPS, 1.0 - EPS)
        return float(-(y * np.log(mu) + (1.0 - y) * np.log(1.0 - mu)).mean())

    res = minimize(
        obj, np.array([1.0, 1.0, 0.0]), method="L-BFGS-B", bounds=[(0.0, 20.0), (0.0, 20.0), (-10.0, 10.0)]
    )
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
        return Calibrator("none")
    if kind == "platt":
        return _fit_platt(pa, ya)
    if kind == "beta":
        return _fit_beta(pa, ya)
    if kind == "isotonic":
        return _fit_isotonic(pa, ya)
    raise ValueError(f"unknown calibrator kind {kind!r}")


def select_calibrator(
    p: Sequence[float],
    y: Sequence[float],
    folds: Sequence[int],
    kinds: Sequence[str] = KINDS,
    min_gain: float = 0.0005,
) -> tuple[Calibrator, dict[str, Any]]:
    """Pick the kind with the lowest fold-cross-fitted log loss (folds = e.g. week ids), fit it on all rows.

    A kind other than "none" is kept only when it beats "none" by at least ``min_gain`` log loss per row.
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
    return fit_calibrator(best, pa, ya), {"cross_fit_log_loss": scores, "chosen": best, "min_gain": min_gain}
