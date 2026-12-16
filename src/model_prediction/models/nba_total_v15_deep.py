"""Scorer for ``nba-total-v15-deep``: the frozen research bundle applied to one game's day-file row.

The bundle is a pickle of fitted sklearn/xgboost models and lives in the runtime models root, not in
git. The committed artifact pins its sha256, and the bytes are hashed before they are unpickled.
Columns are looked up strictly: the research scripts fill an absent column with 0.0, which would
price a game on a feature that was never computed, so here it is a NO_CALL.
"""

from __future__ import annotations

import hashlib
import math
import pickle
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NO_CALL_BUNDLE_MISSING = "NO_CALL_BUNDLE_MISSING"
NO_CALL_BUNDLE_HASH_MISMATCH = "NO_CALL_BUNDLE_HASH_MISMATCH"
NO_CALL_COLUMN_MISSING = "NO_CALL_COLUMN_MISSING"
NO_CALL_FEATURES_MISSING = "NO_CALL_FEATURES_MISSING"


class NoCall(Exception):
    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


@dataclass(frozen=True)
class TotalScore:
    mean: float
    sigma: float

    def p_over(self, line: float) -> float:
        return 0.5 * (1.0 + math.erf((self.mean - line) / (self.sigma * math.sqrt(2.0))))


def _number(source: Any, key: str) -> float:
    value = source.get(key) if isinstance(source, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise NoCall(NO_CALL_COLUMN_MISSING, key)
    return float(value)


class V15DeepScorer:
    def __init__(self, bundle: Mapping[str, Any], deep_keys: Sequence[str]) -> None:
        self._b = bundle
        self._deep_keys = frozenset(deep_keys)

    @classmethod
    def load(cls, artifact: Mapping[str, Any], models_root: Path) -> V15DeepScorer:
        path = Path(models_root) / str(artifact["bundle_file"])
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            raise NoCall(NO_CALL_BUNDLE_MISSING, str(path)) from None
        if hashlib.sha256(raw).hexdigest() != artifact["bundle_sha256"]:
            raise NoCall(NO_CALL_BUNDLE_HASH_MISMATCH, str(path))
        bundle = pickle.loads(raw)
        for key in ("tot_cols", "blind_cols", "sig_cols"):
            if list(bundle[key]) != list(artifact[key]):
                raise NoCall(NO_CALL_BUNDLE_HASH_MISMATCH, f"{key} differs from the artifact")
        return cls(bundle, artifact["deep_keys"])

    def score(self, game: Mapping[str, Any]) -> TotalScore:
        import numpy as np

        deep, feats = game.get("deep"), game.get("tot_feats")
        if not deep or not feats:
            raise NoCall(NO_CALL_FEATURES_MISSING)

        def row(key: str) -> Any:
            names = self._b[key]
            return np.array([[_number(deep if c in self._deep_keys else feats, c) for c in names]])

        b = self._b
        anchor = 0.55 * _number(game, "base_4layer") + 0.45 * _number(deep, "sos_tot_f")
        x, xb, xs = row("tot_cols"), row("blind_cols"), row("sig_cols")
        mu = (
            anchor
            + 0.30 * b["hg_tl1"].predict(x)[0]
            + 0.30 * b["hg_tn"].predict(x)[0]
            + 0.25 * b["xg_tn"].predict(x)[0]
            + 0.15 * b["r_tn"].predict(b["sc_tn"].transform(x))[0]
        )
        blind = 0.65 * b["tb_r"].predict(b["sc_tb"].transform(xb))[0] + 0.35 * b["tb_x"].predict(xb)[0]
        log_sigma = b["mod_sig"].predict(b["sc_sig"].transform(xs))[0]
        sigma = float(np.clip(b["sig_mult"] * b["k_sig"] * np.exp(np.clip(log_sigma, 1.5, 3.3)), 18.0, 26.5))
        return TotalScore(mean=float(mu + b["blind_alpha"] * blind), sigma=sigma)
