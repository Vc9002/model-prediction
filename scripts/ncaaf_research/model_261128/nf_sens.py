"""pbp availability-lag sensitivity on 2024 validation (quick 261128-64i, T2 part b-2b). REPORT ONLY.

    python nf_sens.py run

Question: the frame admits a game's pbp-derived observations at kickoff + 5 h, but ``fetched_at`` is job time and the
only live sample showed late-night games fetched after their admission cutoff. How much would the PINNED model move if
pbp-derived inputs (efficiency group and turnovers) were available only at kickoff + 24 h?

Rule "LAG24" (declared in the b-2b notes before the first run): a game contributes efficiency and turnover
observations to a decision at T = T_G (09:00Z of the ET date) only if kickoff + 24 h <= T. Its points observation keeps
the primary rule (kickoff + 5 h). Season-final solves (the previous-season prior) are not masked. The mask is applied
per decision day inside the solve and never written into the shared observation cache.

Variants, all scored on the identical 919 evaluation-universe games of 2024:
  primary   the pinned model (primary admission rule)
  control   a 5 h lag through the same code path: must equal ``primary`` with == (the mask is a no-op)
  HEADLINE  the pinned coefficients and distribution applied to LAG24 features
  secondary heads and distribution refit on 2017-2023 under LAG24, scored on 2024

Nothing here changes the spec, the selected configuration or the primary admission rule. Seasons 2025 and 2026 are
never touched (the metric layer would refuse them).
"""

from __future__ import annotations

import gc
import math
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nf_common  # noqa: F401  (sets OPENBLAS_NUM_THREADS before numpy loads)
import numpy as np
from nf_common import OUT, canonical_sha256, read_json, write_json
from nf_eval import score_rows
from nf_fit import FIT_SEASONS, VAL, make_bundle
from nf_frame import Frame, Game, decision_time, load_frame
from nf_model import (
    KEY_OFFSET,
    FeatureEngine,
    Fit,
    ModelConfig,
    NoCall,
    PipelineResult,
    Point,
    margin_pmf_matrix,
    point_covariates,
    total_pmf_matrix,
    universe_games,
)
from nf_ratings import FinalSet, RatingConfig, RatingEngine, RatingSet

OUT_PATH = OUT / "sensitivity_pbp_lag.json"
DECLARATION = (
    "LAG24: efficiency and turnover observations of a game H enter a decision at T = T_G only if kickoff(H) + 24 h <= T; "
    "points observations keep kickoff + 5 h; season-final solves unmasked; mask per decision day, never cached. "
    "HEADLINE = pinned coefficients on LAG24 features; SECONDARY = heads refit on 2017-2023 under LAG24. "
    "Controls: 5 h lag reproduces primary with ==; masked-game counts above zero. Nothing changes whatever the result."
)


class LagRatingEngine(RatingEngine):
    """RatingEngine whose current-season solves drop the pbp-derived observations of games inside the lag window."""

    def __init__(self, frame: Frame, cfg: RatingConfig, lag_hours: float) -> None:
        super().__init__(frame, cfg)
        self.lag = timedelta(hours=lag_hours)
        self._mask_day: str | None = None
        self._in_final = False

    def obs(self, g: Game) -> Any:
        o = super().obs(g)
        day = self._mask_day
        if day is None or (o.eff is None and o.to is None):
            return o
        if g.kickoff + self.lag > decision_time(day):
            return replace(o, eff=None, to=None)  # a new object: the cached primary observation is untouched
        return o

    def solve_set(self, season: int, day: str, games: Any, view: Any, prev: FinalSet | None) -> RatingSet:
        if self._in_final:
            return super().solve_set(season, day, games, view, prev)
        self._mask_day = day
        try:
            return super().solve_set(season, day, games, view, prev)
        finally:
            self._mask_day = None

    def final(self, season: int) -> FinalSet | None:
        outer = self._in_final
        self._in_final = True
        try:
            return super().final(season)
        finally:
            self._in_final = outer


def lag_engine(frame: Frame, rc: RatingConfig, lag_hours: float) -> FeatureEngine:
    fe = FeatureEngine(frame, rc)
    fe.re = LagRatingEngine(frame, rc, lag_hours)
    return fe


def masked_counts(frame: Frame, seasons: tuple[int, ...], lag_hours: float) -> dict[str, Any]:
    """Games whose decision would lose at least one pbp-bearing current-season game to the lag, and how many games."""
    lag = timedelta(hours=lag_hours)
    games_hit = 0
    inputs_hit = 0
    total = 0
    for g in universe_games(frame, seasons):
        t = decision_time(g.et)
        q = g.query()
        hist = [h for h in frame.history_as_of(q, t) if h.season == g.season]
        n = sum(1 for h in hist if frame.pbp.get(h.event_id) and h.kickoff + lag > t)
        total += 1
        if n:
            games_hit += 1
            inputs_hit += n
    return {"games": total, "games_with_a_masked_input": games_hit, "masked_game_inputs": inputs_hit}


def arrays_2024(
    frame: Frame, points: dict[str, Point], fit: Fit
) -> tuple[list[str], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Per-game arrays of the 2024 evaluation-universe games (fixed order) from points and one fit."""
    games = [g for g in sorted(universe_games(frame, [VAL]), key=lambda g: (g.et, g.kickoff, g.event_id))]
    games = [g for g in games if g.event_id in points]
    pts = [points[g.event_id] for g in games]
    d = fit.dist
    cov = [point_covariates(p, d.cond_scale) for p in pts]
    mu_m = np.array([p.mu_margin for p in pts])
    mu_t = np.array([p.mu_total for p in pts])
    s_m = np.exp(np.array([c[0] for c in cov]) @ np.array(d.gamma_margin))
    mpmf = margin_pmf_matrix(mu_m, s_m, d.family, d.nu_margin, d.key_mult)
    s_t = np.exp(np.array([c[1] for c in cov]) @ np.array(d.gamma_total))
    _ = total_pmf_matrix(mu_t, s_t, d.family, d.nu_total)  # parity with make_bundle (shape check only)
    p_home = mpmf[:, KEY_OFFSET + 1 :].sum(axis=1)
    margin = np.array([g.home_score - g.away_score for g in games], dtype=float)  # type: ignore[operator]
    total = np.array([g.total for g in games], dtype=float)
    rows = [
        {
            "event_id": g.event_id,
            "season": g.season,
            "game_class": g.game_class,
            "min_gp": p.min_gp,
            "week": g.week,
            "postseason": g.postseason,
            "lined": False,
            "margin": margin[i],
            "total": total[i],
            "proj_margin": p.mu_margin,
            "proj_total": p.mu_total,
            "p_home": float(p_home[i]),
        }
        for i, (g, p) in enumerate(zip(games, pts, strict=True))
    ]
    arr = {
        "mu_m": mu_m,
        "mu_t": mu_t,
        "p_home": p_home,
        "margin": margin,
        "total": total,
        "abs_margin_err": np.abs(margin - mu_m),
        "abs_total_err": np.abs(total - mu_t),
    }
    return [g.event_id for g in games], arr, rows


def _paired(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """b minus a, mean and the standard error of the per-game paired differences (not clustered by week)."""
    d = b - a
    n = len(d)
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    return {"mean_diff": float(d.mean()), "se": se, "z": float(d.mean() / se) if se > 0 else float("nan")}


def compare(ids: list[str], base: dict[str, np.ndarray], other: dict[str, np.ndarray]) -> dict[str, Any]:
    decided = base["margin"] != 0
    out: dict[str, Any] = {
        "margin_abs_err": _paired(base["abs_margin_err"], other["abs_margin_err"]),
        "total_abs_err": _paired(base["abs_total_err"], other["abs_total_err"]),
    }
    y = (base["margin"][decided] > 0).astype(float)
    pb, po = base["p_home"][decided], other["p_home"][decided]
    out["brier"] = _paired((pb - y) ** 2, (po - y) ** 2)
    out["winner_correct"] = _paired(
        ((pb > 0.5) == (y == 1.0)).astype(float), ((po > 0.5) == (y == 1.0)).astype(float)
    )
    change = np.abs(other["mu_m"] - base["mu_m"])
    out["mu_margin_change"] = {
        "games_changed": int((change > 1e-12).sum()),
        "share_changed": float((change > 1e-12).mean()),
        "mean_abs_change": float(change.mean()),
        "max_abs_change": float(change.max()),
    }
    out["n"] = len(ids)
    return out


def lag_points(frame: Frame, fe: FeatureEngine, fit: Fit) -> dict[str, Point]:
    from nf_model import Model

    model = Model(fe, fit)
    out: dict[str, Point] = {}
    for g in universe_games(frame, [VAL]):
        try:
            out[g.event_id] = model.point(g.query())
        except NoCall:
            continue
    return out


def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    m = score_rows(rows, subsets=["all"])["all"]
    return {k: m[k] for k in ("n", "margin_mae", "total_mae", "winner_pct", "brier", "log_loss")}


def run() -> int:
    import nf_spec  # lazy: the gate module is committed after this report-only script

    nf_spec.log_sealed_touch("sensitivity", note="frame load; only 2024 rows are scored")
    frame = load_frame()
    saved = read_json(OUT / "ablations.json")["selected"]
    rcd = dict(saved["rating_config"])
    rc = RatingConfig(**{**rcd, "cap": tuple(rcd["cap"]) if rcd.get("cap") else None})
    mc = ModelConfig(**saved["model_config"])
    print("rule:", DECLARATION, flush=True)

    fe0 = FeatureEngine(frame, rc)
    base: PipelineResult = make_bundle(frame, fe0, mc, FIT_SEASONS).res
    if base.fit.sha() != saved["fit_sha_without_calibrators"]:
        print("STOP: the primary refit does not reproduce the pinned fit sha")
        return 3
    ids0, arr0, rows0 = arrays_2024(frame, base.points, base.fit)
    print(f"primary: n={len(ids0)} margin MAE {arr0['abs_margin_err'].mean():.4f}", flush=True)

    # control: a 5 h lag through the same code path is a no-op
    fe5 = lag_engine(frame, rc, 5.0)
    ctl = make_bundle(frame, fe5, mc, FIT_SEASONS).res
    same_fit = ctl.fit.sha() == base.fit.sha()
    same_points = ctl.points.keys() == base.points.keys() and all(
        ctl.points[k] == base.points[k] for k in base.points
    )
    print(f"control (5 h lag) fit identical {same_fit}, every point identical {same_points}", flush=True)
    del fe5, ctl
    gc.collect()
    if not (same_fit and same_points):
        print("STOP: the 5 h control does not reproduce the primary arm")
        return 4

    # HEADLINE: pinned coefficients on LAG24 features
    fe24 = lag_engine(frame, rc, 24.0)
    pts_b = lag_points(frame, fe24, base.fit)
    ids_b, arr_b, rows_b = arrays_2024(frame, pts_b, base.fit)
    if ids_b != ids0:
        print("STOP: LAG24 headline covers different games")
        return 5
    del fe24
    gc.collect()

    # SECONDARY: refit under LAG24
    fe24b = lag_engine(frame, rc, 24.0)
    refit = make_bundle(frame, fe24b, mc, FIT_SEASONS).res
    ids_a, arr_a, rows_a = arrays_2024(frame, refit.points, refit.fit)
    if ids_a != ids0:
        print("STOP: LAG24 refit covers different games")
        return 5
    del fe24b
    gc.collect()

    counts = {
        "val_2024": masked_counts(frame, (VAL,), 24.0),
        "fit_2017_2023": masked_counts(frame, FIT_SEASONS, 24.0),
        "control_5h_val_2024": masked_counts(frame, (VAL,), 5.0),
    }
    if counts["val_2024"]["games_with_a_masked_input"] == 0:
        print("STOP: LAG24 masks nothing in 2024; the sensitivity would be vacuous")
        return 6
    result = {
        "declaration": DECLARATION,
        "declaration_sha256": canonical_sha256(DECLARATION),
        "selected_arm": saved["arm_id"],
        "fit_sha_without_calibrators": base.fit.sha(),
        "n_games_2024": len(ids0),
        "controls": {
            "lag_5h_fit_sha_identical": bool(same_fit),
            "lag_5h_all_points_identical": bool(same_points),
            "masked_counts": counts,
        },
        "primary": metrics(rows0),
        "headline_pinned_coefficients_on_lag24_features": {
            "metrics": metrics(rows_b),
            "paired_vs_primary": compare(ids0, arr0, arr_b),
        },
        "secondary_heads_refit_under_lag24": {
            "metrics": metrics(rows_a),
            "fit_sha_without_calibrators": refit.fit.sha(),
            "paired_vs_primary": compare(ids0, arr0, arr_a),
        },
        "reading": {
            "se_note": "standard error of the per-game paired differences (LAG24 minus primary); games within a "
            "week are correlated, so it is a little optimistic",
            "decision": "reported only: the selected configuration, the pinned arms and the primary admission rule are unchanged",
        },
    }
    write_json(OUT_PATH, result)
    h = result["headline_pinned_coefficients_on_lag24_features"]
    print(f"primary   {result['primary']}")
    print(f"HEADLINE  {h['metrics']}")
    for k in ("margin_abs_err", "total_abs_err", "brier", "winner_correct"):
        print(f"  headline {k}: {h['paired_vs_primary'][k]}")
    print(f"  headline mu_margin change: {h['paired_vs_primary']['mu_margin_change']}")
    s = result["secondary_heads_refit_under_lag24"]
    print(f"SECONDARY {s['metrics']}")
    for k in ("margin_abs_err", "total_abs_err", "brier", "winner_correct"):
        print(f"  secondary {k}: {s['paired_vs_primary'][k]}")
    print(f"masked counts {counts}")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd != "run":
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(run())
