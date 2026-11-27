"""Post-read robustness checks on PRIOR SEASONS ONLY (no 2026-27 data is read). Descriptive, not part of the pin.

(a) Recency confound: in ``engine.ridge_margin_chain`` a half-life also decays the season-end state that seeds next
    season's priors. This reruns the 30-day arm with FLAT season-end finals (in-season decay only), so the
    recency effect on the < 8 games subset is separated from a worse prior.
(b) Total level decomposition: mean (engine - served) and mean (actual - served) by window, and the pinned total
    blend with its per-date mean shift removed (team-level part only).
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import engine as en
import inv

OUT = inv.OUT / "post_checks_prior_seasons.json"


def ridge_flat_finals(seasons: dict, queries: dict, spec: en.RidgeSpec) -> dict[float, dict[str, float]]:
    """``engine.ridge_margin_chain`` with the season-end solve on UNDECAYED weights (queries still decayed)."""
    prev: dict[float, tuple[dict[str, float], float] | None] = {r: None for r in spec.rhos}
    out: dict[float, dict[str, float]] = {r: {} for r in spec.rhos}
    for s in sorted(seasons):
        games, conf = seasons[s]
        teams = sorted(conf)
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        M = np.zeros((n + 1, len(spec.rhos)))
        for j, r in enumerate(spec.rhos):
            p = prev[r]
            M[:n, j] = en.prior_means(p[0] if p else None, conf, teams, r)
            M[n, j] = p[1] if p else en.H_INIT
        reg = np.concatenate([np.full(n, spec.lam0), [en.LAM_H]])
        st, flat = en._DecayState(n + 1, spec.half_life), en._DecayState(n + 1, None)
        by_q: dict[str, list[en.Query]] = defaultdict(list)
        for q in queries.get(s, []):
            by_q[q.day].append(q)
        for kind, d, gl in en._walk(games, sorted(by_q)):
            st.decay_to(d)
            if kind == "solve":
                X = en._solve(st, reg, M)
                for q in by_q[d]:
                    hi, ai = idx.get(q.home), idx.get(q.away)
                    for j, r in enumerate(spec.rhos):
                        out[r][q.key] = (
                            float(X[hi, j] - X[ai, j] + q.venue * X[n, j])
                            if hi is not None and ai is not None
                            else np.nan
                        )
                continue
            for g in gl:
                h, a = idx[g.home], idx[g.away]
                for state in (st, flat):
                    for ci, vi in zip((h, a, n), (1.0, -1.0, g.venue), strict=True):
                        state.b[ci] += vi * (g.hp - g.ap)
                        for cj, vj in zip((h, a, n), (1.0, -1.0, g.venue), strict=True):
                            state.G[ci, cj] += vi * vj
        if games:
            X = en._solve(flat, reg, M)
            for j, r in enumerate(spec.rhos):
                prev[r] = ({t: float(X[i, j]) for t, i in idx.items()}, float(X[n, j]))
    return out


def mae(a: np.ndarray, p: np.ndarray, m: np.ndarray) -> float:
    return float(np.abs(a - p)[m].mean())


def main() -> int:
    d = inv.discovery_frame()
    seasons = inv.prior_seasons(inv.load_prior_events())
    queries: dict[int, list[en.Query]] = {}
    for r in d.itertuples():
        queries.setdefault(int(r.season), []).append(
            en.Query(
                str(r.event_id), str(r.game_date), str(r.home_team_id), str(r.away_team_id), float(r.venue)
            )
        )
    flat = ridge_flat_finals(seasons, queries, en.RidgeSpec(5.0, (0.8,), half_life=30.0))[0.8]
    d["m_flatfinals_h30"] = d["key"].map(flat)
    a, early = d["actual_margin"].to_numpy(float), (d["n_min"] < inv.EARLY).to_numpy()
    res: dict = {"a_recency_confound": {}, "b_total_level": {}}
    for w in ("train", "validation", "holdout"):
        m = (d["window"] == w).to_numpy()
        res["a_recency_confound"][w] = {
            col: {
                "early_mae": mae(a, d[col].to_numpy(float), m & early),
                "all_mae": mae(a, d[col].to_numpy(float), m),
            }
            for col in ("served_mu_margin", "m_rg_l5_r0.8_h0_c0", "m_rg_l5_r0.8_h30_c0", "m_flatfinals_h30")
        }
    art = json.loads(inv.ARTIFACT.read_text(encoding="utf-8"))
    t = d[d["served_mu_total"].notna() & d["actual_total"].notna()].reset_index(drop=True)
    srv, act = t["served_mu_total"].to_numpy(float), t["actual_total"].to_numpy(float)
    cand = inv.predict(art["total"]["id"], t, "total", art["total"]["betas"])
    delta = pd.Series(cand - srv)
    demeaned = srv + (delta - delta.groupby(t["game_date"]).transform("mean")).to_numpy()
    for w in ("train", "validation", "holdout"):
        m = (t["window"] == w).to_numpy()
        e = m & (t["n_min"] < inv.EARLY).to_numpy()
        res["b_total_level"][w] = {
            "mean_actual_minus_served": float((act - srv)[m].mean()),
            "mean_engine_mufix_minus_served": float(
                (t["t_pt_l5_r0.8_h30_mufix"] - t["served_mu_total"])[m].mean()
            ),
            "mean_engine_inseason_minus_served": float(
                (t["t_pt_l5_r0.8_h30"] - t["served_mu_total"])[m].mean()
            ),
            "mean_candidate_minus_served": float((cand - srv)[m].mean()),
            "mae_served": mae(act, srv, m),
            "mae_candidate": mae(act, cand, m),
            "mae_candidate_team_part_only": mae(act, demeaned, m),
            "early_mae_served": mae(act, srv, e),
            "early_mae_candidate": mae(act, cand, e),
            "early_mae_candidate_team_part_only": mae(act, demeaned, e),
        }
    inv.fw.write_json(OUT, res)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
