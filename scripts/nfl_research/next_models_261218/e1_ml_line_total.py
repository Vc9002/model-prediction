"""E1: NFL moneyline from spread and total together (plan: docs/research/nfl_next_models_2026-12-18.md).

Season-forward on nflverse closing lines, seasons 2015-2024 only (2025-2026 never loaded).
Writes outputs/nfl_research/next_models_261218/e1_ml_line_total.{json,md}. Research only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "outputs/nfl_research/v9_study/schedule_2015_2026.parquet"
OUT = ROOT / "outputs/nfl_research/next_models_261218"
MAX_SEASON = 2024
SCORED = list(range(2017, 2025))
SEED = 261218
DRAWS = 5000
EPS = 1e-6


def load() -> pd.DataFrame:
    df = pd.read_parquet(SRC)
    df = df[df["season"] <= MAX_SEASON].copy()
    assert df["season"].max() <= MAX_SEASON
    df = df.dropna(subset=["spread_line", "total_line", "home_score", "away_score", "home_moneyline", "away_moneyline"])
    # Sign check on prices, not outcomes: nflverse spread_line > 0 should mean home favoured.
    fav_home_price = df["home_moneyline"] < df["away_moneyline"]
    agree = ((df["spread_line"] > 0) & fav_home_price) | ((df["spread_line"] < 0) & ~fav_home_price)
    decisive = df["spread_line"] != 0
    sign_agreement = float(agree[decisive].mean())
    assert sign_agreement > 0.95, sign_agreement
    df["spread"] = df["spread_line"].astype(float)  # points the home team is favoured by
    df["tot"] = df["total_line"].astype(float)
    df["margin"] = (df["home_score"] - df["away_score"]).astype(float)
    df = df[df["margin"] != 0].copy()
    df["y"] = (df["margin"] > 0).astype(int)
    df.attrs["sign_agreement"] = sign_agreement
    return df.reset_index(drop=True)


def _logit_fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xd = np.column_stack([np.ones(len(x)), x])

    def nll(w: np.ndarray) -> float:
        z = xd @ w
        return float(np.sum(np.logaddexp(0.0, z) - y * z))

    def grad(w: np.ndarray) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-(xd @ w)))
        return xd.T @ (p - y)

    return minimize(nll, np.zeros(xd.shape[1]), jac=grad, method="BFGS").x


def _logit_pred(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(np.column_stack([np.ones(len(x)), x]) @ w)))


def _normal_fit(s: np.ndarray, t: np.ndarray, m: np.ndarray, hetero: bool) -> np.ndarray:
    lt = np.log(t / 44.0)

    def nll(w: np.ndarray) -> float:
        mu = w[0] + w[1] * s
        log_sd = w[2] + (w[3] * lt if hetero else 0.0)
        return float(np.sum(log_sd + 0.5 * ((m - mu) / np.exp(log_sd)) ** 2))

    w0 = np.array([0.0, 1.0, np.log(13.5), 0.0])
    return minimize(nll, w0, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-8}).x


def _normal_pred(w: np.ndarray, s: np.ndarray, t: np.ndarray, hetero: bool) -> np.ndarray:
    mu = w[0] + w[1] * s
    sd = np.exp(w[2] + (w[3] * np.log(t / 44.0) if hetero else 0.0))
    p_win = norm.sf(0.5, loc=mu, scale=sd)
    p_loss = norm.cdf(-0.5, loc=mu, scale=sd)
    return p_win / (p_win + p_loss)  # conditioned on no tie (ties excluded from scoring)


def predict(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[int, list[float]]]]:
    rows = []
    params: dict[str, dict[int, list[float]]] = {"BASE": {}, "N0": {}, "C1": {}, "C2": {}}
    for s in SCORED:
        tr, te = df[df["season"] < s], df[df["season"] == s].copy()
        w = _logit_fit(tr[["spread"]].to_numpy(), tr["y"].to_numpy())
        te["BASE"] = _logit_pred(w, te[["spread"]].to_numpy())
        params["BASE"][s] = w.tolist()
        f2 = lambda d: np.column_stack([d["spread"], d["spread"] * np.log(d["tot"] / 44.0)])
        w = _logit_fit(f2(tr), tr["y"].to_numpy())
        te["C2"] = _logit_pred(w, f2(te))
        params["C2"][s] = w.tolist()
        for name, het in (("N0", False), ("C1", True)):
            w = _normal_fit(tr["spread"].to_numpy(), tr["tot"].to_numpy(), tr["margin"].to_numpy(), het)
            te[name] = _normal_pred(w, te["spread"].to_numpy(), te["tot"].to_numpy(), het)
            params[name][s] = w.tolist()
        rows.append(te)
    return pd.concat(rows, ignore_index=True), params


def _ll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _slope(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    z = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
    w = _logit_fit(z[:, None], y)
    return float(w[1]), float(w[0])


def metrics(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    slope, intercept = _slope(p, y)
    return {
        "n": len(y),
        "log_loss": float(_ll(p, y).mean()),
        "brier": float(((p - y) ** 2).mean()),
        "winner_correct": float(((p > 0.5) == (y == 1)).mean()),
        "cal_slope": slope,
        "cal_intercept": intercept,
    }


def paired(df: pd.DataFrame, cand: str, rng: np.random.Generator) -> dict[str, object]:
    y = df["y"].to_numpy()
    d_ll = _ll(df[cand].to_numpy(), y) - _ll(df["BASE"].to_numpy(), y)
    d_br = (df[cand].to_numpy() - y) ** 2 - (df["BASE"].to_numpy() - y) ** 2
    blocks = df.groupby(["season", "week"]).indices
    keys = list(blocks)
    sums = np.array([[d_ll[blocks[k]].sum(), d_br[blocks[k]].sum(), len(blocks[k])] for k in keys])
    boot = np.empty((DRAWS, 2))
    for i in range(DRAWS):
        pick = sums[rng.integers(0, len(keys), len(keys))]
        boot[i] = pick[:, :2].sum(axis=0) / pick[:, 2].sum()
    est_ll, est_br = float(d_ll.mean()), float(d_br.mean())
    se = float(boot[:, 0].std(ddof=1))
    p_two = float(2 * norm.sf(abs(est_ll) / se)) if se > 0 else 1.0
    seasons = {
        int(s): float(d_ll[idx].mean()) for s, idx in df.groupby("season").indices.items()
    }
    return {
        "log_loss_diff": est_ll,
        "log_loss_ci": [float(np.percentile(boot[:, 0], 2.5)), float(np.percentile(boot[:, 0], 97.5))],
        "brier_diff": est_br,
        "brier_ci": [float(np.percentile(boot[:, 1], 2.5)), float(np.percentile(boot[:, 1], 97.5))],
        "p_two_sided": p_two,
        "per_game_sd_log_loss_diff": float(d_ll.std(ddof=1)),
        "seasons_better": int(sum(v < 0 for v in seasons.values())),
        "season_log_loss_diff": seasons,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    pred, params = predict(df)
    rng = np.random.default_rng(SEED)
    y = pred["y"].to_numpy()
    pooled = {m: metrics(pred[m].to_numpy(), y) for m in ("BASE", "N0", "C1", "C2")}
    by_season = {
        int(s): {m: metrics(g[m].to_numpy(), g["y"].to_numpy()) for m in ("BASE", "N0", "C1", "C2")}
        for s, g in pred.groupby("season")
    }
    comps = {m: paired(pred, m, rng) for m in ("N0", "C1", "C2")}
    # Holm over the two decision candidates.
    ps = sorted((comps[m]["p_two_sided"], m) for m in ("C1", "C2"))
    holm = {}
    running = 0.0
    for i, (p, m) in enumerate(ps):
        running = max(running, min(1.0, p * (len(ps) - i)))
        holm[m] = running
    verdicts = {}
    for m in ("C1", "C2"):
        c = comps[m]
        c["holm_p"] = holm[m]
        if c["log_loss_diff"] >= 0:
            verdicts[m] = "REJECTED"
        elif (
            c["log_loss_ci"][1] < 0
            and holm[m] < 0.05
            and c["brier_diff"] < 0
            and c["seasons_better"] >= 6
            and 0.8 <= pooled[m]["cal_slope"] <= 1.2
        ):
            verdicts[m] = "SUPPORTED ON REPLAY"
        else:
            verdicts[m] = "INCONCLUSIVE"
    report = {
        "plan": "docs/research/nfl_next_models_2026-12-18.md",
        "data": str(SRC.relative_to(ROOT)),
        "max_season_loaded": int(df["season"].max()),
        "sign_agreement_with_moneylines": df.attrs["sign_agreement"],
        "scored_games": len(pred),
        "pooled": pooled,
        "by_season": by_season,
        "paired_vs_base": comps,
        "verdicts": verdicts,
        "params_by_season": params,
    }
    (OUT / "e1_ml_line_total.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pred[["game_id", "season", "week", "spread", "tot", "y", "BASE", "N0", "C1", "C2"]].to_parquet(
        OUT / "e1_ml_line_total_rows.parquet", index=False
    )
    lines = [
        "# E1: NFL moneyline from spread and total (closing lines, season-forward, 2017-2024)",
        "",
        (
            f"Plan and pass rule: `{report['plan']}` (committed before scoring). Seasons loaded: 2015-{MAX_SEASON}. "
            f"Scored games: {len(pred)} (ties excluded). Line sign agrees with the moneylines in "
            f"{df.attrs['sign_agreement']:.1%} of games."
        ),
        "",
        "| Model | n | Log loss | Brier | Winner | Cal. slope | Cal. intercept |",
        "|---|---|---|---|---|---|---|",
    ]
    for m, r in pooled.items():
        lines.append(
            f"| {m} | {r['n']} | {r['log_loss']:.4f} | {r['brier']:.4f} | {r['winner_correct']:.1%} | "
            f"{r['cal_slope']:.3f} | {r['cal_intercept']:+.3f} |"
        )
    lines += ["", "Paired against BASE (negative is better; 95% block bootstrap by season-week):", ""]
    lines += ["| Model | Log-loss diff | 95% CI | Brier diff | 95% CI | p | Holm p | Seasons better | Verdict |"]
    lines += ["|---|---|---|---|---|---|---|---|---|"]
    for m, c in comps.items():
        lines.append(
            f"| {m} | {c['log_loss_diff']:+.5f} | [{c['log_loss_ci'][0]:+.5f}, {c['log_loss_ci'][1]:+.5f}] | "
            f"{c['brier_diff']:+.5f} | [{c['brier_ci'][0]:+.5f}, {c['brier_ci'][1]:+.5f}] | "
            f"{c['p_two_sided']:.3f} | {c.get('holm_p', float('nan')):.3f} | {c['seasons_better']} of 8 | "
            f"{verdicts.get(m, 'reference')} |"
        )
    lines += ["", "Per-season log-loss difference vs BASE:", "", "| Season | " + " | ".join(comps) + " |"]
    lines += ["|---|" + "---|" * len(comps)]
    for s in SCORED:
        lines.append(f"| {s} | " + " | ".join(f"{comps[m]['season_log_loss_diff'][s]:+.5f}" for m in comps) + " |")
    (OUT / "e1_ml_line_total.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
