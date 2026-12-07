"""Same-game NBA Moneyline comparison across trailing date windows, weekly cohorts, and historical OOS splits.

Scores `nba-ml-v12-pure` directly from the hash-verified artifact
`config/models/research/nba-ml-v12-pure.json` against `v5`, `v11`, `v5.1`, `pm_mid`,
`v12_anchored`, and `v12_full` on identical settled games. Percentages & cents only.

Usage:
    .venv/Scripts/python.exe scripts/nba_research/ml_v12/compare_windows.py
"""

from __future__ import annotations

import json
import math
import pickle
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
from scipy.special import expit, logit

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from tb_settled_replay import fee, pnl

from model_prediction.production_registry import compute_artifact_hash

OUT_DIR = REPO / "outputs" / "nba" / "ml_v12"
CACHE_PATH = OUT_DIR / "dataset_cache.pkl"
ARTIFACT_PATH = REPO / "config" / "models" / "research" / "nba-ml-v12-pure.json"
WINDOW_MD = OUT_DIR / "WINDOW_COMPARISON.md"

VAL_START = "2025-11-03"
HOLDOUT_START = "2026-02-23"
S27_START = "2026-10-20"
NORM = NormalDist()


def predict_from_artifact(rows: list[dict[str, Any]], art: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Score `nba-ml-v12-pure` strictly from serialized artifact parameters."""
    if art.get("artifact_hash") != compute_artifact_hash(art):
        raise ValueError("nba-ml-v12-pure artifact_hash mismatch")

    arch = art["architecture"]
    par = art["parameters"]
    w1 = float(arch["blend_weights"]["P1_player_c9"])
    w2 = float(arch["blend_weights"]["Core18_ridge"])

    def _mat(cols: list[str]) -> np.ndarray:
        arr = np.array([[float(r["pure"].get(c, 0.0) or 0.0) for c in cols] for r in rows], dtype=float)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    x1 = (_mat(arch["player_margin_cols"]) - np.array(par["p1_scaler_mean"])) / np.array(
        par["p1_scaler_scale"]
    )
    m1 = x1 @ np.array(par["p1_coef"]) + float(par["p1_intercept"])

    x2 = (_mat(arch["core18_cols"]) - np.array(par["core18_scaler_mean"])) / np.array(
        par["core18_scaler_scale"]
    )
    m2 = x2 @ np.array(par["core18_coef"]) + float(par["core18_intercept"])

    mu = w1 * m1 + w2 * m2
    h_cols = [c for c in arch["hetero_scale_cols"] if c != "abs_mu_blend"]
    xh_raw = np.column_stack([_mat(h_cols), np.abs(mu)])
    xh = (xh_raw - np.array(par["hetero_scaler_mean"])) / np.array(par["hetero_scaler_scale"])
    log_sig = np.clip(
        float(par["hetero_log_s0"]) + xh @ np.array(par["hetero_gamma"]), math.log(9.5), math.log(18.0)
    )
    sig = np.exp(log_sig)
    probs = np.array([NORM.cdf(float(m / s)) for m, s in zip(mu, sig)], dtype=float)
    return probs, mu


def _eval_acc(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    wc = float(np.mean((p_c >= 0.5) == (y >= 0.5)))
    br = float(np.mean((p_c - y) ** 2))
    ll = float(-np.mean(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c)))
    return {"wc": wc, "brier": br, "ll": ll}


def _eval_trade(rows: list[dict[str, Any]], probs: np.ndarray, *, min_net_edge: float) -> dict[str, Any]:
    bets = 0
    wins = 0
    gp = 0.0
    npnl = 0.0
    for r, p_raw in zip(rows, probs):
        lm = r["market"]["live"]
        ha, aa = lm.get("ha"), lm.get("aa")
        if ha is None or aa is None:
            continue
        p = float(max(1e-5, min(1.0 - 1e-5, p_raw)))
        eh = p - ha - fee(ha)
        ea = (1.0 - p) - aa - fee(aa)
        sh = eh >= ea
        if (eh if sh else ea) < min_net_edge:
            continue
        a = float(ha if sh else aa)
        res = "win" if ((sh and r["y"] == 1) or ((not sh) and r["y"] == 0)) else "loss"
        bets += 1
        wins += int(res == "win")
        gp += pnl(res, a)
        npnl += pnl(res, a + fee(a))
    return {
        "bets": bets,
        "w": wins,
        "l": bets - wins,
        "wp": (wins / bets) if bets else 0.0,
        "gross": gp,
        "net": npnl,
        "roi": (npnl / bets) if bets else 0.0,
    }


def _anchored_full_probs(rows: list[dict[str, Any]], p_pure: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p_anc = np.copy(p_pure)
    p_full = np.copy(p_pure)
    for i, r in enumerate(rows):
        lm = r["market"]["live"]
        pu = float(np.clip(p_pure[i], 1e-4, 1.0 - 1e-4))
        pe = lm.get("p_espn_ml")
        lad = lm.get("lad_p_home")
        pm = lm.get("pm_mid")
        if pe is not None:
            anc, w = float(np.clip(pe, 1e-4, 1.0 - 1e-4)), 0.30
        elif lad is not None and pm is not None:
            anc, w = (
                0.65 * float(np.clip(lad, 1e-4, 1.0 - 1e-4)) + 0.35 * float(np.clip(pm, 1e-4, 1.0 - 1e-4)),
                0.45,
            )
        elif pm is not None:
            anc, w = float(np.clip(pm, 1e-4, 1.0 - 1e-4)), 0.50
        else:
            anc, w = pu, 1.0
        lp = (1.0 - w) * logit(anc) + w * logit(pu)
        p_anc[i] = float(expit(lp))
        extra = 0.0
        if lm.get("pm_t1_mid") is not None and pm is not None:
            t1 = float(np.clip(lm["pm_t1_mid"], 1e-4, 1.0 - 1e-4))
            dl = max(-0.8, min(0.8, logit(float(np.clip(pm, 1e-4, 1.0 - 1e-4))) - logit(t1)))
            extra += 0.20 * dl
        if lad is not None and pm is not None and pe is None:
            lg = logit(float(np.clip(lad, 1e-4, 1.0 - 1e-4))) - logit(float(np.clip(pm, 1e-4, 1.0 - 1e-4)))
            extra += 0.25 * max(-0.6, min(0.6, lg))
        p_full[i] = float(expit(lp + extra))
    return p_anc, p_full


def main() -> None:
    rows: list[dict[str, Any]] = pickle.loads(CACHE_PATH.read_bytes())["rows"]
    art = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))

    # Verify parity on all splits first
    va_rows = [r for r in rows if VAL_START <= r["date"] < HOLDOUT_START and r["baselines"]["v5"] is not None]
    h26_rows = [
        r for r in rows if HOLDOUT_START <= r["date"] < S27_START and r["baselines"]["v5"] is not None
    ]
    h26_box = [r for r in h26_rows if r["pure"]["player_usable"] > 0.5]
    s27_all = [r for r in rows if r["date"] >= S27_START and r["baselines"]["v5"] is not None]
    s27_pm = [r for r in s27_all if r["market"]["live"].get("ha") is not None]

    lines: list[str] = [
        "# NBA Moneyline `nba-ml-v12` Same-Game Comparison Over Various Dates",
        "",
        f"Artifact: `{art['model_version']}` (hash `{art['artifact_hash'][:16]}...`, zero market features). All metrics computed on identical paired games per window. Percentages and cents only.",
        "",
        "## 1. Cross-Season Out-of-Sample Dates (Same-Game Paired Accuracy)",
        "",
        "| Window | `n` | `v5` WC% / Brier / LL | `v11` WC% / Brier / LL | `v5.1` WC% / Brier / LL | `v12_pure` WC% / Brier / LL | Margin RMSE |",
        "|---|---:|---|---|---|---|---:|",
    ]

    for lbl, grp in [
        ("Val (`2025-11-03..2026-02-22`)", va_rows),
        ("Holdout26 All (`2026-02-23..2026-06-30`)", h26_rows),
        ("Holdout26 Boxed (`2026-02-23..2026-06-30`)", h26_box),
        ("S27 Full Slate (`2026-10-20..2026-12-05`)", s27_all),
        ("S27 PM Paired (`2026-10-21..2026-12-05`)", s27_pm),
    ]:
        y = np.array([r["y"] for r in grp], dtype=float)
        m_act = np.array([r["margin"] for r in grp], dtype=float)
        p5 = np.array([r["baselines"]["v5"] for r in grp], dtype=float)
        p11 = np.array([r["baselines"]["v11"] for r in grp], dtype=float)
        p51 = np.array([r["baselines"]["v51"] for r in grp], dtype=float)
        p12, mu12 = predict_from_artifact(grp, art)
        rmse = float(np.sqrt(np.mean((mu12 - m_act) ** 2)))
        e5, e11, e51, e12 = _eval_acc(y, p5), _eval_acc(y, p11), _eval_acc(y, p51), _eval_acc(y, p12)
        lines.append(
            f"| {lbl} | {len(grp)} | "
            f"{e5['wc'] * 100:.2f}% / {e5['brier']:.4f} / {e5['ll']:.4f} | "
            f"{e11['wc'] * 100:.2f}% / {e11['brier']:.4f} / {e11['ll']:.4f} | "
            f"{e51['wc'] * 100:.2f}% / {e51['brier']:.4f} / {e51['ll']:.4f} | "
            f"**{e12['wc'] * 100:.2f}% / {e12['brier']:.4f} / {e12['ll']:.4f}** | "
            f"{rmse:.3f} |"
        )

    # 2. Trailing & Era Date Windows (S27 PM paired n=268)
    last_d = date.fromisoformat(max(r["date"] for r in s27_pm))
    p12_pm, _ = predict_from_artifact(s27_pm, art)
    _, p_full = _anchored_full_probs(s27_pm, p12_pm)
    p5_pm = np.array([r["baselines"]["v5"] for r in s27_pm], dtype=float)
    p11_pm = np.array([r["baselines"]["v11"] for r in s27_pm], dtype=float)
    pm_mid = np.array([r["market"]["live"]["pm_mid"] for r in s27_pm], dtype=float)

    win_defs = [
        (
            "3d (`12-03..12-05`)",
            [i for i, r in enumerate(s27_pm) if date.fromisoformat(r["date"]) >= last_d - timedelta(days=2)],
        ),
        (
            "5d (`12-01..12-05`)",
            [i for i, r in enumerate(s27_pm) if date.fromisoformat(r["date"]) >= last_d - timedelta(days=4)],
        ),
        (
            "7d (`11-29..12-05`)",
            [i for i, r in enumerate(s27_pm) if date.fromisoformat(r["date"]) >= last_d - timedelta(days=6)],
        ),
        (
            "15d (`11-21..12-05`)",
            [i for i, r in enumerate(s27_pm) if date.fromisoformat(r["date"]) >= last_d - timedelta(days=14)],
        ),
        (
            "30d (`11-06..12-05`)",
            [i for i, r in enumerate(s27_pm) if date.fromisoformat(r["date"]) >= last_d - timedelta(days=29)],
        ),
        (
            "Live ESPN (`11-21..12-05`)",
            [i for i, r in enumerate(s27_pm) if r["market"]["live"].get("p_espn_ml") is not None],
        ),
        ("Pre-12/04 (`10-21..12-03`)", [i for i, r in enumerate(s27_pm) if r["date"] < "2026-12-04"]),
        ("Full S27 (`10-21..12-05`)", list(range(len(s27_pm)))),
    ]

    lines.extend(
        [
            "",
            "## 2. 2026-27 Trailing Date Windows — Accuracy & Polymarket 1U Flat Execution (6% Taker Fee)",
            "",
            "| Window | `n` | `v5` WC% / Brier | `pm_mid` WC% / Brier | `v12_pure` WC% / Brier | `v5` Net (>=0%) | `v12_pure` Net (>=2%) | `v12_full` Net (>=0%) | `v12_full` Net (>=1.5%) |",
            "|---|---:|---|---|---|---|---|---|---|",
        ]
    )

    for wname, idx in win_defs:
        wrows = [s27_pm[i] for i in idx]
        wy = np.array([r["y"] for r in wrows], dtype=float)
        e5 = _eval_acc(wy, p5_pm[idx])
        epm = _eval_acc(wy, pm_mid[idx])
        e12 = _eval_acc(wy, p12_pm[idx])
        t5 = _eval_trade(wrows, p5_pm[idx], min_net_edge=0.0)
        t12p = _eval_trade(wrows, p12_pm[idx], min_net_edge=0.02)
        t12f0 = _eval_trade(wrows, p_full[idx], min_net_edge=0.0)
        t12f15 = _eval_trade(wrows, p_full[idx], min_net_edge=0.015)
        row_str = (
            f"| {wname} | {len(wrows)} | "
            f"{e5['wc'] * 100:.1f}% / {e5['brier']:.4f} | "
            f"{epm['wc'] * 100:.1f}% / {epm['brier']:.4f} | "
            f"**{e12['wc'] * 100:.1f}% / {e12['brier']:.4f}** | "
            f"{t5['w']}-{t5['l']} ({t5['net']:+.2f}U, {t5['roi'] * 100:+.1f}%) | "
            f"**{t12p['w']}-{t12p['l']} ({t12p['net']:+.2f}U, {t12p['roi'] * 100:+.1f}%)** | "
            f"{t12f0['w']}-{t12f0['l']} ({t12f0['net']:+.2f}U, {t12f0['roi'] * 100:+.1f}%) | "
            f"{t12f15['w']}-{t12f15['l']} ({t12f15['net']:+.2f}U, {t12f15['roi'] * 100:+.1f}%) |"
        )
        lines.append(row_str)

    # 3. Week-by-Week Same-Game Cohort (ET Monday Weeks across 2026-27)
    by_week: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(s27_pm):
        d_et = date.fromisoformat(r["date"])
        wk = (d_et - timedelta(days=d_et.weekday())).isoformat()
        by_week[wk].append(i)

    lines.extend(
        [
            "",
            "## 3. 2026-27 Week-by-Week Same-Game Trajectory",
            "",
            "| ET Week | `n` | `v5` WC% / Brier | `pm_mid` WC% / Brier | `v12_pure` WC% / Brier | `v5` Net (>=0%) | `v11` Net (>=0%) | `v12_pure` Net (>=2%) | `v12_full` Net (>=0%) |",
            "|---|---:|---|---|---|---|---|---|---|",
        ]
    )
    for wk in sorted(by_week):
        idx = by_week[wk]
        wrows = [s27_pm[i] for i in idx]
        wy = np.array([r["y"] for r in wrows], dtype=float)
        e5 = _eval_acc(wy, p5_pm[idx])
        epm = _eval_acc(wy, pm_mid[idx])
        e12 = _eval_acc(wy, p12_pm[idx])
        t5 = _eval_trade(wrows, p5_pm[idx], min_net_edge=0.0)
        t11 = _eval_trade(wrows, p11_pm[idx], min_net_edge=0.0)
        t12p = _eval_trade(wrows, p12_pm[idx], min_net_edge=0.02)
        t12f = _eval_trade(wrows, p_full[idx], min_net_edge=0.0)
        lines.append(
            f"| `{wk}` | {len(wrows)} | "
            f"{e5['wc'] * 100:.1f}% / {e5['brier']:.4f} | "
            f"{epm['wc'] * 100:.1f}% / {epm['brier']:.4f} | "
            f"**{e12['wc'] * 100:.1f}% / {e12['brier']:.4f}** | "
            f"{t5['w']}-{t5['l']} ({t5['net']:+.2f}U) | "
            f"{t11['w']}-{t11['l']} ({t11['net']:+.2f}U) | "
            f"**{t12p['w']}-{t12p['l']} ({t12p['net']:+.2f}U)** | "
            f"{t12f['w']}-{t12f['l']} ({t12f['net']:+.2f}U) |"
        )

    # 4. Also check bi-weekly splits across Val & Holdout26
    lines.extend(
        [
            "",
            "## 4. Historical Monthly Same-Game Comparison (`Val` & `Holdout26` & `S27` Full Slate)",
            "",
            "| Month (`YYYY-MM`) | `n` | `v5` WC% / Brier | `v11` WC% / Brier | `v12_pure` WC% / Brier | Brier Δ (`v12_pure - v5`) |",
            "|---|---:|---|---|---|---:|",
        ]
    )
    hist_oos = va_rows + h26_box + s27_all
    p12_hist, _ = predict_from_artifact(hist_oos, art)
    by_month: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(hist_oos):
        by_month[r["date"][:7]].append(i)
    for m in sorted(by_month):
        idx = by_month[m]
        ym = np.array([hist_oos[i]["y"] for i in idx], dtype=float)
        p5m = np.array([hist_oos[i]["baselines"]["v5"] for i in idx], dtype=float)
        p11m = np.array([hist_oos[i]["baselines"]["v11"] for i in idx], dtype=float)
        e5 = _eval_acc(ym, p5m)
        e11 = _eval_acc(ym, p11m)
        e12 = _eval_acc(ym, p12_hist[idx])
        lines.append(
            f"| `{m}` | {len(idx)} | "
            f"{e5['wc'] * 100:.1f}% / {e5['brier']:.4f} | "
            f"{e11['wc'] * 100:.1f}% / {e11['brier']:.4f} | "
            f"**{e12['wc'] * 100:.1f}% / {e12['brier']:.4f}** | "
            f"**{e12['brier'] - e5['brier']:+.4f}** |"
        )

    out_text = "\n".join(lines) + "\n"
    WINDOW_MD.write_text(out_text, encoding="utf-8")
    print(out_text, flush=True)


if __name__ == "__main__":
    main()
