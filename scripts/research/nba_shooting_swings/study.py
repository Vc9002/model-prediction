"""Predictability test: do pre-game shooting / profile / pace / rest / availability features
improve margin and total accuracy?  Research only, nothing here serves or promotes.

Two tiers (both strictly before the NBA registry holdout, 2026-02-23):
  Tier B  (primary)  the 2024-01-29..2026-02-22 harness games that carry the champion v9
          margin/total mean. Baselines: raw v9, v9 recalibrated on train (a + b*v9), and
          recalibrated + features (ridge / small gradient boosting on the residual).
  Tier A  (secondary, NOT v9) 2018-10..2026-02 with a self-built points-level baseline.
Splits come from ``validation.chronological_split`` (complete-date 60/20/20). Everything is
fit on train; hyper-parameters are chosen on validation; the locked holdout is evaluated by
a separate ``holdout`` command, once, from the frozen file written by ``validate``.

  python scripts/research/nba_shooting_swings/study.py validate
  python scripts/research/nba_shooting_swings/study.py holdout      # refuses to run twice
"""

from __future__ import annotations

import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import OUT

from model_prediction.validation import chronological_split

warnings.filterwarnings("ignore")
HARNESS = Path(__file__).resolve().parents[3] / "data/research/nba_v10/harness"
GROUPS = ("shoot", "profile", "pace", "rest", "avail")
ALPHAS = np.logspace(0, 4.7, 24)
HGB_ITERS = (40, 80, 150, 250)
N_BOOT = 2000
N_PLACEBO = 200


@dataclass
class DateRow:
    date: str


# ------------------------------------------------------------------ design matrices


def design(rows: list[dict], group: str, target: str) -> tuple[np.ndarray, list[str]]:
    """Margin features use home-minus-away matchup differences, total features use sums."""
    cols: dict[str, list[float]] = {}

    def add(name: str, fn) -> None:
        cols[name] = [fn(r["f"], r) for r in rows]

    d = target == "margin"

    def pair(f: dict, a: str, b: str) -> float:
        return f[a] - f[b] if d else f[a] + f[b]

    if group == "shoot":
        for tag in ("3", "2", "ft"):
            add(f"x{tag}", lambda f, r, tag=tag: pair(f, f"x{tag}_h", f"x{tag}_a"))
        add(
            "pl3", lambda f, r: pair({"h": f["pl3_h"] + f["def3_a"], "a": f["pl3_a"] + f["def3_h"]}, "h", "a")
        )
        add("plft", lambda f, r: pair(f, "plft_h", "plft_a"))
    elif group == "profile":
        for k in ("3a", "ftr", "rim", "mid", "tov", "orb"):

            def fn(f: dict, r: dict, k: str = k) -> float:
                h = f[f"r{k}_h"] + f[f"d{k}_a"]
                a = f[f"r{k}_a"] + f[f"d{k}_h"]
                return h - a if d else h + a

            add(f"prof_{k}", fn)
    elif group == "pace":
        add("pace_diff" if d else "pace_sum", lambda f, r: f["pace_h"] - f["pace_a"] if d else f["pace_sum"])
        if not d:
            add("pace_prod", lambda f, r: f["pace_prod"])
            add("pace_abs_gap", lambda f, r: abs(f["pace_h"] - f["pace_a"]))
    elif group == "rest":
        for k in ("rest", "b2b", "g3in4", "g4in6", "dist"):
            add(k, lambda f, r, k=k: pair(f, f"{k}_h", f"{k}_a"))
        add("tz", lambda f, r: pair({"h": abs(f["tz_h"]), "a": abs(f["tz_a"])}, "h", "a"))
        add("alt_home", lambda f, r: f["alt_home"])
    elif group == "avail":
        for k in ("miss_min", "miss_pts", "q_min"):
            add(k, lambda f, r, k=k: pair(f, f"{k}_h", f"{k}_a"))
        add("avail_ok", lambda f, r: f["avail_ok"])
    elif group == "base":
        if d:
            add("net", lambda f, r: (f["ppg_h"] - f["papg_h"]) - (f["ppg_a"] - f["papg_a"]))
            add("off_diff", lambda f, r: f["ppg_h"] - f["ppg_a"])
            add("def_diff", lambda f, r: f["papg_h"] - f["papg_a"])
        else:
            add("level", lambda f, r: f["ppg_h"] + f["papg_a"] + f["ppg_a"] + f["papg_h"])
            add("lg_pts", lambda f, r: f["lg_pts"])
        add("is_post", lambda f, r: float(r["season_type"] != "regular-season"))
    else:
        raise ValueError(group)
    names = list(cols)
    return np.column_stack([cols[n] for n in names]).astype(float), names


def build(rows: list[dict], target: str, groups: tuple[str, ...]) -> np.ndarray:
    if not groups:
        return np.zeros((len(rows), 0))
    return np.hstack([design(rows, g, target)[0] for g in groups])


# ------------------------------------------------------------------ models


class Ridge:
    def __init__(self, alpha: float) -> None:
        self.alpha = alpha

    def fit(self, x: np.ndarray, y: np.ndarray) -> Ridge:
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-9
        z = (x - self.mu) / self.sd
        self.ym = y.mean()
        p = z.shape[1]
        self.beta = (
            np.linalg.solve(z.T @ z + self.alpha * np.eye(p), z.T @ (y - self.ym)) if p else np.zeros(0)
        )
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if not x.shape[1]:
            return np.full(len(x), self.ym)
        return self.ym + ((x - self.mu) / self.sd) @ self.beta


def fit_ridge_val(xtr, ytr, xva, yva, alpha=None):
    """Best alpha on validation MAE (or the frozen one). Returns (model, alpha)."""
    if xtr.shape[1] == 0:
        return Ridge(1.0).fit(xtr, ytr), 1.0
    if alpha is not None:
        return Ridge(alpha).fit(xtr, ytr), alpha
    best = min((np.mean(np.abs(yva - Ridge(a).fit(xtr, ytr).predict(xva))), a) for a in ALPHAS)
    return Ridge(best[1]).fit(xtr, ytr), float(best[1])


def fit_hgb_val(xtr, ytr, xva, yva, n_iter=None):
    def mk(n: int) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.03,
            max_iter=n,
            min_samples_leaf=60,
            l2_regularization=5.0,
            random_state=0,
        )

    if n_iter is not None:
        return mk(n_iter).fit(xtr, ytr), n_iter
    best = min((np.mean(np.abs(yva - mk(n).fit(xtr, ytr).predict(xva))), n) for n in HGB_ITERS)
    return mk(best[1]).fit(xtr, ytr), int(best[1])


# ------------------------------------------------------------------ metrics


def cal_slope(p: np.ndarray, won: np.ndarray) -> tuple[float, float]:
    lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=500).fit(lg, won)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def ece(p: np.ndarray, won: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(
        sum(
            abs(won[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
            for b in range(bins)
            if (idx == b).any()
        )
    )


def margin_metrics(pred: np.ndarray, y: np.ndarray, sigma: float) -> dict[str, float]:
    p = norm.cdf(pred / sigma)
    won = (y > 0).astype(float)
    slope, icpt = cal_slope(p, won)
    return {
        "n": len(y),
        "mae": float(np.mean(np.abs(y - pred))),
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "bias": float(np.mean(y - pred)),
        "winner_correct": float(np.mean((pred > 0) == (y > 0))),
        "brier": float(np.mean((p - won) ** 2)),
        "logloss": float(
            -np.mean(won * np.log(np.clip(p, 1e-6, 1)) + (1 - won) * np.log(np.clip(1 - p, 1e-6, 1)))
        ),
        "cal_slope": slope,
        "cal_intercept": icpt,
        "ece": ece(p, won),
    }


def total_metrics(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    slope = float(np.polyfit(pred, y, 1)[0]) if pred.std() > 1e-9 else float("nan")
    return {
        "n": len(y),
        "mae": float(np.mean(np.abs(y - pred))),
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "bias": float(np.mean(y - pred)),
        "cal_slope_y_on_pred": slope,
        "corr": float(np.corrcoef(pred, y)[0, 1]) if pred.std() > 1e-9 else float("nan"),
    }


def per_game(target: str, pred: np.ndarray, y: np.ndarray, sigma: float) -> dict[str, np.ndarray]:
    out = {"abs": np.abs(y - pred), "sq": (y - pred) ** 2}
    if target == "margin":
        p = norm.cdf(pred / sigma)
        won = (y > 0).astype(float)
        out["wc"] = ((pred > 0) == (y > 0)).astype(float)
        out["brier"] = (p - won) ** 2
    return out


def boot_delta(
    dates: np.ndarray, a: dict[str, np.ndarray], b: dict[str, np.ndarray], seed: int = 0
) -> dict[str, dict[str, float]]:
    """Paired date-block bootstrap of mean(b) - mean(a) per metric (b = candidate, a = reference)."""
    udates, inv = np.unique(dates, return_inverse=True)
    rng = np.random.default_rng(seed)
    out = {}
    for k, a_k in a.items():
        d = b[k] - a_k
        sums = np.bincount(inv, weights=d, minlength=len(udates))
        cnt = np.bincount(inv, minlength=len(udates)).astype(float)
        idx = rng.integers(0, len(udates), size=(N_BOOT, len(udates)))
        est = sums[idx].sum(1) / cnt[idx].sum(1)
        out[k] = {"delta": float(d.mean()), "lo": float(np.quantile(est, 0.025)), "hi": float(np.quantile(est, 0.975)),
                  "boot_sd": float(est.std())}  # fmt: skip
    return out


# ------------------------------------------------------------------ data


def load_rows() -> list[dict]:
    with open(OUT / "features.jsonl", encoding="utf-8") as h:
        rows = [json.loads(line) for line in h]
    return [r for r in rows if r["n_h"] >= 10 and r["n_a"] >= 10 and r["date"] >= "2018-10-01"]


def load_harness() -> dict[str, dict]:
    v9 = {}
    with open(HARNESS / "v9.jsonl", encoding="utf-8") as h:
        for line in h:
            r = json.loads(line)
            v9[r["event_id"]] = {"v9_margin": r["model_margin"], "v9_total": r["model_total"],
                                 "line_margin": r["line_margin"], "line_total": r["line_total"]}  # fmt: skip
    with open(HARNESS / "v91_total_final.jsonl", encoding="utf-8") as h:
        for line in h:
            r = json.loads(line)
            if r["event_id"] in v9:
                v9[r["event_id"]]["v92_total"] = r["model_total"]
    return v9


def split_rows(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict], dict]:
    _tr, va, ho, meta = chronological_split([DateRow(r["date"]) for r in rows])  # type: ignore[arg-type]
    v0, h0 = va[0].date, ho[0].date
    return (
        [r for r in rows if r["date"] < v0],
        [r for r in rows if v0 <= r["date"] < h0],
        [r for r in rows if r["date"] >= h0],
        meta,
    )


# ------------------------------------------------------------------ one tier / target


def run_tier(tier: str, target: str, frozen: dict | None, mode: str) -> dict:
    """mode 'val' evaluates validation (tuning allowed); 'hold' evaluates the holdout with frozen settings."""
    rows = load_rows()
    ycol = "y_margin" if target == "margin" else "y_total"
    if tier == "B":
        hz = load_harness()
        rows = [r for r in rows if r["event_id"] in hz]
        for r in rows:
            r["h"] = hz[r["event_id"]]
    # Tier A rows come from the tier-A split; tier B is re-split on its own dates
    tr, va, ho, meta = split_rows(rows)
    test = ho if mode == "hold" else va
    y_tr = np.array([r[ycol] for r in tr], float)
    y_va = np.array([r[ycol] for r in va], float)
    y_te = np.array([r[ycol] for r in test], float)
    dates = np.array([r["date"] for r in test])
    res: dict = {
        "tier": tier,
        "target": target,
        "mode": mode,
        "split": meta,
        "n_test": len(test),
        "models": {},
    }
    new_frozen: dict = {}
    fz = frozen or {}
    feat_groups = GROUPS

    def mats(groups: tuple[str, ...]):
        return tuple(build(s, target, groups) for s in (tr, va, test))

    # ---- baseline predictions (train / val / test)
    if tier == "B":
        key = "v9_margin" if target == "margin" else "v92_total"
        base = {
            n: np.array([r["h"][key] for r in s], float) for n, s in (("tr", tr), ("va", va), ("te", test))
        }
        raw = {
            "raw_v9": {
                n: np.array([r["h"]["v9_margin" if target == "margin" else "v9_total"] for r in s], float)
                for n, s in (("tr", tr), ("va", va), ("te", test))
            },
        }
        if target == "total":
            raw["raw_v92_mean"] = base
        raw["line_reference"] = {
            n: np.array([r["h"]["line_margin" if target == "margin" else "line_total"] for r in s], float)
            for n, s in (("tr", tr), ("va", va), ("te", test))
        }
        a_b = np.polyfit(base["tr"], y_tr, 1)  # recalibration y = a + b*pred, fit on train only
        recal = {n: a_b[1] + a_b[0] * base[n] for n in base}
        res["recalibration"] = {"slope": float(a_b[0]), "intercept": float(a_b[1])}
        preds_base = {n: recal[n] for n in recal}
        offset = preds_base
        ref_name = "recal_v9" if target == "margin" else "recal_v92"
        pred_ref = {"tr": offset["tr"], "va": offset["va"], "te": offset["te"]}
        models_pred = {ref_name: pred_ref}
        for nm, d in raw.items():
            models_pred[nm] = {"tr": d["tr"], "va": d["va"], "te": d["te"]}
        base_groups: tuple[str, ...] = ()
    else:
        ref_name = "ridge_base"
        offset = {n: np.zeros(len(s)) for n, s in (("tr", tr), ("va", va), ("te", test))}
        base_groups = ("base",)
        models_pred = {}
        xtr, xva, xte = mats(base_groups)
        m, a = fit_ridge_val(xtr, y_tr, xva, y_va, fz.get(ref_name))
        new_frozen[ref_name] = a
        models_pred[ref_name] = {"tr": m.predict(xtr), "va": m.predict(xva), "te": m.predict(xte)}

    def feature_model(name: str, groups: tuple[str, ...], kind: str) -> None:
        # Tier B: residual of the recalibrated v9 on features. Tier A: base + groups on y.
        allg = base_groups + groups
        xtr, xva, xte = mats(allg)
        off = offset
        t_tr, t_va = y_tr - off["tr"], y_va - off["va"]
        if kind == "ridge":
            m, a = fit_ridge_val(xtr, t_tr, xva, t_va, fz.get(name))
        else:
            m, a = fit_hgb_val(xtr, t_tr, xva, t_va, fz.get(name))
        new_frozen[name] = a
        models_pred[name] = {"tr": off["tr"] + m.predict(xtr), "va": off["va"] + m.predict(xva),
                             "te": off["te"] + m.predict(xte)}  # fmt: skip

    fz = {
        **fz,
        "ridge_fixed300": 300.0,
    }  # fixed-alpha twin used only to size the paired-difference noise (power)
    feature_model("ridge_all", feat_groups, "ridge")
    feature_model("ridge_fixed300", feat_groups, "ridge")
    feature_model("hgb_all", feat_groups, "hgb")
    if tier == "A":
        feature_model("hgb_base", (), "hgb")
    for g in feat_groups:
        feature_model(f"add_{g}", (g,), "ridge")
        feature_model(f"drop_{g}", tuple(x for x in feat_groups if x != g), "ridge")

    # ---- metrics
    ref_va_resid = y_va - models_pred[ref_name]["va"]
    sigma = float(ref_va_resid.std()) if target == "margin" else 0.0
    sig = {}
    for name, p in models_pred.items():
        sig[name] = float((y_va - p["va"]).std())
    ref_pg = per_game(target, models_pred[ref_name]["te"], y_te, sig[ref_name])
    for name, p in models_pred.items():
        if target == "margin":
            met = margin_metrics(p["te"], y_te, sig[name])
        else:
            met = total_metrics(p["te"], y_te)
        pg = per_game(target, p["te"], y_te, sig[name])
        entry = {"metrics": met}
        if name != ref_name and not name.startswith(("raw_", "line_")):
            entry["delta_vs_ref"] = boot_delta(dates, ref_pg, pg)
        res["models"][name] = entry
    res["reference"] = ref_name
    res["sigma_ref"] = sigma
    res["sd_ref_resid_val"] = float(ref_va_resid.std())
    if mode == "val":
        res["frozen"] = new_frozen
        res["placebo"] = placebo(
            tier, target, tr, va, y_tr, y_va, offset, base_groups, models_pred[ref_name]["va"], ref_name
        )
    # keep per-game predictions for follow-up analyses (flip test) in the run object
    res["_test_ids"] = [r["event_id"] for r in test]
    res["_dates"] = [r["date"] for r in test]
    res["_pred"] = {
        k: v["te"].tolist() for k, v in models_pred.items() if k in (ref_name, "ridge_all", "hgb_all")
    }
    res["_y"] = y_te.tolist()
    return res


def placebo(tier, target, tr, va, y_tr, y_va, offset, base_groups, ref_va, ref_name):
    """Shuffle whole feature rows across games, refit with validation-chosen alpha, 200 times.
    Reports the validation MAE gain of the real all-feature ridge vs the shuffled distribution."""
    rng = np.random.default_rng(7)
    allrows = tr + va
    x_all = build(allrows, target, GROUPS)
    xb = build(allrows, target, base_groups) if base_groups else np.zeros((len(allrows), 0))
    ntr = len(tr)
    ref_mae = float(np.mean(np.abs(y_va - ref_va)))
    off_tr, off_va = offset["tr"], offset["va"]
    t_tr, t_va = y_tr - off_tr, y_va - off_va

    def gain(perm: np.ndarray | None) -> float:
        xs = x_all if perm is None else x_all[perm]
        x = np.hstack([xb, xs])
        m, _ = fit_ridge_val(x[:ntr], t_tr, x[ntr:], t_va)
        return ref_mae - float(np.mean(np.abs(y_va - (off_va + m.predict(x[ntr:])))))

    real = gain(None)
    null = np.array([gain(rng.permutation(len(allrows))) for _ in range(N_PLACEBO)])
    return {
        "real_gain_val_mae": real,
        "null_mean": float(null.mean()),
        "null_sd": float(null.std()),
        "null_p95": float(np.quantile(null, 0.95)),
        "p_value_ge_real": float((1 + (null >= real).sum()) / (1 + len(null))),
        "reps": N_PLACEBO,
    }


# ------------------------------------------------------------------ cli


def summarize(res: dict) -> str:
    lines = [
        f"== tier {res['tier']} {res['target']} [{res['mode']}] n_test={res['n_test']} ref={res['reference']}"
    ]
    for name, e in res["models"].items():
        m = e["metrics"]
        d = e.get("delta_vs_ref", {}).get("abs")
        ds = f" dMAE={d['delta']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}]" if d else ""
        extra = f" wc={m['winner_correct']:.3f} brier={m['brier']:.4f}" if "brier" in m else ""
        lines.append(f"  {name:14s} mae={m['mae']:.3f} bias={m['bias']:+.2f}{extra}{ds}")
    if "placebo" in res:
        lines.append(
            "  placebo: "
            + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res["placebo"].items()})
        )
    return "\n".join(lines)


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "validate":
        out, frozen = {}, {}
        for tier in ("B", "A"):
            for target in ("margin", "total"):
                r = run_tier(tier, target, None, "val")
                print(summarize(r), flush=True)
                frozen[f"{tier}_{target}"] = r["frozen"]
                out[f"{tier}_{target}"] = r
        (OUT / "frozen.json").write_text(json.dumps(frozen, indent=1))
        (OUT / "val_results.json").write_text(json.dumps(out))
    elif cmd == "holdout":
        path = OUT / "holdout_results.json"
        if path.exists():
            raise SystemExit("holdout already evaluated once; refusing to run again")
        frozen = json.loads((OUT / "frozen.json").read_text())
        out = {}
        for tier in ("B", "A"):
            for target in ("margin", "total"):
                r = run_tier(tier, target, frozen[f"{tier}_{target}"], "hold")
                print(summarize(r), flush=True)
                out[f"{tier}_{target}"] = r
        path.write_text(json.dumps(out))
    else:
        raise SystemExit("usage: study.py validate|holdout")


if __name__ == "__main__":
    main()
