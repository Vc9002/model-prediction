"""Feature-lab evaluation (quick-261127-3kr T2). RESEARCH ONLY. Written AFTER the pin commit (faa59819).

Order, enforced in ``run``: verify_pin -> library sha -> guarded join of train + validation outcomes ->
shuffled plumbing -> validation screen -> ONE logged holdout read (read_log.jsonl appended before any holdout
outcome is joined) -> holdout.json -> feature_lab_card.md. Any guard refusal exits 2.

    python scripts/nba_research/lab_261127/evaluate.py run                      # the real, one-shot run
    python scripts/nba_research/lab_261127/evaluate.py run --fabricate 7 --out <scratch>   # dry run, fake scores
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as ft
import lab_common as lc

REPO = lc.REPO
OUT = REPO / "outputs/nba/lab_261127"
BASE = ft.BASE
PROD_START = "2024-01-29"
K_H = 15
PLUMB_SEEDS = (101, 102, 103, 104, 105)
SIGMA = {"spread": 14.0, "total": 18.0}
PRICE_TOKEN = re.compile(r"(?<![\w.])[+-]\d{3}(?![\d.%])")
MARKET_GROUP = {"cover": "spread", "over": "total"}  # V10 probability candidates belong to their market


class GuardError(Exception):
    """A pre-registration or current-season guard refused the run (exit 2)."""


# ------------------------------------------------------------------ bootstrap (mirrors lab_common.cluster_bootstrap)


def boot(
    terms: Mapping[str, np.ndarray],
    dates: Sequence[str],
    fn: Callable[[Mapping[str, float]], float],
    draws: int = lc.BOOTSTRAP_DRAWS,
    seed: int = lc.BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Date-clustered percentile bootstrap; same resampling stream as lab_common.cluster_bootstrap.

    Returns the point, the plain 95% bounds, the one-sided K_h bound and a one-sided p for "stat > 0".
    """
    unique = {d: i for i, d in enumerate(sorted(set(dates)))}
    codes = np.array([unique[d] for d in dates], dtype=np.int64)
    n_dates = len(unique)
    per = {k: np.bincount(codes, weights=np.asarray(v, float), minlength=n_dates) for k, v in terms.items()}
    point = fn({k: float(v.sum()) for k, v in per.items()})
    rng = np.random.default_rng(seed)
    vals = np.empty(draws)
    for i in range(draws):
        counts = np.bincount(rng.integers(0, n_dates, size=n_dates), minlength=n_dates)
        vals[i] = fn({k: float(counts @ v) for k, v in per.items()})
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        nan = float("nan")
        return {
            "point": point,
            "lo95": nan,
            "hi95": nan,
            "lo_kh": nan,
            "p_one_sided": nan,
            "n_dates": n_dates,
        }
    lo, hi = np.percentile(vals, [2.5, 97.5])
    lo_kh = float(np.percentile(vals, 100 * 0.05 / K_H))
    p = (float(np.sum(vals <= 0)) + 1.0) / (len(vals) + 1.0)
    return {
        "point": float(point),
        "lo95": float(lo),
        "hi95": float(hi),
        "lo_kh": lo_kh,
        "p_one_sided": p,
        "n_dates": n_dates,
        "draws": len(vals),
    }


def mean_fn(s: Mapping[str, float]) -> float:
    return s["d"] / s["n"] if s["n"] else float("nan")


def stat_mean(d: np.ndarray, dates: Sequence[str], draws: int) -> dict[str, Any]:
    return boot({"d": d, "n": np.ones(len(d))}, dates, mean_fn, draws=draws)


def holm(pvals: Mapping[str, float]) -> dict[str, float]:
    items = sorted((p, k) for k, p in pvals.items() if np.isfinite(p))
    m = len(items)
    out, running = {}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


# ------------------------------------------------------------------ guards and data


def guard(
    rule_path: Path = ft.RULE_PATH, sha_path: Path = ft.SHA_PATH, library_path: Path = ft.LIBRARY_PATH
) -> tuple[dict[str, Any], dict[str, str]]:
    try:
        pin = lc.verify_pin(rule_path, sha_path)
    except lc.PinError as exc:
        raise GuardError(f"pin refused: {exc}") from None
    rule = json.loads(Path(rule_path).read_text(encoding="utf-8"))
    if lc.file_sha256(library_path) != rule["library_sha256"]:
        raise GuardError("library sha differs from the pinned rule")
    return rule, pin


def zscore_fit(train: pd.DataFrame, cols: Sequence[str]) -> dict[str, Any]:
    """Train-only preprocessing: mean / SD and the columns that get a missing indicator."""
    mu = train[list(cols)].mean()
    sd = train[list(cols)].std(ddof=0).replace(0, 1.0).fillna(1.0)
    ind = [c for c in cols if train[c].isna().any()]
    return {"cols": list(cols), "mu": mu, "sd": sd, "ind": ind}


def zscore_apply(z: Mapping[str, Any], frame: pd.DataFrame) -> np.ndarray:
    x = frame[z["cols"]].astype(float)
    miss = x[z["ind"]].isna().astype(float).to_numpy() if z["ind"] else np.empty((len(x), 0))
    x = (x.fillna(z["mu"]) - z["mu"]) / z["sd"]
    return np.hstack([x.to_numpy(), miss])


def design(frame: pd.DataFrame, option: Mapping[str, Any], line_col: str) -> pd.DataFrame:
    cols = {c: frame[c] for c in option.get("cols", [])}
    for c in option.get("gap_cols", []):
        cols[f"gap:{c}"] = frame[c] - frame[line_col]
    return pd.DataFrame(cols, index=frame.index)


def fit_model(train_x: pd.DataFrame, y: np.ndarray, estimator: str, alpha: float, hgb: Mapping[str, Any]):
    z = zscore_fit(train_x, list(train_x.columns))
    xt = zscore_apply(z, train_x)
    if estimator == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor

        model = HistGradientBoostingRegressor(**hgb).fit(xt, y)
    else:
        from sklearn.linear_model import Ridge

        model = Ridge(alpha=alpha).fit(xt, y)
    return z, model


def predict(fitted, frame_x: pd.DataFrame) -> np.ndarray:
    z, model = fitted
    return model.predict(zscore_apply(z, frame_x))


def served_probs(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    out["p_cover"] = norm.cdf((frame["v9_model_margin"] - frame["line_margin"]) / SIGMA["spread"])
    p91 = np.clip(
        1.0 - norm.cdf((frame["line_total"] - frame["v91t_model_total"]) / SIGMA["total"]), 1e-6, 1 - 1e-6
    )
    out["p_over"] = 1.0 / (1.0 + np.exp(-0.105 * np.log(p91 / (1.0 - p91))))
    out["p_ml"] = frame["lr5_p_home"]
    return out


def load_frames() -> dict[str, pd.DataFrame]:
    cohort = pd.read_parquet(BASE / "cohort.parquet")
    lib = pd.read_parquet(ft.LIBRARY_PATH)
    deep = pd.read_parquet(
        BASE / "served_rows.parquet",
        columns=["event_id", "v9_model_margin", "v91t_model_total", "lr5_p_home"],
    )
    prod = pd.read_parquet(BASE / "served_prod_rows.parquet")
    prod = prod[prod["in_cohort"].astype(bool)][
        ["event_id", "v9_model_margin", "v91t_model_total", "lr5_p_home"]
    ]
    for name, frame in (("cohort", cohort), ("library", lib)):
        ft.assert_prior_frame(frame, name)
    keep = ["event_id", "line_margin", "line_total", "event_start_utc"]
    base = lib.merge(cohort[keep], on="event_id", how="inner")
    return {"base": base, "deep": deep, "prod": prod, "cohort": cohort}


def fabricate_scoreboard(
    cohort: pd.DataFrame, seed: int, centre: Mapping[str, tuple[float, float]] | None = None
) -> list[dict[str, Any]]:
    """DRY RUN ONLY: fake prior-season scores (never real) to exercise the whole path.

    Scores are centred on the close, or on ``centre`` (event_id -> (margin, total)) to plant a signal.
    """
    rng = np.random.default_rng(seed)
    out = []
    for r in cohort.itertuples(index=False):
        cm, ct = (centre or {}).get(r.event_id, (float(r.line_margin), float(r.line_total)))
        margin = cm + rng.normal(0, 13)
        total = ct + rng.normal(0, 18)
        h = round((total + margin) / 2)
        a = round((total - margin) / 2)
        out.append(
            {
                "event_id": r.event_id,
                "season_year": int(r.season_year),
                "et_date": r.et_date,
                "event_start_utc": r.event_start_utc,
                "status": "completed",
                "home_score": h,
                "away_score": a,
            }
        )
    return out


def attach(frame: pd.DataFrame, joined: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    sc = pd.DataFrame(joined)[["event_id", "home_score", "away_score"]]
    out = frame.merge(sc, on="event_id", how="inner")
    out["y_margin"] = out["home_score"] - out["away_score"]
    out["y_total"] = out["home_score"] + out["away_score"]
    return out.drop(columns=["home_score", "away_score"])


# ------------------------------------------------------------------ one candidate


class Evaluator:
    def __init__(
        self,
        rule: Mapping[str, Any],
        frames: Mapping[str, pd.DataFrame],
        data: pd.DataFrame,
        draws: int,
        plumbing: bool = False,
    ) -> None:
        self.rule, self.draws, self.plumbing = rule, draws, plumbing
        self.val_start = rule["split"]["validation_start"]
        self.hold_start = rule["split"]["holdout_start"]
        self.alphas = rule["estimators"]["ridge_alpha_grid"]
        self.hgb = rule["estimators"]["hgb"]
        d = data.copy()
        d["split"] = [lc.split_of(x, self.val_start, self.hold_start) for x in d["et_date"]]
        d["b2b_any"] = ((d["b0__home_b2b"] > 0) | (d["b0__away_b2b"] > 0)).astype(bool)
        d["early"] = d["days_from_opener"] <= ft.EARLY_WINDOW_DAYS
        self.data = d
        prod = frames["prod"].set_index("event_id")
        self.prod_ids = set(prod.index)
        self.prod = prod
        self.deep = frames["deep"].set_index("event_id")
        self.fits: dict[str, Any] = {}

    # -- row sets
    def rows(self, spec: Mapping[str, Any], part: str) -> pd.DataFrame:
        d = self.data
        if spec.get("seasons"):
            d = d[d["season_year"].isin(spec["seasons"])]
        if spec.get("subset") == "early":
            d = d[d["early"]]
        if part == "train":
            return d[d["split"] == "train"]
        if spec["target"] == "a":
            d = d[d["event_id"].isin(self.prod_ids)]
            if part == "validation":
                d = d[(d["split"] == "validation") & (d["et_date"] >= PROD_START)]
            else:
                d = d[d["split"] == "holdout"]
            served = self.prod.loc[d["event_id"]].reset_index(drop=True)
            d = d.reset_index(drop=True)
            for c in ("v9_model_margin", "v91t_model_total", "lr5_p_home"):
                d[c] = served[c].to_numpy()
            return d
        return d[d["split"] == part]

    # -- primary terms
    @staticmethod
    def y_of(spec: Mapping[str, Any], d: pd.DataFrame) -> np.ndarray:
        m = spec["market"]
        if spec["target"] == "a":
            return d["y_margin" if m in ("spread", "cover", "moneyline") else "y_total"].to_numpy(float)
        return (
            (d["y_margin"] - d["line_margin"]).to_numpy(float)
            if m == "spread"
            else (d["y_total"] - d["line_total"]).to_numpy(float)
        )

    def evaluate_option(self, spec, option, alpha, train, evald):
        m = spec["market"]
        line = "line_margin" if m == "spread" else "line_total"
        y = self.y_of(spec, train)
        est = option.get("estimator", "ridge")
        fitted = fit_model(design(train, option, line), y, est, alpha, self.hgb)
        pred = predict(fitted, design(evald, option, line))
        resid_sd = float(np.std(y - predict(fitted, design(train, option, line))))
        return fitted, pred, resid_sd, float(np.mean(y)) if spec["target"] == "b" else None

    def primary_terms(self, spec, d, pred, ref=None):
        """Per-row improvement terms (positive = candidate better) and the row mask used."""
        y = self.y_of(spec, d)
        if spec["target"] == "a":
            served = d["v9_model_margin" if spec["market"] == "spread" else "v91t_model_total"].to_numpy(
                float
            )
            base = served if ref is None else ref
            return np.abs(y - base) - np.abs(y - pred), np.ones(len(y), bool)
        ybar = self.ybar if ref is None else ref
        return (y - ybar) ** 2 - (y - pred) ** 2, np.ones(len(y), bool)

    # -- the main entry
    def run_candidate(
        self, spec: Mapping[str, Any], part: str = "validation", chosen: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        kind = spec["kind"]
        if kind == "calibration":
            return self._calibration(spec, part, chosen)
        if kind == "joint_coherent_ml":
            return self._coherent_ml(spec, part, chosen)
        train = self.rows(spec, "train")
        val = self.rows(spec, "validation")
        y_tr = self.y_of(spec, train)
        self.ybar = float(np.mean(y_tr))
        options = spec["options"]
        grid = []
        if chosen is None:
            ref_val = self._plumb_ref(spec, train, val)
            for key, opt in options.items():
                alphas = [None] if opt.get("estimator") == "hgb" else self.alphas
                for alpha in alphas:
                    _, pred, _, _ = self.evaluate_option(spec, opt, alpha or 1.0, train, val)
                    terms, _ = self.primary_terms(spec, val, pred, ref=ref_val)
                    grid.append((float(np.mean(terms)), key, alpha))
            best = max(grid, key=lambda g: g[0]) if grid else None
            chosen = {"option": best[1], "alpha": best[2]}
        evald = val if part == "validation" else self.rows(spec, "holdout")
        opt = options[chosen["option"]]
        fitted, pred, resid_sd, _ = self.evaluate_option(spec, opt, chosen["alpha"] or 1.0, train, evald)
        self.fits[spec["id"]] = {"fitted": fitted, "option": opt, "resid_sd": resid_sd, "chosen": chosen}
        ref = self._plumb_ref(spec, train, evald)
        terms, _ = self.primary_terms(spec, evald, pred, ref=ref)
        dates = evald["et_date"].tolist()
        res: dict[str, Any] = {
            "id": spec["id"],
            "chosen": chosen,
            "n": len(evald),
            "primary": spec["primary"],
            "stat": stat_mean(terms, dates, self.draws),
        }
        if self.plumbing:
            return res
        res["secondary"] = self._secondary(spec, evald, pred, chosen, part)
        res["by_season"] = {
            int(s): float(np.mean(terms[(evald["season_year"] == s).to_numpy()]))
            for s in sorted(evald["season_year"].unique())
        }
        res["subgroups"] = {
            k: (float(np.mean(terms[evald[k].to_numpy()])) if evald[k].any() else None)
            for k in ("early", "b2b_any")
        }
        if spec["target"] == "a":
            b0 = self._b0_pred(spec, train, evald)
            inc = np.abs(self.y_of(spec, evald) - b0) - np.abs(self.y_of(spec, evald) - pred)
            res["increment_vs_b0"] = stat_mean(inc, dates, self.draws)
            served_terms, _ = self.primary_terms(spec, evald, b0)
            res["b0_vs_served"] = float(np.mean(served_terms))
        return res

    def _b0_pred(self, spec, train, evald):
        opt = {"cols": ft.B0_COLS[spec["market"]]}
        line = "line_margin" if spec["market"] == "spread" else "line_total"
        best, best_pred = None, None
        val = self.rows(spec, "validation")
        for alpha in self.alphas:
            fitted = fit_model(design(train, opt, line), self.y_of(spec, train), "ridge", alpha, self.hgb)
            score = float(np.mean(np.abs(self.y_of(spec, val) - predict(fitted, design(val, opt, line)))))
            if best is None or score < best:
                best, best_pred = score, predict(fitted, design(evald, opt, line))
        return best_pred

    def _plumb_ref(self, spec, train, evald):
        if not self.plumbing or spec["target"] != "a":
            return None
        return self._b0_pred(spec, train, evald)

    def _secondary(self, spec, d, pred, chosen, part):
        y = self.y_of(spec, d)
        m = spec["market"]
        out: dict[str, Any] = {}
        if spec["target"] == "a":
            line = d["line_margin" if m == "spread" else "line_total"].to_numpy(float)
            served = d["v9_model_margin" if m == "spread" else "v91t_model_total"].to_numpy(float)
            out["rmse_delta"] = float(np.sqrt(np.mean((y - served) ** 2)) - np.sqrt(np.mean((y - pred) ** 2)))
            out["mae_served"] = float(np.mean(np.abs(y - served)))
            out["mae_candidate"] = float(np.mean(np.abs(y - pred)))
            out["mae_close"] = float(np.mean(np.abs(y - line)))
            push = y == line
            o = (y > line).astype(float)
            sig = SIGMA[m]
            if m == "spread":
                pc = norm.cdf((pred - line) / sig)
                ps = served_probs(d)["p_cover"].to_numpy()
            else:
                pc = 1.0 - norm.cdf((line - pred) / sig)
                ps = served_probs(d)["p_over"].to_numpy()
            k = ~push
            out["brier_served"] = float(np.mean((ps[k] - o[k]) ** 2))
            out["brier_candidate"] = float(np.mean((pc[k] - o[k]) ** 2))
            out["prob_brier_delta"] = stat_mean(
                (ps[k] - o[k]) ** 2 - (pc[k] - o[k]) ** 2, d["et_date"][k].tolist(), self.draws
            )
            return out
        out["slope"] = float(np.polyfit(pred, y, 1)[0]) if np.std(pred) > 0 else float("nan")
        sig = SIGMA[m]
        k = y != 0
        o = (y > 0).astype(float)
        pc = norm.cdf(pred / sig)
        out["cover_brier_candidate"] = float(np.mean((pc[k] - o[k]) ** 2))
        out["cover_brier_line_only"] = float(np.mean((norm.cdf(self.ybar / sig) - o[k]) ** 2))
        thr = chosen.get("threshold")
        if thr is None:
            thr = self._choose_threshold(pred, y)
            chosen["threshold"] = thr
        out["threshold"] = thr
        out["side"] = self._side_stats(pred, y, thr, d["et_date"].tolist())
        return out

    def _choose_threshold(self, pred, y):
        best = None
        for thr in self.rule["target_b"]["threshold_grid"]:
            bets = (np.abs(pred) >= thr) & (y != 0)
            n = int(bets.sum())
            if n < 200:
                continue
            wins = np.sign(pred[bets]) == np.sign(y[bets])
            roi = float(np.mean(lc.flat_roi(wins, lc.PINNED_PRICE["taker_cost"])))
            if best is None or (roi, n) > (best[0], best[1]):
                best = (roi, n, thr)
        return best[2] if best else self.rule["target_b"]["threshold_grid"][0]

    def _side_stats(self, pred, y, thr, dates):
        bets = (np.abs(pred) >= thr) & (y != 0)
        n = int(bets.sum())
        if n == 0:
            return {"bets": 0}
        wins = np.sign(pred[bets]) == np.sign(y[bets])
        bdates = [dt for dt, b in zip(dates, bets, strict=True) if b]
        ret = lc.flat_roi(wins, lc.PINNED_PRICE["taker_cost"])
        return {
            "bets": n,
            "hit_rate": float(np.mean(wins)),
            "taker_roi": stat_mean(ret, bdates, self.draws),
            "maker_ref_roi": float(np.mean(lc.flat_roi(wins, lc.PINNED_PRICE["maker_cost"]))),
            "sensitivity_roi": float(np.mean(lc.flat_roi(wins, lc.PINNED_PRICE["sensitivity_cost"]))),
        }

    # -- probability candidates
    def _prob_rows(self, spec, part):
        market = spec["market"]
        if part == "train":
            d = self.data[self.data["split"] == "train"]
            src = self.deep.loc[d["event_id"]].reset_index(drop=True)
            d = d.reset_index(drop=True)
            for c in ("v9_model_margin", "v91t_model_total", "lr5_p_home"):
                d[c] = src[c].to_numpy()
        else:
            d = self.rows({"target": "a", "market": market}, part)
        sp = served_probs(d)
        if market == "cover":
            p, o, keep = sp["p_cover"], (d["y_margin"] > d["line_margin"]), d["y_margin"] != d["line_margin"]
        elif market == "over":
            p, o, keep = sp["p_over"], (d["y_total"] > d["line_total"]), d["y_total"] != d["line_total"]
        else:
            p, o, keep = sp["p_ml"], (d["y_margin"] > 0), d["y_margin"] != 0
        keep = keep.to_numpy() & np.isfinite(p.to_numpy())
        return d[keep].reset_index(drop=True), np.clip(p.to_numpy()[keep], 1e-6, 1 - 1e-6), o.to_numpy()[keep]

    def _calibration(self, spec, part, chosen):
        _, p_tr, o_tr = self._prob_rows(spec, "train")
        dv, p_v, o_v = self._prob_rows(spec, "validation")
        cals = {m: calibrator(m, p_tr, o_tr) for m in spec["options"]}
        ref_v = np.full(len(o_v), float(np.mean(o_tr))) if self.plumbing else p_v
        if chosen is None:
            scores = {
                m: float(np.mean((ref_v - o_v) ** 2 - (cals[m](p_v) - o_v) ** 2)) for m in spec["options"]
            }
            chosen = {"option": max(scores, key=lambda k: scores[k]), "alpha": None}
        de, p_e, o_e = (dv, p_v, o_v) if part == "validation" else self._prob_rows(spec, "holdout")
        ref = np.full(len(o_e), float(np.mean(o_tr))) if self.plumbing else p_e
        pc = cals[chosen["option"]](p_e)
        terms = (ref - o_e) ** 2 - (pc - o_e) ** 2
        res = {
            "id": spec["id"],
            "chosen": chosen,
            "n": len(o_e),
            "primary": "brier",
            "stat": stat_mean(terms, de["et_date"].tolist(), self.draws),
        }
        if not self.plumbing:
            res["secondary"] = {
                "brier_served": float(np.mean((p_e - o_e) ** 2)),
                "brier_candidate": float(np.mean((pc - o_e) ** 2)),
                "logloss_served": logloss(p_e, o_e),
                "logloss_candidate": logloss(pc, o_e),
            }
            res["by_season"] = {
                int(s): float(np.mean(terms[(de["season_year"] == s).to_numpy()]))
                for s in sorted(de["season_year"].unique())
            }
            res["subgroups"] = {
                k: (float(np.mean(terms[de[k].to_numpy()])) if de[k].any() else None)
                for k in ("early", "b2b_any")
            }
        return res

    def _coherent_ml(self, spec, part, chosen):
        src = self.fits.get(spec["options"]["all"]["from"])
        if src is None:
            raise RuntimeError(f"{spec['id']} needs its spread model first")
        de, p_e, o_e = self._prob_rows({"market": "moneyline", "target": "a"}, part)
        _, _, o_tr = self._prob_rows({"market": "moneyline", "target": "a"}, "train")
        pred = predict(src["fitted"], design(de, src["option"], "line_margin"))
        pc = np.clip(norm.cdf(pred / src["resid_sd"]), 1e-6, 1 - 1e-6)
        ref = np.full(len(o_e), float(np.mean(o_tr))) if self.plumbing else p_e
        terms = (ref - o_e) ** 2 - (pc - o_e) ** 2
        res = {
            "id": spec["id"],
            "chosen": chosen or {"option": "all", "alpha": src["chosen"]["alpha"]},
            "n": len(o_e),
            "primary": "brier",
            "stat": stat_mean(terms, de["et_date"].tolist(), self.draws),
        }
        if not self.plumbing:
            res["secondary"] = {
                "brier_served": float(np.mean((p_e - o_e) ** 2)),
                "brier_candidate": float(np.mean((pc - o_e) ** 2)),
                "logloss_served": logloss(p_e, o_e),
                "logloss_candidate": logloss(pc, o_e),
            }
        return res


def logloss(p: np.ndarray, o: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(o * np.log(p) + (1 - o) * np.log(1 - p)))


def calibrator(method: str, p: np.ndarray, o: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    from sklearn.linear_model import LogisticRegression

    if method == "isotonic":
        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p, o)
        return lambda q: np.clip(iso.predict(q), 1e-6, 1 - 1e-6)
    if method == "beta":

        def feats(q):
            q = np.clip(q, 1e-6, 1 - 1e-6)
            return np.column_stack([np.log(q), -np.log(1 - q)])
    else:

        def feats(q):
            q = np.clip(q, 1e-6, 1 - 1e-6)
            return np.log(q / (1 - q)).reshape(-1, 1)

    lr = LogisticRegression(C=1e6, max_iter=1000).fit(feats(p), o.astype(int))
    return lambda q: lr.predict_proba(feats(q))[:, 1]


# ------------------------------------------------------------------ stages


def screen(rule: Mapping[str, Any], frames, data, draws: int, plumbing: bool = False) -> list[dict[str, Any]]:
    ev = Evaluator(rule, frames, data, draws, plumbing=plumbing)
    specs = sorted(rule["candidates"], key=lambda s: s["kind"] == "joint_coherent_ml")
    return [ev.run_candidate(spec) for spec in specs]


def market_group(market: str) -> str:
    return MARKET_GROUP.get(market, market)


def shortlist(results: Sequence[Mapping[str, Any]], rule: Mapping[str, Any]) -> list[str]:
    by_key: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    spec_of = {s["id"]: s for s in rule["candidates"]}
    for r in results:
        s = spec_of[r["id"]]
        if np.isfinite(r["stat"]["lo95"]) and r["stat"]["lo95"] > 0:
            by_key.setdefault((s["target"], market_group(s["market"])), []).append(r)
    out = []
    for _, rows in sorted(by_key.items()):
        rows = sorted(rows, key=lambda r: -r["stat"]["point"])[:3]
        out += [r["id"] for r in rows]
    return out


def plumbing_stage(rule, frames, data) -> dict[str, Any]:
    out = {"seeds": {}, "draws": rule["plumbing"]["draws"], "reference": rule["plumbing"]["reference"]}
    worst = 0.0
    for seed in PLUMB_SEEDS:
        d = data.copy()
        rng = np.random.default_rng(seed)
        resid_m = (d["y_margin"] - d["line_margin"]).to_numpy(float)
        resid_t = (d["y_total"] - d["line_total"]).to_numpy(float)
        ym, yt = d["y_margin"].to_numpy(float), d["y_total"].to_numpy(float)
        perm = np.arange(len(d))
        for idx in d.groupby("et_date").indices.values():
            perm[idx] = rng.permutation(idx)
        res_a, res_b = d.copy(), d.copy()
        res_a["y_margin"], res_a["y_total"] = ym[perm], yt[perm]
        res_b["y_margin"] = d["line_margin"].to_numpy() + resid_m[perm]
        res_b["y_total"] = d["line_total"].to_numpy() + resid_t[perm]
        # amendment 2: line-relative outcomes (target b, V10 cover / over) permute the residual
        resid_like = {"a|cover|V10", "a|over|V10"}
        rule_a = {
            **rule,
            "candidates": [s for s in rule["candidates"] if s["target"] == "a" and s["id"] not in resid_like],
        }
        rule_b = {
            **rule,
            "candidates": [s for s in rule["candidates"] if s["target"] == "b" or s["id"] in resid_like],
        }
        results = screen(rule_a, frames, res_a, out["draws"], plumbing=True)
        results += screen(rule_b, frames, res_b, out["draws"], plumbing=True)
        hits = [r["id"] for r in results if np.isfinite(r["stat"]["lo95"]) and r["stat"]["lo95"] > 0]
        share = len(hits) / len(results)
        worst = max(worst, share)
        out["seeds"][str(seed)] = {
            "candidates": len(results),
            "plain_lo95_above_0": len(hits),
            "share": share,
            "ids": hits,
        }
    out["max_share"] = worst
    out["verdict"] = "LEAK_SUSPECT" if worst > 0.10 else "NO-LEAK"
    out["permutation"] = (
        "target a margin / total / moneyline: outcomes permuted within ET date; target b and V10 cover / over: "
        "actual - close permuted within ET date (rule amendments 1 and 2)"
    )
    return out


def append_read_log(path: Path, entry: Mapping[str, Any]) -> None:
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and json.loads(line).get("rule_sha256") == entry["rule_sha256"]:
                raise GuardError(
                    "a holdout read under this rule sha is already logged: refusing a second read"
                )
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")


def verdicts(rule, hold: Mapping[str, Any]) -> dict[str, Any]:
    spec_of = {s["id"]: s for s in rule["candidates"]}
    out: dict[str, Any] = {}
    keys = sorted({(s["target"], market_group(s["market"])) for s in rule["candidates"]})
    for target, market in keys:
        rows = [
            r
            for r in hold.values()
            if spec_of[r["id"]]["target"] == target and market_group(spec_of[r["id"]]["market"]) == market
        ]
        passed = []
        for r in rows:
            ok = np.isfinite(r["stat"]["lo_kh"]) and r["stat"]["lo_kh"] > 0
            if target == "b":
                roi = (r.get("secondary") or {}).get("side", {}).get("taker_roi") or {}
                ok = ok and np.isfinite(roi.get("lo_kh", np.nan)) and roi.get("lo_kh", -1) > 0
            if ok and not spec_of[r["id"]]["pit_unverified"]:
                passed.append(r["id"])
            r["pass_kh"] = bool(ok)
        if target == "a":
            label = "IMPROVES-MODEL (PROVISIONAL)" if passed else "NO-IMPROVEMENT"
        else:
            label = "GO-PROVISIONAL" if passed else "NO-GO"
        out[f"{target}|{market}"] = {
            "verdict": label,
            "passing": passed,
            "shortlisted": [r["id"] for r in rows],
        }
    return out


def run(args: argparse.Namespace) -> int:
    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    read_log = Path(args.read_log) if args.read_log else out_dir / "read_log.jsonl"
    if not args.fabricate and (
        out_dir.resolve() != OUT.resolve() or read_log.resolve() != (OUT / "read_log.jsonl").resolve()
    ):
        raise GuardError("a real run writes only to outputs/nba/lab_261127 (read_log there)")
    try:
        rule, pin = guard()
    except GuardError as exc:
        print(f"REFUSED: {exc}")
        return 2
    frames = load_frames()
    base = frames["base"]
    val_hold = rule["split"]["holdout_start"]
    pre = base[base["et_date"] < val_hold]
    scoreboard = (
        fabricate_scoreboard(
            frames["cohort"],
            args.fabricate,
            dict(
                zip(base["event_id"], zip(base["b0__pmargin"], base["b0__ptotal"], strict=True), strict=True)
            )
            if args.plant
            else None,
        )
        if args.fabricate
        else lc.load_jsonl(ft.SCOREBOARD)
    )
    rows_pre = pre[["event_id", "season_year", "event_start_utc"]].to_dict("records")
    try:
        joined_pre, audit_pre = lc.join_outcomes(rows_pre, scoreboard)
    except lc.CurrentSeasonOutcomeError as exc:
        print(f"REFUSED: {exc}")
        return 2
    data_pre = attach(pre, joined_pre)
    meta = {
        "rule_sha256": pin["rule_sha256"],
        "rule_commit": pin["rule_commit"],
        "rule_id": rule["id"],
        "rule_last_commit": lc._git(
            "log", "-1", "--format=%H", "--", "scripts/nba_research/lab_261127/rule_feature_lab_261127.json"
        ).stdout.strip(),
        "mode": "FABRICATED-DRY-RUN" if args.fabricate else "real",
    }
    plumb = plumbing_stage(rule, frames, data_pre)
    write_json(out_dir / "shuffled_plumbing.json", {**meta, **plumb, "outcome_join_audit": audit_pre})
    print("plumbing", plumb["verdict"], round(plumb["max_share"], 3), round(time.time() - t0))
    if plumb["verdict"] == "LEAK_SUSPECT" and not args.fabricate:
        print("LEAK_SUSPECT: stopping before the screen and the holdout")
        return 3
    results = screen(rule, frames, data_pre, lc.BOOTSTRAP_DRAWS)
    adj = holm({r["id"]: r["stat"]["p_one_sided"] for r in results})
    for r in results:
        r["holm_p"] = adj.get(r["id"])
    short = shortlist(results, rule)
    if args.fabricate and args.force_shortlist:  # dry run only: exercise every holdout path
        short = args.force_shortlist.split(",")
    write_json(
        out_dir / "validation_screen.json",
        {
            **meta,
            "k_screen": len(results),
            "results": results,
            "shortlist": short,
            "outcome_join_audit": audit_pre,
        },
    )
    (out_dir / "validation_screen.md").write_text(render_screen(rule, results, short, meta), encoding="utf-8")
    print("screen", len(results), "shortlist", short, round(time.time() - t0))
    if args.stop_after == "screen":
        return 0
    # ---- the one holdout read: log first, then join holdout outcomes
    append_read_log(read_log, {**meta, "shortlist": short, "timestamp_utc": datetime.now(UTC).isoformat()})
    hold_rows = base[base["et_date"] >= val_hold]
    joined_h, audit_h = lc.join_outcomes(
        hold_rows[["event_id", "season_year", "event_start_utc"]].to_dict("records"), scoreboard
    )
    data_all = pd.concat([data_pre, attach(hold_rows, joined_h)], ignore_index=True)
    ev = Evaluator(rule, frames, data_all, lc.BOOTSTRAP_DRAWS)
    chosen = {r["id"]: r["chosen"] for r in results}
    spec_of = {s["id"]: s for s in rule["candidates"]}
    hold: dict[str, Any] = {}
    need_spread_fit = {
        spec_of[i]["options"]["all"]["from"] for i in short if spec_of[i]["kind"] == "joint_coherent_ml"
    }
    for sid in sorted(need_spread_fit - set(short)):
        ev.run_candidate(spec_of[sid], "validation", chosen[sid])
    for sid in sorted(short, key=lambda i: spec_of[i]["kind"] == "joint_coherent_ml"):
        hold[sid] = ev.run_candidate(spec_of[sid], "holdout", dict(chosen[sid]))
    verdict = verdicts(rule, hold)
    ablations = j1_ablations(ev, rule, chosen)
    audit = lc.merge_audits([audit_pre, audit_h])
    payload = {
        **meta,
        "outcome_join_audit": audit,
        "k_h": K_H,
        "shortlist": short,
        "holdout": hold,
        "verdicts": verdict,
        "ablations_descriptive": ablations,
        "mde": mde_table(hold, rule),
        "seconds": round(time.time() - t0, 1),
    }
    write_json(out_dir / "holdout.json", payload)
    write_card(rule, out_dir)
    print("holdout", json.dumps({k: v["verdict"] for k, v in verdict.items()}), round(time.time() - t0))
    return 0


def write_card(rule: Mapping[str, Any], out_dir: Path) -> None:
    """Render the card from the saved JSONs only (no join); refuses a signed three-digit price token."""
    payload = json.loads((out_dir / "holdout.json").read_text(encoding="utf-8"))
    screen_doc = json.loads((out_dir / "validation_screen.json").read_text(encoding="utf-8"))
    results = screen_doc["results"]
    plumb = json.loads((out_dir / "shuffled_plumbing.json").read_text(encoding="utf-8"))
    hold_n = payload["outcome_join_audit"]["n_joined"] - screen_doc["outcome_join_audit"]["n_joined"]
    card = render_card(rule, {**payload, "holdout_rows": hold_n}, results, plumb)
    if PRICE_TOKEN.search(card):
        raise AssertionError("signed three-digit price token in the card")
    (out_dir / "feature_lab_card.md").write_text(card, encoding="utf-8")


def j1_ablations(ev: Evaluator, rule, chosen) -> dict[str, Any]:
    """Drop-one-group refits of J1 on the holdout, descriptive only (primary metric point estimates)."""
    out: dict[str, Any] = {}
    for spec in rule["candidates"]:
        if spec["family"] != "J1" or spec["kind"] != "joint":
            continue
        opt = spec["options"]["all"]
        groups = sorted({c.split("__")[0].split("_")[0] for c in opt.get("cols", [])} - {"b0"})
        alpha = chosen[spec["id"]]["alpha"] or 1.0
        train, hold = ev.rows(spec, "train"), ev.rows(spec, "holdout")
        ev.ybar = float(np.mean(ev.y_of(spec, train)))
        full = None
        rows = {}
        for g in [None, *groups]:
            o = dict(opt)
            o["cols"] = [c for c in opt.get("cols", []) if g is None or c.split("__")[0].split("_")[0] != g]
            _, pred, _, _ = ev.evaluate_option(spec, o, alpha, train, hold)
            terms, _ = ev.primary_terms(spec, hold, pred)
            val = float(np.mean(terms))
            if g is None:
                full = val
            else:
                rows[g] = {"without_group": val, "drop_cost": full - val}
        out[spec["id"]] = {"full": full, "drop_one": rows}
    return out


def mde_table(hold: Mapping[str, Any], rule) -> dict[str, Any]:
    z = norm.ppf(1 - 0.05 / K_H) + norm.ppf(0.8)
    out = {}
    for sid, r in hold.items():
        s = r["stat"]
        se = (s["hi95"] - s["lo95"]) / (2 * 1.96) if np.isfinite(s["hi95"]) else float("nan")
        row = {"n": r["n"], "primary": r["primary"], "se": se, "mde": z * se}
        side = (r.get("secondary") or {}).get("side")
        if side and side.get("bets"):
            row["hit_rate_mde_pts"] = 100 * z * math.sqrt(0.25 / side["bets"])
        out[sid] = row
    return out


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=_jsonable) + "\n", encoding="utf-8")


def _jsonable(o: Any) -> Any:
    if isinstance(o, np.integer | np.bool_):
        return o.item()
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(type(o))


# ------------------------------------------------------------------ rendering


def _fmt(x: Any, nd: int = 3) -> str:
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def render_screen(rule, results, short, meta) -> str:
    lines = [
        "# NBA feature lab - validation screen (quick-261127-3kr T2)",
        "",
        (
            f"Rule `{rule['id']}` sha256 `{meta['rule_sha256'][:16]}`, mode {meta['mode']}. Screen K = {len(results)}. "
            "Primary: MAE or Brier improvement vs served (target a), MSE improvement vs line-only (target b); "
            "positive = candidate better. Plain 95% bounds; Holm over the screen."
        ),
        "",
        "| candidate | chosen | n | primary | point [95%] | Holm p | shortlisted |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        s = r["stat"]
        ch = r["chosen"].get("option")
        if r["chosen"].get("alpha"):
            ch = f"{ch}, alpha {r['chosen']['alpha']}"
        lines.append(
            f"| {r['id']} | {ch} | {r['n']} | {r['primary']} | {_fmt(s['point'], 4)} "
            f"[{_fmt(s['lo95'], 4)}, {_fmt(s['hi95'], 4)}] | {_fmt(r.get('holm_p'), 3)} | "
            f"{'yes' if r['id'] in short else ''} |"
        )
    return "\n".join(lines) + "\n"


def plain_reading(payload: Mapping[str, Any], results: Sequence[Mapping[str, Any]]) -> list[str]:
    """Data-driven plain-language reading of the verdicts (rendering only; no number is recomputed)."""
    out = ["## Plain reading", ""]
    for sid, r in payload["holdout"].items():
        sec = r.get("secondary") or {}
        if sid.endswith("|V10") and r.get("pass_kh"):
            out.append(
                f"- {sid} passes at K_h: a recalibration of the served probability ({r['chosen']['option']}), "
                f"Brier {_fmt(sec.get('brier_served'), 4)} -> {_fmt(sec.get('brier_candidate'), 4)} (a coin flip "
                f"scores 0.2500; log loss {_fmt(sec.get('logloss_candidate'), 4)} vs ln 2 = 0.6931). It shrinks the "
                "served probability toward 50%: it is not a better margin and not an edge against the close."
            )
    for target, label in (("a", "margin / total / moneyline"), ("b", "residual vs the close")):
        rows = [r for r in results if r["id"].startswith(target + "|") and not r["id"].endswith("|V10")]
        if not rows:
            continue
        best = max(rows, key=lambda r: r["stat"]["point"])
        passing = [r["id"] for r in rows if r["stat"]["lo95"] > 0]
        extra = ""
        if target == "a" and best.get("b0_vs_served") is not None:
            extra = (
                f"; the same-pipeline B0 alone sits {_fmt(best['b0_vs_served'], 3)} vs served on that metric, "
                f"and the best candidate's increment over B0 is {_fmt(best['increment_vs_b0']['point'], 3)}"
            )
        out.append(
            f"- Target ({target}) {label}: {len(passing)} of {len(rows)} non-calibration candidates had a plain 95% "
            f"validation lower bound above 0. Best validation point: {best['id']} {_fmt(best['stat']['point'], 4)} "
            f"[{_fmt(best['stat']['lo95'], 4)}, {_fmt(best['stat']['hi95'], 4)}]{extra}."
        )
    hold_n = payload.get("holdout_rows")
    if hold_n:
        z = norm.ppf(1 - 0.05 / K_H) + norm.ppf(0.8)
        out.append(
            f"- MDE for the markets with no holdout read (empty shortlist): at the realised holdout n {hold_n} the "
            f"hit-rate excess over break-even detectable at K_h = {K_H} (one-sided, 80% power) is "
            f"{100 * z * 0.5 / math.sqrt(hold_n):.1f} pts if every game were bet; an edge GO would need a hit "
            f"rate near {100 * (lc.PINNED_PRICE['taker_cost'] + z * 0.5 / math.sqrt(hold_n)):.1f}% at the "
            f"{100 * lc.PINNED_PRICE['taker_cost']:.2f} cents taker cost."
        )
    floor = (1.0 / (lc.BOOTSTRAP_DRAWS + 1)) * len(results)
    out += [
        (
            f"- Holm floor: with {lc.BOOTSTRAP_DRAWS} draws the smallest one-sided p is 1 / {lc.BOOTSTRAP_DRAWS + 1}, so "
            f"no Holm-adjusted p over {len(results)} tests can fall below {floor:.3f}."
        ),
        "",
    ]
    return out


def render_card(rule, payload, results, plumb) -> str:
    v = payload["verdicts"]
    a = payload["outcome_join_audit"]
    cov = rule["groups"]["coverage"]
    lines = [
        "# NBA feature lab card (quick-261127-3kr T2)",
        "",
        (
            f"Rule `{rule['id']}` sha256 `{payload['rule_sha256'][:16]}` (commit {payload['rule_commit'][:8]}), "
            f"mode {payload['mode']}. Outcome join audit: n {a['n_joined']}, ET dates {a['min_et_date']} to "
            f"{a['max_et_date']}, seasons {a['seasons']} (2026-27 refused by the guard)."
        ),
        "",
        (
            "Every GO is PROVISIONAL: the holdout windows were read by earlier NBA work, the close has no capture time, "
            "and the current-season ban leaves no forward window. A first-sighting ROI on 2026-27 rows was NOT run "
            "(forbidden by the operator hard rule)."
        ),
        "",
        "## Verdicts per (target, market)",
        "",
        "| target | market | verdict | shortlisted | passing at K_h = 15 |",
        "|---|---|---|---|---|",
    ]
    for key, row in sorted(v.items()):
        t, m = key.split("|")
        lines.append(
            f"| {t} | {m} | {row['verdict']} | {', '.join(row['shortlisted']) or 'none'} | "
            f"{', '.join(row['passing']) or 'none'} |"
        )
    lines += [
        "",
        (
            f"Screen K = {len(results)} (target a {rule['k']['screen_target_a']}, target b "
            f"{rule['k']['screen_target_b']}); holdout K_h = {K_H}. Plumbing: {plumb['verdict']} (max share "
            f"{plumb['max_share']:.3f} of candidates with a plain lower bound above 0 under shuffled outcomes)."
        ),
        "",
    ]
    lines += plain_reading(payload, results)
    lines += [
        "## One-shot holdout (shortlist only)",
        "",
        (
            "| candidate | n | primary | point | plain 95% | K_h lower | Holm p (screen) | vs B0 increment [95%] | "
            "side record / taker ROI [95%; K_h lower] |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    holm_of = {r["id"]: r.get("holm_p") for r in results}
    for sid, r in payload["holdout"].items():
        s = r["stat"]
        inc = r.get("increment_vs_b0")
        inc_txt = f"{_fmt(inc['point'], 3)} [{_fmt(inc['lo95'], 3)}, {_fmt(inc['hi95'], 3)}]" if inc else "-"
        side = (r.get("secondary") or {}).get("side")
        side_txt = "-"
        if side and side.get("bets"):
            roi = side["taker_roi"]
            side_txt = (
                f"{side['bets']} bets, {100 * side['hit_rate']:.1f}%; {100 * roi['point']:.1f}% "
                f"[{100 * roi['lo95']:.1f}%, {100 * roi['hi95']:.1f}%; {100 * roi['lo_kh']:.1f}%]"
            )
        lines.append(
            f"| {sid} | {r['n']} | {r['primary']} | {_fmt(s['point'], 4)} | [{_fmt(s['lo95'], 4)}, "
            f"{_fmt(s['hi95'], 4)}] | {_fmt(s['lo_kh'], 4)} | {_fmt(holm_of.get(sid), 3)} | {inc_txt} | "
            f"{side_txt} |"
        )
    if not payload["holdout"]:
        lines.append("| (empty shortlist: nothing passed the validation screen) | | | | | | | | |")
    lines += [
        "",
        "## MDE at the realised n (one-sided alpha 0.05 / 15, power 80%)",
        "",
        "| candidate | n | primary SE | MDE | hit-rate MDE (pts) |",
        "|---|---|---|---|---|",
    ]
    for sid, row in payload["mde"].items():
        lines.append(
            f"| {sid} | {row['n']} | {_fmt(row['se'], 4)} | {_fmt(row['mde'], 4)} | "
            f"{_fmt(row.get('hit_rate_mde_pts'), 1)} |"
        )
    lines += [
        "",
        "## Groups",
        "",
        f"- Dropped before the pin: {json.dumps(rule['groups']['dropped_before_pin'])}.",
        "- Coverage restrictions: "
        + "; ".join(f"{g} {c['decision']}" for g, c in cov.items() if c["decision"] != "all seasons")
        + ".",
        "- Prior reads charged: "
        + "; ".join(
            f"{fam}: {', '.join(reads)}"
            for fam, reads in sorted(
                {
                    s["family"]: s["prior_reads_charged"]
                    for s in rule["candidates"]
                    if s["prior_reads_charged"]
                }.items()
            )
        )
        + ".",
        "",
        "## Ablations (J1 drop-one-group on the holdout, descriptive)",
        "",
    ]
    for sid, ab in payload["ablations_descriptive"].items():
        top = sorted(ab["drop_one"].items(), key=lambda kv: -kv[1]["drop_cost"])[:4]
        lines.append(
            f"- {sid}: full {_fmt(ab['full'], 4)}; largest drop costs "
            + ", ".join(f"{g} {_fmt(x['drop_cost'], 4)}" for g, x in top)
            + "."
        )
    lines += [
        "",
        "## Caveats",
        "",
        (
            "- The served v9 availability term (live ESPN injuries) is not replayable and is absent from served "
            "and lab rows alike."
        ),
        (
            "- In-sample windows: the v9.2 shrink (2025-11-03 .. 2026-02-22) and lr-v5 fit (2024-01-08 .. "
            "2025-06-22) overlap the target (a) validation and holdout rows."
        ),
        (
            "- The close has no capture time: every ROI here is a PROXY at the pinned taker cost of "
            f"{100 * lc.PINNED_PRICE['taker_cost']:.2f} cents per $1 (maker reference "
            f"{100 * lc.PINNED_PRICE['maker_cost']:.1f} cents, UNVERIFIED-MAKER-PREMISE)."
        ),
        "- The holdout windows were read before by earlier NBA work: unscored for this rule, not unread.",
        "- Officials (N12) are post-game records (PIT_UNVERIFIED-HISTORICAL); N12 can never carry a GO alone.",
        (
            "- Target (a) uses the fallback branch: every candidate is a full lab model containing B0, so a win "
            "over served can come from B0 alone; the vs-B0 increment column attributes it."
        ),
        (
            "- 2017-18 box fields (tov / stl / blk / pf) and the player_sum box rows are invalid in the Task 1 "
            "base table; N1-N4 and N9 are restricted to 2018-19 on."
        ),
        (
            "- Every interval is reported twice: the plain 95% bound (the operator's stated bar) and the "
            "K-adjusted bound that decides the verdict."
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["run", "card"])
    parser.add_argument("--force-shortlist", default="", help="dry run only: comma-separated candidate ids")
    parser.add_argument("--fabricate", type=int, default=0, help="DRY RUN with fake scores (seed)")
    parser.add_argument("--plant", action="store_true", help="dry run: centre fake scores on the lab B0")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--read-log", default=None)
    parser.add_argument("--stop-after", choices=["screen", "holdout"], default="holdout")
    args = parser.parse_args(argv)
    if args.cmd == "card":
        write_card(json.loads(ft.RULE_PATH.read_text(encoding="utf-8")), Path(args.out))
        return 0
    try:
        return run(args)
    except GuardError as exc:
        print(f"REFUSED: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
