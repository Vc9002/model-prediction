"""ncaab-atlas (working names ncaab-full-research-model-261128, ncaab-research-v2): the frozen model (predict path). Outcome-free.

One model, three markets, NO served-model input (the served mean was tested as an optional input and is used only if
the spec says so; see the spec's ``served_gap_test``):

* **Team-strength engine** (``inv_ratings_261127.engine``, imported unchanged): opponent-adjusted ratings from D1
  box-score results, season-chained (each season seeded from last season's final ratings, shrunk toward the
  conference mean), home-court term (none on neutral floors), optional recency half-life. Points O/D engine for the
  total; a margin engine for spread and moneyline. Only games on Eastern days strictly before the history cut are
  visible (the cut is ``forward.pit_cut``: every history game had ended by the decision time).
* **Line-anchored location.** For a line L, P(above L) = Phi((a + X b) / s), s = exp(Z g). X holds the accepted
  correction terms (engine minus line, early-season interaction, rest, line size, month, neutral ...) and the
  intercept is itself a gated pseudo-term; each was accepted only if it improved prior-season VALIDATION MAE of the
  result (margin / total) with a date-clustered 95% lower bound above 0 (result accuracy, never market skill).
  a and b are fitted on the binary outcome, not on the mean, because the total residual is right-skewed (prior
  over rate 49-52% with a +0.6..+1.2 mean residual): a Normal centred on the mean is what made research-model-v1
  take the over on every game.
* **Point estimate** (MAE / bias): L + q0 + X beta, a median (LAD) regression on the same terms. It is reported
  separately from the probability location; the two differ by design (median vs probability-matched location).
* **Heteroscedastic SD** s = exp(Z g), Z = [1, line size, early, neutral, log days since opener], fitted on the
  trimmed residual about the point estimate (Gaussian NLL).
* **Moneyline**: P(home win) = Phi((a_ml + m) / (k_ml s)), m = the spread location at the PIT spread line. Without a
  spread line the engine-only fallback is used (own fit, flagged ``basis = engine_only``).
* **No line**: total / spread fall back to an engine-only mean + SD (``basis = engine_only``); their probability at
  a line is ``NO_CALL_NO_LINE``. The moneyline uses the engine-only win probability.
* **Fail closed**: an unrated team, a game that has started, a row, quote or history cut after the decision time is a
  ``NO_CALL_*`` with no output at all.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import fm_common as c
import numpy as np
import pandas as pd

SPEC_PATH = c.HERE / "spec_full_261128.json"
SPEC_STAMP = c.HERE / "spec_full_261128.sha256"
SPEC_REL = "scripts/ncaab_research/total_261128/spec_full_261128.json"
SPEC_STAMP_REL = "scripts/ncaab_research/total_261128/spec_full_261128.sha256"

TOTAL_CENTRE = 143.0  # line-size covariate centre (points), fixed a priori
LINE_BUCKETS = ((-1e9, 130.0, "lb_lt130"), (130.0, 140.0, "lb_130_140"), (150.0, 160.0, "lb_150_160"),
                (160.0, 1e9, "lb_ge160"))  # fmt: skip

# Pre-declared candidate terms per market, in the order they are tested (forward stepwise, prior VALIDATION gate).
TERMS: dict[str, tuple[str, ...]] = {
    "total": (
        "dev",
        "dev_early",
        "lb_lt130",
        "lb_130_140",
        "lb_150_160",
        "lb_ge160",
        "dec",
        "feb",
        "marapr",
        "neutral",
        "rest_min",
    ),
    "spread": ("dev", "dev_early", "rest_diff", "line", "line_early"),
}
OPTIONAL_SERVED = "served_gap"  # tested walk-forward by season; never used unless the spec accepts it


def term_matrix(market: str, d: pd.DataFrame, terms: list[str] | tuple[str, ...]) -> np.ndarray:
    """Design columns (no intercept) for the listed terms. ``d`` needs L, E, n_min, neutral, month, rest_h, rest_a
    (and served_mu for ``served_gap``). Outcome-free; identical for prior fits and 2026-27 predictions."""
    L = d["L"].to_numpy(float)
    E = d["E"].to_numpy(float)
    early = (d["n_min"].to_numpy(float) < c.EARLY_GAMES).astype(float)
    month = d["month"].to_numpy(int)
    cols = []
    for t in terms:
        if t == "dev":
            x = (E - L) / 10.0
        elif t == "dev_early":
            x = (E - L) / 10.0 * early
        elif t.startswith("lb_"):
            lo, hi = next((a, b) for a, b, n in LINE_BUCKETS if n == t)
            x = ((L >= lo) & (L < hi)).astype(float)
        elif t == "dec":
            x = (month == 12).astype(float)
        elif t == "feb":
            x = (month == 2).astype(float)
        elif t == "marapr":
            x = np.isin(month, (3, 4)).astype(float)
        elif t == "neutral":
            x = d["neutral"].to_numpy(float)
        elif t == "rest_min":
            x = (np.minimum(d["rest_h"].to_numpy(float), d["rest_a"].to_numpy(float)) - 3.0) / c.REST_CAP
        elif t == "rest_diff":
            x = (d["rest_h"].to_numpy(float) - d["rest_a"].to_numpy(float)) / c.REST_CAP
        elif t == "line":
            x = L / 10.0
        elif t == "line_early":
            x = L / 10.0 * early
        elif t == OPTIONAL_SERVED:
            x = (d["served_mu"].to_numpy(float) - L) / 10.0
        elif t.startswith("f:"):  # pre-game factor column prepared outcome-free by fm_factors.factor_columns
            x = d[t].to_numpy(float)
        else:
            raise ValueError(f"unknown term {t}")
        cols.append(x)
    return np.column_stack(cols) if cols else np.zeros((len(d), 0))


def sd_matrix(market: str, d: pd.DataFrame) -> np.ndarray:
    L = d["L"].to_numpy(float)
    size = (L - TOTAL_CENTRE) / 10.0 if market == "total" else np.abs(L) / 10.0
    early = (d["n_min"].to_numpy(float) < c.EARLY_GAMES).astype(float)
    ldso = np.log1p(np.clip(d["dso"].to_numpy(float), 0, None)) - 4.0
    return np.column_stack([np.ones(len(d)), size, early, d["neutral"].to_numpy(float), ldso])


def location(fit: dict[str, Any], market: str, d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(probability location mu_p, point estimate, sd) at each row's line L for one market component."""
    X = term_matrix(market, d, fit["terms"])
    s = np.exp(np.clip(sd_matrix(market, d) @ np.asarray(fit["sd_gamma"], float), -5, 5))
    z = (
        (fit["prob_a"] + X @ np.asarray(fit["prob_b"], float))
        if len(fit["terms"])
        else np.full(len(d), fit["prob_a"])
    )
    L = d["L"].to_numpy(float)
    point = L + fit["point_q0"] + (X @ np.asarray(fit["point_beta"], float) if len(fit["terms"]) else 0.0)
    return L + z, point, s


def p_above(mu_p: np.ndarray, s: np.ndarray, L: np.ndarray) -> np.ndarray:
    return c.ncdf((np.asarray(mu_p, float) - np.asarray(L, float)) / np.asarray(s, float))


def engine_only(
    fit: dict[str, Any], d: pd.DataFrame, market: str = "spread"
) -> tuple[np.ndarray, np.ndarray]:
    """Engine-only margin (or total) mean and sd: no line needed (used when a row has no line)."""
    E = d["E"].to_numpy(float)
    mean = fit["q0"] + fit["q1"] * E
    s = np.exp(np.clip(sd_matrix(market, d.assign(L=E)) @ np.asarray(fit["sd_gamma"], float), -5, 5))
    return mean, s


def predict_frame(d: pd.DataFrame, spec: dict[str, Any]) -> pd.DataFrame:
    """Vectorised predictions. ``d``: one row per (game, market) with market_type, L (line; spread = expected home
    margin orientation, total = total line; moneyline = PIT spread line or NaN), E_total, E_margin, n_min, neutral,
    dso, month, rest_h, rest_a. Returns mean / point / sd / prob / basis / no_call per row (prob = P(home covers L)
    for spread, P(over L) for total, P(home wins) for moneyline)."""
    out = pd.DataFrame(
        index=d.index, columns=["mean", "point", "sd", "prob", "basis", "no_call"], dtype=object
    )
    comp = spec["components"]
    for m in c.MARKETS:
        mm = (d["market_type"] == m).to_numpy()
        if not mm.any():
            continue
        sub = d.loc[mm].copy()
        sub["E"] = sub["E_total" if m == "total" else "E_margin"].astype(float)
        E_ok = np.isfinite(sub["E"].to_numpy(float)) & np.isfinite(sub["n_min"].to_numpy(float))
        L_ok = np.isfinite(sub["L"].to_numpy(float))
        res = {k: np.full(len(sub), np.nan) for k in ("mean", "point", "sd", "prob")}
        basis = np.full(len(sub), None, dtype=object)
        nc = np.where(
            ~E_ok, "NO_CALL_UNRATED_TEAM", np.where(~L_ok & (m != "moneyline"), "NO_CALL_NO_LINE", None)
        )
        if m in ("total", "spread"):
            ok = E_ok & L_ok
            if ok.any():
                mu_p, point, s = location(comp[m], m, sub[ok])
                res["mean"][ok], res["point"][ok], res["sd"][ok] = mu_p, point, s
                res["prob"][ok] = p_above(mu_p, s, sub.loc[ok, "L"].to_numpy(float))
                basis[ok] = "line_anchored"
            fb = (
                E_ok & ~L_ok
            )  # no line: engine-only mean + SD; the probability at a line stays NO_CALL_NO_LINE
            if fb.any():
                mean, s = engine_only(comp[m]["engine_only"], sub[fb], m)
                res["mean"][fb], res["point"][fb], res["sd"][fb] = mean, mean, s
                basis[fb] = "engine_only"
        else:
            ml = comp["moneyline"]
            ok = E_ok & L_ok
            if ok.any():
                mu_p, point, s = location(ml["location_fit"], "spread", sub[ok])
                res["prob"][ok] = c.ncdf((ml["a"] + mu_p) / (ml["kappa"] * s))
                res["mean"][ok], res["point"][ok], res["sd"][ok] = mu_p, point, ml["kappa"] * s
                basis[ok] = "line_anchored"
            fb = E_ok & ~L_ok
            if fb.any():
                mean, s = engine_only(ml["engine_only"], sub[fb], "spread")
                res["prob"][fb] = c.ncdf((ml["engine_only"]["a"] + mean) / s)
                res["mean"][fb], res["point"][fb], res["sd"][fb] = mean, mean, s
                basis[fb] = "engine_only"
        keep = pd.isna(nc) | (nc == "NO_CALL_NO_LINE")  # NO_LINE withholds only the probability
        for k, v in res.items():
            out.loc[mm, k] = np.where(keep, v, np.nan)
        out.loc[mm, "basis"] = np.where(keep, basis, None)
        out.loc[mm, "no_call"] = nc
    for k in ("mean", "point", "sd", "prob"):
        out[k] = pd.to_numeric(out[k], errors="coerce")
    return out


# ============================================================================================ PIT / single point
def pit_check(game_row: dict[str, Any], decision_time: datetime) -> str | None:
    """Fail-closed point-in-time checks; None = every input predates ``decision_time``."""
    t = decision_time
    if game_row.get("created_at_utc") and fw_parse(game_row["created_at_utc"]) > t:
        return "NO_CALL_ROW_AFTER_DECISION"
    if not game_row.get("event_start_utc"):
        return "NO_CALL_NO_START_TIME"
    if fw_parse(game_row["event_start_utc"]) <= t:
        return "NO_CALL_GAME_STARTED"
    cut = game_row.get("history_cut_day")
    if not isinstance(cut, str) or not cut:
        return "NO_CALL_NO_HISTORY_CUT"
    if cut > c.et_day(t):
        return "NO_CALL_HISTORY_AFTER_DECISION"
    q = game_row.get("quote_observed_utc")
    if isinstance(q, str) and q and fw_parse(q) > t:
        return "NO_CALL_QUOTE_AFTER_DECISION"
    return None


def fw_parse(s: str) -> datetime:
    return c.fw.parse_utc(s)


def load_spec(check: bool = True) -> dict[str, Any]:
    if check and c.json_sha(SPEC_PATH) != SPEC_STAMP.read_text(encoding="utf-8").split()[0]:
        c.refuse("full-model spec differs from its sha256 stamp")
    return c.read_json(SPEC_PATH)


def predict(
    game_row: dict[str, Any], decision_time: datetime, spec: dict[str, Any] | None = None
) -> dict[str, Any]:
    """predict(game_row, decision_time) -> {market: {...}} for all three markets of ONE game.

    ``game_row``: created_at_utc (optional), event_start_utc, history_cut_day, E_total, E_margin, n_min, neutral,
    dso, month, rest_h, rest_a, and the lines ``line_total``, ``line_spread_home`` (expected home margin), plus an
    optional ``quote_observed_utc``. Missing lines give NO_CALL_NO_LINE for that market's probability; the
    moneyline then uses the engine-only fallback."""
    spec = spec or load_spec()
    nc = pit_check(game_row, decision_time)
    if nc:
        return {m: {"mean": None, "point": None, "sd": None, "prob": None, "basis": None, "no_call": nc}
                for m in c.MARKETS}  # fmt: skip
    base = {
        k: game_row.get(k)
        for k in ("E_total", "E_margin", "n_min", "neutral", "dso", "month", "rest_h", "rest_a")
    }
    rows = []
    for m in c.MARKETS:
        L = game_row.get("line_total") if m == "total" else game_row.get("line_spread_home")
        rows.append({**base, "market_type": m, "L": np.nan if L is None else float(L)})
    d = pd.DataFrame(rows)
    for col in ("E_total", "E_margin", "n_min", "neutral", "dso", "month", "rest_h", "rest_a", "L"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d["month"] = d["month"].fillna(0).astype(int)
    r = predict_frame(d, spec)
    meaning = {
        "total": "P(over line_total)",
        "spread": "P(home margin > line_spread_home)",
        "moneyline": "P(home wins)",
    }
    out = {}
    for i, m in enumerate(c.MARKETS):
        x = r.iloc[i]
        out[m] = {k: (None if pd.isna(x[k]) else float(x[k])) for k in ("mean", "point", "sd", "prob")}
        out[m].update(basis=x["basis"], no_call=x["no_call"], prob_meaning=meaning[m])
    return out
