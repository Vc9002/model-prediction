"""quick-261127-inv-ncaaf-new-features, step 4: discovery on PRIOR SEASONS only (spread / margin).

Rule fixed in this file BEFORE any validation number was computed (written and committed with the library):

* Split: the phase-1 chronological split (``rule_baseline_261127.json``: train to 2022-09-17, validation to
  2024-09-07, holdout after). Fits on train only; every choice (ridge alpha, ladder variant) on validation only.
* Arms. **L (line-anchored):** candidate margin = ESPN close home margin + ridge(group) fit on train to
  (actual - close); control = close + train mean residual. **V (on top of v7.1):** candidate = v7.1 mu + ridge(group)
  fit on train to (actual - v7.1); control = v7.1 + train mean residual (so an intercept alone can never pass; raw
  v7.1 is also reported). Rows: games with a v7.1 call and an ESPN close (identical rows for both arms).
* Groups (20 per arm, K_screen = 40): V1 V2 V3 V4 V5 N1 N2 N3 N4 N5 N6 N7 N9 N10 N11 N12 (phase-1 library), Q (QB
  status, new), P (returning production / portal, new), J1 (ridge on every group's spread columns). V7 is a totals
  group and is not in this spread task. Configs: ridge alpha {1, 10, 100, 1000}; ladder variants (V1 hl15/30/90,
  V2 cap21/28/35/ng, V3 k10/k25) are configs of their group.
* Primary metric: margin MAE improvement (control |error| minus candidate |error|, per game). Secondary (reported,
  never gating): cover Brier at the close (push-excluded); L: P(home cover) = Phi(adj / s), s = train residual SD;
  V: v7.1's P(home cover) shifted by adj / v7.1 margin SD (phase-1 D8).
* Screen: validation estimate > 0 and Holm-adjusted one-sided p (date-clustered bootstrap, 4000 resamples, seed 17)
  < 0.05 over K_screen = 40. These groups (except Q, P) were already screened on this validation window by phase 1
  (rule ``ncaaf-feature-lab-rule-1``), so a pass is PROVISIONAL.
* What is pinned for the 2026 read: per arm, every screen passer; if an arm has none, its single validation-best
  group by point estimate, labelled BEST-OF-SCREEN (FAILED SCREEN). That set is the confirmation family K_c.
  Everything else is descriptive on 2026.
* Shuffled plumbing: the group's feature block permuted within date (5 seeds); leak suspect if > 10% of candidates
  reach a plain validation 95% lower bound > 0.

ERRATUM 2026-11-27 (after the read): the group list above has 19 entries per arm, so K_screen = 38, not 40; the
code always applied Holm over the 38 live candidates, and the pinned rule records K_screen 38. The "20 per arm,
K_screen = 40" text (and the d1a6da1a / 043dde1b commit messages) is a miscount; nothing else changes.

``screen`` writes outputs/ncaaf/inv_features_261127/discovery_screen.json and .md (train + validation outcomes only,
through the phase-1 guarded ``join_outcomes``; the holdout is not joined here).
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import inv_common as ic
import numpy as np

nc = ic.nc
ALPHAS = (1.0, 10.0, 100.0, 1000.0)
GROUPS = (
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "N1",
    "N2",
    "N3",
    "N4",
    "N5",
    "N6",
    "N7",
    "N9",
    "N10",
    "N11",
    "N12",
    "Q",
    "P",
    "J1",
)
ARMS = ("L", "V")
VARIANTS = {"V1": ("hl15", "hl30", "hl90"), "V2": ("cap21", "cap28", "cap35", "ng"), "V3": ("k10", "k25")}
HOLM_ALPHA = 0.05
SHUFFLE_SEEDS = (101, 102, 103, 104, 105)
LEAK_SHARE = 0.10
SCREEN_JSON = ic.OUT / "discovery_screen.json"
SCREEN_MD = ic.OUT / "discovery_screen.md"
BASE_COLS = ("v71_mu", "v71_p_home_cover", "v71_p_home_win", "v71_margin_sd", "close_home_margin")


def _ev():
    import evaluate as ev

    return ev


# ================================================================================================ frame
@dataclass
class Frame:
    event_id: np.ndarray
    date: np.ndarray
    season: np.ndarray
    window: np.ndarray
    week: np.ndarray
    x: Any  # features (pandas)
    base: dict[str, np.ndarray]


def load_frame(seasons: str = "prior") -> Frame:
    """Prior-season frame (2016-2025). The 2026 frame is ``forward_inv.forward_frame``."""
    import build
    import pandas as pd

    if seasons != "prior":
        raise ValueError("discovery reads prior seasons only")
    lib = pd.read_parquet(build.LIBRARY)
    lib = lib[lib["season"] <= 2025]
    b = pd.read_parquet(_ev().BASELINE_PARQUET)
    _ev()._b().assert_outcome_free(b.columns)
    df = lib.merge(b[["event_id", *BASE_COLS]], on="event_id", how="left").reset_index(drop=True)
    feats = [c for c in lib.columns if "__" in c]
    return Frame(
        event_id=df["event_id"].astype(str).to_numpy(),
        date=df["eastern_date"].astype(str).to_numpy(),
        season=df["season"].to_numpy(int),
        window=df["window"].astype(str).to_numpy(),
        week=df["week"].to_numpy(int),
        x=df[feats],
        base={c: df[c].to_numpy(float) for c in BASE_COLS if c in df.columns},
    )


# ================================================================================================ candidates
def group_cols(columns: Sequence[str], g: str, variant: str | None = None) -> list[str]:
    ev = _ev()
    if g == "J1":
        return [c for gg in GROUPS if gg != "J1" for c in ev.group_columns(columns, gg, "s")]
    return ev.group_columns(columns, g, "s", variant)


def configs(columns: Sequence[str], g: str) -> list[dict[str, Any]]:
    out = []
    for v in VARIANTS.get(g, (None,)):
        cols = group_cols(columns, g, v)
        if cols:
            out += [{"cols": cols, "alpha": a, **({"variant": v} if v else {})} for a in ALPHAS]
    return out


def restrict_seasons(fr: Frame, cols: Sequence[str]) -> list[int] | None:
    """Phase-1 coverage rule: a group covering < 90% of cohort games (majority of its columns non-null) in some
    train season is fit on its passing train seasons only; none passing -> dropped (returns [])."""
    tr = fr.window == "train"
    ok = fr.x[list(cols)].notna().mean(axis=1).to_numpy() > 0.5
    passing, failing = [], []
    for s in np.unique(fr.season[tr]):
        m = tr & (fr.season == s)
        (passing if ok[m].mean() >= 0.90 else failing).append(int(s))
    if not failing:
        return None
    return passing


# ================================================================================================ fitting
def arm_target(fr: Frame, arm: str, margin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(residual target, anchor) for an arm."""
    anchor = fr.base["close_home_margin"] if arm == "L" else fr.base["v71_mu"]
    return margin - anchor, anchor


def usable(fr: Frame) -> np.ndarray:
    return np.isfinite(fr.base["close_home_margin"]) & np.isfinite(fr.base["v71_mu"])


@dataclass
class Model:
    arm: str
    group: str
    config: dict[str, Any]
    fitted: Any
    seasons: list[int] | None
    resid_sd: float
    control_icpt: float

    def adj(self, x: np.ndarray) -> np.ndarray:
        return self.fitted.predict(x)

    def coef_hash(self) -> str:
        f = self.fitted
        return nc.canonical_sha256(
            {
                "mean": np.round(f.prep.mean, 12).tolist(),
                "sd": np.round(f.prep.sd, 12).tolist(),
                "ind": f.prep.ind.tolist(),
                "beta": np.round(f.beta, 12).tolist(),
                "icpt": round(float(f.icpt), 12),
                "cols": self.config["cols"],
            }
        )


def fit_one(
    fr: Frame,
    arm: str,
    g: str,
    cfg: Mapping[str, Any],
    margin: np.ndarray,
    seasons: list[int] | None,
    perm: np.ndarray | None = None,
) -> Model:
    ev = _ev()
    y, _ = arm_target(fr, arm, margin)
    x = fr.x[list(cfg["cols"])].to_numpy(float)
    if perm is not None:
        x = x[perm]
    tr = (fr.window == "train") & usable(fr) & np.isfinite(y)
    if seasons is not None:
        tr &= np.isin(fr.season, seasons)
    fitted = ev.fit_model(x[tr], y[tr], "ridge", float(cfg["alpha"]))
    tr_all = (fr.window == "train") & usable(fr) & np.isfinite(y)
    return Model(arm, g, dict(cfg), fitted, seasons, float(np.std(y[tr_all])), float(np.mean(y[tr_all])))


def predictions(fr: Frame, m: Model, perm: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Candidate and control margin and P(home cover at the close) for every row."""
    from scipy.stats import norm

    ev = _ev()
    x = fr.x[list(m.config["cols"])].to_numpy(float)
    if perm is not None:
        x = x[perm]
    adj = m.adj(x)
    close = fr.base["close_home_margin"]
    if m.arm == "L":
        cand, ctrl = close + adj, close + m.control_icpt
        pc_c, pc_0 = norm.cdf(adj / m.resid_sd), norm.cdf(np.full(len(adj), m.control_icpt) / m.resid_sd)
    else:
        mu, sd, p0 = fr.base["v71_mu"], fr.base["v71_margin_sd"], fr.base["v71_p_home_cover"]
        cand, ctrl = mu + adj, mu + m.control_icpt
        pc_c = ev.shift_prob(p0, adj, sd)
        pc_0 = ev.shift_prob(p0, np.full(len(adj), m.control_icpt), sd)
    return {"adj": adj, "cand": cand, "ctrl": ctrl, "pc_cand": pc_c, "pc_ctrl": pc_0}


def improvements(fr: Frame, pr: Mapping[str, np.ndarray], margin: np.ndarray) -> dict[str, np.ndarray]:
    ok = usable(fr) & np.isfinite(margin)
    mae = np.where(ok, np.abs(margin - pr["ctrl"]) - np.abs(margin - pr["cand"]), np.nan)
    res = margin - fr.base["close_home_margin"]
    okc = ok & (res != 0)
    y = (res > 0).astype(float)
    cov = np.where(okc, (pr["pc_ctrl"] - y) ** 2 - (pr["pc_cand"] - y) ** 2, np.nan)
    return {"mae": mae, "cover_brier": cov}


def choose(fr: Frame, arm: str, g: str, margin: np.ndarray, perm: np.ndarray | None = None):
    cfgs = configs(list(fr.x.columns), g)
    if not cfgs:
        return None
    seasons = restrict_seasons(fr, cfgs[0]["cols"])
    if seasons == []:
        return {"dropped": True}
    val = fr.window == "validation"
    best = None
    for cfg in cfgs:
        m = fit_one(fr, arm, g, cfg, margin, seasons, perm)
        imp = improvements(fr, predictions(fr, m, perm), margin)
        mm = val & np.isfinite(imp["mae"])
        score = float(imp["mae"][mm].mean())
        if best is None or score > best[0]:
            best = (score, m, imp)
    return {"dropped": False, "model": best[1], "imp": best[2], "seasons": seasons}


def screen(fr: Frame, margin: np.ndarray, perm_seed: int | None = None) -> list[dict[str, Any]]:
    ev = _ev()
    val = fr.window == "validation"
    boot = ev.Boot(fr.date[val])
    rows = []
    for arm in ARMS:
        for g in GROUPS:
            perm = None if perm_seed is None else ev.within_date_perm(fr.date, perm_seed)
            c = choose(fr, arm, g, margin, perm)
            if c is None:
                continue
            if c["dropped"]:
                rows.append({"arm": arm, "group": g, "dropped": True})
                continue
            m, imp = c["model"], c["imp"]
            rec = {
                "arm": arm,
                "group": g,
                "dropped": False,
                "chosen": {k: v for k, v in m.config.items() if k != "cols"}
                | {"n_cols": len(m.config["cols"])},
                "restrict_seasons": c["seasons"],
            }
            for k in ("mae", "cover_brier"):
                v = imp[k][val]
                mk = np.isfinite(v)
                rec[k] = ev.summarise(np.nan_to_num(v), boot, mk)
            rows.append(rec)
    live = [r for r in rows if not r["dropped"]]
    if perm_seed is None:
        for r, h in zip(live, ev.holm([r["mae"]["p_one_sided"] for r in live]), strict=True):
            r["mae"]["holm_p"] = h
            r["screen_pass"] = bool(r["mae"]["estimate"] > 0 and h < HOLM_ALPHA)
    return rows


def pinned_family(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    fam = []
    for arm in ARMS:
        live = [r for r in rows if r["arm"] == arm and not r["dropped"]]
        passers = [r for r in live if r.get("screen_pass")]
        if passers:
            fam += [{"arm": arm, "group": r["group"], "label": "SCREEN-PASS"} for r in passers]
        else:
            best = max(live, key=lambda r: r["mae"]["estimate"])
            fam.append({"arm": arm, "group": best["group"], "label": "BEST-OF-SCREEN (FAILED SCREEN)"})
    return fam


def join_train_validation(fr: Frame) -> tuple[np.ndarray, dict[str, Any]]:
    tv = fr.window != "holdout"
    out, audit = nc.join_outcomes(fr.event_id[tv].tolist())
    margin = np.full(len(fr.event_id), np.nan)
    for i in np.where(tv)[0]:
        margin[i] = out[fr.event_id[i]]["margin"]
    return margin, audit


def cmd_screen(_: argparse.Namespace) -> int:
    fr = load_frame("prior")
    margin, audit = join_train_validation(fr)
    rows = screen(fr, margin)
    fam = pinned_family(rows)
    shuffled = []
    for seed in SHUFFLE_SEEDS:
        srows = [r for r in screen(fr, margin, seed) if not r["dropped"]]
        hits = [f"{r['arm']}:{r['group']}" for r in srows if r["mae"]["ci95"][0] > 0]
        shuffled.append({"seed": seed, "n": len(srows), "lb_above_0": hits})
    worst = max(len(s["lb_above_0"]) / max(1, s["n"]) for s in shuffled)
    res = {
        "id": "ncaaf-inv-discovery-screen-261127",
        "outcome_join": audit,
        "rows_usable": {
            w: int((usable(fr) & (fr.window == w)).sum()) for w in ("train", "validation", "holdout")
        },
        "K_screen": sum(1 for r in rows if not r["dropped"]),
        "dropped": [f"{r['arm']}:{r['group']}" for r in rows if r["dropped"]],
        "screen": rows,
        "pinned_family": fam,
        "shuffled_plumbing": {"runs": shuffled, "worst_share": worst, "leak_suspect": worst > LEAK_SHARE},
        "note": "train + validation outcomes only; the prior holdout was not joined by this command",
    }
    nc.write_json(SCREEN_JSON, res)
    SCREEN_MD.write_text(render(res), encoding="utf-8")
    print(render(res))
    return 0


def _f(x: Any, nd: int = 4) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def render(res: Mapping[str, Any]) -> str:
    lines = [
        "# NCAAF new-feature discovery screen (prior seasons, validation window)",
        "",
        (
            f"K_screen = {res['K_screen']}; rows usable {res['rows_usable']}. Improvement = control loss minus candidate "
            "loss (positive = candidate better). Margin MAE in points; cover Brier at the close."
        ),
        "",
        "| Arm | Group | Chosen | n | MAE improvement [95% CI] | p one-sided | Holm p | Cover Brier improvement [95% CI] | Screen |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in res["screen"]:
        if r["dropped"]:
            lines.append(f"| {r['arm']} | {r['group']} | dropped (coverage) | | | | | | |")
            continue
        m, c = r["mae"], r["cover_brier"]
        ch = ", ".join(f"{k} {v}" for k, v in r["chosen"].items())
        lines.append(
            f"| {r['arm']} | {r['group']} | {ch} | {m['n']} | {_f(m['estimate'])} [{_f(m['ci95'][0])}, "
            f"{_f(m['ci95'][1])}] | {_f(m['p_one_sided'])} | {_f(m.get('holm_p'))} | {_f(c['estimate'], 5)} "
            f"[{_f(c['ci95'][0], 5)}, {_f(c['ci95'][1], 5)}] | {'PASS' if r.get('screen_pass') else 'fail'} |"
        )
    lines += ["", "Pinned family for the 2026 read:", ""]
    lines += [f"- {f['arm']}:{f['group']} ({f['label']})" for f in res["pinned_family"]]
    sp = res["shuffled_plumbing"]
    lines += [
        "",
        (
            f"Shuffled plumbing: worst share with plain lower bound > 0 = {sp['worst_share']:.3f} "
            f"(leak suspect: {sp['leak_suspect']}); runs {[len(s['lb_above_0']) for s in sp['runs']]}."
        ),
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("screen")
    args = ap.parse_args()
    return {"screen": cmd_screen}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
