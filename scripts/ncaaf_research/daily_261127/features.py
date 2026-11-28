"""quick-261127-daily-ncaaf, FEATURES workstream: prior-season screen of improved and new NCAAF features.

Operator addition 2026-11-27: "consider features improvement, additions, etc". Same protocol as the daily rerun:
discovery on PRIOR SEASONS only (phase-1 split: train to 2022-09-17, validation to 2024-09-07; the prior holdout
is never joined here), point-in-time columns, fail closed on missing (the ridge prep imputes the train mean and
adds a missing indicator), every candidate counted in K, the family pinned before any 2026 outcome is joined.

What is new here (the 38 spread / margin candidates of quick-261127-inv-ncaaf-new-features were screened and read
on 2026 already; they are CITED and counted in K, never re-screened):

* TOTAL target, never screened with these groups: every library group with total-kind (``__t``) or team-level
  (``__x``) columns, on top of v7.1's total (arm V) and on top of the ESPN close total (arm L).
* NEW group E (early-season carry-over), for both targets: the previous season's final SP+ rating (and its offense
  / defense split for totals), the 247 recruiting 4-year weighted points, the previous year's talent composite,
  returning offensive / defensive production and the preseason AP rank (26 - rank, 0 unranked), each as home minus
  away (margin) or home plus away (total), multiplied by an early-season weight w = max(0, 1 - g / k), g = the
  fewer games of history of the two teams. k in {2, 3, 4, 6, 8} is the wider carry-over grid (a config of E). It
  is the tested proxy for "shrink team ratings toward priors early": a v7.1 re-walk with a new prior would take
  about 90 s per walk per variant at 2 workers and was not run (listed in the doc).

Commands: ``screen`` (train + validation outcomes only, through the phase-1 guarded ``join_outcomes``) writes
outputs/ncaaf/daily_261127/features_screen.json and .md; the pinned family and its frozen fits are written by
``daily.py rule``. ``predict_2026`` (outcome-free) is used by ``daily.py build``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "inv_features_261127", HERE.parent / "forward_261127", HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import discover as d  # inv_common sets the research sys.path on import
import inv_common as ic

nc = ic.nc
REPO = ic.REPO
OUT = REPO / "outputs" / "ncaaf" / "daily_261127"
SCREEN_JSON = OUT / "features_screen.json"
SCREEN_MD = OUT / "features_screen.md"
PRIORS = REPO / "data" / "research" / "ncaaf_v7" / "cfbd" / "team_season_priors.jsonl"
SCHEDULE_2026 = ic.DATA / "schedule2026.jsonl"
PRIOR_SPREAD_SCREEN = ic.OUT / "discovery_screen.json"  # the cited 38
ALPHAS = (1.0, 10.0, 100.0, 1000.0)
E_KS = (2, 3, 4, 6, 8)
TOTAL_GROUPS = (
    "V1",
    "V2",
    "V4",
    "V7",
    "N1",
    "N2",
    "N3",
    "N4",
    "N5",
    "N6",
    "N7",
    "N9",
    "N11",
    "N12",
    "Q",
    "E",
    "J1",
)
MARGIN_GROUPS = ("E",)
ARMS = ("V", "L")
VARIANTS = {
    "V1": ("hl15", "hl30", "hl90"),
    "V2": ("cap21", "cap28", "cap35", "ng"),
    "E": tuple(f"k{k}" for k in E_KS),
}
HOLM_ALPHA = 0.05
SHUFFLE_SEEDS = (301, 302, 303)
LEAK_SHARE = 0.10
BASE = (
    "v71_mu",
    "v71_tot",
    "v71_margin_sd",
    "v71_total_sd",
    "v71_p_home_cover",
    "v71_p_over",
    "close_home_margin",
    "close_total",
    "v71_home_games",
    "v71_away_games",
)
PRIOR_FIELDS = (
    "sp_prev_season_rating",
    "sp_prev_season_offense",
    "sp_prev_season_defense",
    "recruiting_points_4yr_weighted",
    "talent_prev_season",
    "returning_off_ppa_pct",
    "returning_def_pct",
    "preseason_ap_rank",
)


def _ev():
    return d._ev()


# ================================================================================================ E group
def load_priors() -> dict[tuple[int, str], dict[str, Any]]:
    out = {}
    for r in ic.jsonl(PRIORS):
        if r.get("espn_team_id") is None or r.get("season") is None:
            continue
        out[(int(r["season"]), str(r["espn_team_id"]))] = {f: r.get(f) for f in PRIOR_FIELDS}
    return out


def _num(v: Any) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def _ap(rank: Any) -> float:
    r = _num(rank)
    return 26.0 - r if math.isfinite(r) and 1 <= r <= 25 else 0.0


def e_columns(
    season: Sequence[int],
    home: Sequence[str],
    away: Sequence[str],
    hg: Sequence[float],
    ag: Sequence[float],
    priors: Mapping[tuple[int, str], Mapping[str, Any]],
) -> dict[str, np.ndarray]:
    """E group columns (names E__k{k}_{feature}__{s|t|x}); NaN where a team has no prior row (FCS mostly)."""
    n = len(season)
    raw: dict[str, np.ndarray] = {}
    for side, ids in (("h", home), ("a", away)):
        rows = [priors.get((int(s), str(t))) or {} for s, t in zip(season, ids, strict=True)]
        for f in PRIOR_FIELDS[:-1]:
            raw[f"{f}_{side}"] = np.array([_num(r.get(f)) for r in rows])
        raw[f"ap_{side}"] = np.array([_ap(r.get("preseason_ap_rank")) for r in rows])
    g = np.fmin(np.asarray(hg, float), np.asarray(ag, float))
    g = np.where(np.isfinite(g), g, 0.0)
    diff = {
        "sp": raw["sp_prev_season_rating_h"] - raw["sp_prev_season_rating_a"],
        "rec": raw["recruiting_points_4yr_weighted_h"] - raw["recruiting_points_4yr_weighted_a"],
        "tal": raw["talent_prev_season_h"] - raw["talent_prev_season_a"],
        "reto": raw["returning_off_ppa_pct_h"] - raw["returning_off_ppa_pct_a"],
        "retd": raw["returning_def_pct_h"] - raw["returning_def_pct_a"],
        "ap": raw["ap_h"] - raw["ap_a"],
    }
    summ = {
        "spo": raw["sp_prev_season_offense_h"] + raw["sp_prev_season_offense_a"],
        "spd": raw["sp_prev_season_defense_h"] + raw["sp_prev_season_defense_a"],
        "reto": raw["returning_off_ppa_pct_h"] + raw["returning_off_ppa_pct_a"],
        "tal": raw["talent_prev_season_h"] + raw["talent_prev_season_a"],
    }
    out: dict[str, np.ndarray] = {}
    for k in E_KS:
        w = np.clip(1.0 - g / k, 0.0, 1.0)
        out[f"E__k{k}_w__x"] = w
        for name, v in diff.items():
            out[f"E__k{k}_{name}__s"] = w * v
        for name, v in summ.items():
            out[f"E__k{k}_{name}__t"] = w * v
    assert all(len(v) == n for v in out.values())
    return out


# ================================================================================================ frame
@dataclass
class Frame:
    event_id: np.ndarray
    date: np.ndarray
    season: np.ndarray
    window: np.ndarray
    x: Any
    base: dict[str, np.ndarray]


def prior_frame() -> Frame:
    import build
    import pandas as pd

    lib = pd.read_parquet(build.LIBRARY)
    lib = lib[lib["season"] <= 2025]
    b = pd.read_parquet(_ev().BASELINE_PARQUET)
    _ev()._b().assert_outcome_free(b.columns)
    df = lib.merge(b[["event_id", "home_id", "away_id", *BASE]], on="event_id", how="left").reset_index(
        drop=True
    )
    ecols = e_columns(
        df["season"].to_numpy(int),
        df["home_id"].astype(str).tolist(),
        df["away_id"].astype(str).tolist(),
        df["v71_home_games"].to_numpy(float),
        df["v71_away_games"].to_numpy(float),
        load_priors(),
    )
    x = pd.concat([df[[c for c in lib.columns if "__" in c]], pd.DataFrame(ecols)], axis=1)
    return Frame(
        event_id=df["event_id"].astype(str).to_numpy(),
        date=df["eastern_date"].astype(str).to_numpy(),
        season=df["season"].to_numpy(int),
        window=df["window"].astype(str).to_numpy(),
        x=x,
        base={c: df[c].to_numpy(float) for c in BASE},
    )


def group_cols(columns: Sequence[str], g: str, target: str, variant: str | None = None) -> list[str]:
    kind = "s" if target == "margin" else "t"
    if g == "J1":
        groups = TOTAL_GROUPS if target == "total" else MARGIN_GROUPS
        out: list[str] = []
        for gg in groups:
            if gg in ("J1", "E"):
                continue
            vs = VARIANTS.get(gg)
            out += group_cols(columns, gg, target, vs[0] if vs else None)
        return out
    out = []
    for c in columns:
        parts = c.split("__")
        if len(parts) != 3 or parts[0] != g or parts[2] not in (kind, "x"):
            continue
        if variant is not None and not (parts[1] == variant or parts[1].startswith(f"{variant}_")):
            continue
        out.append(c)
    return out


def configs(columns: Sequence[str], g: str, target: str) -> list[dict[str, Any]]:
    out = []
    for v in VARIANTS.get(g, (None,)):
        cols = group_cols(columns, g, target, v)
        if cols:
            out += [{"cols": cols, "alpha": a, **({"variant": v} if v else {})} for a in ALPHAS]
    return out


def anchors(fr: Frame, target: str, arm: str) -> np.ndarray:
    if target == "margin":
        return fr.base["close_home_margin"] if arm == "L" else fr.base["v71_mu"]
    return fr.base["close_total"] if arm == "L" else fr.base["v71_tot"]


def usable(fr: Frame, target: str) -> np.ndarray:
    return np.isfinite(anchors(fr, target, "L")) & np.isfinite(anchors(fr, target, "V"))


@dataclass
class Model:
    target: str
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

    def to_json(self) -> dict[str, Any]:
        f = self.fitted
        return {
            "target": self.target,
            "arm": self.arm,
            "group": self.group,
            "alpha": self.config["alpha"],
            "variant": self.config.get("variant"),
            "cols": list(self.config["cols"]),
            "restrict_seasons": self.seasons,
            "resid_sd": self.resid_sd,
            "control_icpt": self.control_icpt,
            "prep_mean": f.prep.mean.tolist(),
            "prep_sd": f.prep.sd.tolist(),
            "prep_ind": f.prep.ind.tolist(),
            "beta": f.beta.tolist(),
            "icpt": float(f.icpt),
            "coef_sha256": self.coef_hash(),
        }


def predict_json(m: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    """Apply a frozen fit stored by ``Model.to_json`` (train-mean imputation + missing indicators, ridge)."""
    mean, sd, ind = np.array(m["prep_mean"]), np.array(m["prep_sd"]), np.array(m["prep_ind"], dtype=int)
    miss = ~np.isfinite(x)
    z = (np.where(miss, mean, x) - mean) / sd
    if len(ind):
        z = np.column_stack([z, miss[:, ind].astype(float)])
    return z @ np.array(m["beta"]) + float(m["icpt"])


def restrict_seasons(fr: Frame, cols: Sequence[str], target: str) -> list[int] | None:
    tr = (fr.window == "train") & usable(fr, target)
    ok = fr.x[list(cols)].notna().mean(axis=1).to_numpy() > 0.5
    passing, failing = [], []
    for s in np.unique(fr.season[tr]):
        m = tr & (fr.season == s)
        (passing if ok[m].mean() >= 0.90 else failing).append(int(s))
    return None if not failing else passing


def fit_one(fr, target, arm, g, cfg, y, seasons, perm=None) -> Model:
    ev = _ev()
    r = y - anchors(fr, target, arm)
    x = fr.x[list(cfg["cols"])].to_numpy(float)
    if perm is not None:
        x = x[perm]
    tr_all = (fr.window == "train") & usable(fr, target) & np.isfinite(r)
    tr = tr_all if seasons is None else tr_all & np.isin(fr.season, seasons)
    fitted = ev.fit_model(x[tr], r[tr], "ridge", float(cfg["alpha"]))
    return Model(
        target, arm, g, dict(cfg), fitted, seasons, float(np.std(r[tr_all])), float(np.mean(r[tr_all]))
    )


def predictions(fr: Frame, m: Model, perm=None) -> dict[str, np.ndarray]:
    from scipy.stats import norm

    ev = _ev()
    x = fr.x[list(m.config["cols"])].to_numpy(float)
    if perm is not None:
        x = x[perm]
    adj = m.adj(x)
    a = anchors(fr, m.target, m.arm)
    c0 = np.full(len(adj), m.control_icpt)
    if m.arm == "L":
        p_c, p_0 = norm.cdf(adj / m.resid_sd), norm.cdf(c0 / m.resid_sd)
    else:
        sd = fr.base["v71_margin_sd" if m.target == "margin" else "v71_total_sd"]
        p = fr.base["v71_p_home_cover" if m.target == "margin" else "v71_p_over"]
        p_c, p_0 = ev.shift_prob(p, adj, sd), ev.shift_prob(p, c0, sd)
    return {"adj": adj, "cand": a + adj, "ctrl": a + c0, "p_cand": p_c, "p_ctrl": p_0}


def improvements(
    fr: Frame, target: str, pr: Mapping[str, np.ndarray], y: np.ndarray
) -> dict[str, np.ndarray]:
    ok = usable(fr, target) & np.isfinite(y)
    mae = np.where(ok, np.abs(y - pr["ctrl"]) - np.abs(y - pr["cand"]), np.nan)
    res = y - anchors(fr, target, "L")
    okc = ok & (res != 0)
    yy = (res > 0).astype(float)
    bri = np.where(okc, (pr["p_ctrl"] - yy) ** 2 - (pr["p_cand"] - yy) ** 2, np.nan)
    return {"mae": mae, "brier_at_close": bri}


def choose(fr, target, arm, g, y, perm=None):
    cfgs = configs(list(fr.x.columns), g, target)
    if not cfgs:
        return None
    seasons = restrict_seasons(fr, cfgs[0]["cols"], target)
    if seasons == []:
        return {"dropped": True}
    val = fr.window == "validation"
    best = None
    for cfg in cfgs:
        m = fit_one(fr, target, arm, g, cfg, y, seasons, perm)
        imp = improvements(fr, target, predictions(fr, m, perm), y)
        mm = val & np.isfinite(imp["mae"])
        score = float(imp["mae"][mm].mean())
        if best is None or score > best[0]:
            best = (score, m, imp)
    return {"dropped": False, "model": best[1], "imp": best[2], "seasons": seasons}


def cells() -> list[tuple[str, str, str]]:
    out = [("margin", arm, g) for arm in ARMS for g in MARGIN_GROUPS]
    out += [("total", arm, g) for arm in ARMS for g in TOTAL_GROUPS]
    return out


def screen(fr: Frame, y: dict[str, np.ndarray], k_total: int | None, perm_seed: int | None = None):
    ev = _ev()
    val = fr.window == "validation"
    boot = ev.Boot(fr.date[val])
    rows = []
    for target, arm, g in cells():
        perm = None if perm_seed is None else ev.within_date_perm(fr.date, perm_seed)
        c = choose(fr, target, arm, g, y[target], perm)
        if c is None:
            rows.append({"target": target, "arm": arm, "group": g, "dropped": True, "why": "no columns"})
            continue
        if c["dropped"]:
            rows.append({"target": target, "arm": arm, "group": g, "dropped": True, "why": "coverage"})
            continue
        m, imp = c["model"], c["imp"]
        rec = {
            "target": target,
            "arm": arm,
            "group": g,
            "dropped": False,
            "chosen": {k: v for k, v in m.config.items() if k != "cols"} | {"n_cols": len(m.config["cols"])},
            "restrict_seasons": c["seasons"],
        }
        for k in ("mae", "brier_at_close"):
            v = imp[k][val]
            rec[k] = ev.summarise(np.nan_to_num(v), boot, np.isfinite(v))
        rows.append(rec)
    live = [r for r in rows if not r["dropped"]]
    if perm_seed is None:
        holm = ev.holm([r["mae"]["p_one_sided"] for r in live], m=k_total)
        for r, h in zip(live, holm, strict=True):
            r["mae"]["holm_p_K_total"] = h
            r["screen_pass"] = bool(r["mae"]["estimate"] > 0 and h < HOLM_ALPHA)
    return rows


def pinned_family(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    fam = []
    for target in ("margin", "total"):
        for arm in ARMS:
            live = [r for r in rows if r["target"] == target and r["arm"] == arm and not r["dropped"]]
            if not live:
                continue
            passers = [r for r in live if r.get("screen_pass")]
            pick = max(passers or live, key=lambda r: r["mae"]["estimate"])
            fam.append(
                {
                    "target": target,
                    "arm": arm,
                    "group": pick["group"],
                    "label": "SCREEN-PASS" if passers else "BEST-OF-SCREEN (FAILED SCREEN)",
                }
            )
    return fam


def join_train_validation(fr: Frame) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    tv = fr.window != "holdout"
    out, audit = nc.join_outcomes(fr.event_id[tv].tolist())
    y = {"margin": np.full(len(fr.event_id), np.nan), "total": np.full(len(fr.event_id), np.nan)}
    for i in np.where(tv)[0]:
        y["margin"][i] = out[fr.event_id[i]]["margin"]
        y["total"][i] = out[fr.event_id[i]]["total"]
    return y, audit


def k_cited() -> int:
    return int(json.loads(PRIOR_SPREAD_SCREEN.read_text(encoding="utf-8"))["K_screen"])


def cmd_screen(_: argparse.Namespace) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fr = prior_frame()
    y, audit = join_train_validation(fr)
    n_new = sum(1 for t, a, g in cells() if configs(list(fr.x.columns), g, t))
    k_total = k_cited() + n_new
    rows = screen(fr, y, k_total)
    fam = pinned_family(rows)
    shuffled = []
    for seed in SHUFFLE_SEEDS:
        srows = [r for r in screen(fr, y, None, seed) if not r["dropped"]]
        hits = [f"{r['target']}:{r['arm']}:{r['group']}" for r in srows if r["mae"]["ci95"][0] > 0]
        shuffled.append({"seed": seed, "n": len(srows), "lb_above_0": hits})
    worst = max(len(s["lb_above_0"]) / max(1, s["n"]) for s in shuffled)
    res = {
        "id": "ncaaf-daily-features-screen-261127",
        "outcome_join": audit,
        "split": "phase-1: train to 2022-09-17, validation to 2024-09-07; prior holdout not joined",
        "rows_usable": {
            t: {w: int((usable(fr, t) & (fr.window == w)).sum()) for w in ("train", "validation")}
            for t in ("margin", "total")
        },
        "K_cited_prior_spread_screen": k_cited(),
        "K_new": sum(1 for r in rows if not r["dropped"]),
        "K_total": k_total,
        "dropped": [f"{r['target']}:{r['arm']}:{r['group']} ({r['why']})" for r in rows if r["dropped"]],
        "screen": rows,
        "pinned_family": fam,
        "shuffled_plumbing": {"runs": shuffled, "worst_share": worst, "leak_suspect": worst > LEAK_SHARE},
    }
    nc.write_json(SCREEN_JSON, res)
    SCREEN_MD.write_text(render(res), encoding="utf-8", newline="\n")
    print(render(res))
    return 0


def frozen_family() -> list[dict[str, Any]]:
    """Refit each pinned family member at its validation-chosen config on train (identical screen code)."""
    scr = json.loads(SCREEN_JSON.read_text(encoding="utf-8"))
    fr = prior_frame()
    y, _ = join_train_validation(fr)
    out = []
    for f in scr["pinned_family"]:
        r = next(
            x
            for x in scr["screen"]
            if x["target"] == f["target"] and x["arm"] == f["arm"] and x["group"] == f["group"]
        )
        cfg = next(
            c
            for c in configs(list(fr.x.columns), f["group"], f["target"])
            if c["alpha"] == r["chosen"]["alpha"] and c.get("variant") == r["chosen"].get("variant")
        )
        m = fit_one(fr, f["target"], f["arm"], f["group"], cfg, y[f["target"]], r["restrict_seasons"])
        out.append({**m.to_json(), "label": f["label"], "validation_mae": r["mae"]})
    return out


# ================================================================================================ 2026 (outcome-free)
def schedule_ids_2026() -> dict[str, tuple[str, str]]:
    """event id -> (home id, away id); score and status fields are never kept."""
    out = {}
    for r in ic.jsonl(SCHEDULE_2026):
        out[str(r["event_id"])] = (str(r.get("home_id")), str(r.get("away_id")))
    return out


def frame_2026(rows: Sequence[Mapping[str, Any]]) -> tuple[Any, list[str]]:
    """2026 library feature block (W2 + W3) aligned to ``rows`` (walk / W3 v7.1 rows), plus the E columns.
    Returns (pandas frame of feature columns, event ids); rows absent from the library get NaN features."""
    import build
    import pandas as pd

    lib = pd.read_parquet(build.LIBRARY)
    lib = lib[lib["season"] == 2026].set_index(lib.loc[lib["season"] == 2026, "event_id"].astype(str))
    feats = [c for c in lib.columns if "__" in c]
    ids = [str(r["event_id"]) for r in rows]
    x = lib.reindex(ids)[feats].reset_index(drop=True)
    sched = schedule_ids_2026()
    home = [str(r.get("home_id") or sched.get(e, ("", ""))[0]) for e, r in zip(ids, rows, strict=True)]
    away = [str(r.get("away_id") or sched.get(e, ("", ""))[1]) for e, r in zip(ids, rows, strict=True)]
    ecols = e_columns(
        [2026] * len(ids),
        home,
        away,
        [_num(r.get("home_games")) for r in rows],
        [_num(r.get("away_games")) for r in rows],
        load_priors(),
    )
    return pd.concat([x, pd.DataFrame(ecols)], axis=1), ids


def render(res: Mapping[str, Any]) -> str:
    def f(x: Any, nd: int = 4) -> str:
        return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"

    lines = [
        "# NCAAF daily rerun: feature screen (prior seasons, validation window)",
        "",
        (
            f"K_total = {res['K_total']} (cited prior spread screen {res['K_cited_prior_spread_screen']} + new "
            f"{res['K_new']}); rows usable {res['rows_usable']}. Improvement = control loss minus candidate loss "
            "(positive = candidate better), points of MAE; Brier at the close (cover for margin, over for total)."
        ),
        "",
        (
            "| Target | Arm | Group | Chosen | n | MAE improvement [95% CI] | p one-sided | Holm p (K_total) | "
            "Brier improvement [95% CI] | Screen |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in res["screen"]:
        if r["dropped"]:
            lines.append(f"| {r['target']} | {r['arm']} | {r['group']} | dropped ({r['why']}) | | | | | | |")
            continue
        m, c = r["mae"], r["brier_at_close"]
        ch = ", ".join(f"{k} {v}" for k, v in r["chosen"].items())
        lines.append(
            f"| {r['target']} | {r['arm']} | {r['group']} | {ch} | {m['n']} | {f(m['estimate'])} "
            f"[{f(m['ci95'][0])}, {f(m['ci95'][1])}] | {f(m['p_one_sided'])} | {f(m.get('holm_p_K_total'))} | "
            f"{f(c['estimate'], 5)} [{f(c['ci95'][0], 5)}, {f(c['ci95'][1], 5)}] | "
            f"{'PASS' if r.get('screen_pass') else 'fail'} |"
        )
    lines += ["", "Pinned family (one per target and arm):", ""]
    lines += [f"- {x['target']} {x['arm']}:{x['group']} ({x['label']})" for x in res["pinned_family"]]
    sp = res["shuffled_plumbing"]
    lines += [
        "",
        (
            "Shuffled plumbing (feature block permuted within date): worst share with plain lower bound > 0 = "
            f"{sp['worst_share']:.3f} (leak suspect: {sp['leak_suspect']}); "
            f"hits {[s['lb_above_0'] for s in sp['runs']]}."
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("screen")
    args = ap.parse_args(argv)
    return {"screen": cmd_screen}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
