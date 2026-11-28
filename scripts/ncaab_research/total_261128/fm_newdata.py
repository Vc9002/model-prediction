"""New pre-game data (polls, head coach) in ncaab-atlas, PRIOR SEASONS ONLY (<= 2025-26). No 2026-27 outcome is read.

    python fm_newdata.py discover     # -> outputs/ncaab/total_261128/newdata_discovery.json
    python fm_newdata.py fit-d3       # NOT-ADOPTED sensitivity arm D3 (engine + every PIT new-data feature, fit on
                                      # every <= 2025-26 row) -> outputs/ncaab/total_261128/d3_fit.json

Data: ``data/research/ncaab_market/new_261128/`` (captured by the new-data study; read-only here). Point-in-time rules
are imported from ``data_261128/nd_pit.py`` (unchanged):

* polls: a poll is usable once ``knowable_at_utc`` (release time from lastUpdated; 37 fail-closed polls have none and
  are skipped) is <= the decision time. Prior seasons: decision time = the tip; 2026-27: the served row's created_at.
* head coach: end-of-season values, so season S is safe only for S+1 games (nd_pit.season_rollover_knowable_at).
  PIT feature = "coach was new LAST season" (S-1 vs S-2). "New THIS season" (S vs S-1) needs season S's value and is
  NOT point-in-time: tested as a labelled NON-PIT sensitivity, never adoptable. A-B-A team-seasons are 'suspect' -> 0.
* 2026-27-only items (previous-game starters, previous-game referee crews, 2026-27 roster height / class) do not
  exist for prior seasons: untestable here.

Places and gates (as fm_factors / fm_engine2: fit TRAIN, validation 95% LB > 0, then a HOLDOUT confirmation with the
same gate; K counted): line-anchored location (total / spread, MAE), the servable engine-only ridge + factor (MAE),
moneyline (line + factor, win log-loss).
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from bisect import bisect_right
from collections import defaultdict
from typing import Any

import fm_common as c
import fm_engine2 as e2
import fm_factors as ff
import fm_fit as ft
import fm_model as fmm
import fm_prior as fpr
import numpy as np
import pandas as pd

ND = c.REPO / "data" / "research" / "ncaab_market" / "new_261128"
if str(c.RES / "data_261128") not in sys.path:
    sys.path.append(str(c.RES / "data_261128"))
import nd_pit

OUT = c.OUT / "newdata_discovery.json"
POLL_TYPES = {"ap": "ap", "usa": "co"}  # poll_type values in polls.jsonl (USA Today Coaches Poll = "usa")
PIT_FACTORS = {
    "spread": ("f:ap_pts_diff", "f:ap_rankdiff", "f:ap_ranked_diff", "f:co_pts_diff", "f:ap_pts_diff_early",
               "f:coach2_diff"),
    "total": ("f:ap_pts_sum", "f:ap_ranked_any", "f:co_pts_sum", "f:ap_pts_sum_early", "f:coach2_any"),
}  # fmt: skip
NON_PIT = {"spread": ("f:coach_new_diff",), "total": ("f:coach_new_any",)}


def _rows(name: str) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (ND / name).read_text(encoding="utf-8").splitlines() if x.strip()]


def _lst(v: Any) -> list[dict[str, Any]]:
    return v if isinstance(v, list) else (ast.literal_eval(v) if isinstance(v, str) and v else [])


def load_polls() -> dict[tuple[int, str], tuple[list, list]]:
    """(season, poll type) -> (sorted knowable times, list of {team_id: (rank, points)})."""
    acc: dict[tuple[int, str], list] = defaultdict(list)
    for p in _rows("polls.jsonl"):
        if not p.get("knowable_at_utc") or p.get("knowable_basis") == "lastUpdated_far_from_date":
            continue
        typ = POLL_TYPES.get(str(p.get("poll_type")))
        if typ is None:
            continue
        tab: dict[str, tuple[int, float]] = {}
        for r in _lst(p.get("ranks")):
            tab[str(r["team_id"])] = (int(r["current"]), float(r.get("points") or 0))
        for r in _lst(p.get("others_receiving_votes")):
            tab.setdefault(str(r["team_id"]), (26, float(r.get("points") or 0)))
        acc[(int(p["season_year"]), typ)].append((nd_pit.parse_utc(p["knowable_at_utc"]), tab))
    out = {}
    for k, v in acc.items():
        v.sort(key=lambda z: z[0])
        out[k] = ([z[0] for z in v], [z[1] for z in v])
    return out


def load_coaches() -> dict[str, dict[int, str | None]]:
    best: dict[tuple[str, int], tuple[str, str | None]] = {}
    for r in _rows("rosters.jsonl"):
        cs = _lst(r.get("coaches"))
        cid = str(cs[0]["coach_id"]) if cs else None
        k = (str(r["team_id"]), int(r["season_year"]))
        if k not in best or r["observed_at_utc"] > best[k][0]:
            best[k] = (r["observed_at_utc"], cid)
    out: dict[str, dict[int, str | None]] = defaultdict(dict)
    for (t, s), (_o, cid) in best.items():
        out[t][s] = cid
    return out


def poll_at(polls: dict, season: int, typ: str, t: Any) -> dict[str, tuple[int, float]] | None:
    ts, tabs = polls.get((season, typ), ([], []))
    i = bisect_right(ts, t)
    return tabs[i - 1] if i else None


def add_columns(d: pd.DataFrame, decision_col: str, polls: dict, coaches: dict) -> pd.DataFrame:
    """Factor columns. ``d``: season (2027 = 2026-27), home_team_id, away_team_id, n_min (games played), and the
    decision time column (ISO UTC). NaN where no poll is known yet in that season (fail closed)."""
    x = d.copy()
    flags = {t: nd_pit.coach_change_flags(v) for t, v in coaches.items()}
    cols: dict[str, list[float]] = defaultdict(list)
    for r in x.itertuples():
        s, t = int(r.season), nd_pit.parse_utc(str(getattr(r, decision_col)))
        h, a = str(r.home_team_id), str(r.away_team_id)
        for typ in ("ap", "co"):
            tab = poll_at(polls, s, typ, t)
            if tab is None:
                for k in ("rank_h", "rank_a", "pts_h", "pts_a"):
                    cols[f"{typ}_{k}"].append(np.nan)
                continue
            rh, ph = tab.get(h, (26, 0.0))
            ra, pa = tab.get(a, (26, 0.0))
            cols[f"{typ}_rank_h"].append(rh), cols[f"{typ}_rank_a"].append(ra)
            cols[f"{typ}_pts_h"].append(ph), cols[f"{typ}_pts_a"].append(pa)
        for side, team in (("h", h), ("a", a)):
            fl = flags.get(team, {})
            prev = fl.get(s - 1)
            cols[f"coach2_{side}"].append(np.nan if prev in (None, "unknown") else float(prev == "changed"))
            cur = fl.get(s)
            cols[f"coachnew_{side}"].append(np.nan if cur in (None, "unknown") else float(cur == "changed"))
    for k, v in cols.items():
        x[f"nd_{k}"] = v
    early = (x["n_min"].astype(float) < c.EARLY_GAMES).astype(float)
    x["f:ap_pts_diff"] = (x["nd_ap_pts_h"] - x["nd_ap_pts_a"]) / 100.0
    x["f:ap_pts_sum"] = (x["nd_ap_pts_h"] + x["nd_ap_pts_a"]) / 100.0
    x["f:ap_rankdiff"] = (x["nd_ap_rank_a"] - x["nd_ap_rank_h"]) / 25.0
    x["f:ap_ranked_diff"] = (x["nd_ap_rank_h"] <= 25).astype(float) - (x["nd_ap_rank_a"] <= 25).astype(float)
    x.loc[x["nd_ap_rank_h"].isna(), "f:ap_ranked_diff"] = np.nan
    x["f:ap_ranked_any"] = (
        ((x["nd_ap_rank_h"] <= 25) | (x["nd_ap_rank_a"] <= 25)).astype(float).where(x["nd_ap_rank_h"].notna())
    )
    x["f:co_pts_diff"] = (x["nd_co_pts_h"] - x["nd_co_pts_a"]) / 100.0
    x["f:co_pts_sum"] = (x["nd_co_pts_h"] + x["nd_co_pts_a"]) / 100.0
    x["f:ap_pts_diff_early"] = x["f:ap_pts_diff"] * early
    x["f:ap_pts_sum_early"] = x["f:ap_pts_sum"] * early
    x["f:coach2_diff"] = x["nd_coach2_h"] - x["nd_coach2_a"]
    x["f:coach2_any"] = np.maximum(x["nd_coach2_h"], x["nd_coach2_a"])
    x["f:coach_new_diff"] = x["nd_coachnew_h"] - x["nd_coachnew_a"]
    x["f:coach_new_any"] = np.maximum(x["nd_coachnew_h"], x["nd_coachnew_a"])
    return x


def prior_frame() -> pd.DataFrame:
    d, _eng, _lib = e2.frame()
    d["n_min"] = d["n_min_e"].astype(float)
    return add_columns(d, "start_utc", load_polls(), load_coaches())


def engine_place(
    f: pd.DataFrame, m: str, y: str, cands: tuple[str, ...], srv: dict[str, Any]
) -> dict[str, Any]:
    steps, accepted = [], []
    for t in cands:
        cols = [*accepted, t]
        ok = np.isfinite(f[cols].to_numpy(float)).all(axis=1)
        tr = f[ok & (f["window"] == "train")].reset_index(drop=True)
        va = f[ok & (f["window"] == "validation")].reset_index(drop=True)
        base = e2.fit_ridge(tr, srv["inputs"] + accepted, y, srv[m]["alpha"])(va)
        cand = e2.fit_ridge(tr, srv["inputs"] + cols, y, srv[m]["alpha"])(va)
        g = ft.gate_mae(base, cand, va[y].to_numpy(float), va["date"].to_numpy())
        steps.append({"factor": t, "n_validation": len(va), "gain": {k: g.get(k) for k in ("point", "ci95", "n_days")},
                      "accepted": g["pass"]})  # fmt: skip
        if g["pass"]:
            accepted.append(t)
    return {"place": "engine", "market": m, "steps": steps, "accepted": accepted, "K": len(cands)}


def holdout(
    place: str, m: str, y: str, f: pd.DataFrame, cols: list[str], srv: dict, spec: dict
) -> dict[str, Any]:
    ok = np.isfinite(f[cols].to_numpy(float)).all(axis=1)
    g = f[ok].reset_index(drop=True)
    tr, ho = (
        g[g["window"] != "holdout"].reset_index(drop=True),
        g[g["window"] == "holdout"].reset_index(drop=True),
    )
    if place == "engine":
        a = ho[y].to_numpy(float)
        x = np.abs(a - e2.fit_ridge(tr, srv["inputs"], y, srv[m]["alpha"])(ho)) - np.abs(
            a - e2.fit_ridge(tr, srv["inputs"] + cols, y, srv[m]["alpha"])(ho))  # fmt: skip
        days = ho["date"].to_numpy()
    elif place == "location":
        a = ho["actual"].to_numpy(float)
        x = np.abs(a - ft.evaluate(ft.fit_component(tr, m, []), ho, m)["point"]) - np.abs(
            a - ft.evaluate(ft.fit_component(tr, m, cols), ho, m)["point"])  # fmt: skip
        days = ho["date"].to_numpy()
    else:
        sg = spec["components"]["spread"]["sd_gamma"]
        o = ho["o_win"].to_numpy(float)
        k = ~np.isnan(o)
        x = c.logloss(ff.ml_fit_eval(tr, ho, [], sg)[k], o[k]) - c.logloss(
            ff.ml_fit_eval(tr, ho, cols, sg)[k], o[k]
        )
        days = ho["date"].to_numpy()[k]
    b = c.boot_day(days, x)
    return {k: b.get(k) for k in ("point", "ci95", "n", "n_days")} | {"pass": bool(b["ci95"][0] > 0)}


def cmd_discover(_a: argparse.Namespace) -> int:
    spec = fmm.load_spec()
    srv = c.read_json(c.OUT / "engine2_servable.json")
    d = prior_frame()
    res: dict[str, Any] = {"model_id": c.MODEL_ID, "outcome_window": "<= 2025-26 only", "places": [],
                           "coverage_prior": {}, "untestable_on_prior_seasons": [
                               "previous-game starters (2026-27 only)", "previous-game referee crews (2026-27 only)",
                               ("2026-27 roster height / weight / class / position (snapshot 2026-11-28; static join "
                               "to earlier games is not point-in-time)"), "injuries (no data)"]}  # fmt: skip
    for m, y, L, ecol in (
        ("spread", "actual_margin", "line_spread_home", "margin"),
        ("total", "actual_total", "line_total", "total"),
    ):
        f = d[np.isfinite(d[y]) & np.isfinite(d[L])].reset_index(drop=True).copy()
        f["L"], f["actual"] = f[L].astype(float), f[y].astype(float)
        f["E"] = f[spec["engines"]["cache_names"][ecol]].astype(float)
        f["o"] = np.where(f["actual"] > f["L"], 1.0, np.where(f["actual"] < f["L"], 0.0, np.nan))
        f["date"] = f["game_date"].astype(str)
        res["coverage_prior"][m] = {
            k: float(np.isfinite(f[k].to_numpy(float)).mean()) for k in PIT_FACTORS[m] + NON_PIT[m]
        }
        for place, cands in (("location", PIT_FACTORS[m]), ("engine", PIT_FACTORS[m]),
                             ("location_NONPIT_sensitivity", NON_PIT[m]), ("engine_NONPIT_sensitivity", NON_PIT[m])):  # fmt: skip
            base_place = place.split("_NONPIT")[0]
            r = (
                ff.stepwise("location", m, f, cands, spec)
                if base_place == "location"
                else engine_place(f, m, y, cands, srv)
            )
            r["place"] = place
            if r["accepted"]:
                r["holdout"] = holdout(base_place, m, y, f, r["accepted"], srv, spec)
                r["adopted"] = bool(r["holdout"]["pass"]) and "NONPIT" not in place
            else:
                r["adopted"] = False
            res["places"].append(r)
            print(m, place, "accepted", r["accepted"], r.get("holdout"), flush=True)
        if m == "spread":
            fw_ = f.assign(o_win=np.where(f["actual"] > 0, 1.0, np.where(f["actual"] < 0, 0.0, np.nan)))
            r = ff.stepwise("moneyline", "moneyline", fw_, PIT_FACTORS["spread"], spec)
            if r["accepted"]:
                r["holdout"] = holdout("moneyline", m, y, fw_, r["accepted"], srv, spec)
            r["adopted"] = bool(r.get("holdout", {}).get("pass"))
            res["places"].append(r)
            print("moneyline accepted", r["accepted"], r.get("holdout"), flush=True)
    for p in res["places"]:
        for s in p["steps"]:
            print("   ", p["market"], p["place"], s["factor"], s["n_validation"], round(s["gain"]["point"], 5),
                  [round(v, 5) for v in s["gain"]["ci95"]])  # fmt: skip
    res["K"] = sum(p["K"] for p in res["places"])
    res["adopted"] = {f"{p['market']}:{p['place']}": p["accepted"] for p in res["places"] if p["adopted"]}
    c.write_json(OUT, res)
    print("K", res["K"], "adopted", res["adopted"])
    _ = fpr
    return 0


D3_FIT = c.OUT / "d3_fit.json"


def cmd_fit_d3(_a: argparse.Namespace) -> int:
    """Arm D3 = the servable engine ridge + every point-in-time new-data feature (polls, prior-season coach change),
    fitted on PRIOR seasons only (no 2026-27 outcome). Not adopted (no feature passed its gate); it exists so the
    2026-27 read can show "atlas with the new data" as a labelled sensitivity. Same SD / moneyline method as
    fm_engine_freeze (cross-fitted residual SD; moneyline Phi((a + mean) / (k s)))."""
    import fm_engine_freeze as fez

    srv = c.read_json(c.OUT / "engine2_servable.json")
    d = prior_frame()
    out: dict[str, Any] = {"not_adopted": True, "fit_window": "every <= 2025-26 row", "markets": {}}
    for m, y, L in (("spread", "actual_margin", "line_spread_home"), ("total", "actual_total", "line_total")):
        x = d[np.isfinite(d[y]) & np.isfinite(d[L])].reset_index(drop=True)
        cols = srv["inputs"] + list(PIT_FACTORS[m])
        alpha = srv[m]["alpha"]
        val = {}
        for w, fm_, em in (("validation", x["window"] == "train", x["window"] == "validation"),
                           ("holdout_PROVISIONAL", x["window"] != "holdout", x["window"] == "holdout")):  # fmt: skip
            fo, ev = x[fm_].reset_index(drop=True), x[em].reset_index(drop=True)
            p3 = e2.fit_ridge(fo, cols, y, alpha)(ev)
            p2 = e2.fit_ridge(fo, srv["inputs"], y, alpha)(ev)
            val[w] = {"mae_d3": float(np.abs(ev[y] - p3).mean()), "mae_d2": float(np.abs(ev[y] - p2).mean()),
                      "mae_line": float(np.abs(ev[y] - ev[L]).mean())}  # fmt: skip
        cf = fez.cross_fit(x, cols, y, alpha)
        g = ft.fit_sd(x[y].to_numpy(float) - cf, fez.sd_Z(x, cf, m))
        rec = {"ridge": fez.ridge_params(x, cols, y, alpha), "sd_gamma": g, "check": val}
        if m == "spread":
            s_ = np.exp(np.clip(fez.sd_Z(x, cf, m) @ np.asarray(g), -5, 5))
            rec["moneyline"] = fez.fit_ml(cf, s_, np.where(x[y] > 0, 1.0, np.where(x[y] < 0, 0.0, np.nan)))
        out["markets"][m] = rec
        print(m, val, flush=True)
    c.write_json(D3_FIT, out)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover")
    sub.add_parser("fit-d3")
    a = p.parse_args(argv)
    return {"discover": cmd_discover, "fit-d3": cmd_fit_d3}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
