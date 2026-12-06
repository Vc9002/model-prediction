"""FULL-COHORT side-by-side: served vs ncaab-research-model-261127 on EVERY settled 2026-27 NCAAB game, with no sample
selection (quick 261127-ncaab-focus, operator 2026-11-28: "you're cherry picking, run on all settled games").

The research model spec is FROZEN (sha a6335dc1bc74...); nothing is refit, retuned, added or dropped on these results.

Cohort (fixed by addendum_fullcohort_261128.json, committed before the read):
    * every completed 2026-27 game in the local box trees, 2026-11-02 .. the latest complete Eastern day, both teams in
      the 2025-26 D1 set (D1 vs D1);
    * per market, the EARLIEST pre-tip flat-tier served row per game, ANY quote provenance (archived BBO, indicative
      slate, model opinion), no first-sighting / quote-age / overround / edge-band filter:
        spread  = ncaab-spread-v7 rows from 2026-11-21 (the earlier rule);
        spread_all_models_SENSITIVITY = earliest of ncaab-spread-v5 / v6 / v7 rows (research = that served mean + the
            v7 bc ridge: NOT the frozen spec for v5/v6 rows, labelled);
        total   = ncaab-total-v6;  moneyline = ncaab-moneyline-v7m.
    * accuracy: served on ALL its games, and served vs research on the games the research model can score.
    * PnL views: A ledger as served (every settled NCAAB SQLite row as stored, by price basis); B real-ask (every
      game-market with a real two-sided Polymarket ask at the served row's decision time: bet-every-game and every
      pre-pinned rule); C proxy full coverage (real ask where it exists, else the pinned proxy: ESPN close fair + 1c
      at the ESPN close line, row-line 51c / spread-implied moneyline fair + 1c fallbacks).

    python fullcohort.py build     # outcome-free frame + coverage (counts, NO_CALL reasons, ask/proxy availability)
    python fullcohort.py pin       # addendum + LF content-sha stamp (commit before the read)
    python fullcohort.py read      # the ONE logged read
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import focus_common as c
import frame
import model
import numpy as np
import pandas as pd

fw, fp, core, daily, ev = c.fw, c.fp, c.core, c.daily, c.ev
OUT = c.OUT / "full"
DATA = c.DATA / "full"
FRAME = DATA / "full_frame.parquet"
COVERAGE = OUT / "coverage.json"
ADD = c.HERE / "addendum_fullcohort_261128.json"
ADD_STAMP = c.HERE / "addendum_fullcohort_261128.sha256"
ADD_REL = "scripts/ncaab_research/focus_261127/addendum_fullcohort_261128.json"
ADD_STAMP_REL = "scripts/ncaab_research/focus_261127/addendum_fullcohort_261128.sha256"
READ_LOG = OUT / "read_log.jsonl"
RESULT = OUT / "full_result.json"
CSV = c.OUT / "side_by_side.csv"
SEASON_FIRST = fw.SEASON_2027_FIRST_DAY
SPREAD_MODELS = ("ncaab-spread-v5", "ncaab-spread-v6", "ncaab-spread-v7")
COHORTS: dict[str, dict[str, Any]] = {
    "spread": {"market": "spread", "models": ("ncaab-spread-v7",), "since": "2026-11-21T00:00:00Z"},
    "spread_all_models_SENSITIVITY": {"market": "spread", "models": SPREAD_MODELS, "since": None},
    "total": {"market": "total", "models": ("ncaab-total-v6",), "since": None},
    "moneyline": {"market": "moneyline", "models": ("ncaab-moneyline-v7m",), "since": None},
}
EVERY = {"t": -1.0, "band": "all", "cap": None}  # bet every game: the better side, no threshold
FAMILY_K = 12  # 4 cohorts x (MAE, Brier, every-game PnL research - served)


# ============================================================================================ outcome-free build
def load_rows(db: Path) -> tuple[list[dict[str, Any]], set[str]]:
    saved = fw.SCOPES
    fw.SCOPES = tuple(saved) + (("ncaab-spread-v5", "spread", None), ("ncaab-spread-v6", "spread", None))
    try:
        return fw.load_ledger_rows(db)
    finally:
        fw.SCOPES = saved


def earliest_rows(
    rows: list[dict[str, Any]], archived: set[str], cohort: str, last_day: str
) -> tuple[list, Counter]:
    spec = COHORTS[cohort]
    st: Counter = Counter()
    best: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r["model_id"] not in spec["models"] or str(r["market_type"]).lower() != spec["market"]:
            continue
        if not r.get("event_id") or not r.get("event_start_utc"):
            st["no_event_or_start"] += 1
            continue
        ct, tip = fw.parse_utc(r["created_at_utc"]), fw.parse_utc(r["event_start_utc"])
        if spec["since"] and ct < fw.parse_utc(spec["since"]):
            continue
        if ct >= tip:
            st["rows_created_after_tip"] += 1
            continue
        e = str(r["event_id"])
        if e not in best or (ct, str(r["pick_id"])) < (
            fw.parse_utc(best[e]["created_at_utc"]),
            str(best[e]["pick_id"]),
        ):
            best[e] = r
    out = []
    for e, r in best.items():
        gd = fw.et_day(r["event_start_utc"])
        if not (SEASON_FIRST <= gd <= last_day):
            st["games_outside_window"] += 1
            continue
        if e in archived:
            st["archived_identity_collision"] += 1
            continue
        out.append(
            {
                **r,
                "cohort": cohort,
                "game_day": gd,
                "decision_day": fw.et_day(r["created_at_utc"]),
                "no_call": None,
            }
        )
    st["earliest_rows"] = len(out)
    return out, st


def served_fields(k: dict[str, Any]) -> None:
    """Served mean / scale / line from the row itself (every provenance; no serving-probability requirement)."""
    mk, sel = k["market_type"], str(k["selection"]).lower()
    line = fw._float(k.get("line"))
    if mk == "spread":
        k.update(mu=fw._float(k.get("f_expected_margin")), scale=fw._float(k.get("f_margin_scale")), dist="t8",
                 line_home=None if line is None or sel not in ("home", "away") else fw.home_line(sel, line))  # fmt: skip
    elif mk == "total":
        k.update(mu=fw._float(k.get("f_expected_total")), scale=fw._float(k.get("f_effective_total_sd")),
                 dist="normal", line_home=line)  # fmt: skip
    else:
        p = fw._float(k.get("serving_probability"))
        p = fw._float(k.get("model_probability")) if p is None else p
        k.update(mu=fw._float(k.get("f_expected_margin")), scale=None, dist=None, line_home=None,
                 p_served=None if p is None else (p if sel == "home" else 1 - p))  # fmt: skip


def settled_d1_games(last_day: str) -> dict[str, dict[str, Any]]:
    """Every completed 2026-27 box game (box or player box), both teams in the 2025-26 D1 set. No score is read."""
    _, _, d1 = fw.season_2026_finals()
    out: dict[str, dict[str, Any]] = {}
    for base, ok in ((fw.SERVING_BOXES, lambda r: r.get("status") == "completed"),
                     (fw.SERVING_PBOXES, lambda r: str(r.get("status_detail") or "").startswith("Final"))):  # fmt: skip
        for d in sorted(p for p in base.iterdir() if p.is_dir() and SEASON_FIRST <= p.name <= last_day):
            for f in d.glob("*.json"):
                r = json.loads(f.read_bytes())
                if not ok(r):
                    continue
                h, a = str(r["home"].get("team_id", "")), str(r["away"].get("team_id", ""))
                out.setdefault(str(r["event_id"]), {"espn_event_id": str(r["event_id"]), "game_day": d.name,
                                                    "home_team": r["home"]["team_name"], "away_team": r["away"]["team_name"],
                                                    "d1": h in d1 and a in d1})  # fmt: skip
    return out


def asks_at(points: pd.DataFrame, runtime: Path) -> pd.DataFrame:
    """Both sides' asks (spread / total / moneyline) from the latest snapshot observed <= the row's created_at."""
    slugs = set(points["f_research_quote_join_market_slug"].dropna())
    lo = (date.fromisoformat(points["decision_day"].min()) - timedelta(days=3)).isoformat()
    hi = points["game_day"].max()
    pat = re.compile(r'"market_slug":\s*"([^"]+)"')
    snaps: dict[str, list] = defaultdict(list)
    for f in sorted((runtime / "odds" / "ncaab").glob("*/polymarket_snapshots.jsonl")):
        if not (lo <= f.parent.name <= hi):
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                m = pat.search(line)
                if m and m.group(1) in slugs:
                    r = json.loads(line)
                    snaps[r["market_slug"]].append((fw.parse_utc(r["observed_at_utc"]),
                                                    {k: r.get(k) for k in ("team", "long", "short", "market_type")}))  # fmt: skip
    for v in snaps.values():
        v.sort(key=lambda x: x[0])
    out = []
    for r in points.itertuples():
        t = fw.parse_utc(r.created_at_utc)
        before = [x for x in snaps.get(r.f_research_quote_join_market_slug, []) if x[0] <= t]
        rec = {"pick_id": r.pick_id, "ask_home_over": None, "ask_away_under": None, "quote_age_min": None}
        if before:
            ts, s = before[-1]
            if r.market_type == "moneyline":
                lo_, sh = fw._side_quote(s.get("long")), fw._side_quote(s.get("short"))
                side = fp.team_side(s.get("team"), r.home_team, r.away_team)
                al, ash = fw._float(lo_.get("ask")), fw._float(sh.get("ask"))
                h, a = (al, ash) if side == "home" else (ash, al) if side == "away" else (None, None)
            else:
                h, a = fp.side_asks(s, r.market_type, r.home_team, r.away_team)
            rec.update(ask_home_over=h, ask_away_under=a, quote_age_min=(t - ts).total_seconds() / 60)
        out.append(rec)
    return pd.DataFrame(out)


def proxy_prices(d: pd.DataFrame) -> pd.DataFrame:
    """Pinned proxy: ESPN close fair + 1c each side at the ESPN close line (tip-time; LEDGER orientation).
    Fallbacks: spread/total 50% fair + 1c at the row's own line; moneyline spread-implied fair (frozen calib fit) at the
    PIT spread line + 1c."""
    import calib

    closes: dict[str, dict] = {str(r["event_id"]): r for r in fw.read_jsonl(fw.EXT_LINES)}
    mlfit = json.loads(model.CAL_ARTS.read_text(encoding="utf-8"))["markets"]["moneyline"][
        "ml_fair_proxy_fit"
    ]
    recs = []
    for r in d.itertuples():
        e = closes.get(str(r.espn_event_id)) or {}
        sel, summ = e.get("selected") or {}, ((e.get("decimal_probs") or {}).get("summary")) or {}
        rev = bool(getattr(r, "espn_reversed", False))
        L, fair, basis = None, None, None
        if r.market_type == "spread":
            hs, fh = (
                fw._float(sel.get("home_spread_line")),
                fw._float(summ.get("median_spread_close_fair_home")),
            )
            if hs is not None and fh is not None:
                L, fair, basis = (hs if rev else -hs), (1 - fh if rev else fh), "espn_close"
        elif r.market_type == "total":
            tl, fo = fw._float(sel.get("total_line")), fw._float(summ.get("median_over_close_fair"))
            if tl is not None and fo is not None:
                L, fair, basis = tl, fo, "espn_close"
        else:
            fm = fw._float(summ.get("median_ml_close_fair_home"))
            if fm is not None:
                fair, basis = (1 - fm if rev else fm), "espn_close"
        if basis is None:
            if r.market_type in ("spread", "total") and r.line_home is not None and np.isfinite(r.line_home):
                L, fair, basis = float(r.line_home), 0.5, "row_line_51c"
            elif r.market_type == "moneyline" and r.L is not None and np.isfinite(r.L):
                fair = float(calib.ml_fair(mlfit, pd.DataFrame({"L": [float(r.L)]}))[0])
                basis = "spread_implied_fair"
        recs.append({"pick_id": r.pick_id, "proxy_basis": basis, "proxy_line_home": L,
                     "proxy_ask_home_over": None if fair is None else fair + 0.01,
                     "proxy_ask_away_under": None if fair is None else 1 - fair + 0.01})  # fmt: skip
    return pd.DataFrame(recs)


def build(
    last_day: str, db: Path = fw.DEFAULT_LEDGER, runtime: Path = fw.DEFAULT_RUNTIME
) -> tuple[pd.DataFrame, dict]:
    import calib

    rows, archived = load_rows(db)
    lines = calib.pit_spread_lines(rows)
    keys, stats = [], {}
    for co in COHORTS:
        ks, st = earliest_rows(rows, archived, co, last_day)
        keys += ks
        stats[co] = dict(st)
    by_day: dict[str, list] = defaultdict(list)
    for k in keys:
        by_day[k["game_day"]].append(k)
    sched = frame.schedule_for(sorted(by_day))
    for dd, ks in by_day.items():
        fw.map_espn(ks, {dd: sched[dd]})
    for k in keys:
        served_fields(k)
        if k["market_type"] == "moneyline":
            k["L"] = calib.pit_line_for(lines, k["event_id"], k["created_at_utc"])
    df = pd.DataFrame(keys)
    df["no_call"] = df["no_call"].where(df["no_call"].notna(), None)
    df["neutral"] = df["espn_neutral"].fillna(False).astype(bool)
    df["role"] = "point"
    for col in ("mu", "scale", "line_home", "L"):
        df[col] = pd.to_numeric(df.get(col), errors="coerce")
    sel = df["selection"].str.lower()
    srv = df["market_type"] != "moneyline"
    df.loc[srv, "p_served"] = model.p_at(df.loc[srv, "mu"], df.loc[srv, "scale"], df.loc[srv, "line_home"],
                                         df.loc[srv, "dist"].fillna("normal").to_numpy())  # fmt: skip
    df["p_served"] = pd.to_numeric(df["p_served"], errors="coerce")
    _ = sel
    mapped = df["no_call"].isna()
    q = asks_at(
        df[mapped].drop_duplicates("pick_id"), runtime
    )  # a pick can sit in two cohorts: right sides unique
    df = df.merge(q.drop_duplicates("pick_id"), on="pick_id", how="left")
    st = df[mapped & df["market_type"].isin(["spread", "total"]) & df["mu"].notna()]
    parts = [frame.features(g.drop_duplicates("pick_id"), day) for day, g in st.groupby("decision_day")]
    f = (
        pd.concat(parts, ignore_index=True).drop_duplicates("pick_id")
        if parts
        else pd.DataFrame(columns=["pick_id"])
    )
    df = df.merge(
        f[["pick_id", *[x for x in f.columns if x != "pick_id" and x not in df.columns]]],
        on="pick_id",
        how="left",
    )
    ex = daily._ledger_extras(db, df["pick_id"].tolist())
    df = df.merge(ex, on="pick_id", how="left")
    df["decision_ts"] = df["created_at_utc"].map(lambda s: fw.parse_utc(s).timestamp())
    df["tip_ts"] = df["event_start_utc"].map(lambda s: fw.parse_utc(s).timestamp())
    df["espn_event_id"] = df["espn_event_id"].astype(str)
    ok = mapped & df["mu"].notna() & ((df["market_type"] == "moneyline") | df["line_home"].notna())
    df["no_call_r"] = np.where(
        ~mapped,
        df["no_call"],
        np.where(df["mu"].isna(), "NO_CALL_NO_SERVED_MEAN", np.where(~ok, "NO_CALL_NO_LINE", None)),
    )
    for col in ("mu_r", "mu_r_point", "sd_r", "p_r", "p_r_unshrunk"):
        df[col] = np.nan
    if ok.any():
        pr = model.predict_frame(df[ok].reset_index(drop=True))
        for col in pr.columns:
            df.loc[ok, col] = pr[col].to_numpy()
    df = frame.add_shadow_candidates(df.assign(p_served=df["p_served"]))
    df = extra_sources(df)
    px = proxy_prices(df[df["no_call"].isna()].drop_duplicates("pick_id").reset_index(drop=True))
    df = df.merge(px, on="pick_id", how="left")
    df = proxy_probs(df)
    return df, stats


def extra_sources(df: pd.DataFrame) -> pd.DataFrame:
    """Every earlier pinned probability source that is computable from the frame: C4 shrink, bc at the served
    scale, S0 shift-only (spread), price-only 50%, and the 29 phase-1 (a)-cell feature ridges (frozen train fits)."""
    cal = json.loads(model.CAL_ARTS.read_text(encoding="utf-8"))
    df["p_c4"], df["p_bc_served_scale"], df["p_s0"], df["p_price_only"] = np.nan, np.nan, np.nan, 0.5
    for m in ("spread", "total"):
        mm = (df["market_type"] == m) & df["p_served"].notna()
        lam = cal["markets"][m]["fits"]["C4_shrink"]["fit_all_le_2025_26"]["lam"]
        df.loc[mm, "p_c4"] = 0.5 + lam * (df.loc[mm, "p_served"] - 0.5)
        rated = mm & df["rated"].astype("boolean").fillna(False).astype(bool) & df["line_home"].notna()
        if rated.any():
            sub = df[rated].reset_index(drop=True)
            corr = model.bc_correction(m, model.phase1_layout(sub, m))
            df.loc[rated, "p_bc_served_scale"] = fp.p_home_at(sub, corr)
        k0 = json.loads(model.BC_ART[m].read_text(encoding="utf-8"))["k0_shift_points"]
        ok = mm & df["line_home"].notna()
        if ok.any():
            df.loc[ok, "p_s0"] = fp.p_home_at(
                df[ok].reset_index(drop=True), np.full(int(ok.sum()), float(k0))
            )
    mm = df["market_type"] == "moneyline"
    df.loc[mm, "p_m6"] = df.loc[mm, "p_r"]
    df.loc[mm, "p_c4"] = np.nan
    # phase-1 feature ridges (K_feat 29): ARM A train fits, exactly as daily.build_inputs did
    rule, joined = fw.phase1_joined()
    st = df[df["market_type"].isin(["spread", "total"]) & df["rated"].astype("boolean").fillna(False).astype(bool)
            & df["line_home"].notna()].drop_duplicates("pick_id").copy()  # fmt: skip
    lay = pd.concat(
        [model.phase1_layout(st[st["market_type"] == m], m) for m in ("spread", "total")],
        ignore_index=True,
    )
    res = fp.arm_a_sides(lay.assign(p_home_or_over_served=lay["p_served"]), joined, rule)
    for spec in c.daily.feature_candidates():
        r = res.get(spec["id"])
        if r is None:
            continue
        adj = r["fits"]["A"].predict(r["x"])
        mp = dict(
            zip(
                r["sub"]["pick_id"],
                np.where(r["complete"], fp.p_home_at(r["sub"], adj), np.nan),
                strict=True,
            )
        )
        df["p_f_" + spec["id"].replace(":", "_")] = df["pick_id"].map(mp)
    return df


def proxy_probs(df: pd.DataFrame) -> pd.DataFrame:
    """Served and research P(home / over) at the proxy line (moneyline: unchanged)."""
    df["p_served_proxy"], df["p_r_proxy"] = df["p_served"], df["p_r"]
    m = df["market_type"].isin(["spread", "total"]) & df["proxy_line_home"].notna() & df["mu"].notna()
    if m.any():
        sub = df[m].copy()
        df.loc[m, "p_served_proxy"] = model.p_at(
            sub["mu"], sub["scale"], sub["proxy_line_home"], sub["dist"].to_numpy()
        )
        ok = m & df["p_r"].notna()
        if ok.any():
            s2 = df[ok].copy()
            s2["line_home"] = s2["proxy_line_home"]
            df.loc[ok, "p_r_proxy"] = model.predict_frame(s2.reset_index(drop=True))["p_r"].to_numpy()
    return df


def last_complete_day() -> str:
    return frame.last_complete_day()


def coverage(df: pd.DataFrame, stats: dict, games: dict[str, dict], last_day: str) -> dict[str, Any]:
    d1 = {e for e, g in games.items() if g["d1"]}
    out: dict[str, Any] = {"outcome_free": True, "last_complete_day": last_day,
                           "settled_games_all": len(games), "settled_games_d1_vs_d1": len(d1),
                           "settled_d1_by_day": dict(sorted(Counter(games[e]["game_day"] for e in d1).items())),
                           "row_stats": stats, "cohorts": {},
                           "feature_ridges_error": df.attrs.get("feature_ridges_error")}  # fmt: skip
    for co in COHORTS:
        x = df[df["cohort"] == co]
        inset = x["espn_event_id"].isin(d1)
        y = x[inset]
        out["cohorts"][co] = {
            "served_earliest_rows": len(x),
            "unmatched_espn": int(x["no_call"].notna().sum()),
            "matched_not_settled_d1": int((x["no_call"].isna() & ~inset).sum()),
            "settled_d1_games_with_served_row": int(y["espn_event_id"].nunique()),
            "served_mean_available": int(y["mu"].notna().sum()),
            "research_called": int(y["p_r"].notna().sum()),
            "research_no_call": {
                str(k): int(v)
                for k, v in y.loc[y["p_r"].isna(), "no_call_r"].fillna("NO_CALL_OTHER").value_counts().items()
            },
            "real_two_sided_ask": int((y["ask_home_over"].notna() & y["ask_away_under"].notna()).sum()),
            "real_ask_age_gt_30min": int((pd.to_numeric(y["quote_age_min"], errors="coerce") > 30).sum()),
            "proxy_basis": {
                str(k): int(v) for k, v in y["proxy_basis"].fillna("none").value_counts().items()
            },
            "provenance": {
                str(k): int(v) for k, v in y["market_quote_provenance"].fillna("").value_counts().items()
            },
            "days": sorted(set(y["game_day"])),
        }
    return out


def cmd_build(_a: argparse.Namespace) -> int:
    last = last_complete_day()
    df, stats = build(last)
    games = settled_d1_games(last)
    cov = coverage(df, stats, games, last)
    DATA.mkdir(parents=True, exist_ok=True)
    keep = [x for x in df.columns if not x.startswith(("n1_", "n2_", "n3_", "n4_", "n5_", "n6_", "n7_", "n8_", "n9_", "n10_", "n11_",
                                                     "v1_", "v2_", "v3_", "v4_", "v5_", "v6_", "v7r", "v8_", "miss_"))]  # fmt: skip
    df[keep].to_parquet(FRAME, index=False)
    cov["frame_content_sha256"] = daily.frame_sha(pd.read_parquet(FRAME))
    c.write_json(COVERAGE, cov)
    print(
        json.dumps({k: v for k, v in cov.items() if k != "settled_d1_by_day"}, indent=1, default=str)[:6000]
    )
    return 0


# ============================================================================================ addendum
def rules_inventory() -> list[dict[str, Any]]:
    """EVERY pinned probability rule of the earlier stages that is computable on the full cohort (all reported)."""
    R: list[dict[str, Any]] = []

    def add(stage: str, name: str, markets: tuple, src: str, t: float = 0.0, cap: int | None = None,
            band: tuple | None = None, max_ask: float | None = None) -> None:  # fmt: skip
        for m in markets:
            R.append({"id": f"{stage}|{name}|{m}", "stage": stage, "market": m, "source": src, "t": t, "cap": cap,
                      "edge_band": band, "max_ask": max_ask})  # fmt: skip

    ST, TOT, ALL = ("spread", "total"), ("total",), ("spread", "total", "moneyline")
    add("focus_261127", "research_every_game", ALL, "p_r", t=-1.0)
    add("focus_261127", "served_every_game", ALL, "p_served", t=-1.0)
    add("focus_261127", "research_fixed_t0", ALL, "p_r")
    add("focus_261127", "research_pinned_spread_t0", ("spread",), "p_r")
    add("focus_261127", "research_pinned_total_t0", TOT, "p_r")
    add("focus_261127", "research_pinned_moneyline_t0_cap10", ("moneyline",), "p_r", cap=10)
    add("focus_261127", "research_unshrunk_t0_SENSITIVITY", ST, "p_r_unshrunk")
    add("all_stages", "CONTROL_served_p_t0", ALL, "p_served")
    add("all_stages", "served_band_5_12", ("spread", "total"), "p_served", band=(0.05, 0.12))
    add("all_stages", "served_band_5_8", TOT, "p_served", band=(0.05, 0.08))
    add("all_stages", "served_band_ge_12", ("moneyline",), "p_served", band=(0.12, 9.9))
    add("inv_calibration", "PRICE_ONLY_50pct_t0", ST, "p_price_only")
    add("inv_calibration", "C4_shrink_t0", ST, "p_c4")
    add("inv_calibration", "M6_t0_favourite_cap_75c", ("moneyline",), "p_m6", max_ask=0.75)
    add("daily_261127", "dev_pick_total_A1_t0", TOT, "p_a1")
    add("daily_261127", "prior_pick_total_V10_t0", TOT, "p_v10")
    add("daily_261127", "prior_pick_moneyline_M6_t0", ("moneyline",), "p_m6")
    add("forward_261127", "V10_t0", ("spread",), "p_v10")
    add("challenger_261127", "S0_shift_only_t0", ("spread",), "p_s0")
    add("challenger_261127", "bc_candidate_t0", ST, "p_bc_served_scale")
    add("challenger_261127", "bc_candidate_band_5_12", ST, "p_bc_served_scale", band=(0.05, 0.12))
    add("inv_ensemble_261127", "ANCHOR_pm_centre_k_t0", ST, "p_centre_k")
    for spec in c.daily.feature_candidates():
        m = spec["id"].split(":")[1]
        add("daily_261127_features", spec["id"], (m,), "p_f_" + spec["id"].replace(":", "_"))
    return R


NOT_RECOMPUTED = {
    "players addendum-2 (N8, N7, V9, SC, moneyline N7@spread-fit)": "needs the players pipeline (players.py build) for "
    "every served row incl. indicative / model-opinion rows; not rebuilt here. Their earlier (BBO-only) results stand "
    "in ncaab_daily_profit_261127.md section 5A",
    "forward_261127 J1 joint / N3": "J1 is a phase-1 DATA-GAP (CBBD); N3 is in the 29 feature ridges above",
    "inv_ensemble RS_a1 candidate": "needs the ensemble fit objects at the decision-time centre; the ANCHOR is included",
}


def build_addendum() -> dict[str, Any]:
    inv = rules_inventory()
    return {
        "id": "ncaab-focus-fullcohort-261128",
        "operator_instruction": "you're cherry picking, run on all settled games",
        "model_spec_sha256": model.spec_sha(),
        "frozen": "no refit, no retune, no rule added or dropped on these results",
        "cohort": {
            k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()}
            for k, v in COHORTS.items()
        },
        "cohort_rule": "earliest pre-tip flat-tier served row per game and market, any quote provenance; game = completed "
        "local box, both teams in the 2025-26 D1 set; no first-sighting, quote-age, overround or edge-band filter",
        "coverage_sha256": c.json_sha(COVERAGE),
        "frame_content_sha256": c.read_json(COVERAGE)["frame_content_sha256"],
        "windows": {
            "all": "every day (reported first)",
            "provisional": "<= 2026-11-26",
            "clean": ">= 2026-11-27",
        },
        "accuracy": "served on all its games; served vs research on the games the research model scores (paired, CIs "
        "by game day); MAE / RMSE / bias of the mean, Brier / log-loss / hit at the served row's own line",
        "views": {
            "A": "every settled NCAAB SQLite ledger row as stored, by tier / model / market / price basis "
            "(sportsbook field), flat 1U at the stored decimal price and stored ledger units",
            "B": "real two-sided Polymarket ask at the served row's created_at (latest snapshot <= it, any age, "
            "age reported); bet-every-game and every rule in rules_inventory; flat + edge-scaled; fee 0.07 p (1 - p)",
            "C": "B's ask where it exists, else the pinned proxy (ESPN close fair + 1c each side at the ESPN close "
            "line; fallbacks row-line 51c / spread-implied moneyline fair + 1c); real-ask subset shown inside",
        },
        "rules_inventory": inv,
        "K_rules": len(inv),
        "family": {
            "K": FAMILY_K,
            "members": "per cohort: MAE, Brier, every-game daily PnL research - served",
            "correction": "Holm, two-sided day-clustered bootstrap",
            "N_min_dates": 10,
        },
        "not_recomputed": NOT_RECOMPUTED,
        "w3_note": "the operator asked for clean days in every market: reading 2026-11-27 totals spends that day of the "
        "addendum-4 W3 window (its research-total vs served MAE); W3 is NOT read here and its gate is unchanged",
    }


def add_sha() -> str:
    return c.json_sha(ADD)


def cmd_pin(_a: argparse.Namespace) -> int:
    c.write_json(ADD, build_addendum())
    ADD_STAMP.write_text(f"{add_sha()}  addendum_fullcohort_261128.json\n", encoding="utf-8", newline="\n")
    print(add_sha(), "K_rules", c.read_json(ADD)["K_rules"])
    return 0


def _git(args: list[str]) -> bool:
    return subprocess.run(["git", *args], cwd=c.REPO, capture_output=True, check=False).returncode == 0


def guard(git: Any = _git) -> str:
    sha = add_sha()
    if sha != ADD_STAMP.read_text(encoding="utf-8").split()[0]:
        c.refuse("full-cohort addendum differs from its stamp")
    a = c.read_json(ADD)
    if a["model_spec_sha256"] != model.spec_sha():
        c.refuse("model spec changed")
    if (
        a["coverage_sha256"] != c.json_sha(COVERAGE)
        or daily.frame_sha(pd.read_parquet(FRAME)) != a["frame_content_sha256"]
    ):
        c.refuse("frame or coverage changed after the pin")
    if git is not None:
        for rel in (ADD_REL, ADD_STAMP_REL, "outputs/ncaab/focus_261127/full/coverage.json"):
            if not git(["ls-files", "--error-unmatch", rel]) or not git(
                ["diff", "--quiet", "HEAD", "--", rel]
            ):
                c.refuse(f"{rel} is not committed clean")
    return sha


def read_logged(sha: str, path: Path | None = None) -> bool:
    return any(r.get("addendum_sha256") == sha for r in c.read_jsonl(path or READ_LOG))


def append_read_line(sha: str, path: Path | None = None) -> None:
    p = path or READ_LOG
    if read_logged(sha, p):
        c.refuse("the one full-cohort read for this addendum is already logged")
    c.append_jsonl(p, [{"addendum_sha256": sha, "read_at_utc": c.utc_now().isoformat(timespec="seconds"),
                        "fullcohort_py_sha256": fw.sha_file(Path(__file__))}])  # fmt: skip


# ============================================================================================ scoring
def outcome_of(d: pd.DataFrame, line_col: str = "line_home") -> tuple[np.ndarray, np.ndarray]:
    m = d["market_type"].iloc[0] if len(d) else "spread"
    if m == "total":
        return d["actual_total"].to_numpy(float), d[line_col].to_numpy(float)
    act = d["actual_margin"].to_numpy(float)
    return act, (np.zeros(len(d)) if m == "moneyline" else d[line_col].to_numpy(float))


def binary(act: np.ndarray, line: np.ndarray) -> np.ndarray:
    return np.where(
        np.isnan(act) | np.isnan(line), np.nan, np.where(act > line, 1.0, np.where(act < line, 0.0, np.nan))
    )


def acc_block(d: pd.DataFrame) -> dict[str, Any]:
    act, line = outcome_of(d)
    d = d[~np.isnan(act)].reset_index(drop=True)
    act, line = outcome_of(d)
    out: dict[str, Any] = {"games_with_final": len(d), "dates": int(d["game_day"].nunique())}
    if not len(d):
        return out
    o = binary(act, line)
    mu = d["mu"].to_numpy(float)
    ps = d["p_served"].to_numpy(float)
    okm, okp = np.isfinite(mu), np.isfinite(ps) & ~np.isnan(o)
    out["served_all"] = {"n_mean": int(okm.sum()), "mae": float(np.abs(act - mu)[okm].mean()) if okm.any() else None,
                         "rmse": float(np.sqrt(((act - mu)[okm] ** 2).mean())) if okm.any() else None,
                         "bias": float((act - mu)[okm].mean()) if okm.any() else None, "n_prob": int(okp.sum()),
                         "brier": float(((ps - o)[okp] ** 2).mean()) if okp.any() else None,
                         "logloss": float(model.logloss(ps[okp], o[okp]).mean()) if okp.any() else None,
                         "hit_pct": float(100 * ((ps[okp] > 0.5) == (o[okp] == 1)).mean()) if okp.any() else None}  # fmt: skip
    r = d["p_r"].notna().to_numpy() & okm
    dr_, a, sm = d[r], act[r], mu[r]
    rm = dr_["mu_r"].to_numpy(float)
    pr, pss, orr = dr_["p_r"].to_numpy(float), ps[r], o[r]
    ob = ~np.isnan(orr) & np.isfinite(pss)
    days = dr_["game_day"].to_numpy()
    out["same_games"] = {
        "n": int(r.sum()), "n_prob": int(ob.sum()),
        "served_mae": float(np.abs(a - sm).mean()) if r.any() else None,
        "research_mae": float(np.abs(a - rm).mean()) if r.any() else None,
        "served_bias": float((a - sm).mean()) if r.any() else None,
        "research_bias": float((a - rm).mean()) if r.any() else None,
        "served_rmse": float(np.sqrt(((a - sm) ** 2).mean())) if r.any() else None,
        "research_rmse": float(np.sqrt(((a - rm) ** 2).mean())) if r.any() else None,
        "served_brier": float(((pss - orr)[ob] ** 2).mean()) if ob.any() else None,
        "research_brier": float(((pr - orr)[ob] ** 2).mean()) if ob.any() else None,
        "served_logloss": float(model.logloss(pss[ob], orr[ob]).mean()) if ob.any() else None,
        "research_logloss": float(model.logloss(pr[ob], orr[ob]).mean()) if ob.any() else None,
        "served_hit_pct": float(100 * ((pss[ob] > 0.5) == (orr[ob] == 1)).mean()) if ob.any() else None,
        "research_hit_pct": float(100 * ((pr[ob] > 0.5) == (orr[ob] == 1)).mean()) if ob.any() else None,
        "d_mae": daily._boot_day(days, np.abs(a - sm) - np.abs(a - rm)) if r.any() else {"n": 0},
        "d_brier": daily._boot_day(days[ob], (pss[ob] - orr[ob]) ** 2 - (pr[ob] - orr[ob]) ** 2) if ob.any() else {"n": 0},
    }  # fmt: skip
    for k in ("d_mae", "d_brier"):
        b = out["same_games"][k]
        if b.get("n"):
            x = (
                (np.abs(a - sm) - np.abs(a - rm))
                if k == "d_mae"
                else ((pss[ob] - orr[ob]) ** 2 - (pr[ob] - orr[ob]) ** 2)
            )
            dd = days if k == "d_mae" else days[ob]
            per = pd.Series(x).groupby(dd).mean().to_numpy()
            b["mde_80pct"] = 2.8 * float(per.std(ddof=1)) / math.sqrt(len(per)) if len(per) > 1 else None
    return out


def bets(
    d: pd.DataFrame, rule: dict[str, Any], pcol: str, ah: str, aa: str, line_col: str, coef: float = c.FEE
) -> pd.DataFrame:
    """Apply one rule (no quote filter); a bet needs a finite ask on its side. Graded at ``line_col``."""
    if not len(d) or pcol not in d:
        return pd.DataFrame()
    x = d[d[pcol].notna()].reset_index(drop=True)
    if not len(x):
        return pd.DataFrame()
    s = model.apply_rule({"t": rule["t"], "band": "all", "cap": rule.get("cap")}, x[pcol].to_numpy(float),
                         x[ah].to_numpy(float), x[aa].to_numpy(float), x["game_day"].to_numpy(), coef)  # fmt: skip
    side = s["side"].copy()
    if rule.get("edge_band"):
        lo, hi = rule["edge_band"]
        side = np.where((s["edge"] >= lo) & (s["edge"] < hi), side, 0.0)
    if rule.get("max_ask"):
        side = np.where(s["ask"] <= rule["max_ask"], side, 0.0)
    y = x.copy()
    y["line_home"] = x[line_col]
    y["ask_home_over"], y["ask_away_under"] = x[ah], x[aa]
    return daily.bet_table(y, {"side": side, "ask": s["ask"], "p_side": s["p_side"], "edge": s["edge"]}, coef)


def pnl_stats(t: pd.DataFrame, days: list[str]) -> dict[str, Any]:
    out = {}
    for sz in ("flat", "edge"):
        s = daily.summarise(t, daily.size(t, sz), days)
        s.pop("series", None)
        out[sz] = s
    f = out["flat"]
    f["bets_per_day"] = f["bets"] / max(1, len(days))
    f["pnl_per_bet"] = f["units_net"] / f["bets"] if f["bets"] else None
    return out


def view_b(j: pd.DataFrame, days: list[str], coef: float = c.FEE) -> dict[str, Any]:
    out: dict[str, Any] = {}
    real = j["ask_home_over"].notna() & j["ask_away_under"].notna()
    for r in rules_inventory():
        for co in COHORTS:
            if COHORTS[co]["market"] != r["market"]:
                continue
            d = j[(j["cohort"] == co) & real]
            t = bets(d, r, r["source"], "ask_home_over", "ask_away_under", "line_home", coef)
            out[f"{r['id']}|{co}"] = {"rule": r, "cohort": co, "eligible_games": len(d), **pnl_stats(t, days)}
    return out


def view_c(j: pd.DataFrame, days: list[str]) -> dict[str, Any]:
    """Real ask where it exists, else proxy (line, asks and both models' p at the proxy line)."""
    real = j["ask_home_over"].notna() & j["ask_away_under"].notna()
    x = j.copy()
    x["c_line"] = np.where(real, x["line_home"], x["proxy_line_home"])
    x["c_ah"] = np.where(real, x["ask_home_over"], x["proxy_ask_home_over"])
    x["c_aa"] = np.where(real, x["ask_away_under"], x["proxy_ask_away_under"])
    x["c_p_served"] = np.where(real, x["p_served"], x["p_served_proxy"])
    x["c_p_r"] = np.where(real, x["p_r"], x["p_r_proxy"])
    x["c_basis"] = np.where(real, "real_ask", x["proxy_basis"].fillna("none"))
    out: dict[str, Any] = {}
    for co in COHORTS:
        d = x[x["cohort"] == co]
        if d["market_type"].iloc[0] == "moneyline" if len(d) else False:
            d = d.assign(c_line=0.0)
        for name, pcol in (("served_every_game", "c_p_served"), ("research_every_game", "c_p_r"),
                           ("control_served_t0", "c_p_served"), ("research_t0", "c_p_r")):  # fmt: skip
            rule = EVERY if "every" in name else {"t": 0.0}
            t = bets(d, rule, pcol, "c_ah", "c_aa", "c_line")
            rec = {"games": len(d), "priced": int(np.isfinite(d["c_ah"].astype(float)).sum()),
                   "basis": {str(k): int(v) for k, v in d["c_basis"].value_counts().items()}, **pnl_stats(t, days)}  # fmt: skip
            rr = d["c_basis"] == "real_ask"
            tr = bets(d[rr], rule, pcol, "c_ah", "c_aa", "c_line")
            rec["real_ask_subset"] = pnl_stats(tr, days)["flat"]
            out[f"{co}|{name}"] = rec
    return out


def view_a(db: Path = fw.DEFAULT_LEDGER) -> dict[str, Any]:
    """Every settled NCAAB ledger row as stored (all tiers / models / markets), by price basis."""
    conn = fw._connect_ro(db)
    try:
        q = ("SELECT ledger_tier, model_id, market_type, status, result, units, pnl_units, event_start_utc, "
             "json_extract(decision_payload_json, '$.sportsbook'), json_extract(decision_payload_json, '$.decimal_odds') "
             "FROM ledger_records WHERE sport = 'ncaab' AND status IN ('settled', 'archived')")  # fmt: skip
        rows = conn.execute(q).fetchall()
    finally:
        conn.close()
    basis_of = {"polymarket_us_executable_ask": "REAL executable ask", "polymarket_us_indicative": "indicative Polymarket price (not executable)",
                "model_opinion_indicative_market": "MODEL OPINION, no market price (not a real price)"}  # fmt: skip
    recs = []
    for tier, mid, mk, st, res, u, pu, start, book, dec in rows:
        decf = fw._float(dec)
        flat = (decf - 1.0 if decf else np.nan) if res == "win" else (-1.0 if res == "loss" else 0.0)
        recs.append({"tier": tier, "model": mid, "market": mk, "status": st, "result": res, "units": fw._float(u) or 0.0,
                     "pnl_units": fw._float(pu) or 0.0, "flat": flat, "day": fw.et_day(start) if start else None,
                     "basis": basis_of.get(str(book), f"other:{book}")})  # fmt: skip
    df = pd.DataFrame(recs)
    out: dict[str, Any] = {"rows": len(df), "by_status": df["status"].value_counts().to_dict()}
    s = df[df["status"] == "settled"]

    def agg(g: pd.DataFrame) -> dict[str, Any]:
        days = sorted(set(g["day"].dropna()))
        per = g.groupby("day").agg(flat=("flat", "sum"), units=("pnl_units", "sum"))
        x = per["flat"].to_numpy(float)
        return {"rows": len(g), "W-L-P": [int((g["result"] == "win").sum()), int((g["result"] == "loss").sum()),
                                          int((g["result"] == "push").sum())],
                "flat_net_u": float(np.nansum(g["flat"])), "flat_roi_pct": 100 * float(np.nansum(g["flat"])) / max(1, len(g)),
                "ledger_units_staked": float(g["units"].sum()), "ledger_units_net": float(g["pnl_units"].sum()),
                "days": len(days), "flat_pos_days_pct": 100 * float((x > 0).mean()) if len(x) else None,
                "flat_worst_day": float(x.min()) if len(x) else None,
                "flat_mean_day_ci95": daily._boot_day(per.index.to_numpy(), x).get("ci95") if len(x) > 1 else None}  # fmt: skip

    out["by_tier_basis"] = {f"{t}|{b}": agg(g) for (t, b), g in s.groupby(["tier", "basis"])}
    out["by_tier_model_market"] = {
        f"{t}|{m}|{k}": agg(g) for (t, m, k), g in s.groupby(["tier", "model", "market"])
    }
    out["by_tier"] = {t: agg(g) for t, g in s.groupby("tier")}
    out["archived_rows_not_counted"] = int((df["status"] == "archived").sum())
    return out


def family(acc: dict[str, Any], pnl_pairs: dict[str, Any]) -> dict[str, Any]:
    rows, ps = [], []
    for co in COHORTS:
        a = acc[co]["all"].get("same_games", {})
        for k in ("d_mae", "d_brier"):
            b = a.get(k) or {}
            rows.append({"member": f"{co}:{k}", "point": b.get("point"), "ci95": b.get("ci95"), "p": b.get("p_two_sided"),
                         "n": b.get("n"), "n_days": b.get("n_days"), "mde": b.get("mde_80pct")})  # fmt: skip
            ps.append(b.get("p_two_sided"))
        b = pnl_pairs.get(co, {})
        rows.append({"member": f"{co}:every_game_pnl_research_minus_served", "point": b.get("mean"), "ci95": b.get("ci95"),
                     "p": b.get("p_two_sided"), "n": None, "n_days": b.get("n_days"), "mde": b.get("mde_mean_daily_80pct")})  # fmt: skip
        ps.append(b.get("p_two_sided"))
    for r, h in zip(rows, core.holm(ps), strict=True):
        r["holm_p"] = h
        r["verdict"] = ("INSUFFICIENT-N" if (r["n_days"] or 0) < 10 else
                        ("DISTINGUISHABLE" if h is not None and h < 0.05 else "NOT-DISTINGUISHABLE"))  # fmt: skip
    return {"K": len(rows), "members": rows}


def daily_series(t: pd.DataFrame, days: list[str]) -> list[dict]:
    return (
        daily.summarise(t, daily.size(t, "flat"), days)["series"]
        if len(t)
        else [{"date": d, "bets": 0, "staked": 0.0, "pnl": 0.0} for d in days]
    )


# every column that carries the research total: its mean, SD and probabilities, and the bc candidate itself
W3_RESEARCH_COLUMNS = ("mu_r", "mu_r_point", "sd_r", "p_r", "p_r_unshrunk", "p_r_proxy", "p_bc_served_scale")


def withhold_w3(j: pd.DataFrame, w3_open: bool) -> pd.DataFrame:
    """Until the single addendum-4 W3 read is logged, no research-total number exists for game days from 11-27:
    blanked in the joined rows, so no window, view, paired series or CSV can show one."""
    if w3_open:
        return j
    out = j.copy()
    sealed = (out["market_type"] == "total") & (out["game_day"] >= c.FIRST_CLEAN_DAY)
    for col in W3_RESEARCH_COLUMNS:
        if col in out:
            out.loc[sealed, col] = np.nan
    return out


def cmd_read(_a: argparse.Namespace) -> int:
    import challenger as ch
    import compare

    sha = guard()
    append_read_line(sha)
    cov = c.read_json(COVERAGE)
    last = cov["last_complete_day"]
    df = pd.read_parquet(FRAME)
    games = settled_d1_games(last)
    d1 = {e for e, g in games.items() if g["d1"]}
    finals = fw.index_final_scores(last)
    j, jst = fw.join_outcomes(
        df.assign(espn_event_id=df["espn_event_id"].where(df["no_call"].isna(), "")), finals, True
    )
    j["in_cohort"] = j["espn_event_id"].isin(d1) & j["no_call"].isna()
    w3_open = ch.read_logged(ch.add4_sha(), "W3")
    j = withhold_w3(j, w3_open)
    jc = j[j["in_cohort"]].reset_index(drop=True)
    windows = {
        "all": lambda s: s.notna(),
        "provisional": lambda s: s <= c.PROVISIONAL_LAST,
        "clean": lambda s: s >= c.FIRST_CLEAN_DAY,
    }
    acc: dict[str, Any] = {}
    for co in COHORTS:
        x = jc[jc["cohort"] == co]
        acc[co] = {w: acc_block(x[f(x["game_day"])].reset_index(drop=True)) for w, f in windows.items()}
    all_days = sorted(set(jc["game_day"]))
    res: dict[str, Any] = {"addendum_sha256": sha, "last_complete_day": last, "join_stats": dict(jst),
                           "research_total_withheld_until_w3": not w3_open,
                           "settled_d1_games": len(d1), "accuracy": acc}  # fmt: skip
    res["view_b"] = {
        w: view_b(jc[f(jc["game_day"])], [d for d in all_days if f(pd.Series([d])).iloc[0]])
        for w, f in windows.items()
    }
    res["view_b_rebated_fee"] = {k: {"flat": {x: v["flat"].get(x) for x in ("bets", "units_net", "roi_pct")}}
                                 for k, v in view_b(jc, all_days, c.FEE_REBATED).items() if "every_game" in k or "fixed_t0" in k}  # fmt: skip
    res["view_c"] = {
        w: view_c(jc[f(jc["game_day"])], [d for d in all_days if f(pd.Series([d])).iloc[0]])
        for w, f in windows.items()
    }
    res["view_a"] = view_a()
    # paired daily every-game PnL, research - served (real-ask view B, all days)
    pairs, series = {}, {}
    real = jc["ask_home_over"].notna() & jc["ask_away_under"].notna()
    for co in COHORTS:
        d = jc[(jc["cohort"] == co) & real]
        dd = sorted(set(jc.loc[jc["cohort"] == co, "game_day"]))
        tr = bets(d, EVERY, "p_r", "ask_home_over", "ask_away_under", "line_home")
        ts = bets(d[d["p_r"].notna()], EVERY, "p_served", "ask_home_over", "ask_away_under", "line_home")
        ts_all = bets(d, EVERY, "p_served", "ask_home_over", "ask_away_under", "line_home")
        sr, ss = daily_series(tr, dd), daily_series(ts, dd)
        pairs[co] = compare.paired_daily(np.array([r["pnl"] for r in sr]), np.array([r["pnl"] for r in ss]))
        series[co] = {
            "research_every_game": sr,
            "served_every_game_same_games": ss,
            "served_every_game_all": daily_series(ts_all, dd),
        }
    res["paired_every_game"] = pairs
    res["series_every_game"] = series
    res["family"] = family(acc, pairs)
    res["not_recomputed"] = NOT_RECOMPUTED
    c.write_json(RESULT, res)
    write_csv(j, games, d1)
    print("read logged", sha[:12])
    for r in res["family"]["members"]:
        print(r)
    return 0


def write_csv(j: pd.DataFrame, games: dict[str, dict], d1: set[str]) -> None:
    """One row per (settled D1 game x market cohort) plus every served row NOT in a settled D1 game: nothing silent."""
    recs = []
    for co in COHORTS:
        x = j[j["cohort"] == co]
        by_e = {str(r["espn_event_id"]): r for r in x[x["in_cohort"]].to_dict("records")}
        for e in sorted(d1):
            g = games[e]
            r = by_e.get(e)
            recs.append(row_of(co, g, r, "settled_d1_game"))
        for r in x[~x["in_cohort"]].to_dict("records"):
            recs.append(
                row_of(
                    co, None, r, "served_row_unmatched" if r.get("no_call") else "served_row_not_settled_d1"
                )
            )
    pd.DataFrame(recs).to_csv(CSV, index=False, lineterminator="\n")


def row_of(co: str, g: dict | None, r: dict | None, status: str) -> dict[str, Any]:
    def v(k: str) -> Any:
        if r is None:
            return None
        x = r.get(k)
        return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else x

    act = None
    if r is not None:
        act = v("actual_total") if r["market_type"] == "total" else v("actual_margin")
    return {"cohort": co, "row_status": status, "game_day": (g or {}).get("game_day") or v("game_day"),
            "espn_event_id": (g or {}).get("espn_event_id") or v("espn_event_id"),
            "home_team": (g or {}).get("home_team") or v("home_team"), "away_team": (g or {}).get("away_team") or v("away_team"),
            "has_served_row": r is not None, "served_model": v("model_id"), "pick_id": v("pick_id"),
            "served_provenance": v("market_quote_provenance"), "decision_utc": v("created_at_utc"),
            "line_home_or_total": v("line_home"), "pit_spread_line_home": v("L"),
            "served_mean": v("mu"), "served_p_home_or_over_or_win": v("p_served"),
            "research_mean": v("mu_r"), "research_line_anchored_point": v("mu_r_point"),
            "research_p_home_or_over_or_win": v("p_r"), "research_no_call": v("no_call_r"),
            "real_ask_home_over": v("ask_home_over"), "real_ask_away_under": v("ask_away_under"), "real_ask_age_min": v("quote_age_min"),
            "proxy_basis": v("proxy_basis"), "proxy_line_home": v("proxy_line_home"),
            "proxy_ask_home_over": v("proxy_ask_home_over"), "proxy_ask_away_under": v("proxy_ask_away_under"),
            "actual": act}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for n in ("build", "pin", "read"):
        sub.add_parser(n)
    a = p.parse_args(argv)
    return {"build": cmd_build, "pin": cmd_pin, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
