"""Prior-season (<= 2025-26) frames for ncaab-atlas: the phase-1 library rows joined (guarded phase-1 path)
to their outcomes, the cached team-rating engine outputs (``inv_ratings_261127/engines_prior.parquet``, computed by
the unchanged engine code, history strictly before each game day) and rest days from the event lists.

Windows are the phase-1 chronological 60/20/20 split: train < 2023-12-18, validation 2023-12-18 .. 2025-02-08,
holdout 2025-02-09 .. 2026-04-06 (the holdout was read by phase 1, so holdout numbers are PROVISIONAL diagnostics).
"""

from __future__ import annotations

import pickle
from bisect import bisect_left
from collections import defaultdict
from typing import Any

import fm_common as c
import numpy as np
import pandas as pd

ENGINE_CACHE = c.REPO / "data" / "research" / "ncaab_market" / "inv_ratings_261127" / "engines_prior.parquet"
EVENTS_CACHE = c.REPO / "data" / "research" / "ncaab_market" / "inv_ratings_261127" / "events_prior.pkl"
# Engine candidates per market (pre-declared, K_engine = 3 each; names are inv_ratings_261127 cache columns).
ENGINES = {
    "total": ("t_pt_l5_r0.8_h0", "t_pt_l5_r0.8_h30", "t_pt_l2_r0.8_h0"),
    "margin": ("m_rg_l5_r0.8_h0_c0", "m_kf_p16_q0.02", "m_pt_l5_r0.8_h0"),
}


def team_days(events: list[dict[str, Any]]) -> dict[tuple[int, str], list[str]]:
    """(season, team) -> sorted Eastern game days (every completed event, any opponent)."""
    out: dict[tuple[int, str], set[str]] = defaultdict(set)
    for e in events:
        for side in ("home", "away"):
            t = str(e[side].get("team") or "")
            if t:
                out[(int(e["season"]), t)].add(str(e["day"]))
    return {k: sorted(v) for k, v in out.items()}


def rest_days(days: dict[tuple[int, str], list[str]], season: int, team: str, day: str) -> float:
    """Days since the team's previous game strictly before ``day`` (capped); first game of the season = cap."""
    lst = days.get((season, str(team)), [])
    i = bisect_left(lst, day)
    if i == 0:
        return c.REST_CAP
    return float(min(c.REST_CAP, c.days_between(lst[i - 1], day)))


def load_events() -> dict[str, dict[str, Any]]:
    return pickle.loads(EVENTS_CACHE.read_bytes())


def prior_frame() -> pd.DataFrame:
    """One row per prior library game: lines, every candidate engine column, n_min, rest, month, dso, neutral,
    optional served means, actual margin / total (events), window."""
    _rule, j = c.fw.phase1_joined()
    j = j.loc[:, ~j.columns.duplicated()]
    eng = pd.read_parquet(ENGINE_CACHE)
    cols = ["key", "n_h", "n_a", *ENGINES["total"], *ENGINES["margin"]]
    d = j[["event_id", "season", "game_date", "window", "home_team_id", "away_team_id", "neutral",
           "line_spread_home", "line_total", "days_since_opener", "served_mu_margin", "served_mu_total"]].copy()  # fmt: skip
    d["event_id"] = d["event_id"].astype(str)
    d = d.merge(eng[cols].rename(columns={"key": "event_id"}).assign(event_id=lambda x: x["event_id"].astype(str)),
                on="event_id", how="left")  # fmt: skip
    events = load_events()
    td = team_days(list(events.values()))
    pts = {
        k: (float(e["home"]["pts"]), float(e["away"]["pts"]), str(e["home"]["team"]))
        for k, e in events.items()
    }
    hp = np.array([pts.get(e, (np.nan, np.nan, ""))[0] for e in d["event_id"]])
    ap = np.array([pts.get(e, (np.nan, np.nan, ""))[1] for e in d["event_id"]])
    same = np.array(
        [pts.get(e, (0, 0, ""))[2] == str(h) for e, h in zip(d["event_id"], d["home_team_id"], strict=True)]
    )
    if not same.all():
        raise AssertionError(f"event orientation differs from the library on {int((~same).sum())} rows")
    d["actual_margin"], d["actual_total"] = hp - ap, hp + ap
    d["n_min"] = np.minimum(d["n_h"].to_numpy(float), d["n_a"].to_numpy(float))
    d["rest_h"] = [rest_days(td, int(s), h, str(g)) for s, h, g in zip(d["season"], d["home_team_id"], d["game_date"], strict=True)]  # fmt: skip
    d["rest_a"] = [rest_days(td, int(s), a, str(g)) for s, a, g in zip(d["season"], d["away_team_id"], d["game_date"], strict=True)]  # fmt: skip
    d["month"] = pd.to_datetime(d["game_date"]).dt.month.astype(int)
    d["dso"] = d["days_since_opener"].astype(float)
    d["neutral"] = d["neutral"].astype(bool).astype(float)
    d["date"] = d["game_date"].astype(str)
    return d


def market_frame(d: pd.DataFrame, market: str, engine_col: str) -> pd.DataFrame:
    """Rows with a finite line, engine value and outcome for one market; ``E`` = the chosen engine column."""
    tot = market == "total"
    x = d.copy()
    x["L"] = x["line_total" if tot else "line_spread_home"].astype(float)
    x["E"] = x[engine_col].astype(float)
    x["actual"] = x["actual_total" if tot else "actual_margin"].astype(float)
    x["served_mu"] = x["served_mu_total" if tot else "served_mu_margin"].astype(float)
    ok = np.isfinite(x["L"]) & np.isfinite(x["E"]) & np.isfinite(x["actual"]) & np.isfinite(x["n_min"])
    x = x[ok].reset_index(drop=True)
    line0 = np.zeros(len(x)) if market == "moneyline" else x["L"].to_numpy(float)
    a = x["actual"].to_numpy(float)
    x["o"] = np.where(a > line0, 1.0, np.where(a < line0, 0.0, np.nan))
    return x
