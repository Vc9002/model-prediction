"""Candidates 17 and 18 (quick 261208-n10): last season's final Torvik efficiencies as a preseason prior.

Rules are in the n10 PLAN. Development evidence on seasons through 2025-26; no 2026-27 outcome is read.
Season-S games see only the season S-1 table, because each table is that season's final value.
"""

from __future__ import annotations

import io
import json

import eval_v10_round2 as r2
import numpy as np
import pandas as pd

from model_prediction.data_sources.ncaab_team_crosswalk import normalize_team_name

EXT = r2.REPO / "data" / "research" / "ncaab_external"
TORVIK = EXT / "kaggle_datasets" / "jswanson__barttorvik-t-rank-2015-2026" / "files"
CBBDATA_TEAMS = EXT / "cbbdata" / "data__teams" / "all_44136fa355b3.parquet"
PRIOR_SEASONS = range(2021, 2026)  # mens_2026.csv is a mid-season snapshot
EARLY_GAMES = 10.0
TOTAL_BAR = 0.03


def read_table(year: int) -> pd.DataFrame:
    """The 2021 and 2022 files merged two header names into one, which silently shifts every column."""
    text = (TORVIK / f"mens_{year}.csv").read_text(encoding="utf-8")
    header, body = text.split("\n", 1)
    header = header.replace('"Fun Rk, adjt"', "Fun Rk,adjt")
    table = pd.read_csv(io.StringIO(header + "\n" + body), index_col=False)
    for col in ("adjoe", "adjde", "adjt"):
        table[col] = pd.to_numeric(table[col], errors="raise")
    if not (table["adjoe"].between(60, 150).all() and table["adjt"].between(55, 85).all()):
        raise ValueError(f"mens_{year}.csv columns are out of range: header misparsed")
    return table


def torvik_ids(names: set[str]) -> dict[str, str]:
    """Torvik name -> ESPN id via cbbdata's own table, then an exact normalised ESPN name."""
    teams = pd.read_parquet(CBBDATA_TEAMS)
    direct = {str(r.torvik_team): str(r.espn_id) for r in teams.itertuples() if r.espn_id}
    espn = json.loads((EXT / "espn_teams" / "teams.json").read_text(encoding="utf-8"))
    rows = espn["teams"] if isinstance(espn, dict) else espn
    by_name: dict[str, set[str]] = {}
    for row in rows:
        for key in ("location", "shortDisplayName", "displayName"):
            if row.get(key):
                by_name.setdefault(normalize_team_name(row[key]), set()).add(str(row["id"]))
    out = {}
    for name in names:
        if name in direct:
            out[name] = direct[name]
            continue
        found = by_name.get(normalize_team_name(name), set())
        if len(found) == 1:
            out[name] = next(iter(found))
    return out


def prior_ratings() -> tuple[dict[tuple[int, str], np.ndarray], list[str]]:
    """(game season, ESPN team id) -> adjoe, adjde, adjt of the season before, centred on that table."""
    tables = {y: read_table(y) for y in PRIOR_SEASONS}
    names = {str(n) for t in tables.values() for n in t["team"]}
    ids = torvik_ids(names)
    out: dict[tuple[int, str], np.ndarray] = {}
    for year, table in tables.items():
        values = table[["adjoe", "adjde", "adjt"]].to_numpy(float)
        centred = values - values.mean(axis=0)
        for name, row in zip(table["team"], centred, strict=True):
            if str(name) in ids:
                key = (year + 1, ids[str(name)])
                if key in out:
                    raise ValueError(f"two Torvik rows for {key}")
                out[key] = row
    return out, sorted(names - set(ids))


def game_sides(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Home and away prior rows per game (zeros when unknown) and whether both were found."""
    priors, _ = prior_ratings()
    boxes, names = r2.box_index(), r2.frame_teams()
    home, away = np.zeros((len(df), 3)), np.zeros((len(df), 3))
    both = np.zeros(len(df), dtype=bool)
    for i, (eid, season) in enumerate(zip(df["event_id"], df["season"], strict=True)):
        pair = boxes["events"].get(eid)
        if pair is None:
            pair = tuple(boxes["names"].get(n) for n in names[eid])
        h, a = (priors.get((int(season), t)) for t in pair)
        home[i] = 0.0 if h is None else h
        away[i] = 0.0 if a is None else a
        both[i] = h is not None and a is not None
    return home, away, both


def early_weight(df: pd.DataFrame) -> np.ndarray:
    return np.maximum(0.0, 1.0 - df["n_min"].to_numpy(float) / EARLY_GAMES)


def coverage(df: pd.DataFrame, both: np.ndarray) -> dict[str, float]:
    season = df["season"].to_numpy()
    return {str(s): float(1.0 - both[season == s].mean()) for s in sorted(set(season))}


def spread() -> None:
    df, x = r2.spread_frame()
    home, away, both = game_sides(df)
    margin = (home[:, 0] - home[:, 1]) - (away[:, 0] - away[:, 1])
    x2 = np.column_stack([x, margin, early_weight(df) * margin])
    control_raw, control_l = r2.spread_control(df, x)
    cand_raw, cand_l = r2.spread_control(df, x2)
    free = r2.spread_judge(df, control_raw, cand_raw)
    has_line = df["line_spread_home"].notna()
    lined = r2.spread_judge(df, np.where(has_line, control_l, np.nan), np.where(has_line, cand_l, np.nan))
    y = df["y"].to_numpy(float)
    folds = np.isin(df["season"].to_numpy(), r2.FOLDS)
    r2.write_json(
        r2.SPREAD_OUT / "S4_prior_torvik.json",
        {
            "unmapped_torvik_names": prior_ratings()[1],
            "share_of_games_missing_a_prior": coverage(df, both),
            "corr_prior_margin_diff_with_result": float(np.corrcoef(margin[folds], y[folds])[0, 1]),
            "market_free": free,
            "line_aware": lined,
            "passed": free["passed"],
        },
    )


def total() -> None:
    p = r2.total_parts()
    d = p["df"]
    home, away, both = game_sides(d)
    sums = home + away
    extra = np.column_stack([sums, early_weight(d)[:, None] * sums])
    x2, alt2 = np.column_stack([p["x"], extra]), np.column_stack([p["x_alt"], extra])
    diag = json.loads(r2.tv.DIAG_PATH.read_text(encoding="utf-8"))
    k = r2.tv.tracker_k_by_season(diag["tracker"])
    raw = r2.tv.market_free(d, x2, alt2, prior_anchor=True, hgb=False, k_by_season=k)
    mu = r2.tv.walk_forward_line(d, alt2, p["anchor"], raw, "constant")[0]
    line = d["line_total"].to_numpy(float)
    free = r2.total_judge(d, p["raw"], raw, line, bar=TOTAL_BAR)
    has_line = ~np.isnan(line)
    lined = r2.total_judge(
        d, np.where(has_line, p["mu"], np.nan), np.where(has_line, mu, np.nan), line, bar=TOTAL_BAR
    )
    r2.write_json(
        r2.TOTAL_OUT / "T4_prior_torvik.json",
        {
            "share_of_games_missing_a_prior": coverage(d, both),
            "market_free": free,
            "line_aware": lined,
            "passed": free["passed"],
        },
    )


if __name__ == "__main__":
    spread()
    total()
