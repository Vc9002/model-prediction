"""Point-in-time ncaab-atlas inputs for 2026-27 decision points (outcome-free for the target game).

For each decision point (a game, its decision time and its lines) the team-rating engines named in the pinned spec
are run over the season chain 2017-18 .. 2026-27 with 2026-27 history = local D1-vs-D1 box results on Eastern days
strictly before the history cut. The cut is ``forward.pit_cut``: the decision's Eastern day, stepped back until
every visible history game had ended (tip + 3 h) by the decision time. The target game's own result is never an
input (it is on or after the cut). Rest days use completed games before the cut only.

Parity gate: the same run also queries a fixed set of prior (2025-26) library games and must reproduce the cached
engine values the model was fitted on (``engines_prior.parquet``) to 1e-6.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any

import fm_common as c
import fm_prior as fpr
import numpy as np
import pandas as pd

en, fw = c.en, c.fw
SEASONS_PRIOR = tuple(range(2017, 2027))
PARITY_N = 200


class _Cut:
    """Stand-in for ``build_library.Season`` in ``forward.pit_cut`` (it reads only ``games``)."""

    def __init__(self, games: list[dict]) -> None:
        self.games = games


def engine_objects(spec: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for kind in ("total", "margin"):
        e = spec["engines"][kind]
        if e["engine"] == "points_chain":
            out[kind] = en.PointsSpec(lam0=e["lam0"], rhos=(e["rho"],), half_life=e["half_life"],
                                      lam_mu=1e9 if e.get("lam_mu_frozen") else en.LAM_MU)  # fmt: skip
        elif e["engine"] == "ridge_margin_chain":
            out[kind] = en.RidgeSpec(lam0=e["lam0"], rhos=(e["rho"],), half_life=e["half_life"], cap=e["cap"])
        else:
            out[kind] = en.KalmanSpec(p0=e["p0"], q=e["q"])
    return out


def run_engine(spec: dict[str, Any], seasons: dict, queries: dict[int, list]) -> dict[str, dict[str, float]]:
    """key -> {'E_total', 'E_margin'} from the two pinned engines."""
    objs = engine_objects(spec)
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for kind, o in objs.items():
        name = spec["engines"][kind]
        if isinstance(o, en.PointsSpec):
            res = next(iter(en.points_chain(seasons, queries, o).values()))
            idx = 0 if name.get("output") == "total" else 1
            vals = {k: v[idx] for k, v in res.items()}
        elif isinstance(o, en.RidgeSpec):
            vals = next(iter(en.ridge_margin_chain(seasons, queries, o).values()))
        else:
            vals = en.kalman_margin_chain(seasons, queries, o)
        for k, v in vals.items():
            out[k]["E_total" if kind == "total" else "E_margin"] = float(v)
    return out


def load_history(last_day: str, opt_in: bool) -> tuple[dict, list[dict]]:
    """Prior seasons from the ratings cache + 2026-27 local box events through ``last_day`` (history only)."""
    events = fpr.load_events()
    seasons = {s: en.season_games(list(events.values()), s) for s in SEASONS_PRIOR}
    evs, _b, _p, _dig = fw.load_2027_history(opt_in, last_day)
    games, conf = en.season_games(evs, 2027)
    # Last season's D1 teams join the 2026-27 team set even before their first D1 game, so a live run rates them
    # from their carried-over priors exactly as a later replay does (team membership only; no result enters).
    for team, cf in seasons[2026][1].items():
        conf.setdefault(team, cf)
    seasons[2027] = (games, conf)
    return seasons, evs


def parity_queries(prior: pd.DataFrame) -> list:
    p = prior[(prior["season"] == 2026)].sort_values("event_id").head(PARITY_N)
    return [en.Query(f"P|{r.event_id}", str(r.game_date), str(r.home_team_id), str(r.away_team_id),
                     0.0 if r.neutral else 1.0) for r in p.itertuples()]  # fmt: skip


def build_points(
    points: list[dict[str, Any]], spec: dict[str, Any], opt_in: bool, parity: bool = True
) -> pd.DataFrame:
    """``points``: dicts with key, decision_utc (ISO), game_day, home_id, away_id (ledger orientation), neutral (bool),
    start_utc. Returns key, history_cut_day, E_total, E_margin, n_min, rest_h, rest_a, dso, month, neutral,
    no_call (NO_CALL_* when an input is missing)."""
    if not points:
        return pd.DataFrame()
    last = max(p["game_day"] for p in points)
    seasons, evs = load_history((datetime.fromisoformat(last) - timedelta(days=1)).date().isoformat(), opt_in)
    d1d1 = [e for e in evs if e["home"]["conf"] and e["away"]["conf"]]
    cutter = _Cut(d1d1)
    qs = []
    cuts = {}
    for p in points:
        dec = fw.parse_utc(p["decision_utc"])
        day = min(p["game_day"], c.et_day(dec))
        cut = fw.pit_cut(day, dec, cutter)
        cuts[p["key"]] = cut
        venue = 0.0 if p["neutral"] else 1.0
        qs.append(en.Query(p["key"], cut, str(p["home_id"]), str(p["away_id"]), venue))
    queries: dict[int, list] = {2027: qs}
    prior = None
    if parity:
        prior = fpr.prior_frame()
        queries[2026] = parity_queries(prior)
    E = run_engine(spec, seasons, queries)
    played = en.games_played(seasons[2027][0])
    td = fpr.team_days([e for e in evs])
    out = []
    for p, q in zip(points, qs, strict=True):
        e = E.get(p["key"], {})
        nh, na = en.n_before(played, q.home, q.day), en.n_before(played, q.away, q.day)
        rh = _rest(td, q.home, q.day, p["game_day"])
        ra = _rest(td, q.away, q.day, p["game_day"])
        rec = {"key": p["key"], "history_cut_day": q.day, "E_total": e.get("E_total", np.nan),
               "E_margin": e.get("E_margin", np.nan), "n_min": float(min(nh, na)), "rest_h": rh, "rest_a": ra,
               "dso": float(c.days_between(c.OPENER_2027, p["game_day"])),
               "month": int(p["game_day"][5:7]), "neutral": float(bool(p["neutral"])),
               "n_h": float(nh), "n_a": float(na)}  # fmt: skip
        rec["no_call"] = (
            None if np.isfinite(rec["E_total"]) and np.isfinite(rec["E_margin"]) else "NO_CALL_UNRATED_TEAM"
        )
        out.append(rec)
    df = pd.DataFrame(out)
    if parity and prior is not None:
        df.attrs["parity_max_abs_diff"] = parity_check(E, prior, spec)
        if not df.attrs["parity_max_abs_diff"] <= 1e-6:
            c.refuse(f"engine parity failed: max |diff| {df.attrs['parity_max_abs_diff']}")
    return df


def _rest(td: dict, team: str, cut: str, game_day: str) -> float:
    lst = [d for d in td.get((2027, str(team)), []) if d < cut]
    return c.REST_CAP if not lst else float(min(c.REST_CAP, c.days_between(lst[-1], game_day)))


def parity_check(E: dict[str, dict[str, float]], prior: pd.DataFrame, spec: dict[str, Any]) -> float:
    eng = pd.read_parquet(fpr.ENGINE_CACHE).set_index("key")
    names = spec["engines"]["cache_names"]
    diffs = []
    for k, v in E.items():
        if not k.startswith("P|"):
            continue
        eid = k[2:]
        diffs.append(abs(v["E_total"] - float(eng.loc[eid, names["total"]])))
        diffs.append(abs(v["E_margin"] - float(eng.loc[eid, names["margin"]])))
    x = np.array(diffs, float)
    x = x[np.isfinite(x)]
    return float(x.max()) if len(x) else float("nan")
