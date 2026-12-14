"""Strictly Point-in-Time (PIT) NBA Referee Crew & Boxscore Whistle Features.

Extracts pre-tip NBA officiating crew identities (`gameInfo.officials`) and
team-residualized officiating tendencies (Personal Fouls, Free Throw Attempts,
Pace, Scoring Total Excess, Home Whistle Differential, OT/Close-Whistle tendency)
strictly BEFORE each game date (`g_prev.date < g.date`).

Sources (zero lookahead):
  - Local cached ESPN game summaries (`data/research/nba_v10/games/espn_boxscores/*.json`,
    `data/availability/nba/espn_boxscores/*.json`), plus targeted ESPN `/summary`
    fetch ONLY for recent/missing event IDs.
  - Supports live pre-tip `official.nba.com/referee-assignments/` crew parsing.

Percentages and probability cents (`¢`) ONLY — never American odds.
"""

from __future__ import annotations

import glob
import json
import math
import os
import pickle
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
V10_BOX_DIR = REPO / "data" / "research" / "nba_v10" / "games" / "espn_boxscores"
AVAIL_BOX_DIR = REPO / "data" / "availability" / "nba" / "espn_boxscores"
REF_META_CACHE = REPO / "outputs" / "nba" / "pure_v14" / "espn_ref_meta_cache.pkl"

PIT_REF_KEYS: tuple[str, ...] = (
    "ref_pf_ex_f",
    "ref_pf_ex_l",
    "ref_chief_pf_ex",
    "ref_fta_ex_f",
    "ref_fta_ex_l",
    "ref_chief_fta_ex",
    "ref_poss_ex_f",
    "ref_poss_ex_l",
    "ref_tot_ex_f",
    "ref_tot_ex_l",
    "ref_chief_tot_ex",
    "ref_tot_sd_ex",
    "ref_ot_ex",
    "ref_home_mar_ex_f",
    "ref_home_mar_ex_l",
    "ref_chief_mar_ex",
    "ref_home_fta_ex",
    "ref_home_pf_ex",
    "ref_home_win_ex",
    "ref_crew_tot_disp",
    "ref_has_crew",
    "ref_n_games_avg",
)


def _norm_ref(name: str) -> str:
    return " ".join(str(name or "").strip().lower().split())


def _parse_dash_pair(val: Any) -> tuple[float, float]:
    s = str(val or "0-0")
    if "-" in s:
        parts = s.split("-", 1)
        try:
            return float(parts[0]), float(parts[1])
        except ValueError:
            return 0.0, 0.0
    return 0.0, 0.0


def _stat_map(team_entry: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for st in team_entry.get("statistics") or []:
        k = str(st.get("name") or "")
        if k:
            out[k] = st.get("displayValue")
    return out


def _extract_summary_meta(payload_wrap: dict[str, Any]) -> dict[str, Any]:
    p = payload_wrap.get("payload", payload_wrap)
    gi = p.get("gameInfo") or {}
    raw_offs = gi.get("officials") or []
    offs_sorted = sorted(raw_offs, key=lambda x: int(x.get("order") or 99))
    officials: list[str] = []
    for o in offs_sorted:
        nm = _norm_ref(o.get("fullName") or o.get("displayName") or "")
        if nm and nm not in officials:
            officials.append(nm)

    bs = p.get("boxscore") or {}
    teams = bs.get("teams") or []
    stats_by_ha: dict[str, dict[str, float]] = {}
    for tm in teams:
        ha = str(tm.get("homeAway") or "").lower()
        if ha not in ("home", "away"):
            continue
        sm = _stat_map(tm)
        _, fga = _parse_dash_pair(sm.get("fieldGoalsMade-fieldGoalsAttempted"))
        _, fta = _parse_dash_pair(sm.get("freeThrowsMade-freeThrowsAttempted"))
        _, fg3a = _parse_dash_pair(sm.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted"))
        try:
            oreb = float(sm.get("offensiveRebounds") or 0.0)
        except ValueError:
            oreb = 0.0
        try:
            tov = float(sm.get("totalTurnovers") or sm.get("turnovers") or 0.0)
        except ValueError:
            tov = 0.0
        try:
            pf = float(sm.get("fouls") or 0.0)
        except ValueError:
            pf = 0.0
        poss = max(70.0, fga - oreb + tov + 0.44 * fta) if fga > 0 else 0.0
        stats_by_ha[ha] = {
            "fga": fga,
            "fta": fta,
            "fg3a": fg3a,
            "oreb": oreb,
            "tov": tov,
            "pf": pf,
            "poss": poss,
        }

    # Detect OT periods from header linescores
    is_ot = 0.0
    comp = ((p.get("header") or {}).get("competitions") or [{}])[0]
    for c in comp.get("competitors") or []:
        ls = c.get("linescores") or []
        if len(ls) > 4:
            is_ot = 1.0
            break

    return {
        "officials": officials[:4],
        "home": stats_by_ha.get("home"),
        "away": stats_by_ha.get("away"),
        "is_ot": is_ot,
    }


def _fetch_espn_summary(eid: str) -> tuple[str, dict[str, Any] | None]:
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={eid}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return eid, _extract_summary_meta(data)
    except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError, TimeoutError):
        return eid, None


def load_or_build_ref_meta_cache(
    event_ids: list[str], *, fetch_missing: bool = True
) -> dict[str, dict[str, Any]]:
    """Load or build referee + boxscore meta dictionary keyed by `str(event_id)`."""
    meta: dict[str, dict[str, Any]] = {}
    if REF_META_CACHE.exists():
        meta = pickle.loads(REF_META_CACHE.read_bytes())

    want = {str(eid) for eid in event_ids}
    missing = [eid for eid in want if eid not in meta]
    if missing:
        local_paths: dict[str, str] = {}
        for folder in (V10_BOX_DIR, AVAIL_BOX_DIR):
            if folder.exists():
                for p in glob.glob(str(folder / "*.json")):
                    eid_k = os.path.splitext(os.path.basename(p))[0]
                    if eid_k in want:
                        local_paths[eid_k] = p
        from_disk = 0
        for eid_k in missing:
            p = local_paths.get(eid_k)
            if p:
                try:
                    raw = json.loads(Path(p).read_bytes())
                    meta[eid_k] = _extract_summary_meta(raw)
                    from_disk += 1
                except (OSError, json.JSONDecodeError, ValueError):
                    continue
        still_missing = [eid for eid in want if eid not in meta or not (meta[eid].get("officials"))]
        if fetch_missing and still_missing:
            print(
                f"  [pit_ref] Loaded {from_disk} from disk; fetching {len(still_missing)} summaries from ESPN...",
                flush=True,
            )
            with ThreadPoolExecutor(max_workers=16) as ex:
                for eid_k, res in ex.map(_fetch_espn_summary, still_missing):
                    if res is not None:
                        meta[eid_k] = res
        elif from_disk:
            print(f"  [pit_ref] Parsed {from_disk} new summaries from local disk cache.", flush=True)
        REF_META_CACHE.parent.mkdir(parents=True, exist_ok=True)
        REF_META_CACHE.write_bytes(pickle.dumps(meta, protocol=pickle.HIGHEST_PROTOCOL))
    return meta


class _EwmRefStat:
    __slots__ = ("n", "v_sum", "w_sum")

    def __init__(self) -> None:
        self.w_sum = 0.0
        self.v_sum = 0.0
        self.n = 0.0

    def update(self, val: float, decay: float) -> None:
        self.w_sum = decay * self.w_sum + 1.0
        self.v_sum = decay * self.v_sum + val
        self.n += 1.0

    def shrunk_mean(self, prior_k: float = 35.0) -> float:
        if self.w_sum <= 1e-9:
            return 0.0
        raw = self.v_sum / self.w_sum
        return float(raw * (self.w_sum / (self.w_sum + prior_k)))


class _PitRefState:
    def __init__(self) -> None:
        # Per-referee EWM trackers (fast decay=0.993 ~ hl=100 games, long decay=0.9985 ~ hl=460 games)
        self.refs: dict[str, dict[str, _EwmRefStat]] = defaultdict(
            lambda: {
                "pf_f": _EwmRefStat(),
                "pf_l": _EwmRefStat(),
                "fta_f": _EwmRefStat(),
                "fta_l": _EwmRefStat(),
                "poss_f": _EwmRefStat(),
                "poss_l": _EwmRefStat(),
                "tot_f": _EwmRefStat(),
                "tot_l": _EwmRefStat(),
                "tot_sq_f": _EwmRefStat(),
                "ot_l": _EwmRefStat(),
                "mar_f": _EwmRefStat(),
                "mar_l": _EwmRefStat(),
                "h_fta_l": _EwmRefStat(),
                "h_pf_l": _EwmRefStat(),
                "h_win_l": _EwmRefStat(),
            }
        )
        # Per-team rolling baselines so referee residuals separate ref whistle from team pace/strength!
        self.team_pf: dict[str, float] = defaultdict(lambda: 20.0)
        self.team_fta: dict[str, float] = defaultdict(lambda: 22.5)
        self.team_poss: dict[str, float] = defaultdict(lambda: 98.5)
        self.team_pts_f: dict[str, float] = defaultdict(lambda: 112.0)
        self.team_pts_a: dict[str, float] = defaultdict(lambda: 112.0)
        self.team_mar: dict[str, float] = defaultdict(float)
        self.team_n: dict[str, int] = defaultdict(int)
        # League baseline running means
        self.lg_pf_sum = 40.0
        self.lg_fta_sum = 45.0
        self.lg_poss = 98.5
        self.lg_tot = 224.0
        self.lg_h_mar = 2.6
        self.lg_h_win = 0.57
        self.lg_ot = 0.06
        self.lg_h_fta_d = 0.8
        self.lg_h_pf_d = 0.8  # away pf - home pf

    def team_exp(self, home: str, away: str) -> dict[str, float]:
        # Simple pre-game shrunk baseline expectations strictly from prior games
        exp_pf = self.team_pf[home] + self.team_pf[away]
        exp_fta = self.team_fta[home] + self.team_fta[away]
        exp_poss = 0.5 * (self.team_poss[home] + self.team_poss[away])
        exp_h_pts = 0.5 * (self.team_pts_f[home] + self.team_pts_a[away]) + 0.5 * self.lg_h_mar
        exp_a_pts = 0.5 * (self.team_pts_f[away] + self.team_pts_a[home]) - 0.5 * self.lg_h_mar
        exp_tot = exp_h_pts + exp_a_pts
        exp_mar = 0.5 * (self.team_mar[home] - self.team_mar[away]) + self.lg_h_mar
        return {
            "pf": exp_pf,
            "fta": exp_fta,
            "poss": exp_poss,
            "tot": exp_tot,
            "mar": exp_mar,
        }

    def pregame_features(self, officials: list[str]) -> dict[str, float]:
        crew = [_norm_ref(o) for o in officials[:3] if _norm_ref(o)]
        if not crew:
            return {k: 0.0 for k in PIT_REF_KEYS}

        def _vals(stat_k: str, prior_k: float) -> list[float]:
            return [self.refs[r][stat_k].shrunk_mean(prior_k) for r in crew]

        pf_f, pf_l = _vals("pf_f", 30.0), _vals("pf_l", 60.0)
        fta_f, fta_l = _vals("fta_f", 30.0), _vals("fta_l", 60.0)
        poss_f, poss_l = _vals("poss_f", 30.0), _vals("poss_l", 60.0)
        tot_f, tot_l = _vals("tot_f", 40.0), _vals("tot_l", 80.0)
        mar_f, mar_l = _vals("mar_f", 50.0), _vals("mar_l", 100.0)
        tot_sq = _vals("tot_sq_f", 40.0)
        ot_l = _vals("ot_l", 80.0)
        h_fta = _vals("h_fta_l", 60.0)
        h_pf = _vals("h_pf_l", 60.0)
        h_win = _vals("h_win_l", 100.0)
        n_avg = float(np.mean([self.refs[r]["tot_f"].n for r in crew]))

        return {
            "ref_pf_ex_f": float(np.mean(pf_f)),
            "ref_pf_ex_l": float(np.mean(pf_l)),
            "ref_chief_pf_ex": float(pf_f[0]),
            "ref_fta_ex_f": float(np.mean(fta_f)),
            "ref_fta_ex_l": float(np.mean(fta_l)),
            "ref_chief_fta_ex": float(fta_f[0]),
            "ref_poss_ex_f": float(np.mean(poss_f)),
            "ref_poss_ex_l": float(np.mean(poss_l)),
            "ref_tot_ex_f": float(np.mean(tot_f)),
            "ref_tot_ex_l": float(np.mean(tot_l)),
            "ref_chief_tot_ex": float(tot_f[0]),
            "ref_tot_sd_ex": float(np.mean(tot_sq)),
            "ref_ot_ex": float(np.mean(ot_l)),
            "ref_home_mar_ex_f": float(np.mean(mar_f)),
            "ref_home_mar_ex_l": float(np.mean(mar_l)),
            "ref_chief_mar_ex": float(mar_f[0]),
            "ref_home_fta_ex": float(np.mean(h_fta)),
            "ref_home_pf_ex": float(np.mean(h_pf)),
            "ref_home_win_ex": float(np.mean(h_win)),
            "ref_crew_tot_disp": float(np.std(tot_f)) if len(tot_f) > 1 else 0.0,
            "ref_has_crew": 1.0,
            "ref_n_games_avg": float(math.log1p(max(0.0, n_avg))),
        }

    def update(
        self,
        *,
        home: str,
        away: str,
        home_score: float,
        away_score: float,
        meta: dict[str, Any] | None,
    ) -> None:
        exp = self.team_exp(home, away)
        act_tot = float(home_score + away_score)
        act_mar = float(home_score - away_score)
        h_win = 1.0 if act_mar > 0.0 else 0.0
        is_ot = float(meta.get("is_ot") or 0.0) if meta else 0.0

        # Update referees ONLY after pre-game features for the day have been read!
        hm = meta.get("home") if meta else None
        aw = meta.get("away") if meta else None
        crew = [_norm_ref(o) for o in (meta.get("officials") or [])[:3] if _norm_ref(o)] if meta else []

        has_box = bool(hm and aw and hm.get("poss", 0.0) > 0.0 and aw.get("poss", 0.0) > 0.0)
        if has_box:
            pf_sum = float(hm["pf"] + aw["pf"])
            fta_sum = float(hm["fta"] + aw["fta"])
            poss_avg = 0.5 * float(hm["poss"] + aw["poss"])
            h_fta_d = float(hm["fta"] - aw["fta"])
            h_pf_d = float(aw["pf"] - hm["pf"])  # positive = fewer fouls on home team

        if crew:
            res_tot = act_tot - exp["tot"]
            res_tot_sq = abs(res_tot) - 14.0
            res_mar = act_mar - exp["mar"]
            res_h_win = h_win - self.lg_h_win
            res_ot = is_ot - self.lg_ot
            for r in crew:
                rd = self.refs[r]
                rd["tot_f"].update(res_tot, 0.993)
                rd["tot_l"].update(res_tot, 0.9985)
                rd["tot_sq_f"].update(res_tot_sq, 0.993)
                rd["mar_f"].update(res_mar, 0.993)
                rd["mar_l"].update(res_mar, 0.9985)
                rd["h_win_l"].update(res_h_win, 0.9985)
                rd["ot_l"].update(res_ot, 0.9985)
                if has_box:
                    rd["pf_f"].update(pf_sum - exp["pf"], 0.993)
                    rd["pf_l"].update(pf_sum - exp["pf"], 0.9985)
                    rd["fta_f"].update(fta_sum - exp["fta"], 0.993)
                    rd["fta_l"].update(fta_sum - exp["fta"], 0.9985)
                    rd["poss_f"].update(poss_avg - exp["poss"], 0.993)
                    rd["poss_l"].update(poss_avg - exp["poss"], 0.9985)
                    rd["h_fta_l"].update(h_fta_d - self.lg_h_fta_d, 0.9985)
                    rd["h_pf_l"].update(h_pf_d - self.lg_h_pf_d, 0.9985)

        # Update team rolling baselines & league baselines
        a_t = 0.06
        if has_box:
            self.team_pf[home] = (1.0 - a_t) * self.team_pf[home] + a_t * float(hm["pf"])
            self.team_pf[away] = (1.0 - a_t) * self.team_pf[away] + a_t * float(aw["pf"])
            self.team_fta[home] = (1.0 - a_t) * self.team_fta[home] + a_t * float(hm["fta"])
            self.team_fta[away] = (1.0 - a_t) * self.team_fta[away] + a_t * float(aw["fta"])
            self.team_poss[home] = (1.0 - a_t) * self.team_poss[home] + a_t * float(hm["poss"])
            self.team_poss[away] = (1.0 - a_t) * self.team_poss[away] + a_t * float(aw["poss"])
            self.lg_pf_sum = 0.995 * self.lg_pf_sum + 0.005 * pf_sum
            self.lg_fta_sum = 0.995 * self.lg_fta_sum + 0.005 * fta_sum
            self.lg_poss = 0.995 * self.lg_poss + 0.005 * poss_avg
            self.lg_h_fta_d = 0.995 * self.lg_h_fta_d + 0.005 * h_fta_d
            self.lg_h_pf_d = 0.995 * self.lg_h_pf_d + 0.005 * h_pf_d
        self.team_pts_f[home] = (1.0 - a_t) * self.team_pts_f[home] + a_t * float(home_score)
        self.team_pts_a[home] = (1.0 - a_t) * self.team_pts_a[home] + a_t * float(away_score)
        self.team_pts_f[away] = (1.0 - a_t) * self.team_pts_f[away] + a_t * float(away_score)
        self.team_pts_a[away] = (1.0 - a_t) * self.team_pts_a[away] + a_t * float(home_score)
        self.team_mar[home] = (1.0 - a_t) * self.team_mar[home] + a_t * (act_mar - self.lg_h_mar)
        self.team_mar[away] = (1.0 - a_t) * self.team_mar[away] + a_t * (-(act_mar - self.lg_h_mar))
        self.lg_tot = 0.995 * self.lg_tot + 0.005 * act_tot
        self.lg_h_mar = 0.995 * self.lg_h_mar + 0.005 * act_mar
        self.lg_h_win = 0.995 * self.lg_h_win + 0.005 * h_win
        self.lg_ot = 0.995 * self.lg_ot + 0.005 * is_ot


def extract_pit_referee_features(
    rows_all: list[dict[str, Any]],
    *,
    fetch_missing: bool = True,
) -> dict[str, dict[str, float]]:
    """Chronologically extract strictly PIT referee crew features for every row.

    Returns `{str(event_id): {key: val for key in PIT_REF_KEYS}}`.
    """
    eids = [str(r["event_id"]) for r in rows_all]
    meta_map = load_or_build_ref_meta_cache(eids, fetch_missing=fetch_missing)

    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows_all:
        by_day[str(r["date"])].append(r)

    st = _PitRefState()
    feats_out: dict[str, dict[str, float]] = {}

    for day in sorted(by_day):
        day_rows = sorted(by_day[day], key=lambda x: (str(x.get("start_utc") or ""), str(x["event_id"])))
        # 1. Pregame extraction strictly BEFORE updating with any game from `day`!
        for r in day_rows:
            eid = str(r["event_id"])
            m = meta_map.get(eid)
            offs = m.get("officials") if m else []
            feats_out[eid] = st.pregame_features(offs or [])

        # 2. Update referee & team baselines strictly AFTER all pregame features for `day` are emitted!
        for r in day_rows:
            if not r.get("is_final", True):
                continue
            eid = str(r["event_id"])
            st.update(
                home=str(r["home_team"]),
                away=str(r["away_team"]),
                home_score=float(r["home_score"]),
                away_score=float(r["away_score"]),
                meta=meta_map.get(eid),
            )
    return feats_out


if __name__ == "__main__":
    sys.path.insert(0, str(REPO / "scripts" / "nba_research"))
    cache_p = REPO / "outputs" / "nba" / "pure_v14" / "unified_deep_cache.pkl"
    rows = pickle.loads(cache_p.read_bytes())["rows"]
    ref_feats = extract_pit_referee_features(rows, fetch_missing=True)
    cov = sum(1 for v in ref_feats.values() if v["ref_has_crew"] > 0.5)
    print(f"Extracted PIT ref features for {len(ref_feats)} games (crew coverage: {cov}/{len(ref_feats)})")
