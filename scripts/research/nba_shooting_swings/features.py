"""Point-in-time pre-game feature walk for the NBA shooting-swings study (research only).

Contract (CLAUDE.md "one invariant"): the features for a game on ET date D use only box
scores of games on ET dates strictly before D (the production ``games_before`` cut), team
schedule facts known before tip, and official injury-report rows observed at or before
tip minus 60 minutes. Nothing here reads the game's own box. Fitted constants (decay,
shrinkage strength) are tuned on the TRAIN window only (``tune``), then frozen.

Feature groups (the ablation unit):
  shoot    prior shrunk 3P% / FT% / 2P% skill, team-level and player-roster based, both
           teams, offence and defence
  profile  prior 3PA rate, rim and mid shot share, FTA rate, turnover and offensive
           rebound rates, taken and allowed
  pace     prior possessions per game for both teams and the matchup interaction
  rest     rest days, back-to-back, 3-in-4, 4-in-6, travel miles and timezone shift
  avail    minutes-weighted expected missing rotation minutes and quality points from the
           official injury report at the decision time
  base     team points-level baseline (points for / against), the Tier-A reference only
"""

from __future__ import annotations

import gzip
import json
import math
import sys
from collections import defaultdict, deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from model_prediction.features.nba_player_ratings import (
    InjuryReportIndex,
    match_report,
    parse_utc,
)

OUT = Path("E:/model-prediction-runtime/research/nba_shooting_swings")
INJ_INDEX = ROOT / "data/research/nba_v10/player/injury_index.jsonl"
LOCK_DATE = "2026-02-23"  # registry holdout: never read by this study
DECISION_LEAD = timedelta(minutes=60)
# Nominal play probabilities by listed status (same table as features/nba_player_availability.py).
P_PLAY = {
    "out": 0.0,
    "doubtful": 0.25,
    "questionable": 0.5,
    "probable": 0.9,
    "available": 1.0,
    "unknown": 0.5,
    "unlisted": 1.0,
}
# ESPN team id -> (lat, lon, utc offset standard hours)
TEAM_LOC = {
    "1": (33.76, -84.40, -5),
    "2": (42.37, -71.06, -5),
    "3": (29.95, -90.08, -6),
    "4": (41.88, -87.67, -6),
    "5": (41.50, -81.69, -5),
    "6": (32.79, -96.81, -6),
    "7": (39.75, -105.01, -7),
    "8": (42.34, -83.06, -5),
    "9": (37.77, -122.39, -8),
    "10": (29.75, -95.36, -6),
    "11": (39.76, -86.16, -5),
    "12": (34.04, -118.27, -8),
    "13": (34.04, -118.27, -8),
    "14": (25.78, -80.19, -5),
    "15": (43.04, -87.92, -6),
    "16": (44.98, -93.28, -6),
    "17": (40.68, -73.97, -5),
    "18": (40.75, -73.99, -5),
    "19": (28.54, -81.38, -5),
    "20": (39.90, -75.17, -5),
    "21": (33.45, -112.07, -7),
    "22": (45.53, -122.67, -8),
    "23": (38.58, -121.50, -8),
    "24": (29.43, -98.44, -6),
    "25": (35.46, -97.52, -6),
    "26": (40.77, -111.90, -7),
    "27": (38.90, -77.02, -5),
    "28": (43.64, -79.38, -5),
    "29": (35.14, -90.05, -6),
    "30": (35.23, -80.84, -5),
}
ALTITUDE = {"7", "26"}  # Denver, Utah


def haversine(a: tuple[float, float, int], b: tuple[float, float, int]) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 3959.0 * 2 * math.asin(math.sqrt(h))


# ------------------------------------------------------------------ data load


def load_tables() -> tuple[list[dict], dict[str, dict[str, dict]], dict[str, list[dict]]]:
    with open(OUT / "games.jsonl", encoding="utf-8") as h:
        games = [json.loads(line) for line in h]
    games = [
        g for g in games if g["home_id"] in TEAM_LOC and g["away_id"] in TEAM_LOC
    ]  # drop All-Star/exhibition
    teams: dict[str, dict[str, dict]] = defaultdict(dict)
    with open(OUT / "team_games.jsonl", encoding="utf-8") as h:
        for line in h:
            r = json.loads(line)
            teams[r["event_id"]][r["side"]] = r
    players: dict[str, list[dict]] = defaultdict(list)
    with gzip.open(OUT / "player_games.jsonl.gz", "rt", encoding="utf-8") as h:
        for line in h:
            r = json.loads(line)
            players[r["event_id"]].append(r)
    return games, teams, players


# ------------------------------------------------------------------ decayed ratios

STAT_KEYS = (
    "g", "pts", "poss", "fgm", "fga", "fg3m", "fg3a", "fg2m", "fg2a", "ftm", "fta", "tov", "oreb",
    "rim_a", "rim_m", "mid_a", "mid_m", "dreb",
)  # fmt: skip


def _team_poss(a: dict) -> float:
    return a["fga"] - a["oreb"] + a["tov"] + 0.44 * a["fta"]


def possessions(t: dict, o: dict) -> float:
    """Both-team average of the box possession estimate."""
    return 0.5 * (_team_poss(t) + _team_poss(o))


def stat_vector(t: dict, o: dict) -> dict[str, float]:
    return {
        "g": 1.0, "pts": t["pts"], "poss": possessions(t, o), "fgm": t["fgm"], "fga": t["fga"],
        "fg3m": t["fg3m"], "fg3a": t["fg3a"], "fg2m": t["fgm"] - t["fg3m"], "fg2a": t["fga"] - t["fg3a"],
        "ftm": t["ftm"], "fta": t["fta"], "tov": t["tov"], "oreb": t["oreb"], "dreb": t["dreb"],
        "rim_a": t["rim_a"], "rim_m": t["rim_m"], "mid_a": t["mid_a"], "mid_m": t["mid_m"],
    }  # fmt: skip


class TeamState:
    """Decayed sums of a team's own box (``off``) and its opponents' box vs it (``dfn``)."""

    def __init__(self) -> None:
        self.off = dict.fromkeys(STAT_KEYS, 0.0)
        self.dfn = dict.fromkeys(STAT_KEYS, 0.0)
        self.season = None
        self.n = 0
        self.last_date: str | None = None
        self.last_venue: str | None = None
        self.dates: deque[str] = deque(maxlen=8)

    def add(self, season: int, own: dict, opp: dict, decay: float, carry: float) -> None:
        if self.season is not None and season != self.season:
            for k in STAT_KEYS:
                self.off[k] *= carry
                self.dfn[k] *= carry
        self.season = season
        for k in STAT_KEYS:
            self.off[k] = self.off[k] * decay + own[k]
            self.dfn[k] = self.dfn[k] * decay + opp[k]
        self.n += 1


def shr(num: float, den: float, mu: float, k: float) -> float:
    return (num + k * mu) / (den + k)


class League:
    """Slowly decayed league totals (the shrinkage prior mean), prior games only."""

    def __init__(self, decay: float = 0.9995) -> None:
        self.s = dict.fromkeys(STAT_KEYS, 0.0)
        self.decay = decay

    def add(self, vec: dict[str, float]) -> None:
        for k in STAT_KEYS:
            self.s[k] = self.s[k] * self.decay + vec[k]

    def mu(self, num: str, den: str, default: float) -> float:
        d = self.s[den]
        return self.s[num] / d if d > 50 else default


# ------------------------------------------------------------------ player state


class PlayerState:
    def __init__(self) -> None:
        self.team = ""
        self.last_idx = -99  # team game counter at last appearance
        self.recent: deque[tuple[float, float, float]] = deque(maxlen=10)  # (min, fg3a, fta)
        self.m3 = self.a3 = self.mft = self.aft = 0.0
        self.pm = self.mins = 0.0
        self.name = ""
        self.season: int | None = None


# ------------------------------------------------------------------ tuning on train only


def tune(games: list[dict], teams: dict[str, dict[str, dict]], train_end: str) -> dict[str, Any]:
    """Pick decay half-life (team games) and shrinkage strength (attempts) for the shooting
    percentages by out-of-sample binomial deviance of the next game, TRAIN games only,
    each prediction using strictly earlier dates. Returns the frozen constants."""
    tr = [g for g in games if g["date"] < train_end and g["season_type"] == "regular-season"]
    out: dict[str, Any] = {"grid": {}}
    for fam, (mkey, akey, floor_default) in {
        "fg3": ("fg3m", "fg3a", 0.36),
        "ft": ("ftm", "fta", 0.77),
        "fg2": ("fg2m", "fg2a", 0.52),
    }.items():
        best = None
        table = []
        for half in (20, 40, 80, 160):
            decay = 0.5 ** (1 / half)
            ks = (50, 150, 400, 1000, 2500, 6000)
            dev = dict.fromkeys(ks, 0.0)
            nobs = 0
            st: dict[str, TeamState] = defaultdict(TeamState)
            lg = League()
            by_date: dict[str, list[dict]] = defaultdict(list)
            for g in tr:
                by_date[g["date"]].append(g)
            for day in sorted(by_date):
                pend = []
                for g in by_date[day]:
                    h, a = teams[g["event_id"]]["home"], teams[g["event_id"]]["away"]
                    hv, av = stat_vector(h, a), stat_vector(a, h)
                    sh, sa = st[h["team_id"]], st[a["team_id"]]
                    mu = lg.mu(mkey, akey, floor_default)
                    if sh.n >= 10 and sa.n >= 10 and g["season_year"] >= 2018:
                        for own, opp, vec in ((sh, sa, hv), (sa, sh, av)):
                            for k in ks:
                                p = mu + (shr(own.off[mkey], own.off[akey], mu, k) - mu)
                                p += shr(opp.dfn[mkey], opp.dfn[akey], mu, k) - mu
                                p = min(max(p, 0.02), 0.98)
                                m, n_ = vec[mkey], vec[akey]
                                dev[k] -= m * math.log(p) + (n_ - m) * math.log(1 - p)
                        nobs += int(hv[akey] + av[akey])
                    pend.append((g, h, a, hv, av))
                for g, h, a, hv, av in pend:
                    st[h["team_id"]].add(g["season_year"], hv, av, decay, 0.6)
                    st[a["team_id"]].add(g["season_year"], av, hv, decay, 0.6)
                    lg.add(hv)
                    lg.add(av)
            for k in ks:
                table.append({"half_life_games": half, "k": k, "deviance_per_attempt": dev[k] / max(nobs, 1)})
                if best is None or dev[k] < best[0]:
                    best = (dev[k], half, k)
        assert best is not None
        out["grid"][fam] = table
        out[fam] = {"half_life_games": best[1], "k": best[2]}
    return out


# ------------------------------------------------------------------ walk


def walk(
    games: list[dict],
    teams: dict[str, dict[str, dict]],
    players: dict[str, list[dict]],
    params: dict[str, Any],
    end_date: str = LOCK_DATE,
) -> list[dict]:
    """One feature row per game with ET date < ``end_date`` (never the registry holdout)."""
    assert end_date <= LOCK_DATE
    inj = InjuryReportIndex.from_jsonl(INJ_INDEX)
    half = 40  # pre-set decay for rates, pace, base (not tuned)
    decay = 0.5 ** (1 / half)
    carry = 0.6
    fam = {f: (0.5 ** (1 / params[f]["half_life_games"]), params[f]["k"]) for f in ("fg3", "ft", "fg2")}
    st: dict[str, TeamState] = defaultdict(TeamState)
    st_fam: dict[str, dict[str, TeamState]] = {f: defaultdict(TeamState) for f in fam}
    lg = League()
    pl: dict[str, PlayerState] = {}
    team_games_played: dict[str, int] = defaultdict(int)
    team_players: dict[str, dict[str, PlayerState]] = defaultdict(dict)
    rows: list[dict] = []
    by_date: dict[str, list[dict]] = defaultdict(list)
    for g in games:
        if g["date"] < end_date:
            by_date[g["date"]].append(g)

    def lgmu(num: str, den: str, d: float) -> float:
        return lg.mu(num, den, d)

    mu3, muft, mu2 = 0.36, 0.77, 0.52
    for day in sorted(by_date):
        todays = by_date[day]
        pend = []
        for g in todays:
            ev = g["event_id"]
            if ev not in teams or "home" not in teams[ev]:
                continue
            h, a = teams[ev]["home"], teams[ev]["away"]
            hid, aid = g["home_id"], g["away_id"]
            sh, sa = st[hid], st[aid]
            mu3 = lgmu("fg3m", "fg3a", mu3)
            muft = lgmu("ftm", "fta", muft)
            mu2 = lgmu("fg2m", "fg2a", mu2)
            r: dict[str, Any] = {
                "event_id": ev, "date": day, "season_year": g["season_year"], "season_type": g["season_type"],
                "home_id": hid, "away_id": aid, "n_h": sh.n, "n_a": sa.n,
                "y_home": h["pts"], "y_away": a["pts"], "y_margin": h["pts"] - a["pts"],
                "y_total": h["pts"] + a["pts"],
            }  # fmt: skip
            f: dict[str, float] = {}
            # ---- shoot: team-level shrunk skill (tuned) + player-roster prior
            fam_state = {k: (st_fam[k][hid], st_fam[k][aid]) for k in fam}
            for tag, num, den, mu, famk in (("3", "fg3m", "fg3a", mu3, "fg3"), ("ft", "ftm", "fta", muft, "ft"),
                                            ("2", "fg2m", "fg2a", mu2, "fg2")):  # fmt: skip
                k = fam[famk][1]
                th, ta = fam_state[famk]
                off_h = shr(th.off[num], th.off[den], mu, k) - mu
                off_a = shr(ta.off[num], ta.off[den], mu, k) - mu
                def_h = shr(th.dfn[num], th.dfn[den], mu, k) - mu
                def_a = shr(ta.dfn[num], ta.dfn[den], mu, k) - mu
                f[f"x{tag}_h"] = mu + off_h + def_a  # expected % home offence vs away defence
                f[f"x{tag}_a"] = mu + off_a + def_h
                f[f"off{tag}_h"], f[f"off{tag}_a"], f[f"def{tag}_h"], f[f"def{tag}_a"] = (
                    off_h,
                    off_a,
                    def_h,
                    def_a,
                )
            # player-roster priors for 3P and FT
            for side, tid in (("h", hid), ("a", aid)):
                roster = [
                    p for p in team_players[tid].values()
                    if p.team == tid and team_games_played[tid] - p.last_idx <= 10 and p.recent
                ]  # fmt: skip
                for tag, w_i, m_i, a_i, mu, kp in (
                    ("3", 1, "m3", "a3", mu3, 150.0),
                    ("ft", 2, "mft", "aft", muft, 60.0),
                ):
                    wsum = psum = 0.0
                    for p in roster:
                        w = sum(x[w_i] for x in p.recent) / len(p.recent)
                        if w <= 0:
                            continue
                        wsum += w
                        psum += w * shr(getattr(p, m_i), getattr(p, a_i), mu, kp)
                    f[f"pl{tag}_{side}"] = (psum / wsum - mu) if wsum > 0.5 else 0.0

            # ---- profile: rates taken (off) and allowed (dfn), deviations from league
            def rate(s: TeamState, side: str, num: str, den: str, kk: float = 300.0) -> float:
                d = getattr(s, side)
                lm = lg.s[num] / max(lg.s[den], 1.0)
                return shr(d[num], d[den], lm, kk) - lm

            for side, s, tag in (("off", sh, "h"), ("off", sa, "a")):
                f[f"r3a_{tag}"] = rate(s, "off", "fg3a", "fga")
                f[f"rftr_{tag}"] = rate(s, "off", "fta", "fga")
                f[f"rrim_{tag}"] = rate(s, "off", "rim_a", "fga")
                f[f"rmid_{tag}"] = rate(s, "off", "mid_a", "fga")
                f[f"rtov_{tag}"] = rate(s, "off", "tov", "poss", 200.0)
                f[f"rorb_{tag}"] = rate(s, "off", "oreb", "fga", 300.0)
            for s, tag in ((sh, "h"), (sa, "a")):
                f[f"d3a_{tag}"] = rate(s, "dfn", "fg3a", "fga")
                f[f"dftr_{tag}"] = rate(s, "dfn", "fta", "fga")
                f[f"drim_{tag}"] = rate(s, "dfn", "rim_a", "fga")
                f[f"dmid_{tag}"] = rate(s, "dfn", "mid_a", "fga")
                f[f"dtov_{tag}"] = rate(s, "dfn", "tov", "poss", 200.0)
                f[f"dorb_{tag}"] = rate(s, "dfn", "oreb", "fga", 300.0)
            # ---- pace
            lp = lg.s["poss"] / max(lg.s["g"], 1.0) if lg.s["g"] > 100 else 98.0
            ph = shr(sh.off["poss"], sh.off["g"], lp, 8.0)
            pa = shr(sa.off["poss"], sa.off["g"], lp, 8.0)
            f["pace_h"], f["pace_a"] = ph - lp, pa - lp
            f["pace_sum"], f["pace_prod"] = ph + pa - 2 * lp, (ph - lp) * (pa - lp)
            # ---- base: points level
            lpts = lg.s["pts"] / max(lg.s["g"], 1.0) if lg.s["g"] > 100 else 105.0
            for s, tag in ((sh, "h"), (sa, "a")):
                f[f"ppg_{tag}"] = shr(s.off["pts"], s.off["g"], lpts, 8.0) - lpts
                f[f"papg_{tag}"] = shr(s.dfn["pts"], s.dfn["g"], lpts, 8.0) - lpts
            f["lg_pts"] = lpts
            # ---- rest and travel
            for s, tid, tag, venue_here in ((sh, hid, "h", hid), (sa, aid, "a", hid)):
                if s.last_date is None:
                    rest, dist, tz = 4, 0.0, 0.0
                else:
                    rest = (datetime.fromisoformat(day) - datetime.fromisoformat(s.last_date)).days
                    rest = min(rest, 7)
                    dist = haversine(TEAM_LOC[s.last_venue], TEAM_LOC[venue_here]) if s.last_venue else 0.0
                    tz = TEAM_LOC[venue_here][2] - TEAM_LOC[s.last_venue][2] if s.last_venue else 0.0
                    if rest > 4:
                        dist, tz = 0.0, 0.0
                dts = [datetime.fromisoformat(x) for x in s.dates]
                d0 = datetime.fromisoformat(day)
                f[f"rest_{tag}"] = float(rest)
                f[f"b2b_{tag}"] = float(rest == 1)
                f[f"g3in4_{tag}"] = float(sum(1 for x in dts if (d0 - x).days <= 3) >= 2)
                f[f"g4in6_{tag}"] = float(sum(1 for x in dts if (d0 - x).days <= 5) >= 3)
                f[f"dist_{tag}"] = dist / 1000.0
                f[f"tz_{tag}"] = tz
            f["alt_home"] = float(hid in ALTITUDE)
            # ---- availability from the official report at tip - 60 min
            av = availability(g, hid, aid, team_players, team_games_played, inj)
            r["flip"] = av.pop("flip", None)  # hindsight block, never a feature
            f.update(av)
            r["f"] = f
            r["x_exp"] = {  # prior-only expected shooting for the decomposition
                "x3_h": f["x3_h"], "x3_a": f["x3_a"], "xft_h": f["xft_h"], "xft_a": f["xft_a"],
                "x2_h": f["x2_h"], "x2_a": f["x2_a"], "pl3_h": f["pl3_h"], "pl3_a": f["pl3_a"],
                "plft_h": f["plft_h"], "plft_a": f["plft_a"], "exp_poss": ph + pa - lp,
            }  # fmt: skip
            r["act"] = {
                tag: {
                    k: tm[k]
                    for k in ("fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "pts", "tov", "oreb", "dreb")
                }
                for tag, tm in (("h", h), ("a", a))
            }
            r["act"]["poss"] = possessions(h, a)
            rows.append(r)
            pend.append((g, h, a))
        # ---- after the day's rows are cut, fold the day's results into state
        for g, h, a in pend:
            ev = g["event_id"]
            hv, av_ = stat_vector(h, a), stat_vector(a, h)
            hid, aid = g["home_id"], g["away_id"]
            st[hid].add(g["season_year"], hv, av_, decay, carry)
            st[aid].add(g["season_year"], av_, hv, decay, carry)
            for famk, (dc, _) in fam.items():
                st_fam[famk][hid].add(g["season_year"], hv, av_, dc, carry)
                st_fam[famk][aid].add(g["season_year"], av_, hv, dc, carry)
            lg.add(hv)
            lg.add(av_)
            for tid in (hid, aid):
                st[tid].last_date = day
                st[tid].last_venue = hid
                st[tid].dates.append(day)
                team_games_played[tid] += 1
            for pr in players.get(ev, []):
                if pr["min"] <= 0:
                    continue
                tid = pr["team_id"]
                p = team_players[tid].get(pr["pid"])
                if p is None:
                    p = pl.get(pr["pid"]) or PlayerState()
                    pl[pr["pid"]] = p
                    team_players[tid][pr["pid"]] = p
                # a traded player leaves the old team's roster view
                if p.team and p.team != tid:
                    team_players[p.team].pop(pr["pid"], None)
                if p.season is not None and g["season_year"] != p.season:
                    for attr in ("m3", "a3", "mft", "aft", "pm", "mins"):
                        setattr(p, attr, getattr(p, attr) * 0.7)
                p.season = g["season_year"]
                p.team, p.name = tid, pr["name"]
                p.last_idx = team_games_played[tid]
                p.recent.append((pr["min"], pr["fg3a"], pr["fta"]))
                dcy = 0.985
                p.m3, p.a3 = p.m3 * dcy + pr["fg3m"], p.a3 * dcy + pr["fg3a"]
                p.mft, p.aft = p.mft * dcy + pr["ftm"], p.aft * dcy + pr["fta"]
                p.mins = p.mins * dcy + pr["min"]
                if pr["pm"] is not None:
                    p.pm = p.pm * dcy + pr["pm"]
                team_players[tid][pr["pid"]] = p
    return rows


# ------------------------------------------------------------------ availability


def availability(
    g: dict,
    hid: str,
    aid: str,
    team_players: dict[str, dict[str, PlayerState]],
    team_games_played: dict[str, int],
    inj: InjuryReportIndex,
) -> dict[str, Any]:
    """Expected missing rotation minutes by status at tip-60 min. Also returns, under
    ``flip`` (hindsight, NOT a feature), the same quantity at the last pre-tip report and
    with actual DNP, to test whether late status changes explain residuals."""
    out: dict[str, Any] = {"avail_ok": 0.0, "miss_min_h": 0.0, "miss_min_a": 0.0, "miss_pts_h": 0.0,
                           "miss_pts_a": 0.0, "q_min_h": 0.0, "q_min_a": 0.0}  # fmt: skip
    if not inj.covers(g["date"]):
        return out
    start = parse_utc(
        g["start_utc"].replace("Z", "+00:00") if g["start_utc"].endswith("Z") else g["start_utc"]
    )
    dec = start - DECISION_LEAD
    flip: dict[str, Any] = {}
    oks = []
    for side, tid, tname in (("h", hid, g["home_name"]), ("a", aid, g["away_name"])):
        cands = {
            pid: p.name for pid, p in team_players[tid].items()
            if p.team == tid and team_games_played[tid] - p.last_idx <= 10 and p.recent
        }  # fmt: skip
        reps = {}
        for label, when in (("dec", dec), ("final", start)):
            rep = inj.team_report(g["date"], g["away_name"], g["home_name"], tname, when)
            if rep.reason is not None or rep.players is None:
                reps[label] = None
                continue
            status, _ = match_report(cands, rep.players)
            reps[label] = status
        if reps["dec"] is None:
            oks.append(False)
            continue
        oks.append(True)
        miss = pts = q = 0.0
        miss_f = 0.0
        for pid in cands:
            p = team_players[tid][pid]
            mpg = sum(x[0] for x in p.recent) / len(p.recent)
            stt = reps["dec"].get(pid, "unlisted")
            pp = P_PLAY.get(stt, 0.5)
            qual = (p.pm / (p.mins + 600.0)) * 48.0 if p.mins > 0 else 0.0
            miss += mpg * (1 - pp)
            pts += mpg / 48.0 * (1 - pp) * qual
            if stt in ("questionable", "doubtful", "probable"):
                q += mpg
            if reps["final"] is not None:
                miss_f += mpg * (1 - P_PLAY.get(reps["final"].get(pid, "unlisted"), 0.5))
        out[f"miss_min_{side}"] = miss
        out[f"miss_pts_{side}"] = pts
        out[f"q_min_{side}"] = q
        flip[side] = [
            [pid, team_players[tid][pid].name,
             sum(x[0] for x in team_players[tid][pid].recent) / len(team_players[tid][pid].recent),
             (team_players[tid][pid].pm / (team_players[tid][pid].mins + 600.0)) * 48.0
             if team_players[tid][pid].mins > 0 else 0.0,
             reps["dec"].get(pid, "unlisted"),
             (reps["final"] or reps["dec"]).get(pid, "unlisted")]
            for pid in cands
        ]  # fmt: skip
    out["avail_ok"] = float(all(oks) and len(oks) == 2)
    if out["avail_ok"]:
        out["flip"] = flip
    else:
        for k in ("miss_min_h", "miss_min_a", "miss_pts_h", "miss_pts_a", "q_min_h", "q_min_a"):
            out[k] = 0.0
    return out


if __name__ == "__main__":
    games, teams, players = load_tables()
    train_end = "2024-06-01"
    print(json.dumps(tune(games, teams, train_end)["grid"]["fg3"][:3], indent=1))
