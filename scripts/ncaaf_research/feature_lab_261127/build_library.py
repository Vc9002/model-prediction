"""quick-261127-3kq Task 2, steps 2-3: ladder walks (improved existing features) and the outcome-free feature library.

``walks``  re-runs v7.1's walk machinery (cfb_v71_fit.walk_combo) on Task 1's guarded copies, or V2-transformed
           copies of them, inside a lab worker that overrides every module path constant in-process and refuses a
           path outside data/research/ncaaf_lab_261127. First a reproduction walk of the selected combo, diffed
           (ratings only) against the guarded v7.1 walk copy.
``build``  writes data/research/ncaaf_lab_261127/feature_lab/library.parquet and the committed library_manifest.json.

Library rows are point in time: a game decided at T (cfb_features_v7.decision_time_for) uses only games with kickoff
+ 5 h <= T (``admitted``). Prior-game scores and prior-game v7.1 residuals are feature history read from the guarded
copies; no target-game outcome column is written, and no window-level aggregate of outcomes is computed here.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "baseline_261127"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import ncaaf_common_261127 as nc

DATA = nc.LAB_DIR / "feature_lab"
WALKS = DATA / "walks"
V2_INPUTS = DATA / "inputs_v2"
LIBRARY = DATA / "library.parquet"
OUT = REPO / "outputs" / "ncaaf" / "feature_lab_261127"
LIB_MANIFEST = OUT / "library_manifest.json"
BASELINE_MANIFEST = REPO / "outputs" / "ncaaf" / "baseline_261127" / "baseline_manifest.json"
BASELINE_RULE = HERE.parent / "baseline_261127" / "rule_baseline_261127.json"
BASELINE_PARQUET = nc.LAB_DIR / "baseline" / "baseline_predictions.parquet"
CFBD_T1 = nc.LAB_DIR / "baseline" / "cfbd"
CFBD_RANKINGS = REPO / "data" / "research" / "ncaaf_v7" / "cfbd" / "raw" / "rankings"
V71_SPEC = REPO / "outputs" / "ncaaf" / "cfb_v71_spec.json"
TEAM_GAME_EXTRA = DATA / "team_game_extra.jsonl"
PBP_AUDIT = DATA / "pbp_audit.json"

SELECTED = ("cfbd_portal", 0.5, 45.0)  # v7.1's selected walk (arm, lambda multiplier, half-life)
V1_HALF_LIVES = (15.0, 30.0, 90.0)
V2_CAPS = (21, 28, 35)
HALF_LIFE_DAYS = 45.0  # v7.1's selected half-life, reused for every in-season adjusted metric
LAM_GAMES = 4.0  # ridge strength of in-season adjusted metrics, in games of the metric's median denominator
EB_M = {"d3": 60.0, "d4": 20.0, "rz": 20.0, "o40": 20.0, "fg": 10.0}  # EB prior strength (rule-fixed)
FORM_ALPHA = 0.3  # EWMA weight on the newest prior game (N12 form)
SERIES_YEARS = 3  # N11 annual series: met in each of the prior 3 seasons held (fewer in 2017-2018; 2016 null)
UNRANKED = 30.0
PYTH_EXP = 2.37
ET = ZoneInfo("America/New_York")

# ------------------------------------------------------------------------------------------------ guarded inputs


def _baseline():
    import baseline as b  # Task 1's module: copy paths and the guarded copy reader

    return b


def load_copy(name: str) -> list[dict[str, Any]]:
    return _baseline().load_copy(name)


def copy_path(name: str) -> Path:
    return _baseline().copy_path(name)


def manifest_copy_sha(name: str) -> str:
    m = json.loads(BASELINE_MANIFEST.read_text(encoding="utf-8"))
    return str(m["prior_season_audit"]["files"][name]["copy_sha256"])


def check_inputs_against_manifest() -> dict[str, str]:
    """The guarded copies and the baseline export must match Task 1's manifest sha256s (plan precondition)."""
    m = json.loads(BASELINE_MANIFEST.read_text(encoding="utf-8"))
    out = {}
    for name, fa in m["prior_season_audit"]["files"].items():
        sha = nc.file_sha256(copy_path(name))
        if sha != fa["copy_sha256"]:
            raise nc.PriorSeasonGuardError(f"guarded copy {name} sha {sha[:12]} != manifest")
        out[name] = sha
    psha = nc.file_sha256(BASELINE_PARQUET)
    if psha != m["parquet_sha256"]:
        raise nc.PriorSeasonGuardError("baseline_predictions.parquet sha differs from the manifest")
    out["baseline_predictions.parquet"] = psha
    return out


def under_lab(path: str | Path) -> bool:
    p = Path(path).resolve()
    lab = nc.LAB_DIR.resolve()
    return p == lab or lab in p.parents


# ================================================================================================ walks
@dataclass(frozen=True)
class WalkJob:
    variant: str
    arm: str
    mult: float
    half_life: float | None
    pbp: str
    snapshot: str


def lab_walk(job: WalkJob) -> dict[str, Any]:
    """Top-level so Windows spawn workers apply every override inside their own process."""
    import cfb_v7_fit as v7
    import cfb_v71_fit as v71

    work = WALKS / job.variant
    work.mkdir(parents=True, exist_ok=True)
    v7.PBP = Path(job.pbp)
    v7.SNAPSHOT = Path(job.snapshot)
    v7.V5_ROWS = copy_path("v5_replay_rows")
    v7.CFBD_DIR = nc.INPUTS_DIR
    v7.CFBD_PRIORS = copy_path("cfbd_priors")
    v7.CFBD_LINES = copy_path("cfbd_lines")
    v7.ESPN_LINES = copy_path("espn_lines")
    v7.WORK = work
    v7.OUT = work
    v7.HOLDOUT_MARK = work / "holdout_read.json"
    v71.WORK = work
    v71.OUT = work
    v71.HOLDOUT_MARK = work / "holdout_read.json"
    for p in (
        v7.PBP,
        v7.SNAPSHOT,
        v7.V5_ROWS,
        v7.CFBD_PRIORS,
        v7.CFBD_LINES,
        v7.ESPN_LINES,
        v71.WORK,
        v7.WORK,
    ):
        if not under_lab(p):
            raise nc.PriorSeasonGuardError(f"walk input/output outside the lab dir: {p}")
    v7.V5_ROWS_SHA_PREFIX = nc.file_sha256(
        v7.V5_ROWS
    )  # the copy's own sha (checked only after the path guard)
    res = v71.walk_combo((job.arm, job.mult, job.half_life))
    res["variant"] = job.variant
    return res


def transform_points(row: dict[str, Any], kind: str, *, snapshot: bool) -> dict[str, Any]:
    """V2 input transforms. ``capN``: keep the game total, cap the score difference at N. ``ng``: garbage-filtered
    points (pbp rows only; a snapshot-only game keeps its raw score)."""
    r = dict(row)
    if kind == "ng":
        if not snapshot and r.get("off_points_ng") is not None:
            r["points_for"] = r["off_points_ng"]
        return r
    cap = float(kind.removeprefix("cap"))
    a, b = ("home_score", "away_score") if snapshot else ("points_for", "points_against")
    if r.get(a) is None or r.get(b) is None:
        return r
    tot, diff = float(r[a]) + float(r[b]), float(r[a]) - float(r[b])
    d2 = math.copysign(min(abs(diff), cap), diff)
    r[a], r[b] = (tot + d2) / 2.0, (tot - d2) / 2.0
    return r


def write_v2_inputs(kind: str) -> tuple[Path, Path, dict[str, Any]]:
    out = V2_INPUTS / kind
    pbp_rows = [transform_points(r, kind, snapshot=False) for r in load_copy("team_game_pbp")]
    snap_rows = [transform_points(r, kind, snapshot=True) for r in load_copy("history_snapshot")]
    pbp_p, snap_p = out / "team_game_pbp.jsonl", out / "history_snapshot.jsonl"
    nc.write_jsonl(pbp_p, pbp_rows)
    nc.write_jsonl(snap_p, snap_rows)
    audits = {}
    for name, p, season_key, kick in (
        ("pbp", pbp_p, "season", "kickoff_utc"),
        ("snapshot", snap_p, None, "start_utc"),
    ):
        _, a = nc.load_prior_season_jsonl(p, season_key, kick)
        if a.rows_dropped_current_season or a.rows_refused_unverifiable:
            raise nc.PriorSeasonGuardError(f"V2 copy {p} holds a row the guard drops")
        audits[f"v2_{kind}_{name}"] = a.to_json()
    return pbp_p, snap_p, audits


def walk_jobs() -> tuple[list[WalkJob], dict[str, Any]]:
    arm, mult, hl = SELECTED
    pbp, snap = str(copy_path("team_game_pbp")), str(copy_path("history_snapshot"))
    jobs = [WalkJob("repro_hl45", arm, mult, hl, pbp, snap)]
    jobs += [WalkJob(f"v1_hl{h:g}", arm, mult, h, pbp, snap) for h in V1_HALF_LIVES]
    audits: dict[str, Any] = {}
    for kind in (*(f"cap{c}" for c in V2_CAPS), "ng"):
        p, s, a = write_v2_inputs(kind)
        audits.update(a)
        jobs.append(WalkJob(f"v2_{kind}", arm, mult, hl, str(p), str(s)))
    return jobs, audits


def walk_file(variant: str, holdout: bool) -> Path:
    import cfb_v7_fit as v7

    arm, mult, hl = SELECTED
    hl_v = {"v1_hl15": 15.0, "v1_hl30": 30.0, "v1_hl90": 90.0}.get(variant, hl)
    key = v7.combo_key(mult, hl_v, arm)
    return WALKS / variant / (f"walk_{key}.holdout.jsonl" if holdout else f"walk_{key}.jsonl")


def load_walk_ratings(variant: str) -> dict[str, dict[str, Any]]:
    """Walk rows by event id, ACTUALS DROPPED at load (margin/total never kept); prior seasons only."""
    out: dict[str, dict[str, Any]] = {}
    idx = nc.kickoff_index(copy_path("v5_replay_rows"), "season", "start_utc")
    for holdout in (False, True):
        rows, audit = nc.load_prior_season_jsonl(walk_file(variant, holdout), "season", None, crosswalk=idx)
        if audit.rows_dropped_current_season or audit.rows_refused_unverifiable:
            raise nc.PriorSeasonGuardError(f"walk {variant} holds a current-season row")
        for r in rows:
            r.pop("margin", None)
            r.pop("total", None)
            out[str(r["event_id"])] = r
    return out


def project_walk(rows: dict[str, dict[str, Any]]) -> dict[str, tuple[float, float]]:
    """v7.1's pinned stage-2 and calibration applied to a walk's ratings (no refit; outcome-free)."""
    import cfb_v71_fit as v71

    spec = json.loads(V71_SPEC.read_text(encoding="utf-8"))
    called = [r for r in rows.values() if "no_call" not in r and "home_e" in r]
    mu, tot = v71.project(called, spec["stage2"])
    return {r["event_id"]: (float(mu[i]), float(tot[i])) for i, r in enumerate(called)}


def cmd_walks(args: argparse.Namespace) -> int:
    t0 = time.time()
    check_inputs_against_manifest()
    jobs, audits = walk_jobs()
    if args.only:
        jobs = [j for j in jobs if j.variant in set(args.only.split(","))]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        for res in pool.map(lab_walk, jobs):
            print(json.dumps(res), flush=True)
    # reproduction diff (ratings only; outcome-free) against the guarded v7.1 walk copies
    rep = load_walk_ratings("repro_hl45")
    ref = {str(r["event_id"]): r for r in load_copy("v71_walk") + load_copy("v71_walk_holdout")}
    worst, n = 0.0, 0
    for e, r in ref.items():
        if "home_e" not in r:
            continue
        q = rep.get(e)
        if q is None or "home_e" not in q:
            raise SystemExit(f"repro walk misses {e}")
        for side in ("home_e", "away_e"):
            for k, v in r[side].items():
                worst = max(worst, abs(float(v) - float(q[side][k])))
        n += 1
    nc.write_json(
        DATA / "walks_audit.json", {"v2_input_audits": audits, "repro_max_abs_diff": worst, "repro_n": n}
    )
    print(f"repro walk vs guarded v7.1 walk: n {n}, max abs rating diff {worst:.3g}; {time.time() - t0:.0f}s")
    if worst > 1e-9:
        raise SystemExit("reproduction walk differs from the guarded v7.1 walk")
    return 0


# ================================================================================================ library pieces
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def eb_rate(succ: float, att: float, league: float, m: float) -> float:
    """Empirical-Bayes shrink toward the league rate with prior strength ``m`` attempts."""
    return (succ + m * league) / (att + m)


def fumble_luck(recovered: float, fumbles: float) -> float:
    """Share of all fumbles in a team's games that the team recovered, minus 0.5 (0 when exactly half)."""
    return 0.0 if fumbles <= 0 else recovered / fumbles - 0.5


def pythag(pf: float, pa: float) -> float:
    if pf <= 0 and pa <= 0:
        return 0.5
    a, b = pf**PYTH_EXP, pa**PYTH_EXP
    return a / (a + b)


def ridge_ratings(
    team: np.ndarray,
    opp: np.ndarray,
    home_sign: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    n_teams: int,
    lam: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Weighted ridge y = mu + o[team] + d[opp] + h * home_sign; o and d shrunk to 0 with strength ``lam``."""
    p = 2 * n_teams + 2
    a = np.zeros((p, p))
    b = np.zeros(p)
    ok = (w > 0) & np.isfinite(y)
    team, opp, home_sign, y, w = team[ok], opp[ok], home_sign[ok], y[ok], w[ok]
    cols = np.stack(
        [team, n_teams + opp, np.full_like(team, 2 * n_teams), np.full_like(team, 2 * n_teams + 1)], 1
    )
    vals = np.stack([np.ones_like(y), np.ones_like(y), np.ones_like(y), home_sign.astype(float)], 1)
    flat = (cols[:, :, None] * p + cols[:, None, :]).reshape(-1)
    np.add.at(a.reshape(-1), flat, (w[:, None, None] * vals[:, :, None] * vals[:, None, :]).reshape(-1))
    np.add.at(b, cols.reshape(-1), (w[:, None] * y[:, None] * vals).reshape(-1))
    pen = np.full(p, lam)
    pen[2 * n_teams :] = 1e-6
    centre = np.zeros(p)
    if len(y):
        centre[2 * n_teams] = float(np.average(y, weights=w))
    beta = np.linalg.solve(a + np.diag(pen), b + pen * centre)
    return beta[:n_teams], beta[n_teams : 2 * n_teams], float(beta[2 * n_teams]), float(beta[2 * n_teams + 1])


# (name, numerator key(s), denominator key) over off_* counts of team_game_extra; rate = num / den per team-game
ADJ_METRICS: dict[str, tuple[tuple[str, ...], str]] = {
    "pass_sr": (("pass_succ_ng",), "pass_n_ng"),
    "rush_sr": (("rush_succ_ng",), "rush_n_ng"),
    "pass_ypp": (("pass_yds_ng",), "pass_n_ng"),
    "rush_ypp": (("rush_yds_ng",), "rush_n_ng"),
    "pass_expl": (("pass_expl_ng",), "pass_n_ng"),
    "rush_expl": (("rush_expl_ng",), "rush_n_ng"),
    "pass_rate": (("pass_n_ng",), "plays_ng"),
    "havoc": (("sacks", "tfl", "ints", "fum_own", "fum_lost"), "plays"),
    "stuff": (("stuffs",), "rush_n"),
    "line_yds": (("line_yds",), "rush_n"),
    "sack_rate": (("sacks",), "pass_n"),
    "epa_ng": (("epa_sum_ng",), "epa_n_ng"),
    "epa_all": (("epa_sum",), "epa_n"),
    "start_yte": (("start_yte_sum",), "start_n"),
    "punt_gross": (("punt_yds",), "punts"),
    "pts": (("points_for",), "_one"),
}
GROUP_ADJ = {
    "N1": ("pass_sr", "rush_sr", "pass_ypp", "rush_ypp", "pass_expl", "rush_expl", "pass_rate"),
    "N2": ("havoc", "stuff", "line_yds", "sack_rate"),
    "N5": ("start_yte", "punt_gross"),
    "N6": ("epa_ng", "epa_all"),
}


def metric_value(row: Mapping[str, Any], metric: str) -> tuple[float, float]:
    nums, den = ADJ_METRICS[metric]
    raw = row.get(den) if den.startswith("epa") else row.get(f"off_{den}")
    d = 1.0 if den == "_one" else float(raw or 0.0)
    if d <= 0:
        return math.nan, 0.0
    s = 0.0
    for k in nums:
        key = k if (k.startswith("epa") or k == "points_for") else f"off_{k}"
        v = row.get(key)
        if v is None:
            return math.nan, 0.0
        s += float(v)
    return s / d, d


@dataclass
class Game:
    event_id: str
    season: int
    kickoff: datetime
    home: str
    away: str
    neutral: bool
    home_pts: float | None
    away_pts: float | None
    game_class: str | None


@dataclass
class TeamSeason:
    games: int = 0
    wins: float = 0.0
    pf: float = 0.0
    pa: float = 0.0
    one_w: float = 0.0
    one_l: float = 0.0
    off: Counter[str] = field(default_factory=Counter)
    deff: Counter[str] = field(default_factory=Counter)
    take: float = 0.0
    give: float = 0.0
    exp_take: float = 0.0
    exp_give: float = 0.0
    fum_rec: float = 0.0
    fum_all: float = 0.0
    nonconf: int = 0
    opps: list[str] = field(default_factory=list)
    last_kick: datetime | None = None
    last_opp: str | None = None


EB_KEYS = ("d3_att", "d3_conv", "d4_att", "d4_conv", "trips20", "pts20", "trips40", "pts40", "pass_n", "ints")
EB_KEYS += tuple(f"fg_att_b{i}" for i in range(4)) + tuple(f"fg_make_b{i}" for i in range(4))


class LibraryState:
    """Point-in-time state advanced game by game in kickoff order; ``admit`` is called only for games with
    kickoff + 5 h <= the decision time being served."""

    def __init__(
        self,
        extra: Mapping[tuple[str, str], Mapping[str, Any]],
        v71_mu: Mapping[str, float],
        is_conf: Mapping[str, bool],
    ) -> None:
        self.extra = extra
        self.v71_mu = v71_mu
        self.is_conf = is_conf
        self.season: int | None = None
        self.ts: dict[str, TeamSeason] = defaultdict(TeamSeason)
        self.admitted_season: list[Game] = []
        self.league: Counter[str] = Counter()
        self.home_res: dict[str, list[float]] = defaultdict(list)  # V3: (sum, n) of prior home residuals
        self.form: dict[str, float] = {}
        self.form_tot: dict[str, float] = {}
        self.meet_seasons: dict[frozenset[str], set[int]] = defaultdict(set)
        self.last_kick: dict[str, datetime] = {}

    def new_season(self, season: int) -> None:
        self.season = season
        self.ts = defaultdict(TeamSeason)
        self.admitted_season = []

    def admit(self, g: Game) -> None:
        if g.season == self.season:
            self.admitted_season.append(g)
        self.meet_seasons[frozenset((g.home, g.away))].add(g.season)
        for t in (g.home, g.away):
            self.last_kick[t] = g.kickoff
        if g.home_pts is None or g.away_pts is None:
            return
        margin = g.home_pts - g.away_pts
        total = g.home_pts + g.away_pts
        mu = self.v71_mu.get(g.event_id)
        tot = self.v71_mu.get(f"{g.event_id}#tot")
        if mu is not None:
            res = margin - mu
            if not g.neutral:
                s = self.home_res.setdefault(g.home, [0.0, 0.0])
                s[0] += res
                s[1] += 1
            for t, sgn in ((g.home, 1.0), (g.away, -1.0)):
                prev = self.form.get(t)
                self.form[t] = sgn * res if prev is None else (1 - FORM_ALPHA) * prev + FORM_ALPHA * sgn * res
            if tot is not None:
                for t in (g.home, g.away):
                    prev = self.form_tot.get(t)
                    rt = total - tot
                    self.form_tot[t] = rt if prev is None else (1 - FORM_ALPHA) * prev + FORM_ALPHA * rt
        if g.season != self.season:
            return
        ex_h, ex_a = self.extra.get((g.event_id, g.home)), self.extra.get((g.event_id, g.away))
        conf = self.is_conf.get(g.event_id, False)
        for t, o, pf, pa, ex, exo in (
            (g.home, g.away, g.home_pts, g.away_pts, ex_h, ex_a),
            (g.away, g.home, g.away_pts, g.home_pts, ex_a, ex_h),
        ):
            s = self.ts[t]
            s.games += 1
            s.pf += pf
            s.pa += pa
            s.wins += 1.0 if pf > pa else (0.5 if pf == pa else 0.0)
            if abs(pf - pa) <= 8:
                s.one_w += float(pf > pa)
                s.one_l += float(pf < pa)
            s.nonconf += 0 if conf else 1
            s.opps.append(o)
            s.last_opp = o
            if ex is not None and exo is not None:
                for k in EB_KEYS:
                    s.off[k] += float(ex.get(f"off_{k}") or 0.0)
                    s.deff[k] += float(exo.get(f"off_{k}") or 0.0)
                s.give += float(ex.get("off_ints") or 0) + float(ex.get("off_fum_lost") or 0)
                s.take += float(exo.get("off_ints") or 0) + float(exo.get("off_fum_lost") or 0)
                s.fum_rec += float(ex.get("off_fum_own") or 0) + float(exo.get("off_fum_lost") or 0)
                s.fum_all += sum(
                    float(e.get(f"off_{k}") or 0) for e in (ex, exo) for k in ("fum_own", "fum_lost")
                )
                lint = self.league["ints"] / self.league["pass_n"] if self.league["pass_n"] else 0.03
                fum_t = float(ex.get("off_fum_own") or 0) + float(ex.get("off_fum_lost") or 0)
                fum_o = float(exo.get("off_fum_own") or 0) + float(exo.get("off_fum_lost") or 0)
                s.exp_give += lint * float(ex.get("off_pass_n") or 0) + 0.5 * fum_t
                s.exp_take += lint * float(exo.get("off_pass_n") or 0) + 0.5 * fum_o
        for ex in (ex_h, ex_a):
            if ex is not None:
                for k in EB_KEYS:
                    self.league[k] += float(ex.get(f"off_{k}") or 0.0)


def league_rate(league: Mapping[str, float], num: str, den: str, default: float) -> float:
    return league[num] / league[den] if league.get(den) else default


def adjusted_features(
    state: LibraryState, decision: datetime, teams: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Opponent-adjusted season-to-date ratings per metric at ``decision`` (admitted games of the season only)."""
    games = state.admitted_season
    index = {t: i for i, t in enumerate(sorted(set(teams) | {x for g in games for x in (g.home, g.away)}))}
    out: dict[str, dict[str, Any]] = {}
    rows_t, rows_o, rows_h, rows_age, rows_ex = [], [], [], [], []
    for g in games:
        age = (decision - g.kickoff).total_seconds() / 86400.0
        for t, o, sign in ((g.home, g.away, 1), (g.away, g.home, -1)):
            ex = state.extra.get((g.event_id, t))
            if ex is None:
                ex = (
                    {"points_for": g.home_pts if t == g.home else g.away_pts}
                    if g.home_pts is not None
                    else None
                )
            if ex is None:
                continue
            rows_t.append(index[t])
            rows_o.append(index[o])
            rows_h.append(0 if g.neutral else sign)
            rows_age.append(age)
            rows_ex.append(ex)
    n = len(index)
    team = np.asarray(rows_t, dtype=np.int64)
    opp = np.asarray(rows_o, dtype=np.int64)
    hs = np.asarray(rows_h, dtype=float)
    decay = 0.5 ** (np.asarray(rows_age, dtype=float) / HALF_LIFE_DAYS)
    for metric in ADJ_METRICS:
        vals = [metric_value(ex, metric) for ex in rows_ex]
        y = np.asarray([v for v, _ in vals], dtype=float)
        d = np.asarray([dd for _, dd in vals], dtype=float)
        if not len(y) or not np.isfinite(y).any():
            # no admitted game this season yet: every team sits at the league level (no evidence, not missing)
            out[metric] = {"o": {}, "d": {}, "mu": 0.0, "h": 0.0, "n": {}}
            continue
        med = float(np.median(d[d > 0])) if (d > 0).any() else 1.0
        w = decay * d / med
        o, dd, mu, h = ridge_ratings(team, opp, hs, y, w, n, LAM_GAMES)
        cnt = Counter(t for t, ok in zip(rows_t, np.isfinite(y), strict=True) if ok)
        inv = {i: t for t, i in index.items()}
        out[metric] = {
            "o": {inv[i]: float(o[i]) for i in range(n)},
            "d": {inv[i]: float(dd[i]) for i in range(n)},
            "mu": mu,
            "h": h,
            "n": {inv[i]: cnt.get(i, 0) for i in range(n)},
        }
    return out


def matchup(adj: Mapping[str, Any], metric: str, home: str, away: str, neutral: bool) -> tuple[float, float]:
    """(home minus away, sum) of the team terms of one adjusted metric, relative to the league level (the league mean
    and home term are constants v7.1 already carries; a team with no admitted game sits at 0)."""
    m = adj[metric]
    he = m["o"].get(home, 0.0) + m["d"].get(away, 0.0)
    ae = m["o"].get(away, 0.0) + m["d"].get(home, 0.0)
    return he - ae, he + ae


def eb_side(
    state: LibraryState, t: str, num: str, den: str, league: float, m: float, *, defence: bool
) -> float:
    s = state.ts.get(t)
    c = (s.deff if defence else s.off) if s is not None else Counter()
    return eb_rate(c[num], c[den], league, m) - league


# ------------------------------------------------------------------------------------------------ row builder
@dataclass
class Context:
    """Outcome-free per-season lookups."""

    venues: Mapping[str, tuple[float, float, str | None]]  # event -> (lat, lon, tz)
    team_home: Mapping[str, tuple[float, float, str | None]]  # team -> home venue (lat, lon, tz)
    sp: Mapping[tuple[int, str], Mapping[str, Any]]  # (season, team) -> cfbd prior row
    polls: Mapping[tuple[int, int], Mapping[str, float]]  # (season, week) -> team -> AP rank
    tenure: Mapping[tuple[int, str], tuple[float, float]]  # (season, team) -> (tenure years, first year flag)
    prev_rating: Mapping[int, Mapping[str, float]]  # season -> team -> prior-season final net points rating
    fbs_teams: frozenset[
        tuple[int, str]
    ]  # (season, team) playing any FBS-FBS game that season (schedule only)
    fcs_conf_tier: Mapping[int, Mapping[str, float]]  # season -> team -> conference mean prior-season rating
    next_opp: Mapping[tuple[str, str], str | None]  # (event, team) -> next regular-season opponent
    walk_mu: Mapping[str, Mapping[str, tuple[float, float]]]  # variant -> event -> (mu, tot)
    v71_side: Mapping[str, Mapping[str, Any]]  # event -> v7.1 walk row (home_e/away_e)


def poll_rank(ctx: Context, season: int, week: int, team: str) -> float:
    wk = max(1, week - 1)
    for w in range(wk, 0, -1):
        poll = ctx.polls.get((season, w))
        if poll is not None:
            return float(poll.get(team, UNRANKED))
    return UNRANKED


def build_row(
    state: LibraryState, adj: Mapping[str, Any], cg: Mapping[str, Any], ctx: Context
) -> dict[str, Any]:
    """Every feature of one cohort game at its decision time. Uses only ``state`` (admitted games) and outcome-free
    context; the game's own score is never read."""
    e, h, a, neutral = cg["event_id"], cg["home_id"], cg["away_id"], bool(cg["neutral"])
    season, week = int(cg["season"]), int(cg["week"])
    kick: datetime = cg["kickoff"]
    post = bool(cg["postseason"])
    f: dict[str, Any] = {}
    # N1 / N2 / N5 / N6: opponent-adjusted season-to-date rates
    for grp, metrics in GROUP_ADJ.items():
        for m in metrics:
            s, t = matchup(adj, m, h, a, neutral)
            f[f"{grp}__{m}__s"], f[f"{grp}__{m}__t"] = s, t
    # N3 situational conversion, scoring-opportunity points (EB-shrunk, raw season to date)
    lg = state.league
    for key, num, den, m, dflt in (
        ("d3", "d3_conv", "d3_att", EB_M["d3"], 0.4),
        ("d4", "d4_conv", "d4_att", EB_M["d4"], 0.5),
        ("rz", "pts20", "trips20", EB_M["rz"], 4.8),
        ("o40", "pts40", "trips40", EB_M["o40"], 4.0),
    ):
        L = league_rate(lg, num, den, dflt)
        oh, oa = (
            eb_side(state, h, num, den, L, m, defence=False),
            eb_side(state, a, num, den, L, m, defence=False),
        )
        dh, da = (
            eb_side(state, h, num, den, L, m, defence=True),
            eb_side(state, a, num, den, L, m, defence=True),
        )
        f[f"N3__{key}__s"] = (oh + da) - (oa + dh)
        f[f"N3__{key}__t"] = oh + da + oa + dh
    # N5 field goals by distance bucket (kicking team only)
    for b in range(4):
        L = league_rate(lg, f"fg_make_b{b}", f"fg_att_b{b}", 0.75)
        fh = eb_side(state, h, f"fg_make_b{b}", f"fg_att_b{b}", L, EB_M["fg"], defence=False)
        fa = eb_side(state, a, f"fg_make_b{b}", f"fg_att_b{b}", L, EB_M["fg"], defence=False)
        f[f"N5__fg_b{b}__s"], f[f"N5__fg_b{b}__t"] = fh - fa, fh + fa
    # N4 luck
    lk: dict[str, dict[str, float]] = {}
    for t in (h, a):
        s = state.ts.get(t)
        if s is None or s.games == 0:
            lk[t] = {"fum": 0.0, "to": 0.0, "pyth": 0.0, "one": 0.0}
            continue
        lk[t] = {
            "fum": fumble_luck(s.fum_rec, s.fum_all),
            "to": ((s.take - s.give) - (s.exp_take - s.exp_give)) / s.games,
            "pyth": s.wins / s.games - pythag(s.pf, s.pa),
            "one": (s.one_w - s.one_l) / s.games,
        }
    for k in ("fum", "to", "pyth", "one"):
        f[f"N4__{k}__s"], f[f"N4__{k}__t"] = lk[h][k] - lk[a][k], lk[h][k] + lk[a][k]
    # N7 schedule: rest, byes, travel, time zone, kickoff local hour
    rest = {}
    for t in (h, a):
        lk_ = state.last_kick.get(t)
        rest[t] = None if lk_ is None else (kick - lk_).total_seconds() / 86400.0
    ven = ctx.venues.get(e)
    hh, ah = ctx.team_home.get(h), ctx.team_home.get(a)
    if ven is None and not neutral and hh is not None:
        ven = hh  # a true home game is played at the home team's venue
    for t, loc, tag in ((h, hh, "h"), (a, ah, "a")):
        r = rest[t]  # None only before a team's first game in the data; > 60 days = season opener
        f[f"N7__rest_{tag}__x"] = math.nan if r is None else min(r, 21.0)
        f[f"N7__bye_{tag}__x"] = math.nan if r is None else float(13 <= r <= 60)
        f[f"N7__short_{tag}__x"] = math.nan if r is None else float(r <= 5)
        f[f"N7__opener_{tag}__x"] = math.nan if r is None else float(r > 60)
        if ven is not None and loc is not None:
            f[f"N7__travel_{tag}__x"] = haversine_km(loc[0], loc[1], ven[0], ven[1]) / 1000.0
            f[f"N7__tz_{tag}__x"] = round((ven[1] - loc[1]) / 15.0)
        else:
            f[f"N7__travel_{tag}__x"] = math.nan
            f[f"N7__tz_{tag}__x"] = math.nan
    tzname = ven[2] if ven is not None and ven[2] else None
    try:
        local = kick.astimezone(ZoneInfo(tzname)) if tzname else kick.astimezone(ET)
    except Exception:  # noqa: BLE001 - an unknown tz string falls back to Eastern
        local = kick.astimezone(ET)
    f["N7__kick_hour__x"] = local.hour + local.minute / 60.0
    f["N7__no_venue__x"] = float(ven is None)
    # N9 prior-season SP+ and preseason polls (CFBD, current-revised)
    early = float(week <= 4 and not post)
    sph, spa = ctx.sp.get((season, h), {}), ctx.sp.get((season, a), {})

    def g(row: Mapping[str, Any], k: str) -> float:
        v = row.get(k)
        return math.nan if v is None else float(v)

    def rk(row: Mapping[str, Any], k: str) -> float:
        v = row.get(k)
        return UNRANKED if v in (None, 0) else float(v)

    fcs_game = bool(cg["is_fcs"])
    if (
        fcs_game
    ):  # SP+ and preseason polls are FBS-only: undefined for an FCS side, so 0 plus V4/is_fcs carry it
        sph = spa = {
            "sp_prev_season_rating": 0.0,
            "sp_prev_season_offense": 0.0,
            "sp_prev_season_defense": 0.0,
        }
    f["N9__fcs_game__x"] = float(fcs_game)
    f["N9__sp__s"] = g(sph, "sp_prev_season_rating") - g(spa, "sp_prev_season_rating")
    f["N9__sp_early__s"] = f["N9__sp__s"] * early
    f["N9__sp_off__t"] = g(sph, "sp_prev_season_offense") + g(spa, "sp_prev_season_offense")
    f["N9__sp_def__t"] = g(sph, "sp_prev_season_defense") + g(spa, "sp_prev_season_defense")
    f["N9__sp_early__t"] = (f["N9__sp_off__t"] - f["N9__sp_def__t"]) * early
    f["N9__ap__s"] = rk(spa, "preseason_ap_rank") - rk(sph, "preseason_ap_rank")
    f["N9__coaches__s"] = rk(spa, "preseason_coaches_rank") - rk(sph, "preseason_coaches_rank")
    f["N9__ap_early__s"] = f["N9__ap__s"] * early
    # N10 coach tenure (identity and years before the target season only)
    th, ta = ctx.tenure.get((season, h)), ctx.tenure.get((season, a))
    if fcs_game:  # CFBD coaches cover FBS programmes; the FCS side gets no tenure term
        th = ta = (0.0, 0.0)
    f["N10__tenure__s"] = math.nan if th is None or ta is None else min(th[0], 10) - min(ta[0], 10)
    f["N10__first_year__s"] = math.nan if th is None or ta is None else th[1] - ta[1]
    # N11 rivalry and motivation
    held = [y for y in range(season - SERIES_YEARS, season) if y >= 2016]
    met = state.meet_seasons.get(frozenset((h, a)), set())
    f["N11__series__s"] = math.nan if not held else float(all(y in met for y in held))
    for t, tag in ((h, "h"), (a, "a")):
        s = state.ts.get(t)
        wins = 0.0 if s is None else s.wins
        f[f"N11__bowl_stake_{tag}__x"] = float(not post and abs(wins - 5.0) < 1e-9)
        nxt = None if post else ctx.next_opp.get((e, t))  # advance-schedule next game only (never a result)
        f[f"N11__lookahead_{tag}__x"] = (
            0.0 if nxt is None else float(poll_rank(ctx, season, week, nxt) < UNRANKED)
        )
        prev = None if s is None else s.last_opp
        f[f"N11__letdown_{tag}__x"] = (
            0.0 if prev is None else float(poll_rank(ctx, season, week, prev) < UNRANKED)
        )
    # N12 form, SOS, connectivity
    pts = adj["pts"]
    for t, tag in ((h, "h"), (a, "a")):
        s = state.ts.get(t)
        f[f"N12__form_{tag}__x"] = state.form.get(t, 0.0)  # no prior cohort game: 0 plus the indicator
        f[f"N12__form_tot_{tag}__x"] = state.form_tot.get(t, 0.0)
        f[f"N12__form_none_{tag}__x"] = float(t not in state.form)
        f[f"N12__no_games_{tag}__x"] = float(s is None or not s.opps)
        if s is None or not s.opps:
            f[f"N12__sos_{tag}__x"] = 0.0
            f[f"N12__nonconf_{tag}__x"] = 0.0
        else:
            f[f"N12__sos_{tag}__x"] = statistics.fmean(
                pts["o"].get(o, 0.0) - pts["d"].get(o, 0.0) for o in s.opps
            )
            f[f"N12__nonconf_{tag}__x"] = s.nonconf / len(s.opps)
    # V1 / V2 alternate walks: implied mu (tot) minus v7.1's
    base_mu, base_tot = cg["v71_mu"], cg["v71_tot"]
    for variant, by_e in ctx.walk_mu.items():
        fam = "V1" if variant.startswith("v1_") else "V2"
        tag = variant.split("_", 1)[1]
        v = by_e.get(e)
        f[f"{fam}__{tag}__s"] = math.nan if v is None else v[0] - base_mu
        f[f"{fam}__{tag}__t"] = math.nan if v is None else v[1] - base_tot
    # V3 per-team home edge (EB-shrunk prior home residuals vs v7.1), k in {10, 25}
    s3 = state.home_res.get(h, [0.0, 0.0])
    for k in (10, 25):
        f[f"V3__k{k}__s"] = 0.0 if neutral else s3[0] / (s3[1] + k)
    # V4 FCS handling: each FCS side's prior-season rating percentile and conference tier (FBS sides add 0)
    fcs = bool(cg["is_fcs"])
    pr = ctx.prev_rating.get(season, {})
    tier = ctx.fcs_conf_tier.get(season, {})
    parts: dict[str, list[float]] = {"strength": [0.0, 0.0], "tier": [0.0, 0.0], "missing": [0.0, 0.0]}
    for j, t in enumerate((h, a)):
        if not fcs or (season, t) in ctx.fbs_teams:
            continue
        st_, ti = pr.get(t), tier.get(t)
        parts["strength"][j] = math.nan if st_ is None else st_
        parts["tier"][j] = math.nan if ti is None else ti
        parts["missing"][j] = float(st_ is None)
    for k, (vh, va) in parts.items():
        f[f"V4__fcs_{k}__s"] = vh - va
        f[f"V4__fcs_{k}__t"] = vh + va
    # V5 week-dependent margin calibration: v7.1 mu times week bucket
    bucket = "post" if post else ("w0_4" if week <= 4 else ("w5_9" if week <= 9 else "w10p"))
    for bk in ("w0_4", "w5_9", "w10p", "post"):
        f[f"V5__mu_{bk}__s"] = base_mu * float(bucket == bk)
    # V7 multiplicative total: pace times points per drive from the v7.1 walk ratings
    w = ctx.v71_side.get(e, {})
    he, ae = w.get("home_e"), w.get("away_e")
    if he and ae:
        plays = float(he["plays"]) + float(ae["plays"])
        f["V7__ppd_h_x_plays__t"] = float(he["ppd"]) * plays
        f["V7__ppd_a_x_plays__t"] = float(ae["ppd"]) * plays
        f["V7__ppd_sum_x_plays__t"] = (float(he["ppd"]) + float(ae["ppd"])) * plays
    else:
        f["V7__ppd_h_x_plays__t"] = f["V7__ppd_a_x_plays__t"] = f["V7__ppd_sum_x_plays__t"] = math.nan
    return f


def iter_library(
    games: Sequence[Game], cohort: Sequence[Mapping[str, Any]], state: LibraryState, ctx: Context
) -> Iterable[dict[str, Any]]:
    """Walk cohort games in decision order; admit schedule games strictly by kickoff + 5 h <= decision."""
    from model_prediction.features.cfb_features_v7 import admitted

    order = sorted(cohort, key=lambda r: (r["decision"], r["event_id"]))
    gi = 0
    games = sorted(games, key=lambda g: (g.kickoff, g.event_id))
    i = 0
    while i < len(order):
        dec = order[i]["decision"]
        season = int(order[i]["season"])
        group = []
        while i < len(order) and order[i]["decision"] == dec and int(order[i]["season"]) == season:
            group.append(order[i])
            i += 1
        if state.season != season:
            state.new_season(season)
            for g in games[:gi]:
                if g.season == season:
                    state.admitted_season.append(g)
        while gi < len(games) and admitted(games[gi].kickoff, dec):
            state.admit(games[gi])
            gi += 1
        teams = sorted({x for r in group for x in (r["home_id"], r["away_id"])})
        adj = adjusted_features(state, dec, teams)
        for cg in group:
            yield {"event_id": cg["event_id"], **build_row(state, adj, cg, ctx)}


# ================================================================================================ build
GROUPS = (
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V7",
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
)


def load_schedule() -> tuple[list[Game], dict[str, Any]]:
    """Every prior-season game of the guarded history snapshot copy (scores are feature history only)."""
    from model_prediction.domain import parse_utc

    rows = load_copy("history_snapshot")
    out = []
    for s in rows:
        if s.get("is_forfeit"):
            continue
        kick = parse_utc(s["start_utc"])
        out.append(
            Game(
                event_id=str(s["event_id"]),
                season=nc.season_of(kick),
                kickoff=kick,
                home=str(s["home_id"]),
                away=str(s["away_id"]),
                neutral=bool(s.get("neutral")),
                home_pts=None if s.get("home_score") is None else float(s["home_score"]),
                away_pts=None if s.get("away_score") is None else float(s["away_score"]),
                game_class=s.get("game_class"),
            )
        )
    return out, {"history_snapshot_rows": len(rows)}


GAMES_WHITELIST = (
    "id",
    "season",
    "week",
    "seasonType",
    "startDate",
    "neutralSite",
    "conferenceGame",
    "venueId",
    "homeId",
    "awayId",
    "homeConference",
    "awayConference",
    "homeClassification",
    "awayClassification",
)


def load_cfbd_games() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Task 1's CFBD games payloads, projected to a non-score whitelist through the guarded iterator."""
    out: list[dict[str, Any]] = []
    audits: dict[str, Any] = {}
    for p in sorted((CFBD_T1 / "games").glob("*.json")):
        if p.name.endswith(".meta.json"):
            continue
        recs = json.loads(p.read_text(encoding="utf-8"))
        audit = nc.LoadAudit(path=str(p), sha256=nc.file_sha256(p), season_source="field")
        proj = ({k: r.get(k) for k in GAMES_WHITELIST} for r in recs)
        out.extend(nc.iter_prior_season(proj, audit, "season", "startDate", event_key="id"))
        audits[f"cfbd_games_{p.name[:24]}"] = audit.to_json()
    return out, audits


def cfbd_team_map() -> dict[str, str]:
    """CFBD team id -> ESPN team id, from the guarded CFBD priors and the matched CFBD line rows."""
    m: dict[str, str] = {}
    for r in load_copy("cfbd_priors"):
        if r.get("cfbd_team_id") is not None and r.get("espn_team_id"):
            m[str(r["cfbd_team_id"])] = str(r["espn_team_id"])
    return m


def cfbd_event_map(games_by_espn: Mapping[str, Game], team_map: Mapping[str, str]) -> dict[str, str]:
    """CFBD game id -> ESPN event id, from matched line rows, then by (date, mapped teams)."""
    out: dict[str, str] = {}
    for r in load_copy("cfbd_lines"):
        e = r.get("espn_event_id")
        if e and str(r.get("espn_match_status", "")).startswith("MATCHED"):
            out[str(r["cfbd_game_id"])] = str(e)
    return out


def build_context(
    games: Sequence[Game], cohort: Sequence[Mapping[str, Any]]
) -> tuple[Context, dict[str, Any], dict[str, Any]]:
    audits: dict[str, Any] = {}
    stats: dict[str, Any] = {}
    team_map = cfbd_team_map()
    by_e = {g.event_id: g for g in games}
    ev_map = cfbd_event_map(by_e, team_map)
    cgames, ga = load_cfbd_games()
    audits.update(ga)
    vfile = next(p for p in (CFBD_T1 / "venues").glob("*.json") if not p.name.endswith(".meta.json"))
    venues_raw = {str(v["id"]): v for v in json.loads(vfile.read_text(encoding="utf-8"))}
    # extend the team map from CFBD games matched to ESPN events (home/away orientation from the ESPN event)
    for cgm in cgames:
        e = ev_map.get(str(cgm["id"]))
        g = by_e.get(e) if e else None
        if g is None:
            continue
        team_map.setdefault(str(cgm["homeId"]), g.home)
        team_map.setdefault(str(cgm["awayId"]), g.away)
    # second pass: match unmatched CFBD games by Eastern date and mapped team ids
    by_key: dict[tuple[str, str, str], str] = {}
    for g in games:
        by_key[(nc.eastern_date(g.kickoff), g.home, g.away)] = g.event_id
    venues: dict[str, tuple[float, float, str | None]] = {}
    conf: dict[tuple[int, str], str] = {}
    home_votes: dict[str, Counter[str]] = defaultdict(Counter)
    matched = 0
    for cgm in cgames:
        e = ev_map.get(str(cgm["id"]))
        h, a = team_map.get(str(cgm["homeId"])), team_map.get(str(cgm["awayId"]))
        if e is None and h and a:
            e = by_key.get((nc.eastern_date(cgm["startDate"]), h, a))
        for tid, cname in ((h, cgm.get("homeConference")), (a, cgm.get("awayConference"))):
            if tid and cname:
                conf[(int(cgm["season"]), tid)] = str(cname)
        v = venues_raw.get(str(cgm.get("venueId")))
        if v is None or v.get("latitude") is None or v.get("longitude") is None:
            continue
        loc = (float(v["latitude"]), float(v["longitude"]), v.get("timezone"))
        if e is not None:
            venues[e] = loc
            matched += 1
        if h and not cgm.get("neutralSite"):
            home_votes[h][str(cgm["venueId"])] += 1
    team_home = {}
    for t, c in home_votes.items():
        vid = c.most_common(1)[0][0]
        v = venues_raw[vid]
        team_home[t] = (float(v["latitude"]), float(v["longitude"]), v.get("timezone"))
    stats["venue_events"] = len(venues)
    stats["teams_with_home_venue"] = len(team_home)
    # CFBD priors (N9)
    sp = {
        (int(r["season"]), str(r["espn_team_id"])): r
        for r in load_copy("cfbd_priors")
        if r.get("espn_team_id")
    }
    # weekly AP polls (N11), seasons 2016-2025 only; ranks only
    polls: dict[tuple[int, int], dict[str, float]] = {}
    for season in range(2016, 2026):
        files = [p for p in CFBD_RANKINGS.glob(f"year-{season}_*.json") if not p.name.endswith(".meta.json")]
        if not files:
            continue
        p = files[0]
        audit = nc.LoadAudit(path=str(p), sha256=nc.file_sha256(p), season_source="filename")
        audit.rows_read = audit.rows_kept = 1
        audit.max_season_kept = season
        audit.max_kickoff_kept = f"{season + 1}-01-31T00:00:00Z"
        audits[f"cfbd_rankings_{season}"] = audit.to_json()
        for wk in json.loads(p.read_text(encoding="utf-8")):
            if wk.get("seasonType") != "regular":
                continue
            for poll in wk.get("polls") or []:
                if poll.get("poll") != "AP Top 25":
                    continue
                polls[(season, int(wk["week"]))] = {
                    team_map[str(r["teamId"])]: float(r["rank"])
                    for r in poll.get("ranks") or []
                    if str(r.get("teamId")) in team_map
                }
    # coach tenure (N10): identity and years strictly before the target season
    cfile = next(p for p in (CFBD_T1 / "coaches").glob("*.json") if not p.name.endswith(".meta.json"))
    coaches = json.loads(cfile.read_text(encoding="utf-8"))
    tenure: dict[tuple[int, str], tuple[float, float]] = {}
    for c in coaches:
        by_team: dict[str, set[int]] = defaultdict(set)
        for s in c.get("seasons") or []:
            tid = team_map.get(str(s.get("teamId")))
            if tid and s.get("year") is not None:
                by_team[tid].add(int(s["year"]))
        for tid, years in by_team.items():
            for y in years:
                if not 2016 <= y <= 2025:
                    continue
                k = 0
                while (y - k - 1) in years:
                    k += 1
                cur = tenure.get((y, tid))
                if cur is None or k > cur[0]:
                    tenure[(y, tid)] = (float(k), float(k == 0))
    audits["cfbd_coaches"] = {
        "path": str(cfile),
        "sha256": nc.file_sha256(cfile),
        "rows_read": len(coaches),
        "rows_kept": len(coaches),
        "rows_dropped_current_season": 0,
        "max_season_kept": 2025,
        "max_kickoff_kept": "2026-01-31T00:00:00Z",
        "note": "only (coach, team, year) identity for years 2016-2025 is read; W/L/SRS fields are never read",
    }
    # prior-season final net points ratings (V4) and FCS conference tiers
    by_season: dict[int, list[Game]] = defaultdict(list)
    for g in games:
        by_season[g.season].append(g)
    prev_rating: dict[int, dict[str, float]] = {}
    tiers: dict[int, dict[str, float]] = {}
    for season in range(2017, 2026):
        gs = [g for g in by_season.get(season - 1, []) if g.home_pts is not None]
        teams = sorted({x for g in gs for x in (g.home, g.away)})
        idx = {t: i for i, t in enumerate(teams)}
        tt, oo, hh, yy = [], [], [], []
        for g in gs:
            for t, o, sg, pf in ((g.home, g.away, 1, g.home_pts), (g.away, g.home, -1, g.away_pts)):
                tt.append(idx[t])
                oo.append(idx[o])
                hh.append(0 if g.neutral else sg)
                yy.append(pf)
        o_, d_, _, _ = ridge_ratings(
            np.asarray(tt),
            np.asarray(oo),
            np.asarray(hh, float),
            np.asarray(yy, float),
            np.ones(len(yy)),
            len(teams),
            1.0,
        )
        net = {t: float(o_[i] - d_[i]) for t, i in idx.items()}
        vals = sorted(net.values())
        prev_rating[season] = {
            t: float(np.searchsorted(vals, v) / max(1, len(vals) - 1)) for t, v in net.items()
        }
        members: dict[str, list[float]] = defaultdict(list)
        for (ys, t), cn in conf.items():
            if ys == season - 1 and t in prev_rating[season]:
                members[cn].append(prev_rating[season][t])
        tiers[season] = {
            t: statistics.fmean(members[cn])
            for (ys, t), cn in conf.items()
            if ys == season - 1 and members.get(cn)
        }
    next_opp, adv_stats = advance_next_opponents(games, postseason_ids())
    stats["advance_schedule"] = adv_stats
    # alternate walks
    walk_mu = {}
    for variant in (*(f"v1_hl{h:g}" for h in V1_HALF_LIVES), *(f"v2_cap{c}" for c in V2_CAPS), "v2_ng"):
        walk_mu[variant] = project_walk(load_walk_ratings(variant))
    v71_side = {str(r["event_id"]): r for r in load_copy("v71_walk") + load_copy("v71_walk_holdout")}
    for r in v71_side.values():
        r.pop("margin", None)
        r.pop("total", None)
    ctx = Context(
        venues=venues,
        team_home=team_home,
        sp=sp,
        polls=polls,
        tenure=tenure,
        prev_rating=prev_rating,
        fbs_teams=frozenset(
            (g.season, t) for g in games if g.game_class == "FBS-FBS" for t in (g.home, g.away)
        ),
        fcs_conf_tier=tiers,
        next_opp=next_opp,
        walk_mu=walk_mu,
        v71_side=v71_side,
    )
    stats["cfbd_games_matched_to_venue"] = matched
    stats["poll_weeks"] = len(polls)
    stats["tenure_rows"] = len(tenure)
    return ctx, audits, stats


FULL_SLATE_GAMES = 25  # a "full slate" date holds at least this many schedule games


def postseason_ids() -> set[str]:
    """Events ESPN types as postseason (raw pbp header), from the guarded team_game_extra rows."""
    rows = nc.load_prior_season_jsonl(TEAM_GAME_EXTRA, "season", "kickoff_utc")[0]
    return {str(r["event_id"]) for r in rows if r.get("postseason")}


def advance_next_opponents(
    games: Sequence[Game], post_ids: set[str]
) -> tuple[dict[tuple[str, str], str | None], dict[str, Any]]:
    """(event, team) -> the team's next game ON THE ADVANCE SCHEDULE. Conference title games, bowls and anything after
    a season's last full-slate date exist only because of results, so they never count as a next game (a team's
    last advance-schedule game gets None, which the library writes as 0)."""
    per_date: Counter[tuple[int, str]] = Counter((g.season, nc.eastern_date(g.kickoff)) for g in games)
    last_full: dict[int, str] = {}
    for (season, d), n in per_date.items():
        if n >= FULL_SLATE_GAMES and d > last_full.get(season, ""):
            last_full[season] = d

    def advance(g: Game) -> bool:
        if g.event_id in post_ids:
            return False
        ed = nc.eastern_date(g.kickoff)
        if ed[5:7] == "01" or (ed[5:7] == "12" and int(ed[8:10]) >= 14):
            return False
        return ed <= last_full.get(g.season, "0000")

    out: dict[tuple[str, str], str | None] = {}
    team_games: dict[tuple[int, str], list[Game]] = defaultdict(list)
    for g in sorted(games, key=lambda x: x.kickoff):
        if advance(g):
            for t in (g.home, g.away):
                team_games[(g.season, t)].append(g)
    for (_, t), lst in team_games.items():
        for i, g in enumerate(lst):
            nxt = lst[i + 1] if i + 1 < len(lst) else None
            out[(g.event_id, t)] = None if nxt is None else (nxt.away if nxt.home == t else nxt.home)
    excluded = Counter(g.season for g in games if not advance(g))
    return out, {
        "last_full_slate_date": last_full,
        "excluded_games_per_season": dict(sorted(excluded.items())),
    }


def load_cohort() -> tuple[list[dict[str, Any]], dict[str, float], dict[str, bool]]:
    import pandas as pd

    from model_prediction.domain import parse_utc
    from model_prediction.features.cfb_features_v7 import decision_time_for

    df = pd.read_parquet(BASELINE_PARQUET)
    _baseline().assert_outcome_free(df.columns)
    v71_mu: dict[str, float] = {}
    for r in df.itertuples():
        if r.v71_mu == r.v71_mu:
            v71_mu[str(r.event_id)] = float(r.v71_mu)
            v71_mu[f"{r.event_id}#tot"] = float(r.v71_tot)
    is_conf = {str(r["event_id"]): bool(r.get("is_conf")) for r in load_copy("v5_replay_rows")}
    pbp_post: dict[str, bool] = {}
    for r in nc.load_prior_season_jsonl(TEAM_GAME_EXTRA, "season", "kickoff_utc")[0]:
        pbp_post[str(r["event_id"])] = bool(r["postseason"])
    cohort = []
    for r in df.to_dict("records"):
        if r["v71_mu"] != r["v71_mu"]:
            continue  # a v7.1 no-call is never scored
        kick = parse_utc(r["start_utc"])
        e = str(r["event_id"])
        post = pbp_post.get(e)
        if post is None:  # no raw pbp: Eastern date on/after Dec 14 or in January
            ed = nc.eastern_date(kick)
            post = ed[5:7] == "01" or (ed[5:7] == "12" and int(ed[8:10]) >= 14)
        cohort.append(
            {
                **{
                    k: r[k] for k in ("event_id", "season", "week", "home_id", "away_id", "neutral", "is_fcs")
                },
                "event_id": e,
                "kickoff": kick,
                "decision": decision_time_for(kick),
                "postseason": bool(post),
                "game_class": r.get("game_class"),
                "v71_mu": float(r["v71_mu"]),
                "v71_tot": float(r["v71_tot"]),
            }
        )
    return cohort, v71_mu, is_conf


def coverage_decisions(df: Any, bounds: Mapping[str, Any]) -> dict[str, Any]:
    """Pre-pin coverage rule (null rates only). A row is covered by a group when a majority of the group's feature
    columns are non-null (the rest is train-mean imputed with a missing indicator). A group covering fewer than 90%
    of cohort games in some train-window season is fit on its passing train seasons only (K unchanged); with no
    passing train season it is dropped and K falls. N8 is dropped (no data before 2022)."""
    train = df[df["window"] == "train"]
    out: dict[str, Any] = {
        "N8": {
            "decision": "DROPPED",
            "reason": "qb_starters holds 2022+ only; raw plays carry "
            "no athlete ids; 0% coverage in train seasons 2016-2021",
        }
    }
    for grp in GROUPS:
        cols = [c for c in df.columns if c.startswith(f"{grp}__")]
        per = {}
        for season, sub in train.groupby("season"):
            ok = (sub[cols].notna().mean(axis=1) > 0.5).mean() if cols else 0.0
            per[int(season)] = round(float(ok), 4)
        failing = [s for s, v in per.items() if v < 0.90]
        out[grp] = {
            "train_season_coverage": per,
            "decision": "KEEP"
            if not failing
            else ("DROPPED" if len(failing) == len(per) else "RESTRICT_TO_PASSING_SEASONS"),
            "failing_train_seasons": failing,
        }
    return out


def cmd_build(_: argparse.Namespace) -> int:
    import pandas as pd

    t0 = time.time()
    in_sha = check_inputs_against_manifest()
    bounds = json.loads(BASELINE_RULE.read_text(encoding="utf-8"))["split"]
    extra_rows, extra_audit = nc.load_prior_season_jsonl(TEAM_GAME_EXTRA, "season", "kickoff_utc")
    extra = {(str(r["event_id"]), str(r["team_id"])): r for r in extra_rows}
    games, _ = load_schedule()
    cohort, v71_mu, is_conf = load_cohort()
    ctx, audits, stats = build_context(games, cohort)
    state = LibraryState(extra, v71_mu, is_conf)
    rows = list(iter_library(games, cohort, state, ctx))
    df = pd.DataFrame(rows)
    meta = pd.DataFrame(
        [
            {
                "event_id": c["event_id"],
                "season": int(c["season"]),
                "week": int(c["week"]),
                "eastern_date": nc.eastern_date(c["kickoff"]),
                "postseason": c["postseason"],
            }
            for c in cohort
        ]
    )
    df = meta.merge(df, on="event_id", how="inner")
    df["window"] = [nc.window_of(d, bounds) for d in df["eastern_date"]]
    bad = {"margin", "total", "home_score", "away_score", "points_for", "points_against"} & set(df.columns)
    if bad:
        raise nc.PriorSeasonGuardError(f"library holds outcome columns {bad}")
    df = df.sort_values(["eastern_date", "event_id"]).reset_index(drop=True)
    df.to_parquet(LIBRARY, index=False)
    cov = coverage_decisions(df, bounds)
    pbp_audit = json.loads(PBP_AUDIT.read_text(encoding="utf-8"))
    walks_audit = json.loads((DATA / "walks_audit.json").read_text(encoding="utf-8"))
    files = {
        **{k: {kk: v for kk, v in a.items() if kk != "unknown_types"} for k, a in pbp_audit["files"].items()},
        **walks_audit["v2_input_audits"],
        **audits,
        "team_game_extra": extra_audit.to_json(),
    }
    m = json.loads(BASELINE_MANIFEST.read_text(encoding="utf-8"))
    for k, a in m["prior_season_audit"]["files"].items():
        files[f"guarded_copy_{k}"] = {
            "copy_sha256": a["copy_sha256"],
            "max_season_kept": a["max_season_kept"],
            "max_kickoff_kept": a["max_kickoff_kept"],
            "rows_dropped_current_season": a["rows_dropped_current_season"],
        }
    feats = [c for c in df.columns if "__" in c]
    manifest = {
        "id": "ncaaf-feature-lab-library-261127",
        "as_of_utc": datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z"),
        "library": str(LIBRARY.relative_to(REPO).as_posix()),
        "library_sha256": nc.file_sha256(LIBRARY),
        "code_sha256": {
            p.name: nc.file_sha256(p) for p in (HERE / "build_library.py", HERE / "pbp_extra.py")
        },
        "input_sha256": {
            **in_sha,
            "team_game_extra.jsonl": nc.file_sha256(TEAM_GAME_EXTRA),
            "ep_model.json": pbp_audit["ep_model_sha256"],
        },
        "rows": len(df),
        "rows_per_season": {int(k): int(v) for k, v in df.groupby("season").size().items()},
        "rows_per_window": {str(k): int(v) for k, v in df.groupby("window").size().items()},
        "features": feats,
        "null_rate": {c: round(float(df[c].isna().mean()), 4) for c in feats},
        "coverage_decisions": cov,
        "context_stats": stats,
        "walk_repro": {"max_abs_rating_diff": walks_audit["repro_max_abs_diff"], "n": walks_audit["repro_n"]},
        "walk_cache_hashes_before": json.loads((DATA / "hashes_before.json").read_text(encoding="utf-8"))[
            "walk_cache"
        ],
        "walk_cache_hashes_after": _baseline().walk_hashes(),
        "outcome_columns_present": False,
        "statement": "no target-game outcome column; per-row point-in-time feature values only; no window-level "
        "aggregate of outcomes or residuals was computed",
        "prior_season_audit": nc.prior_season_audit(files),
    }
    nc.assert_prior_season_audit(manifest["prior_season_audit"])
    nc.write_json(LIB_MANIFEST, manifest)
    print(f"library rows {len(df)}, features {len(feats)}, {time.time() - t0:.0f}s")
    for g, d in cov.items():
        print(g, d["decision"], d.get("failing_train_seasons", ""))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("walks")
    w.add_argument("--workers", type=int, default=4)
    w.add_argument("--only", default="")
    sub.add_parser("build")
    args = ap.parse_args()
    return {"walks": cmd_walks, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
