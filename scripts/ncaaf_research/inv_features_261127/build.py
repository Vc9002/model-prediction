"""quick-261127-inv-ncaaf-new-features, step 3: build the point-in-time features for 2016-2026 (OUTCOME-FREE).

``extra``    2026 play-by-play extras (the N1-N6 inputs): every frozen 2026 ESPN summary parsed by phase-1
             ``pbp_extra.parse_game`` and scored by the FROZEN phase-1 EP model (fit on train-window plays only; never
             refit). Same row schema as phase-1 team_game_extra.jsonl. Parity: the identical code re-run on held
             2016-2025 games must reproduce phase-1's rows exactly.
``qb``       NEW group Q input (QB status): the primary passer (most pass attempts) of every team-game 2016-2026 from
             the ESPN summary boxscore (athlete ids). Prior seasons are read through the phase-1 guarded raw dir.
``walks``    V1 / V2 for 2026: v7.1's walk machinery re-run on the full (2016-2026) inputs at the alternate half-lives
             and transformed points, into data/research/ncaaf_inv_261127/walks (never the v7.1 work dir). A
             reproduction walk at v7.1's own setting must equal the v7.1 2026 walk exactly.
``library``  One LibraryState walk from 2016 through 2026 (V3, N7, N11, N12 carry state across seasons), the phase-1
             context plus a 2026 extension, plus groups Q and P. Parity: every 2016-2025 phase-1 column must equal
             library.parquet. Writes data/.../library_inv.parquet and outputs/.../library_manifest.json (coverage and
             null rates only; no moment of any column is printed or written).

Point in time: a game decided at T uses only games with kickoff + 5 h <= T (``admitted``); a game's own score or
boxscore is never a feature of itself. 2026 scores of earlier games enter as admitted history only.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import inv_common as ic
import numpy as np

nc = ic.nc
EXTRA_2026 = ic.DATA / "team_game_extra_2026.jsonl"
QB_ROWS = ic.DATA / "qb_team_game.jsonl"
LIBRARY = ic.DATA / "library_inv.parquet"
LIB_MANIFEST = ic.OUT / "library_manifest.json"
WALKS = ic.DATA / "walks"
PRIORS_FULL = ic.REPO / "data" / "research" / "ncaaf_v7" / "cfbd" / "team_season_priors.jsonl"
W3_ROWS = ic.REPO / "outputs" / "ncaaf" / "challenger_261127" / "w3_rows.jsonl"
V71_WALK_2026 = ic.REPO / "data" / "research" / "ncaaf_v71_work" / "walk_cfbd_portal_m0.5_hl45.holdout.jsonl"

# ---- group Q (QB status), rule-fixed before any outcome join
Q_STARTS_CAP = 40.0
Q_YPA_M = 150.0  # EB prior strength (attempts) of a passer's career yards per attempt
Q_LEAGUE_YPA = 7.0  # EB centre when no league rate is held yet
# ---- group P (returning production / portal), from the CFBD team-season priors (current-revised; portal-in is
# as-of-fetch destination: approximate point in time, labelled so)
P_FIELDS = {
    "portal_in_stars": "portal_in_stars_sum",
    "portal_in_n": "portal_in_count",
    "portal_net": "portal_net",
    "ret_pass": "returning_off_passing_ppa_pct",
    "ret_rush": "returning_off_rushing_ppa_pct",
    "ret_rec": "returning_off_receiving_ppa_pct",
    "ret_usage": "returning_off_usage_pct",
}
NEW_GROUPS = ("Q", "P")


def _pbp():
    import pbp_extra as px

    return px


def _bl():
    import build_library as bl

    return bl


# ================================================================================================ extra (2026)
def extra_rows(g: Mapping[str, Any], st: np.ndarray, ep_model: Any) -> list[dict[str, Any]]:
    """phase-1 ``pbp_extra.cmd_ep`` row construction for ONE parsed game (identical arithmetic)."""
    px = _pbp()
    ep = ep_model.ep(px.state_matrix(st)) if len(st) else np.zeros(0)
    epa = px.epa_for_game(st, ep) if len(st) else np.zeros(0)
    sel = np.arange(len(st))
    out = []
    for team, opp, is_home in ((g["home_id"], g["away_id"], True), (g["away_id"], g["home_id"], False)):
        own = sel[(st[sel, 1] == (1.0 if is_home else 0.0)) & (st[sel, 10] == 1.0)] if len(st) else sel
        own_ng = own[st[own, 11] == 1.0] if len(own) else own
        row = {
            "event_id": g["event_id"],
            "season": g["season"],
            "kickoff_utc": g["kickoff_utc"],
            "team_id": team,
            "opponent_id": opp,
            "is_home": is_home,
            "neutral": g["neutral"],
            "postseason": g["postseason"],
            "points_for": g["home_points"] if is_home else g["away_points"],
            "points_against": g["away_points"] if is_home else g["home_points"],
            "epa_sum": float(epa[own].sum()),
            "epa_n": len(own),
            "epa_sum_ng": float(epa[own_ng].sum()),
            "epa_n_ng": len(own_ng),
        }
        row.update({f"off_{k}": v for k, v in g["counts"][team].items()})
        out.append(row)
    return out


def parse_one(path: Path) -> tuple[dict[str, Any] | None, np.ndarray | None, list[dict[str, Any]]]:
    from model_prediction.features.cfb_pbp_rows import load_raw

    meta, payload = load_raw(path)
    g = _pbp().parse_game(meta, payload)
    qb = qb_rows(meta, payload)
    if g is None:
        return None, None, qb
    g.pop("unknown", None)
    st = np.asarray(g.pop("states"), dtype=float).reshape(-1, 12)
    return g, st, qb


def _ep_model() -> Any:
    px = _pbp()
    return px.EPModel.from_json(json.loads(px.EP_MODEL.read_text(encoding="utf-8")))


def cmd_extra(_: argparse.Namespace) -> int:
    t0 = time.time()
    files = ic.raw2026_files()
    ep_model = _ep_model()
    rows: list[dict[str, Any]] = []
    qbs: list[dict[str, Any]] = []
    failed = 0
    for eid, p in sorted(files.items()):
        try:
            g, st, qb = parse_one(p)
        except Exception:  # noqa: BLE001 - a corrupt cache file is counted, never guessed
            failed += 1
            continue
        qbs.extend(qb)
        if g is None:
            failed += 1
            continue
        rows.extend(extra_rows(g, st, ep_model))
    rows.sort(key=lambda r: (r["kickoff_utc"], r["event_id"], not r["is_home"]))
    nc.write_jsonl(EXTRA_2026, rows)
    nc.write_jsonl(ic.DATA / "qb_team_game_2026.jsonl", qbs)
    # parity: re-run the identical path on 40 held 2025 games and diff against phase-1 team_game_extra
    px = _pbp()
    ref = {
        (str(r["event_id"]), str(r["team_id"])): r
        for r in nc.load_prior_season_jsonl(px.TEAM_GAME_EXTRA, "season", "kickoff_utc")[0]
        if r["season"] == 2025
    }
    folder = nc.raw_pbp_dir(2025)
    worst, n = 0.0, 0
    for p in sorted(folder.glob("*.json.gz"))[:60]:
        g, st, _ = parse_one(p)
        if g is None:
            continue
        for r in extra_rows(g, st, ep_model):
            q = ref.get((str(r["event_id"]), str(r["team_id"])))
            if q is None:
                continue
            n += 1
            for k, v in r.items():
                if isinstance(v, float):
                    worst = max(worst, abs(v - float(q[k])))
                elif v != q[k]:
                    raise SystemExit(f"parity mismatch {r['event_id']} {k}: {v} != {q[k]}")
    audit = {
        "rows": len(rows),
        "games": len(rows) // 2,
        "parse_failed_or_no_teams": failed,
        "qb_rows_2026": len(qbs),
        "parity_2025": {"team_games_compared": n, "max_abs_diff": worst},
        "ep_model_sha256": nc.file_sha256(px.EP_MODEL),
        "extra_2026_sha256": nc.file_sha256(EXTRA_2026),
        "seconds": round(time.time() - t0, 1),
    }
    nc.write_json(ic.OUT / "extra2026_audit.json", audit)
    print(json.dumps(audit))
    if n < 50 or worst > 1e-9:
        raise SystemExit("2025 parity failed")
    return 0


# ================================================================================================ qb
def _att(text: Any) -> tuple[float, float] | None:
    s = str(text or "")
    if "/" not in s:
        return None
    a, _, b = s.partition("/")
    try:
        return float(a), float(b)
    except ValueError:
        return None


def qb_rows(meta: Mapping[str, Any], payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Per team-game: primary passer (most attempts; first listed on a tie), his attempts and yards, team attempts."""
    out = []
    for team in (payload.get("boxscore") or {}).get("players") or []:
        tid = str((team.get("team") or {}).get("id") or "")
        passers = []
        for st in team.get("statistics") or []:
            if st.get("name") != "passing":
                continue
            labels = [str(x) for x in st.get("labels") or []]
            if "C/ATT" not in labels:
                continue
            ica = labels.index("C/ATT")
            iy = labels.index("YDS") if "YDS" in labels else None
            for a in st.get("athletes") or []:
                aid = str((a.get("athlete") or {}).get("id") or "")
                stats = a.get("stats") or []
                ca = _att(stats[ica]) if ica < len(stats) else None
                if not aid or ca is None:
                    continue
                try:
                    yds = float(stats[iy]) if iy is not None and iy < len(stats) else math.nan
                except ValueError:
                    yds = math.nan
                passers.append((aid, ca[1], yds))
        if not tid or not passers:
            continue
        best = max(passers, key=lambda x: x[1])  # max keeps the first on a tie
        out.append(
            {
                "event_id": str(meta["event_id"]),
                "season": int(meta["season"]),
                "kickoff_utc": str(meta["start_utc"]),
                "team_id": tid,
                "qb_id": best[0],
                "qb_att": best[1],
                "qb_yds": best[2],
                "team_att": float(sum(x[1] for x in passers)),
                "n_passers": len(passers),
            }
        )
    return out


def _qb_season(season: int) -> tuple[int, list[dict[str, Any]], dict[str, Any]]:
    from model_prediction.features.cfb_pbp_rows import load_raw

    folder = nc.raw_pbp_dir(season)  # guarded: refuses the current season
    audit = nc.LoadAudit(
        path=str(folder), sha256="per-file sha256 verified by load_raw", season_source="field"
    )
    out: list[dict[str, Any]] = []
    failed = 0
    for f in sorted(folder.glob("*.json.gz")):
        try:
            meta, payload = load_raw(f)
        except Exception:  # noqa: BLE001
            failed += 1
            continue
        if not list(nc.iter_prior_season([meta], audit, "season", "start_utc", event_key="event_id")):
            continue
        out.extend(qb_rows(meta, payload))
    return season, out, {**audit.to_json(), "parse_failed": failed}


def cmd_qb(args: argparse.Namespace) -> int:
    t0 = time.time()
    rows: list[dict[str, Any]] = []
    audits: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for season, part, a in pool.map(_qb_season, range(2016, 2026)):
            rows.extend(part)
            audits[f"raw_pbp_{season}"] = a
            print(season, len(part), f"{time.time() - t0:.0f}s", flush=True)
    for a in audits.values():
        if a["rows_dropped_current_season"] or (a["max_season_kept"] or 0) > 2025:
            raise nc.PriorSeasonGuardError("qb pass saw a current-season game in a prior-season folder")
    rows.extend(ic.jsonl(ic.DATA / "qb_team_game_2026.jsonl"))
    rows.sort(key=lambda r: (r["kickoff_utc"], r["event_id"], r["team_id"]))
    nc.write_jsonl(QB_ROWS, rows)
    per = Counter(r["season"] for r in rows)
    audit = {"rows_per_season": dict(sorted(per.items())), "files": audits, "sha256": nc.file_sha256(QB_ROWS)}
    nc.write_json(ic.OUT / "qb_audit.json", audit)
    print(json.dumps(audit["rows_per_season"]))
    return 0


# ================================================================================================ walks (V1 / V2 2026)
def _walk_job(job: tuple[str, float, str, str]) -> dict[str, Any]:
    """Top-level so Windows spawn workers apply every override inside their own process."""
    import cfb_v7_fit as v7
    import cfb_v71_fit as v71

    variant, hl, pbp, snap = job
    work = WALKS / variant
    work.mkdir(parents=True, exist_ok=True)
    v7.PBP, v7.SNAPSHOT = Path(pbp), Path(snap)
    v7.WORK = v7.OUT = work
    v7.HOLDOUT_MARK = work / "holdout_read.json"
    v71.WORK = v71.OUT = work
    v71.HOLDOUT_MARK = work / "holdout_read.json"
    for p in (v7.WORK, v71.WORK):
        if ic.DATA not in Path(p).resolve().parents:
            raise nc.PriorSeasonGuardError(f"walk output outside the inv data dir: {p}")
    res = v71.walk_combo(("cfbd_portal", 0.5, hl))
    res["variant"] = variant
    return res


def _transform_full(kind: str) -> tuple[str, str]:
    """V2 transformed copies of the FULL v7 inputs (2016-2026) under the inv data dir (phase-1 transform)."""
    import cfb_v7_fit as v7

    bl = _bl()
    out = WALKS / "inputs" / kind
    out.mkdir(parents=True, exist_ok=True)
    pbp_p, snap_p = out / "team_game_pbp.jsonl", out / "history_snapshot.jsonl"
    if not (pbp_p.exists() and snap_p.exists()):
        nc.write_jsonl(pbp_p, (bl.transform_points(r, kind, snapshot=False) for r in ic.jsonl(v7.PBP)))
        nc.write_jsonl(snap_p, (bl.transform_points(r, kind, snapshot=True) for r in ic.jsonl(v7.SNAPSHOT)))
    return str(pbp_p), str(snap_p)


def walk_path(variant: str) -> Path:
    import cfb_v7_fit as v7

    hl = {"v1_hl15": 15.0, "v1_hl30": 30.0, "v1_hl90": 90.0}.get(variant, 45.0)
    return WALKS / variant / f"walk_{v7.combo_key(0.5, hl, 'cfbd_portal')}.holdout.jsonl"


def cmd_walks(args: argparse.Namespace) -> int:
    import cfb_v7_fit as v7

    t0 = time.time()
    jobs = [("repro_hl45", 45.0, str(v7.PBP), str(v7.SNAPSHOT))]
    jobs += [(f"v1_hl{h:g}", h, str(v7.PBP), str(v7.SNAPSHOT)) for h in (15.0, 30.0, 90.0)]
    for kind in ("cap21", "cap28", "cap35", "ng"):
        p, s = _transform_full(kind)
        jobs.append((f"v2_{kind}", 45.0, p, s))
    if args.only:
        jobs = [j for j in jobs if j[0] in set(args.only.split(","))]
    jobs = [j for j in jobs if not walk_path(j[0]).exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_walk_job, jobs):
            print(json.dumps(res), flush=True)
    # reproduction: the repro walk's 2026 ratings must equal the v7.1 2026 walk exactly
    ref = {str(r["event_id"]): r for r in ic.jsonl(V71_WALK_2026) if r.get("season") == 2026}
    rep = {str(r["event_id"]): r for r in ic.jsonl(walk_path("repro_hl45")) if r.get("season") == 2026}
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
    audit = {"repro_2026_n": n, "repro_2026_max_abs_diff": worst, "seconds": round(time.time() - t0, 1)}
    nc.write_json(ic.OUT / "walks2026_audit.json", audit)
    print(json.dumps(audit))
    if worst > 1e-9:
        raise SystemExit("reproduction walk differs from the v7.1 2026 walk")
    return 0


def walk_mu_2026() -> dict[str, dict[str, tuple[float, float]]]:
    """variant -> 2026 event -> (mu, tot) from the alternate walks (v7.1's pinned stage 2; outcomes dropped)."""
    bl = _bl()
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for variant in ("v1_hl15", "v1_hl30", "v1_hl90", "v2_cap21", "v2_cap28", "v2_cap35", "v2_ng"):
        p = walk_path(variant)
        if not p.exists():
            continue
        rows = {}
        for r in ic.jsonl(p):
            if r.get("season") != 2026:
                continue
            rows[str(r["event_id"])] = ic.drop_outcomes(r)
        out[variant] = bl.project_walk(rows)
    return out


# ================================================================================================ library
def _priors_full() -> dict[tuple[int, str], dict[str, Any]]:
    return {
        (int(r["season"]), str(r["espn_team_id"])): r for r in ic.jsonl(PRIORS_FULL) if r.get("espn_team_id")
    }


def schedule_2026_games() -> list[Any]:
    import fetch

    from model_prediction.domain import parse_utc

    bl = _bl()
    out = []
    for s in ic.jsonl(fetch.SCHEDULE_FREEZE):
        if str(s.get("status")) not in ("final", "pending"):
            continue
        final = str(s.get("status")) == "final"
        out.append(
            bl.Game(
                event_id=str(s["event_id"]),
                season=2026,
                kickoff=parse_utc(s["kickoff_utc"]),
                home=str(s["home_id"]),
                away=str(s["away_id"]),
                neutral=bool(s.get("neutral_site")),
                home_pts=float(s["home_score"]) if final and s.get("home_score") is not None else None,
                away_pts=float(s["away_score"]) if final and s.get("away_score") is not None else None,
                game_class=s.get("game_class"),
            )
        )
    return out


def cohort_2026(
    games26: Sequence[Any],
) -> tuple[list[dict[str, Any]], dict[str, float], dict[str, bool], dict]:
    """W2 (the v7.1 2026 walk cohort, kickoff < 2026-11-22) and W3 (the challenger's fresh rows) as library cohort
    rows, v7.1 predictions outcome-free. Returns (cohort, v71_mu, is_conf, v71_side)."""
    import fetch
    import forward_core as fc

    from model_prediction.domain import parse_utc
    from model_prediction.features.cfb_features_v7 import decision_time_for

    b = _bl()._baseline()
    meta = fc.forward_meta()
    walk = fc.forward_walk()
    closes, _ = fc.forward_closes(meta)
    preds = b.v71_predictions([dict(r) for r in walk], closes)
    gcls = {g.event_id: g.game_class for g in games26}
    cg = {str(r["id"]): r for r in fetch.cfbd_games_2026()}
    cohort, v71_mu, is_conf, side = [], {}, {}, {}
    for r in walk:
        e = str(r["event_id"])
        p = preds.get(e)
        if p is None:
            continue
        kick = parse_utc(meta[e]["start_utc"])
        cohort.append(
            {
                "event_id": e,
                "season": 2026,
                "week": int(meta[e]["week"]),
                "home_id": str(r["home_id"]),
                "away_id": str(r["away_id"]),
                "neutral": bool(meta[e]["neutral"]),
                "is_fcs": bool(meta[e]["is_fcs"]),
                "kickoff": kick,
                "decision": decision_time_for(kick),
                "postseason": False,
                "game_class": gcls.get(e),
                "v71_mu": p["v71_mu"],
                "v71_tot": p["v71_tot"],
                "window26": "W2",
            }
        )
        v71_mu[e], v71_mu[f"{e}#tot"] = p["v71_mu"], p["v71_tot"]
        is_conf[e] = bool(meta[e].get("is_conf"))
        side[e] = {"home_e": r["home_e"], "away_e": r["away_e"]}
    sched = {g.event_id: g for g in games26}
    seen = {c["event_id"] for c in cohort}
    for r in ic.jsonl(W3_ROWS):
        e = str(r["event_id"])
        g = sched.get(e)
        if r.get("status") != "ok" or e in seen or g is None or r.get("serving_mu") is None:
            continue
        c = cg.get(e) or {}
        if c.get("week") is None:
            continue
        kick = parse_utc(r["start_utc"])
        cohort.append(
            {
                "event_id": e,
                "season": 2026,
                "week": int(c["week"]),
                "home_id": g.home,
                "away_id": g.away,
                "neutral": bool(r["neutral"]),
                "is_fcs": bool(r["is_fcs"]),
                "kickoff": kick,
                "decision": decision_time_for(kick),
                "postseason": str(c.get("seasonType")) == "postseason",
                "game_class": r.get("game_class"),
                "v71_mu": float(r["serving_mu"]),
                "v71_tot": float(r["serving_total"]),
                "window26": "W3",
            }
        )
        v71_mu[e], v71_mu[f"{e}#tot"] = float(r["serving_mu"]), float(r["serving_total"])
        side[e] = {"home_e": r["home_e"], "away_e": r["away_e"]}
    for e, c in cg.items():
        is_conf.setdefault(e, bool(c.get("conferenceGame")))
    return cohort, v71_mu, is_conf, side


def extend_context(ctx: Any, games_prior: Sequence[Any], games26: Sequence[Any], side26: Mapping) -> dict:
    """The 2026 extension of the phase-1 Context (phase-1 build_context hard-codes seasons <= 2025)."""
    import fetch

    from model_prediction.domain import parse_utc

    bl = _bl()
    stats: dict[str, Any] = {}
    team_map = bl.cfbd_team_map()
    sched = {g.event_id: g for g in games26}
    cg = fetch.cfbd_games_2026()
    orient_bad = 0
    for c in cg:
        g = sched.get(str(c["id"]))
        if g is None:
            continue
        h, a = str(c["homeId"]), str(c["awayId"])
        if team_map.get(h, g.home) != g.home or team_map.get(a, g.away) != g.away:
            orient_bad += 1
            continue
        team_map.setdefault(h, g.home)
        team_map.setdefault(a, g.away)
    stats["cfbd_2026_orientation_conflicts"] = orient_bad
    vfile = next(p for p in (bl.CFBD_T1 / "venues").glob("*.json") if not p.name.endswith(".meta.json"))
    venues_raw = {str(v["id"]): v for v in json.loads(vfile.read_text(encoding="utf-8"))}
    n_ven = 0
    for c in cg:
        v = venues_raw.get(str(c.get("venueId")))
        if v is None or v.get("latitude") is None or v.get("longitude") is None:
            continue
        ctx.venues[str(c["id"])] = (float(v["latitude"]), float(v["longitude"]), v.get("timezone"))
        n_ven += 1
    stats["venue_events_2026"] = n_ven
    for k, r in _priors_full().items():
        if k[0] == 2026:
            ctx.sp[k] = r
    # weekly AP polls 2026 (ranks only)
    files = [p for p in bl.CFBD_RANKINGS.glob("year-2026_*.json") if not p.name.endswith(".meta.json")]
    for wk in json.loads(files[0].read_text(encoding="utf-8")):
        if wk.get("seasonType") != "regular":
            continue
        for poll in wk.get("polls") or []:
            if poll.get("poll") == "AP Top 25":
                ctx.polls[(2026, int(wk["week"]))] = {
                    team_map[str(r["teamId"])]: float(r["rank"])
                    for r in poll.get("ranks") or []
                    if str(r.get("teamId")) in team_map
                }
    # coach tenure 2026 (identity and years strictly before 2026)
    cfile = next(p for p in (bl.CFBD_T1 / "coaches").glob("*.json") if not p.name.endswith(".meta.json"))
    for c in json.loads(cfile.read_text(encoding="utf-8")):
        by_team: dict[str, set[int]] = defaultdict(set)
        for s in c.get("seasons") or []:
            tid = team_map.get(str(s.get("teamId")))
            if tid and s.get("year") is not None:
                by_team[tid].add(int(s["year"]))
        for tid, years in by_team.items():
            if 2026 not in years:
                continue
            k = 0
            while (2026 - k - 1) in years:
                k += 1
            cur = ctx.tenure.get((2026, tid))
            if cur is None or k > cur[0]:
                ctx.tenure[(2026, tid)] = (float(k), float(k == 0))
    # prior-season (2025) final net points rating percentile and 2025 conference tiers
    gs = [g for g in games_prior if g.season == 2025 and g.home_pts is not None]
    teams = sorted({x for g in gs for x in (g.home, g.away)})
    idx = {t: i for i, t in enumerate(teams)}
    tt, oo, hh, yy = [], [], [], []
    for g in gs:
        for t, o, sg, pf in ((g.home, g.away, 1, g.home_pts), (g.away, g.home, -1, g.away_pts)):
            tt.append(idx[t])
            oo.append(idx[o])
            hh.append(0 if g.neutral else sg)
            yy.append(pf)
    o_, d_, _, _ = bl.ridge_ratings(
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
    ctx.prev_rating[2026] = {
        t: float(np.searchsorted(vals, v) / max(1, len(vals) - 1)) for t, v in net.items()
    }
    cg25, _ = bl.load_cfbd_games()
    conf: dict[str, str] = {}
    for c in cg25:
        if int(c["season"]) != 2025:
            continue
        for tid, cname in (
            (team_map.get(str(c["homeId"])), c.get("homeConference")),
            (team_map.get(str(c["awayId"])), c.get("awayConference")),
        ):
            if tid and cname:
                conf[tid] = str(cname)
    members: dict[str, list[float]] = defaultdict(list)
    for t, cn in conf.items():
        if t in ctx.prev_rating[2026]:
            members[cn].append(ctx.prev_rating[2026][t])
    ctx.fcs_conf_tier[2026] = {t: statistics.fmean(members[cn]) for t, cn in conf.items() if members.get(cn)}
    ctx.fbs_teams = frozenset(
        set(ctx.fbs_teams)
        | {(2026, t) for g in games26 if g.game_class == "FBS-FBS" for t in (g.home, g.away)}
    )
    # advance-schedule next opponent 2026: the full CFBD 2026 schedule (played and unplayed), FBS/FCS games only
    adv = []
    for c in cg:
        if c.get("homeClassification") not in ("fbs", "fcs") and c.get("awayClassification") not in (
            "fbs",
            "fcs",
        ):
            continue
        h, a = team_map.get(str(c["homeId"])), team_map.get(str(c["awayId"]))
        g = sched.get(str(c["id"]))
        if g is not None:
            h, a = g.home, g.away
        if not h or not a or not c.get("startDate"):
            continue
        adv.append(
            bl.Game(
                str(c["id"]),
                2026,
                parse_utc(c["startDate"]),
                h,
                a,
                bool(c.get("neutralSite")),
                None,
                None,
                None,
            )
        )
    post26 = {str(c["id"]) for c in cg if str(c.get("seasonType")) == "postseason"}
    nxt, adv_stats = bl.advance_next_opponents(adv, post26)
    ctx.next_opp.update(nxt)
    stats["advance_schedule_2026"] = adv_stats
    ctx.v71_side.update(side26)
    for variant, by_e in walk_mu_2026().items():
        ctx.walk_mu.setdefault(variant, {}).update(by_e)
    stats["walk_variants_2026"] = sorted(walk_mu_2026())
    return stats


def q_features(cohort: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """Group Q at each cohort decision from admitted team-games only (kickoff + 5 h <= decision)."""
    from model_prediction.domain import parse_utc
    from model_prediction.features.cfb_features_v7 import admitted

    rows = sorted(ic.jsonl(QB_ROWS), key=lambda r: (r["kickoff_utc"], r["event_id"], r["team_id"]))
    kicks = [parse_utc(r["kickoff_utc"]) for r in rows]
    team_hist: dict[str, list[dict[str, Any]]] = defaultdict(list)
    starts: Counter[str] = Counter()
    car_att: Counter[str] = Counter()
    car_yds: Counter[str] = Counter()
    lg = [0.0, 0.0]
    out: dict[str, dict[str, float]] = {}
    i = 0
    for c in sorted(cohort, key=lambda r: (r["decision"], r["event_id"])):
        while i < len(rows) and admitted(kicks[i], c["decision"]):
            r = rows[i]
            r = {**r, "starts_after": starts[r["qb_id"]] + 1}
            team_hist[r["team_id"]].append(r)
            starts[r["qb_id"]] += 1
            if math.isfinite(r["qb_yds"]):
                car_att[r["qb_id"]] += r["qb_att"]
                car_yds[r["qb_id"]] += r["qb_yds"]
                lg[0] += r["qb_yds"]
                lg[1] += r["qb_att"]
            i += 1
        league = lg[0] / lg[1] if lg[1] else Q_LEAGUE_YPA
        side = {}
        for t in (c["home_id"], c["away_id"]):
            hist = [h for h in team_hist.get(str(t), []) if h["season"] == int(c["season"])]
            if not hist:
                side[t] = {"none": 1.0, "change": 0.0, "starts": 0.0, "share": 0.0, "ypa": 0.0}
                continue
            last = hist[-1]
            q = last["qb_id"]
            tot = sum(h["team_att"] for h in hist)
            ypa = (car_yds[q] + Q_YPA_M * league) / (car_att[q] + Q_YPA_M) - league
            side[t] = {
                "none": 0.0,
                "change": float(len(hist) >= 2 and hist[-2]["qb_id"] != q),
                "starts": min(float(last["starts_after"]), Q_STARTS_CAP) / Q_STARTS_CAP,
                "share": sum(h["qb_att"] for h in hist if h["qb_id"] == q) / tot if tot > 0 else 0.0,
                "ypa": ypa,
            }
        h, a = side[c["home_id"]], side[c["away_id"]]
        f = {f"Q__none_{tag}__x": s["none"] for tag, s in (("h", h), ("a", a))}
        for k in ("change", "starts", "share", "ypa"):
            f[f"Q__{k}__s"] = h[k] - a[k]
            f[f"Q__{k}__t"] = h[k] + a[k]
        out[c["event_id"]] = f
    return out


def p_features(cohort: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """Group P: preseason team-season priors (observed at the season's first kickoff); NaN when not held.

    The priors are FBS-only, so (as N9 does for SP+ and polls) an FBS-vs-FCS game gets 0 on both sides plus the
    P__fcs_game__x indicator; the remaining NaN (portal before 2021, an unmatched FBS team) is imputed downstream."""
    pri = _priors_full()
    out = {}
    for c in cohort:
        s = int(c["season"])
        rh, ra = pri.get((s, str(c["home_id"])), {}), pri.get((s, str(c["away_id"])), {})
        early = float(int(c["week"]) <= 4 and not c["postseason"])
        fcs = bool(c["is_fcs"])
        f = {"P__fcs_game__x": float(fcs)}
        for name, key in P_FIELDS.items():
            vh, va = rh.get(key), ra.get(key)
            vh = math.nan if vh is None else float(vh)
            va = math.nan if va is None else float(va)
            if fcs:
                vh = va = 0.0
            f[f"P__{name}__s"] = vh - va
            f[f"P__{name}__t"] = vh + va
        f["P__ret_pass_early__s"] = f["P__ret_pass__s"] * early
        f["P__portal_in_stars_early__s"] = f["P__portal_in_stars__s"] * early
        out[c["event_id"]] = f
    return out


def cmd_library(_: argparse.Namespace) -> int:
    import pandas as pd

    t0 = time.time()
    bl = _bl()
    bl.check_inputs_against_manifest()
    bounds = json.loads(bl.BASELINE_RULE.read_text(encoding="utf-8"))["split"]
    extra_rows_p, _ = nc.load_prior_season_jsonl(bl.TEAM_GAME_EXTRA, "season", "kickoff_utc")
    extra = {(str(r["event_id"]), str(r["team_id"])): r for r in extra_rows_p}
    for r in ic.jsonl(EXTRA_2026):
        extra[(str(r["event_id"]), str(r["team_id"]))] = r
    games_p, _ = bl.load_schedule()
    games26 = schedule_2026_games()
    cohort_p, v71_mu, is_conf = bl.load_cohort()
    ctx, _, stats = bl.build_context(games_p, cohort_p)
    cohort26, mu26, conf26, side26 = cohort_2026(games26)
    v71_mu.update(mu26)
    for k, v in conf26.items():
        is_conf.setdefault(k, v)
    stats["ext_2026"] = extend_context(ctx, games_p, games26, side26)
    state = bl.LibraryState(extra, v71_mu, is_conf)
    cohort = cohort_p + cohort26
    rows = list(bl.iter_library(list(games_p) + list(games26), cohort, state, ctx))
    qf, pf = q_features(cohort), p_features(cohort)
    df = pd.DataFrame([{**r, **qf[r["event_id"]], **pf[r["event_id"]]} for r in rows])
    meta = pd.DataFrame(
        [
            {
                "event_id": c["event_id"],
                "season": int(c["season"]),
                "week": int(c["week"]),
                "eastern_date": nc.eastern_date(c["kickoff"]),
                "postseason": bool(c["postseason"]),
                "window26": c.get("window26", ""),
            }
            for c in cohort
        ]
    )
    df = meta.merge(df, on="event_id", how="inner")
    df["window"] = [
        nc.window_of(d, bounds) if s <= 2025 else "forward"
        for d, s in zip(df["eastern_date"], df["season"], strict=True)
    ]
    bad = {"margin", "total", "home_score", "away_score", "points_for", "points_against"} & set(df.columns)
    if bad:
        raise nc.PriorSeasonGuardError(f"library holds outcome columns {bad}")
    df = df.sort_values(["eastern_date", "event_id"]).reset_index(drop=True)
    # parity: phase-1 columns on 2016-2025 rows must equal library.parquet
    ref = pd.read_parquet(bl.LIBRARY).set_index("event_id")
    mine = df[df["season"] <= 2025].set_index("event_id")
    common = [c for c in ref.columns if "__" in c]
    if set(ref.index) != set(mine.index):
        raise SystemExit(f"parity: cohort differs ({len(ref)} vs {len(mine)})")
    a = ref.loc[mine.index, common].to_numpy(float)
    b = mine[common].to_numpy(float)
    same_nan = np.isnan(a) == np.isnan(b)
    diff = np.nanmax(np.abs(a - b)) if np.isfinite(a).any() else 0.0
    parity = {
        "rows": len(mine),
        "columns": len(common),
        "nan_pattern_equal": bool(same_nan.all()),
        "max_abs_diff": float(diff),
    }
    print("parity", parity, flush=True)
    if not same_nan.all() or diff > 1e-9:
        raise SystemExit("library parity with phase-1 library.parquet failed")
    df.to_parquet(LIBRARY, index=False)
    feats = [c for c in df.columns if "__" in c]
    groups = sorted({c.split("__")[0] for c in feats})
    fwd = df[df["season"] == 2026]
    cov26 = {}
    for g in groups:
        cols = [c for c in feats if c.startswith(f"{g}__")]
        ok = fwd[cols].notna().mean(axis=1) > 0.5
        cov26[g] = {
            "W2_covered": round(float(ok[fwd["window26"] == "W2"].mean()), 4),
            "W3_covered": round(float(ok[fwd["window26"] == "W3"].mean()), 4)
            if (fwd["window26"] == "W3").any()
            else None,
            "null_rate_2026": round(float(fwd[cols].isna().to_numpy().mean()), 4),
        }
    train = df[df["window"] == "train"]
    train_cov = {}
    for g in NEW_GROUPS:
        cols = [c for c in feats if c.startswith(f"{g}__")]
        train_cov[g] = {
            int(s): round(float((sub[cols].notna().mean(axis=1) > 0.5).mean()), 4)
            for s, sub in train.groupby("season")
        }
    manifest = {
        "id": "ncaaf-inv-library-261127",
        "as_of_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "library": LIBRARY.relative_to(ic.REPO).as_posix(),
        "library_sha256": nc.file_sha256(LIBRARY),
        "code_sha256": {p.name: nc.file_sha256(p) for p in (ic.HERE / "build.py", ic.HERE / "fetch.py")},
        "inputs_sha256": {
            "team_game_extra_2026": nc.file_sha256(EXTRA_2026),
            "qb_team_game": nc.file_sha256(QB_ROWS),
            "raw2026_manifest": nc.file_sha256(ic.RAW2026_MANIFEST),
            "priors_full": nc.file_sha256(PRIORS_FULL),
        },
        "rows_per_season": {int(k): int(v) for k, v in df.groupby("season").size().items()},
        "rows_2026_per_window": {str(k): int(v) for k, v in fwd.groupby("window26").size().items()},
        "features": feats,
        "groups": groups,
        "parity_with_phase1_library": parity,
        "coverage_2026": cov26,
        "new_group_train_season_coverage": train_cov,
        "null_rate_2026": {c: round(float(fwd[c].isna().mean()), 4) for c in feats},
        "context_stats": stats,
        "outcome_columns_present": False,
        "statement": "coverage and null rates only; no moment of any feature column (incl. outcome-derived V3, N4, "
        "N12) was computed or printed; 2026 scores entered only as admitted history",
        "seconds": round(time.time() - t0, 1),
    }
    nc.write_json(LIB_MANIFEST, manifest)
    print(f"library rows {len(df)} (2026: {len(fwd)}), features {len(feats)}, {time.time() - t0:.0f}s")
    print(json.dumps(cov26))
    print(json.dumps(train_cov))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("extra")
    q = sub.add_parser("qb")
    q.add_argument("--workers", type=int, default=2)
    w = sub.add_parser("walks")
    w.add_argument("--workers", type=int, default=2)
    w.add_argument("--only", default="")
    sub.add_parser("library")
    args = ap.parse_args()
    return {"extra": cmd_extra, "qb": cmd_qb, "walks": cmd_walks, "library": cmd_library}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
