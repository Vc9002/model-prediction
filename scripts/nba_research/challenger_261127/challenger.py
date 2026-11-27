"""NBA research challenger "v9-avail-candidate" (quick-261127-fwd, operator 2026-11-27). RESEARCH ONLY.

NOT served, NOT promoted, NOT wired into any job. No src/, config, ledger or state writes. Artifacts go to
outputs/nba/challenger_261127/.

Candidate: a residual-on-the-line margin / total model. Phase 1 showed v9's margin is less accurate than the line
itself, so the candidate starts from the line and adds a ridge correction from point-in-time player
availability (phase-1 N11 definition):
- official NBA injury report rows observed at or before min(decision time, tip - 60 min), latest per player;
- weighted by P(miss) (Out 1, Doubtful 0.9, Questionable 0.5, Probable 0.05);
- and by each player's minutes over the team's last 10 games of the season that had settled before the decision.
Missing reports or history -> NO_CALL.

    python challenger.py inventory          # outcome-free data inventory -> inventory.json
    python challenger.py build              # parse local runtime PDFs, N11 parity check, prior-season fit
    python challenger.py verify-pin
    python challenger.py counts             # outcome-free n / MDE per window -> counts.json
    python challenger.py read-w1            # ONE read of the prior-season holdout (2025-26)
    python challenger.py read-w2 --allow-2026-27-outcomes   # ONE read of 2026-27 games through 11-25
    python challenger.py read-w3 --allow-2026-27-outcomes   # FRESH games after 11-25; refuses below 200 games
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
FWD = HERE.parent / "forward_261127"
sys.path.insert(0, str(FWD))
import accuracy as acc
import forward as fw
import pnl

lc, ev, inventory, ft = fw.lc, fw.ev, fw.inventory, fw.ev.ft
parse_utc, EASTERN = fw.parse_utc, fw.EASTERN

REPO = fw.REPO
OUT = REPO / "outputs" / "nba" / "challenger_261127"
ADDENDUM4 = HERE / "rule_challenger_addendum4_261127.json"
ADDENDUM4_SHA = HERE / "rule_challenger_addendum4_261127.sha256"
CANDIDATE = OUT / "candidate.json"
RUNTIME_ROWS = OUT / "injury_rows_runtime.jsonl.gz"
LIVE_BOX = REPO / "data" / "availability" / "nba" / "espn_boxscores"
PG = ft.BASE / "player_games.parquet"
COHORT = ft.BASE / "cohort.parquet"
W2_END_ET = "2026-11-25"
W3_MIN_GAMES = 200
MIN_N = 200
K = 3
FAMILY = ("P1_margin_vs_line", "P2_margin_vs_served", "P3_total_vs_served")
ALPHA = 0.05
ALPHA_GRID = (0.0, 1.0, 10.0, 100.0, 1000.0)
HIST_GAMES = 10
LEAD = timedelta(minutes=ft.INJURY_LEAD_MIN)
W1_PINNED_ASK = lc.PINNED_TAKER_ASK  # 0.505 both sides (phase-1 pinned price), W1 spread/total PnL proxy
FAB_SEEDS, FAB_DRAWS = 30, 500
SLOT = re.compile(r"Injury-Report_(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})(AM|PM)\.pdf$")


# ------------------------------------------------------------------ injury rows


def _slot_utc(name: str) -> str | None:
    m = SLOT.search(name)
    if not m:
        return None
    day, hh, mm, ap = m.groups()
    local = datetime.strptime(f"{day} {hh}:{mm} {ap}", "%Y-%m-%d %I:%M %p").replace(tzinfo=EASTERN)
    return local.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _header_utc(text: str | None) -> str | None:
    if not text:
        return None
    try:
        local = datetime.strptime(text, "%m/%d/%y %I:%M %p").replace(tzinfo=EASTERN)
    except ValueError:
        return None
    return local.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_runtime_pdfs(root: Path, after_observed: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse runtime-captured report PDFs (read-only) observed after the research archive ends.

    observed_at_utc = max(filename slot, report header time), the backfill parser's rule."""
    from model_prediction.data_sources.nba_injury_report import parse_report, row_is_consistent

    rows, stats = [], Counter()
    seen_sha: dict[str, list[dict[str, Any]]] = {}
    for pdf in sorted((root / "injury_reports" / "nba").glob("*/*.pdf")):
        slot = _slot_utc(pdf.name)
        if slot is None:
            stats["bad_filename"] += 1
            continue
        data = pdf.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        stats["pdfs"] += 1
        if sha not in seen_sha:
            try:
                parsed = parse_report(pdf)
            except Exception:  # noqa: BLE001 -- one bad PDF must not stop the archive
                stats["parse_error"] += 1
                seen_sha[sha] = []
                continue
            header = _header_utc(parsed.header_time_text)
            seen_sha[sha] = [dict(r, _header=header) for r in parsed.rows]
            stats["distinct"] += 1
        for r in seen_sha[sha]:
            observed = max(filter(None, (slot, r.get("_header"))))
            if observed <= after_observed:
                continue
            out = {k: v for k, v in r.items() if k != "_header"}
            out.update(
                report_filename=pdf.name,
                report_sha256=sha,
                observed_at_utc=observed,
                consistent=row_is_consistent(out),
            )
            rows.append(out)
    stats["rows"] = len(rows)
    return rows, dict(stats)


def load_injury_index(months: Sequence[str]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """(game_date, team full name lower) -> report rows (research archive + parsed runtime rows)."""
    rows = ft.load_injury_rows(months)
    if RUNTIME_ROWS.is_file():
        with gzip.open(RUNTIME_ROWS, "rt", encoding="utf-8") as handle:
            rows += [json.loads(line) for line in handle if line.strip()]
    out: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        out[(str(r.get("game_date")), str(r.get("team", "")).strip().lower())].append(r)
    return out


# ------------------------------------------------------------------ minutes history


def _minutes(value: Any) -> float | None:
    try:
        return float(str(value).split(":")[0])
    except (TypeError, ValueError):
        return None


def live_box_games(event_meta: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """2026-27 per-team player minutes from the held live box captures (box content only)."""
    out = []
    for eid, meta in event_meta.items():
        path = LIVE_BOX / f"{eid}.json"
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8")).get("payload") or {}
        for team in (payload.get("boxscore") or {}).get("players") or []:
            tid = str((team.get("team") or {}).get("id"))
            players = []
            for block in team.get("statistics") or []:
                labels = [str(x).upper() for x in block.get("labels") or []]
                if "MIN" not in labels:
                    continue
                i = labels.index("MIN")
                for ath in block.get("athletes") or []:
                    a = ath.get("athlete") or {}
                    stats = ath.get("stats") or []
                    m = _minutes(stats[i]) if len(stats) > i else None
                    if a.get("id") and m and m > 0:
                        players.append((str(a["id"]), ft.norm_name(a.get("displayName", "")), m))
            out.append(
                {
                    "event_id": eid,
                    "team_id": tid,
                    "season": int(meta["season_year"]),
                    "et_date": meta["et_date"],
                    "tip": meta["event_start_utc"],
                    "players": players,
                }
            )
    return out


def prior_box_games(seasons: Sequence[int]) -> list[dict[str, Any]]:
    pg = pd.read_parquet(PG)
    pg = pg[pg["season_year"].isin(seasons) & (pg["minutes"].fillna(0) > 0)]
    names = ft.player_name_index(pg["event_id"].astype(str))
    cohort = pd.read_parquet(COHORT, columns=["event_id", "event_start_utc"])
    tips = dict(zip(cohort["event_id"].astype(str), cohort["event_start_utc"], strict=True))
    out = []
    for (eid, tid), grp in pg.groupby(["event_id", "team_id"]):
        eid = str(eid)
        if eid not in tips:
            continue
        out.append(
            {
                "event_id": eid,
                "team_id": str(tid),
                "season": int(grp["season_year"].iloc[0]),
                "et_date": str(grp["et_date"].iloc[0]),
                "tip": tips[eid],
                "players": [
                    (str(p), names.get(str(p), ""), float(m))
                    for p, m in zip(grp["player_id"], grp["minutes"], strict=True)
                ],
            }
        )
    return out


class Availability:
    """PIT N11 features at any decision time; fails closed with NO_CALL reasons."""

    def __init__(self, box_games: Sequence[Mapping[str, Any]], injuries, team_names: Mapping[str, str]):
        self.by_team: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
        for g in box_games:
            self.by_team[(g["team_id"], g["season"])].append(g)
        for v in self.by_team.values():
            v.sort(key=lambda g: (g["et_date"], g["tip"]))
        self.inj = injuries
        self.team_names = team_names  # team_id -> full name lower

    def team(self, tid: str, season: int, et_date: str, tip: datetime, cutoff: datetime):
        hist = [
            g
            for g in self.by_team.get((tid, season), [])
            if g["et_date"] < et_date and parse_utc(str(g["tip"])) + fw.SETTLE_LAG <= cutoff
        ]
        hist = hist[-HIST_GAMES:]
        if not hist:
            return None, "NO_CALL_NO_MINUTES_HISTORY"
        mins: dict[str, float] = defaultdict(float)
        by_name: dict[str, set[str]] = defaultdict(set)
        for g in hist:
            for pid, name, m in g["players"]:
                mins[pid] += m
                if name:
                    by_name[name].add(pid)
        tot = sum(mins.values())
        rep_cut = min(cutoff, tip - LEAD)
        cands = self.inj.get((et_date, self.team_names.get(tid, "")), [])
        kept = ft.injury_rows_before_tip(
            [r for r in cands if parse_utc(str(r["observed_at_utc"])) <= rep_cut],
            (rep_cut + LEAD).isoformat(),
        )
        starters = set(sorted(mins, key=lambda k: -mins[k])[:5])
        out = lost = 0.0
        for r in kept:
            ids = by_name.get(ft.norm_name(r["player_name"]), set())
            if len(ids) != 1:
                continue
            pid = next(iter(ids))
            status = str(r.get("status"))
            out += status == "Out" and pid in starters
            lost += ft.P_MISS.get(status, 0.0) * mins.get(pid, 0.0)
        return {
            "starters_out": float(out),
            "min_share_lost": lost / tot if tot > 0 else float("nan"),
            "reported": bool(kept),
        }, "ok"

    def game(self, home: str, away: str, season: int, et_date: str, tip_utc: str, decision_utc: str):
        tip = parse_utc(tip_utc)
        cutoff = min(parse_utc(decision_utc), tip)
        h, why = self.team(home, season, et_date, tip, cutoff)
        if h is None:
            return None, why
        a, why = self.team(away, season, et_date, tip, cutoff)
        if a is None:
            return None, why
        if not (h["reported"] or a["reported"]):
            return None, "NO_CALL_NO_REPORT_AT_CUTOFF"
        return {
            "h_lost": h["min_share_lost"],
            "a_lost": a["min_share_lost"],
            "h_out": h["starters_out"],
            "a_out": a["starters_out"],
        }, "ok"


def x_margin(f: Mapping[str, float]) -> np.ndarray:
    return np.array([f["h_lost"] - f["a_lost"], f["h_out"] - f["a_out"]], float)


def x_total(f: Mapping[str, float]) -> np.ndarray:
    return np.array([f["h_lost"] + f["a_lost"], f["h_out"] + f["a_out"]], float)


# ------------------------------------------------------------------ prior-season data and fit


def prior_frame() -> pd.DataFrame:
    lib = pd.read_parquet(
        ft.LIBRARY_PATH,
        columns=["event_id", "season_year", "et_date"]
        + [f"N11__{s}_{k}" for s in "ha" for k in ("starters_out", "min_share_lost")],
    )
    lib = lib.dropna()
    lib = lib[lib["season_year"] >= ft.INJURY_SEASON_MIN]
    coh = pd.read_parquet(COHORT)
    d = lib.merge(
        coh[
            [
                "event_id",
                "event_start_utc",
                "line_margin",
                "line_total",
                "home_team_id",
                "away_team_id",
                "ml_close_devig_home",
            ]
        ],
        on="event_id",
        how="inner",
    )
    d = d.dropna(subset=["line_margin", "line_total"])
    joined, audit = lc.join_outcomes(
        d[["event_id", "season_year", "event_start_utc"]].to_dict("records"), lc.load_jsonl(ft.SCOREBOARD)
    )
    sc = pd.DataFrame(joined)[["event_id", "home_score", "away_score"]]
    d = d.merge(sc, on="event_id", how="inner")
    d["y_margin"] = d["home_score"] - d["away_score"]
    d["y_total"] = d["home_score"] + d["away_score"]
    d.attrs["audit"] = audit
    return d.drop(columns=["home_score", "away_score"])


def split_dates(dates: Sequence[str]) -> tuple[str, str]:
    """60/20/20 on unique ET dates (validation.chronological_split semantics): (train_end, validation_end)."""
    u = sorted(set(dates))
    n = len(u)
    return u[int(n * 0.6) - 1], u[int(n * 0.8) - 1]


def lib_features(d: pd.DataFrame) -> list[dict[str, float]]:
    return [
        {
            "h_lost": r.N11__h_min_share_lost,
            "a_lost": r.N11__a_min_share_lost,
            "h_out": r.N11__h_starters_out,
            "a_out": r.N11__a_starters_out,
        }
        for r in d.itertuples()
    ]


def ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> dict[str, Any]:
    """Ridge with an unpenalised intercept (closed form)."""
    xm, ym = x.mean(axis=0), y.mean()
    xc = x - xm
    beta = np.linalg.solve(xc.T @ xc + alpha * np.eye(x.shape[1]), xc.T @ (y - ym))
    return {"intercept": float(ym - xm @ beta), "coef": [float(b) for b in beta], "alpha": alpha}


def apply(fit: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    return fit["intercept"] + np.atleast_2d(x) @ np.asarray(fit["coef"])


def fit_candidate(d: pd.DataFrame) -> dict[str, Any]:
    train_end, val_end = split_dates(d["et_date"])
    tr, va = d[d["et_date"] <= train_end], d[(d["et_date"] > train_end) & (d["et_date"] <= val_end)]
    out: dict[str, Any] = {
        "split": {
            "train_end": train_end,
            "validation_end": val_end,
            "first": str(d["et_date"].min()),
            "last": str(d["et_date"].max()),
            "n_train": len(tr),
            "n_validation": len(va),
            "n_holdout": int((d["et_date"] > val_end).sum()),
        }
    }
    for name, xf, line, y in (
        ("margin", x_margin, "line_margin", "y_margin"),
        ("total", x_total, "line_total", "y_total"),
    ):
        xtr = np.vstack([xf(f) for f in lib_features(tr)])
        xva = np.vstack([xf(f) for f in lib_features(va)])
        rtr = (tr[y] - tr[line]).to_numpy(float)
        scores = {}
        for a in ALPHA_GRID:
            f = ridge(xtr, rtr, a)
            pred = va[line].to_numpy(float) + apply(f, xva)
            scores[a] = float(np.mean(np.abs(va[y].to_numpy(float) - pred)))
        best = min(scores, key=lambda a: (scores[a], -a))
        f = ridge(xtr, rtr, best)
        resid = rtr - apply(f, xtr)
        out[name] = f | {
            "sigma": float(np.std(resid, ddof=1)),
            "validation_mae_by_alpha": scores,
            "validation_mae_line_only": float(np.mean(np.abs(va[y] - va[line]))),
            "features": ["h_lost - a_lost", "h_out - a_out"]
            if name == "margin"
            else ["h_lost + a_lost", "h_out + a_out"],
        }
    out["hash"] = lc.canonical_sha256({k: out[k] for k in ("split", "margin", "total")})
    return out


# ------------------------------------------------------------------ 2026-27 rows (outcome-free)


def forward_meta() -> dict[str, dict[str, Any]]:
    """event_id -> outcome-free 2026-27 schedule fields (ids, names, tip) for completed regular-season games."""
    out = {}
    for rec in lc.load_jsonl(fw.HISTORY):
        if rec.get("season_year") != fw.FORWARD_SEASON_YEAR or rec.get("season_type") != "regular-season":
            continue
        if rec.get("status") != "completed":
            continue
        out[str(rec["event_id"])] = {
            k: rec.get(k)
            for k in (
                "event_id",
                "season_year",
                "event_start_utc",
                "home_team_id",
                "away_team_id",
                "home_team",
                "away_team",
            )
        } | {"et_date": lc.et_date_of(rec["event_start_utc"])}
    return out


def team_names(meta: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    names = {}
    coh = pd.read_parquet(COHORT, columns=["home_team_id", "home"])
    for t, n in zip(coh["home_team_id"], coh["home"], strict=True):
        names[str(t)] = str(n).strip().lower()
    for m in meta.values():
        names[str(m["home_team_id"])] = str(m["home_team"]).strip().lower()
        names[str(m["away_team_id"])] = str(m["away_team"]).strip().lower()
    return names


def forward_engine() -> tuple[Availability, dict[str, dict[str, Any]]]:
    meta = forward_meta()
    games = live_box_games(meta)
    inj = load_injury_index(["2026-10", "2026-11", "2026-12"])
    return Availability(games, inj, team_names(meta)), meta


def corrections(cand: Mapping[str, Any], f: Mapping[str, float]) -> tuple[float, float]:
    return float(apply(cand["margin"], x_margin(f))[0]), float(apply(cand["total"], x_total(f))[0])


def key_rows(ledger, model: str, market: str, meta) -> tuple[list[dict[str, Any]], Counter]:
    """First-sighting keys with both sides' real asks (outcome-free)."""
    rows = [r for r in ledger if r["model_id"] == model and str(r["market_type"]).lower() == market]
    snaps, causes, out = inventory.SnapshotIndex(), Counter(), []
    for key, v in sorted(inventory.first_sightings(rows).items()):
        first = v["first"]
        if first is None or str(first["event_id"]) not in meta:
            causes["no_qualifying_or_unsettled"] += 1
            continue
        snap, why = snaps.lookup(str(first["snapshot_path"]), str(first["snapshot_record_id"]))
        if snap is None:
            causes[why] += 1
            continue
        ask, other = pnl._side_asks(first, snap)
        if ask is None or other is None:
            causes["NO_CALL_ASK_UNRESOLVED"] += 1
            continue
        sel = str(first["selection"]).lower()
        parser = {"spread": fw.v10_input, "total": acc.parse_total, "moneyline": acc.parse_moneyline}[market]
        parsed, why = parser(first)
        if parsed is None:
            causes[why] += 1
            continue
        yes_side = {"spread": "home", "total": "over", "moneyline": "home"}[market]
        p_yes = {
            "spread": parsed.get("p_home_cover"),
            "total": parsed.get("p_over"),
            "moneyline": parsed.get("p_home"),
        }[market]
        line_yes = -parsed["home_line"] if market == "spread" else parsed.get("line")
        out.append(
            {
                "key": "|".join(key),
                "model": model,
                "market": market,
                "event_id": str(first["event_id"]),
                "event_start_utc": str(first["event_start_utc"]),
                "created_at_utc": str(first["created_at_utc"]),
                "et_date": lc.et_date_of(first["event_start_utc"]),
                "selection": sel,
                "line_home_margin": parsed.get("home_line"),
                "line_total": parsed.get("line"),
                "line_yes": line_yes,
                "served_p_yes": p_yes,
                "ask_yes": ask if sel == yes_side else other,
                "ask_no": other if sel == yes_side else ask,
            }
        )
        causes["ok"] += 1
    return out, causes


# ------------------------------------------------------------------ statistics


def paired(loss_ref, loss_cand, dates, draws: int = fw.DRAWS) -> dict[str, Any]:
    d = np.asarray(loss_ref, float) - np.asarray(loss_cand, float)
    if len(d) == 0:
        return {"n_games": 0}
    unique = {x: i for i, x in enumerate(sorted(set(dates)))}
    codes = np.array([unique[x] for x in dates])
    per = np.bincount(codes, weights=d, minlength=len(unique))
    cnt = np.bincount(codes, minlength=len(unique)).astype(float)
    rng = np.random.default_rng(fw.SEED)
    vals = np.array(
        [
            (w @ per) / (w @ cnt)
            for w in (
                np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
                for _ in range(draws)
            )
        ]
    )
    lo, hi = np.percentile(vals, [2.5, 97.5])
    lo_k, hi_k = np.percentile(vals, [100 * ALPHA / (2 * K), 100 * (1 - ALPHA / (2 * K))])
    p2 = min(1.0, 2 * min((np.sum(vals <= 0) + 1) / (draws + 1), (np.sum(vals >= 0) + 1) / (draws + 1)))
    return {
        "n_games": len(d),
        "n_dates": len(unique),
        "point": float(d.mean()),
        "ci95": [float(lo), float(hi)],
        "ci_k": [float(lo_k), float(hi_k)],
        "p_two_sided": float(p2),
        "se": float(np.std(vals, ddof=1)),
    }


def label(stat: Mapping[str, Any], holm_p: float) -> str:
    if stat.get("n_games", 0) < MIN_N:
        return "INSUFFICIENT-N"
    if holm_p < ALPHA and stat["ci_k"][0] > 0:
        return "IMPROVES-ACCURACY"
    if holm_p < ALPHA and stat["ci_k"][1] < 0:
        return "WORSE"
    return "NO-DIFFERENCE"


def verdicts(fam: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, float], dict[str, str]]:
    holm = ev.holm({m: fam[m]["p_two_sided"] for m in FAMILY if fam[m].get("n_games")})
    return holm, {m: label(fam[m], holm.get(m, 1.0)) for m in FAMILY}


def point(pred, y) -> dict[str, Any]:
    e = np.asarray(y, float) - np.asarray(pred, float)
    return (
        {
            "n": len(e),
            "mae": float(np.mean(np.abs(e))),
            "rmse": float(np.sqrt(np.mean(e**2))),
            "bias": float(np.mean(e)),
        }
        if len(e)
        else {"n": 0}
    )


def prob(p, o) -> dict[str, Any]:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    o = np.asarray(o, float)
    return (
        {
            "n": len(o),
            "brier": float(np.mean((p - o) ** 2)),
            "logloss": ev.logloss(p, o),
            "accuracy": float(np.mean((p > 0.5) == (o == 1))),
            "mean_pred": float(p.mean()),
        }
        if len(o)
        else {"n": 0}
    )


def pick(p_yes: float, ask_yes: float, ask_no: float) -> str | None:
    """The one bet rule for every model: the side whose probability - ask >= 0 (larger edge if both)."""
    e = {"yes": p_yes - ask_yes, "no": (1 - p_yes) - ask_no}
    ok = {k: v for k, v in e.items() if v >= 0}
    return max(ok, key=lambda k: ok[k]) if ok else None


def bet_rows(keys, probs: Sequence[float | None], rule: str) -> list[dict[str, Any]]:
    out = []
    for k, p in zip(keys, probs, strict=True):
        if p is None:
            continue
        side = pick(p, k["ask_yes"], k["ask_no"])
        if side is None:
            continue
        out.append(_bet(k, side, rule))
    return out


def _bet(k: Mapping[str, Any], side: str, rule: str) -> dict[str, Any]:
    market = k["market"]
    sel = {
        "spread": {"yes": "home", "no": "away"},
        "total": {"yes": "over", "no": "under"},
        "moneyline": {"yes": "home", "no": "away"},
    }[market][side]
    if market == "spread":
        line = -k["line_home_margin"] if sel == "home" else k["line_home_margin"]
    elif market == "total":
        line = k["line_total"]
    else:
        line = None
    return {
        "rule": rule,
        "key": k["key"],
        "event_id": k["event_id"],
        "et_date": k["et_date"],
        "market_type": market,
        "selection": sel,
        "line": line,
        "ask": k["ask_yes"] if side == "yes" else k["ask_no"],
    }


def as_served(keys, rule: str) -> list[dict[str, Any]]:
    yes = {"spread": "home", "total": "over", "moneyline": "home"}
    return [_bet(k, "yes" if k["selection"] == yes[k["market"]] else "no", rule) for k in keys]


def grade_bets(bets, scores) -> list[dict[str, Any]]:
    return pnl.attach(bets, scores)


# ------------------------------------------------------------------ guards


def assert_one_read(read_log: Path) -> None:
    if read_log.is_file() and read_log.read_text(encoding="utf-8").strip():
        raise fw.ForwardGuardError(f"{read_log.name} already has an entry: this window's read is one-shot")


def assert_resume_after_crash(read_log: Path, results: Path) -> None:
    """The one narrow exception to the one-read rule: exactly one logged attempt, which produced no results."""
    lines = (
        [x for x in read_log.read_text(encoding="utf-8").splitlines() if x.strip()]
        if read_log.is_file()
        else []
    )
    if len(lines) != 1 or results.exists():
        raise fw.ForwardGuardError("resume-after-crash needs exactly one logged attempt and no results file")


def verify_addendum4() -> dict[str, str]:
    try:
        return lc.verify_pin(ADDENDUM4, ADDENDUM4_SHA)
    except lc.PinError as exc:
        raise fw.ForwardGuardError(f"addendum-4 pin refused: {exc}") from None


def load_candidate(rule: Mapping[str, Any]) -> dict[str, Any]:
    cand = json.loads(CANDIDATE.read_text(encoding="utf-8"))
    h = lc.canonical_sha256({k: cand[k] for k in ("split", "margin", "total")})
    if h != cand["hash"] or h != rule["candidate"]["hash"]:
        raise fw.ForwardGuardError("candidate.json does not match the pinned hash")
    return cand


def _log(path: Path, meta: Mapping[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(meta, sort_keys=True) + "\n")


# ------------------------------------------------------------------ W1 (prior-season holdout)


def w1_rows(cand: Mapping[str, Any], d: pd.DataFrame | None = None) -> pd.DataFrame:
    d = prior_frame() if d is None else d
    h = d[d["et_date"] > cand["split"]["validation_end"]].copy()
    feats = lib_features(h)
    h["cand_margin"] = h["line_margin"].to_numpy(float) + apply(
        cand["margin"], np.vstack([x_margin(f) for f in feats])
    )
    h["cand_total"] = h["line_total"].to_numpy(float) + apply(
        cand["total"], np.vstack([x_total(f) for f in feats])
    )
    prod = pd.read_parquet(
        pnl.fw.REPO / "data/research/nba_lab_261127/base/served_prod_rows.parquet",
        columns=["event_id", "v9_model_margin", "v9_model_total", "lr5_p_home"],
    )
    return h.merge(prod.drop_duplicates("event_id"), on="event_id", how="left")


def w1_family(h: pd.DataFrame, draws: int = fw.DRAWS) -> dict[str, Any]:
    s = h.dropna(subset=["v9_model_margin", "v9_model_total"])
    y, yt = s["y_margin"].to_numpy(float), s["y_total"].to_numpy(float)
    dates = s["et_date"].tolist()
    return {
        "P1_margin_vs_line": paired(np.abs(y - s["line_margin"]), np.abs(y - s["cand_margin"]), dates, draws),
        "P2_margin_vs_served": paired(
            np.abs(y - s["v9_model_margin"]), np.abs(y - s["cand_margin"]), dates, draws
        ),
        "P3_total_vs_served": paired(
            np.abs(yt - s["v9_model_total"]), np.abs(yt - s["cand_total"]), dates, draws
        ),
    }


def cmd_read_w1(args: argparse.Namespace) -> int:
    rule = json.loads(ADDENDUM4.read_text(encoding="utf-8"))
    pin = verify_addendum4()
    cand = load_candidate(rule)
    log = OUT / "read_log_w1.jsonl"
    entry = {
        "window": "W1",
        "addendum4_sha256": pin["rule_sha256"],
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }
    if args.resume_after_crash:
        assert_resume_after_crash(log, OUT / "w1_results.json")
        entry |= {
            "attempt": 2,
            "reason": "attempt 1 crashed in reporting code (AttributeError) before any result "
            "was written or printed; fixed and re-run once",
        }
    else:
        assert_one_read(log)
    _log(log, entry)
    h = w1_rows(cand)
    fam = w1_family(h)
    holm, labels = verdicts(fam)
    s = h.dropna(subset=["v9_model_margin", "v9_model_total"])
    y, yt = s["y_margin"].to_numpy(float), s["y_total"].to_numpy(float)
    sig, sigt = cand["margin"]["sigma"], cand["total"]["sigma"]
    cover_keep = (y != s["line_margin"]).to_numpy()
    oc = (y > s["line_margin"]).astype(int).to_numpy()[cover_keep]
    p_c = np.asarray(norm.cdf((s["cand_margin"] - s["line_margin"]) / sig))[cover_keep]
    p_v9 = np.asarray(norm.cdf((s["v9_model_margin"] - s["line_margin"]) / ev.SIGMA["spread"]))[cover_keep]
    over_keep = (yt != s["line_total"]).to_numpy()
    oo = (yt > s["line_total"]).astype(int).to_numpy()[over_keep]
    po_c = np.asarray(norm.cdf((s["cand_total"] - s["line_total"]) / sigt))[over_keep]
    po_v9 = np.asarray(norm.cdf((s["v9_model_total"] - s["line_total"]) / ev.SIGMA["total"]))[over_keep]
    ml = s.dropna(subset=["lr5_p_home"])
    oml = (ml["y_margin"] > 0).astype(int).to_numpy()
    p_ml_c = np.asarray(norm.cdf(ml["cand_margin"] / sig))
    descr = {
        "margin": {
            "candidate": point(s["cand_margin"], y),
            "line": point(s["line_margin"], y),
            "served v9 (replay)": point(s["v9_model_margin"], y),
        },
        "total": {
            "candidate": point(s["cand_total"], yt),
            "line": point(s["line_total"], yt),
            "served v9 total (replay)": point(s["v9_model_total"], yt),
        },
        "cover_at_close": {
            "candidate": prob(p_c, oc),
            "served v9 (replay)": prob(p_v9, oc),
            "coin flip": prob(np.full(len(oc), 0.5), oc),
        },
        "over_at_close": {"candidate": prob(po_c, oo), "served v9 total (replay)": prob(po_v9, oo)},
        "moneyline": {
            "candidate": prob(p_ml_c, oml),
            "served lr-v5 (replay, partly in-sample)": prob(ml["lr5_p_home"], oml),
        },
    }
    descr["pnl_proxy_pinned_ask_0505"] = w1_pnl(s, p_c, p_v9, oc, cover_keep, po_c, po_v9, oo, over_keep)
    payload = {
        "window": "W1 prior-season holdout",
        "addendum4_sha256": pin["rule_sha256"],
        "label": "PRIOR-SEASON HOLDOUT; windows partly read before (see doc)",
        "n_holdout_rows": len(h),
        "n_with_served_replay": len(s),
        "dates": [s["et_date"].min(), s["et_date"].max()],
        "family": fam,
        "holm_p": holm,
        "verdicts": labels,
        "descriptive": descr,
        "outcome_join_audit": h.attrs.get("audit") if hasattr(h, "attrs") else None,
    }
    ev.write_json(OUT / "w1_results.json", payload)
    print(json.dumps({"verdicts": labels, "holm": holm}, indent=1))
    return 0


def w1_pnl(s, p_c, p_v9, oc, ck, po_c, po_v9, oo, ok) -> dict[str, Any]:
    """Prior seasons have no Polymarket asks: both sides priced at the phase-1 pinned 50.5 c (descriptive)."""
    out = {}
    dates_c = s["et_date"].to_numpy()[ck]
    dates_o = s["et_date"].to_numpy()[ok]
    for name, p, o, dates in (
        ("spread candidate", p_c, oc, dates_c),
        ("spread served v9 (replay)", p_v9, oc, dates_c),
        ("total candidate", po_c, oo, dates_o),
        ("total served v9 (replay)", po_v9, oo, dates_o),
    ):
        bets = []
        for pi, oi, di in zip(p, o, dates, strict=True):
            side = pick(float(pi), W1_PINNED_ASK, W1_PINNED_ASK)
            if side is None:
                continue
            win = int(oi) if side == "yes" else 1 - int(oi)
            bets.append(
                {
                    "event_id": str(di) + str(pi),
                    "et_date": di,
                    "ask": W1_PINNED_ASK,
                    "outcome": win,
                    "units": pnl.units(win, W1_PINNED_ASK),
                    "units_gross": pnl.units(win, W1_PINNED_ASK, gross=True),
                }
            )
        out[name] = pnl.summarize(bets)
        out[name].pop("cumulative_units_by_date", None)
    return out


# ------------------------------------------------------------------ W2 / W3 (2026-27)


def forward_window(cand, engine, meta, ledger, et_from: str, et_to: str) -> dict[str, Any]:
    """Outcome-free rows of one 2026-27 window: per-game accuracy rows and per-key PnL rows."""
    in_win = {e: m for e, m in meta.items() if et_from <= m["et_date"] <= et_to}
    rows, causes = acc.earliest_per_game(ledger, in_win)
    nocall = Counter()

    def feats(eid: str, t: str):
        m = in_win[eid]
        f, why = engine.game(
            str(m["home_team_id"]), str(m["away_team_id"]), 2027, m["et_date"], m["event_start_utc"], t
        )
        nocall[why] += 1
        return f

    games_s, games_t = [], []
    for eid, r in sorted(rows.get((acc.V9S, "spread"), {}).items()):
        f = feats(eid, r["created_at_utc"])
        if f is None:
            continue
        cm, _ = corrections(cand, f)
        games_s.append(
            {
                "event_id": eid,
                "et_date": r["et_date"],
                "line": r["home_line"],
                "served": r["mean"],
                "served_p": r["p_home_cover"],
                "cand": r["home_line"] + cm,
                "cand_p": float(norm.cdf(cm / cand["margin"]["sigma"])),
                "features": f,
            }
        )
    for eid, r in sorted(acc.served_total(rows).items()):
        f = feats(eid, r["created_at_utc"])
        if f is None:
            continue
        _, ct = corrections(cand, f)
        games_t.append(
            {
                "event_id": eid,
                "et_date": r["et_date"],
                "line": r["line"],
                "served": r["mean"],
                "served_p": r["p_over"],
                "model": r["model"],
                "cand": r["line"] + ct,
                "cand_p": float(norm.cdf(ct / cand["total"]["sigma"])),
            }
        )
    keys: dict[str, list[dict[str, Any]]] = {}
    for label_, model, market in (
        ("spread", acc.V9S, "spread"),
        ("total v9", acc.V9T, "total"),
        ("total v9.2", acc.V92T, "total"),
        ("moneyline", acc.LR5, "moneyline"),
    ):
        ks, _ = key_rows(ledger, model, market, in_win)
        for k in ks:
            if market == "moneyline":
                # market + correction: the ML mid of the key's own snapshot, shifted by the availability
                # correction in margin units (no spread line exists at most ML decision times)
                f = feats(k["event_id"], k["created_at_utc"])
                mid = min(max((k["ask_yes"] + 1.0 - k["ask_no"]) / 2.0, 1e-4), 1 - 1e-4)
                k["cand_p_yes"] = (
                    None
                    if f is None
                    else float(norm.cdf(norm.ppf(mid) + corrections(cand, f)[0] / cand["margin"]["sigma"]))
                )
            else:
                f = feats(k["event_id"], k["created_at_utc"])
                if f is None:
                    k["cand_p_yes"] = None
                elif market == "spread":
                    k["cand_p_yes"] = float(norm.cdf(corrections(cand, f)[0] / cand["margin"]["sigma"]))
                else:
                    k["cand_p_yes"] = float(norm.cdf(corrections(cand, f)[1] / cand["total"]["sigma"]))
        keys[label_] = ks
    first_ml: dict[str, dict[str, Any]] = {}
    for k in sorted(keys["moneyline"], key=lambda k: (k["created_at_utc"], k["key"])):
        first_ml.setdefault(k["event_id"], k)
    games_m = [
        {"event_id": e, "et_date": k["et_date"], "served_p": k["served_p_yes"], "cand_p": k["cand_p_yes"]}
        for e, k in sorted(first_ml.items())
        if k["cand_p_yes"] is not None
    ]
    return {
        "spread": games_s,
        "total": games_t,
        "moneyline": games_m,
        "keys": keys,
        "parse_causes": causes,
        "nocall": dict(nocall),
        "n_window_games": len(in_win),
    }


def forward_eval(win: Mapping[str, Any], scores, fits_line: Mapping[str, Any]) -> dict[str, Any]:
    sp, tt, ml = win["spread"], win["total"], win["moneyline"]
    for r in sp:
        s = scores[r["event_id"]]
        r["y"] = s["home_score"] - s["away_score"]
    for r in tt:
        s = scores[r["event_id"]]
        r["y"] = s["home_score"] + s["away_score"]
    for r in ml:
        s = scores[r["event_id"]]
        r["y"] = int(s["home_score"] > s["away_score"])
    y = np.asarray([r["y"] for r in sp], float)
    yt = np.asarray([r["y"] for r in tt], float)
    ds, dt = [r["et_date"] for r in sp], [r["et_date"] for r in tt]
    la = fits_line
    line_a = np.asarray([la["a"] + la["b"] * r["line"] for r in sp])
    fam = {
        "P1_margin_vs_line": paired(
            np.abs(y - [r["line"] for r in sp]), np.abs(y - [r["cand"] for r in sp]), ds
        ),
        "P2_margin_vs_served": paired(
            np.abs(y - [r["served"] for r in sp]), np.abs(y - [r["cand"] for r in sp]), ds
        ),
        "P3_total_vs_served": paired(
            np.abs(yt - [r["served"] for r in tt]), np.abs(yt - [r["cand"] for r in tt]), dt
        ),
    }
    cov = [r for r in sp if r["y"] != r["line"]]
    oc = np.asarray([int(r["y"] > r["line"]) for r in cov])
    ov = [r for r in tt if r["y"] != r["line"]]
    oo = np.asarray([int(r["y"] > r["line"]) for r in ov])
    oml = np.asarray([r["y"] for r in ml])
    descr = {
        "margin": {
            "candidate": point([r["cand"] for r in sp], y),
            "served v9": point([r["served"] for r in sp], y),
            "line": point([r["line"] for r in sp], y),
            "line baseline A": point(line_a, y),
        },
        "total": {
            "candidate": point([r["cand"] for r in tt], yt),
            "served total": point([r["served"] for r in tt], yt),
            "line": point([r["line"] for r in tt], yt),
        },
        "cover": {
            "candidate": prob([r["cand_p"] for r in cov], oc),
            "served v9": prob([r["served_p"] for r in cov], oc),
            "line baseline A": prob(
                [float(norm.cdf((la["a"] + (la["b"] - 1) * r["line"]) / la["sigma"])) for r in cov], oc
            ),
            "coin flip": prob(np.full(len(oc), 0.5), oc),
        },
        "over": {
            "candidate": prob([r["cand_p"] for r in ov], oo),
            "served total": prob([r["served_p"] for r in ov], oo),
        },
        "moneyline": {
            "candidate": prob([r["cand_p"] for r in ml], oml),
            "served lr-v5": prob([r["served_p"] for r in ml], oml),
        },
        "candidate_correction_points": {
            "margin_abs_mean": float(np.mean([abs(r["cand"] - r["line"]) for r in sp])) if sp else None,
            "total_abs_mean": float(np.mean([abs(r["cand"] - r["line"]) for r in tt])) if tt else None,
        },
    }
    # PnL: same rule for every model (prob - real ask >= 0), plus as-served
    bets = []
    for label_, ks in win["keys"].items():
        bets += as_served(ks, f"{label_} as served (all keys)")
        bets += bet_rows(ks, [k["served_p_yes"] for k in ks], f"{label_} served prob, rule")
        bets += bet_rows(ks, [k["cand_p_yes"] for k in ks], f"{label_} candidate, rule")
        if label_ == "spread":
            bets += bet_rows(
                ks,
                [
                    float(norm.cdf((la["a"] + (la["b"] - 1) * k["line_home_margin"]) / la["sigma"]))
                    for k in ks
                ],
                "spread line baseline A, rule",
            )
    graded = grade_bets(bets, scores)
    by: dict[str, list] = defaultdict(list)
    for b in graded:
        by[b["rule"]].append(b)
    pnl_table = {}
    for r, v in sorted(by.items()):
        s = pnl.summarize(v)
        s.pop("cumulative_units_by_date", None)
        pnl_table[r] = s
    holm, labels = verdicts(fam)
    return {
        "family": fam,
        "holm_p": holm,
        "verdicts": labels,
        "descriptive": descr,
        "pnl": pnl_table,
        "candidate_nocall_keys": {
            lbl: sum(1 for k in ks if k["cand_p_yes"] is None) for lbl, ks in win["keys"].items()
        },
    }


def _scores_for(win) -> dict[str, Any]:
    ids = sorted(
        {r["event_id"] for part in ("spread", "total", "moneyline") for r in win[part]}
        | {k["event_id"] for ks in win["keys"].values() for k in ks}
    )
    meta = forward_meta()
    rows = [{"event_id": e, "event_start_utc": meta[e]["event_start_utc"], "season_year": 2027} for e in ids]
    joined, audit = fw.join_forward_outcomes(rows, lc.load_jsonl(fw.HISTORY), allow_current_season=True)
    if len(joined) != len(ids):
        raise fw.ForwardGuardError("a window game has no score")
    return {r["event_id"]: r for r in joined}, audit


def cmd_read_forward(args: argparse.Namespace, window: str) -> int:
    if not args.allow_2026_27_outcomes:
        print(f"REFUSED: the {window} read needs {fw.OPT_IN_FLAG}")
        return 2
    rule = json.loads(ADDENDUM4.read_text(encoding="utf-8"))
    pin = verify_addendum4()
    cand = load_candidate(rule)
    if lc._git("ls-files", "--error-unmatch", str((OUT / "counts.json").relative_to(REPO))).returncode != 0:
        raise fw.ForwardGuardError("counts.json must be committed before any read")
    log = OUT / f"read_log_{window.lower()}.jsonl"
    assert_one_read(log)
    root = lc.runtime_root(args.runtime_root)
    engine, meta = forward_engine()
    ledger = fw.load_forward_ledger(root / "ledgers" / "ledgers.db")
    lo, hi = ("2026-07-01", W2_END_ET) if window == "W2" else ("2026-11-26", "2099-12-31")
    win = forward_window(cand, engine, meta, ledger, lo, hi)
    if window == "W3" and len(win["spread"]) < W3_MIN_GAMES:
        print(
            f"REFUSED: W3 has {len(win['spread'])} settled buildable games (< {W3_MIN_GAMES}); no outcome read"
        )
        return 2
    _log(
        log,
        {
            "window": window,
            "addendum4_sha256": pin["rule_sha256"],
            "timestamp_utc": datetime.now(UTC).isoformat(),
        },
    )
    scores, audit = _scores_for(win)
    fits = json.loads(fw.FROZEN_FITS.read_text(encoding="utf-8"))
    res = forward_eval(win, scores, fits["margin_on_line_a"])
    payload = {
        "window": window,
        "label": "PROVISIONAL (read 3 times before)" if window == "W2" else "CONFIRMATORY",
        "addendum4_sha256": pin["rule_sha256"],
        "outcome_join_audit": audit,
        "n_games": {p: len(win[p]) for p in ("spread", "total", "moneyline")},
        "nocall": win["nocall"],
        **res,
    }
    ev.write_json(OUT / f"{window.lower()}_results.json", payload)
    print(json.dumps({"verdicts": res["verdicts"], "holm": res["holm_p"]}, indent=1))
    return 0


# ------------------------------------------------------------------ build / inventory / counts


def cmd_inventory(args: argparse.Namespace) -> int:
    root = lc.runtime_root(args.runtime_root)
    meta = forward_meta()
    pdf_days = {
        p.name: len(list(p.glob("*.pdf")))
        for p in sorted((root / "injury_reports" / "nba").glob("*"))
        if p.is_dir()
    }
    research = json.loads(
        (REPO / "data/research/nba_v10/injury_reports/PROVENANCE.json").read_text(encoding="utf-8")
    )
    payload = {
        "label": "OUTCOME-FREE data inventory",
        "official_injury_reports_research_archive": {
            "path": "data/research/nba_v10/injury_reports/rows/<YYYY-MM>.jsonl.gz",
            "first_day": research.get("first_day"),
            "last_day": research.get("last_day"),
            "observed_at": research.get("observed_at"),
        },
        "official_injury_report_pdfs_runtime": {
            "path": "<runtime>/injury_reports/nba/<date>/*.pdf (unparsed live capture)",
            "pdfs_per_day": pdf_days,
        },
        "live_box_scores_2026_27": {
            "path": "data/availability/nba/espn_boxscores/<event_id>.json",
            "completed_2026_27_games": len(meta),
            "with_box": sum((LIVE_BOX / f"{e}.json").is_file() for e in meta),
        },
        "prior_player_minutes": "data/research/nba_lab_261127/base/player_games.parquet (2016-17 .. 2025-26)",
        "phase1_N11_library": "library.parquet N11__{h,a}_{starters_out,min_share_lost}, 2021-22 .. 2025-26, 99% coverage",
        "served_v9_availability_term": "payload features availability_points_gap_input / availability_margin_component / "
        "availability_total_loss_input (live ESPN injuries at decision time); 2026-27 ledger rows only, no history -> "
        "cannot train on <= 2025-26",
        "espn_injury_snapshots": "data/availability/nba/espn_injury_snapshots (live-only signal, no history)",
        "injury_latency_events": "outputs/nba/injury_latency_events.csv (another session's untracked file; not used)",
        "gaps": [
            (
                "the research archive ends with reports observed 2026-11-20T04:45Z; runtime PDF capture starts "
                "2026-11-21 (38 PDFs that day), so 2026-11-20 games only see the previous night's report"
            ),
            (
                "runtime PDFs are unparsed: this module parses them read-only with the existing parser "
                "(model_prediction.data_sources.nba_injury_report.parse_report) into outputs/nba/challenger_261127/"
            ),
            (
                "no historical decision-time sportsbook / Polymarket lines for 2021-22 .. 2025-26: the candidate is "
                "trained against the CLOSE line, which already prices late injury news"
            ),
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    ev.write_json(OUT / "inventory.json", payload)
    print(json.dumps(payload, indent=1)[:3000])
    return 0


def parity_check(sample_season: int = 2026, max_games: int = 400) -> dict[str, Any]:
    """My PIT builder vs the phase-1 library N11 values on prior-season games (decision time = tip)."""
    box = prior_box_games([sample_season])
    coh = pd.read_parquet(COHORT)
    coh = coh[coh["season_year"] == sample_season]
    inj = load_injury_index(sorted({d[:7] for d in coh["et_date"]}))
    names = team_names({})
    eng = Availability(box, inj, names)
    lib = pd.read_parquet(
        ft.LIBRARY_PATH,
        columns=["event_id"] + [f"N11__{s}_{k}" for s in "ha" for k in ("starters_out", "min_share_lost")],
    )
    lib = lib.dropna().set_index("event_id")
    diffs, n, nocall = [], 0, Counter()
    for r in coh.sort_values("et_date").itertuples():
        if r.event_id not in lib.index or n >= max_games:
            continue
        f, why = eng.game(
            str(r.home_team_id),
            str(r.away_team_id),
            sample_season,
            r.et_date,
            r.event_start_utc,
            r.event_start_utc,
        )
        nocall[why] += 1
        if f is None:
            continue
        n += 1
        L = lib.loc[r.event_id]
        diffs.append(
            max(
                abs(f["h_lost"] - L["N11__h_min_share_lost"]),
                abs(f["a_lost"] - L["N11__a_min_share_lost"]),
                abs(f["h_out"] - L["N11__h_starters_out"]),
                abs(f["a_out"] - L["N11__a_starters_out"]),
            )
        )
    d = np.asarray(diffs)
    return {
        "season": sample_season,
        "games_compared": n,
        "causes": dict(nocall),
        "exact_share": float(np.mean(d < 1e-9)) if n else None,
        "within_0_02_share": float(np.mean(d < 0.02)) if n else None,
        "max_abs_diff": float(d.max()) if n else None,
    }


def cmd_build(args: argparse.Namespace) -> int:
    root = lc.runtime_root(args.runtime_root)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows, stats = parse_runtime_pdfs(root, "2026-11-20T04:45:00Z")
    with gzip.open(RUNTIME_ROWS, "wt", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r, sort_keys=True) + "\n")
    parity = parity_check()
    d = prior_frame()
    cand = fit_candidate(d)
    cand["prior_outcome_join_audit"] = d.attrs.get("audit")
    cand["runtime_pdf_parse"] = stats
    cand["runtime_rows_sha256"] = lc.file_sha256(RUNTIME_ROWS)
    cand["n11_parity_vs_phase1_library"] = parity
    cand["generated_utc"] = datetime.now(UTC).isoformat()
    ev.write_json(CANDIDATE, cand)
    print(
        json.dumps(
            {
                k: cand[k]
                for k in (
                    "split",
                    "margin",
                    "total",
                    "hash",
                    "n11_parity_vs_phase1_library",
                    "runtime_pdf_parse",
                )
            },
            indent=1,
            default=str,
        ),
        round(time.time() - t0),
    )
    return 0


def fabricated_scores(eids_lines: Mapping[str, tuple[float, float]], seed: int) -> dict[str, dict[str, int]]:
    rng = np.random.default_rng(seed)
    out = {}
    for eid, (cm, ct) in sorted(eids_lines.items()):
        m, t = cm + rng.normal(0, 13), ct + rng.normal(0, 18)
        h, a = round((t + m) / 2), round((t - m) / 2)
        out[eid] = {"home_score": h + (h == a), "away_score": a}
    return out


def cmd_counts(args: argparse.Namespace) -> int:
    rule = json.loads(ADDENDUM4.read_text(encoding="utf-8"))
    pin = verify_addendum4()
    cand = load_candidate(rule)
    root = lc.runtime_root(args.runtime_root)
    # W1: n and dates are outcome-free (the frame join is prior-season, already used for the fit's split)
    d = prior_frame()
    h = d[d["et_date"] > cand["split"]["validation_end"]]
    prod = pd.read_parquet(
        REPO / "data/research/nba_lab_261127/base/served_prod_rows.parquet",
        columns=["event_id", "v9_model_margin"],
    )
    w1_n = int(h["event_id"].isin(set(prod.dropna()["event_id"])).sum())
    w1_dates = h["et_date"].nunique()
    engine, meta = forward_engine()
    ledger = fw.load_forward_ledger(root / "ledgers" / "ledgers.db")
    w2 = forward_window(cand, engine, meta, ledger, "2026-07-01", W2_END_ET)
    w3 = forward_window(cand, engine, meta, ledger, "2026-11-26", "2099-12-31")
    # W2 MDE from fabricated nulls through the real family code
    ses: dict[str, list[float]] = defaultdict(list)
    centre = {r["event_id"]: (r["line"], 224.0) for r in w2["spread"]}
    for r in w2["total"]:
        centre[r["event_id"]] = (centre.get(r["event_id"], (0.0, 0.0))[0], r["line"])
    for seed in range(3000, 3000 + FAB_SEEDS):
        sc = fabricated_scores(centre, seed)
        y = np.asarray(
            [sc[r["event_id"]]["home_score"] - sc[r["event_id"]]["away_score"] for r in w2["spread"]], float
        )
        yt = np.asarray(
            [sc[r["event_id"]]["home_score"] + sc[r["event_id"]]["away_score"] for r in w2["total"]], float
        )
        ds, dt = [r["et_date"] for r in w2["spread"]], [r["et_date"] for r in w2["total"]]
        ses["P1_margin_vs_line"].append(
            paired(
                np.abs(y - [r["line"] for r in w2["spread"]]),
                np.abs(y - [r["cand"] for r in w2["spread"]]),
                ds,
                FAB_DRAWS,
            )["se"]
        )
        ses["P2_margin_vs_served"].append(
            paired(
                np.abs(y - [r["served"] for r in w2["spread"]]),
                np.abs(y - [r["cand"] for r in w2["spread"]]),
                ds,
                FAB_DRAWS,
            )["se"]
        )
        ses["P3_total_vs_served"].append(
            paired(
                np.abs(yt - [r["served"] for r in w2["total"]]),
                np.abs(yt - [r["cand"] for r in w2["total"]]),
                dt,
                FAB_DRAWS,
            )["se"]
        )
    z = float(norm.ppf(1 - ALPHA / (2 * K)) + norm.ppf(0.80))
    w2_mde = {m: z * float(np.median(v)) for m, v in ses.items()}
    w2_n = len(w2["spread"])
    per_day = w2_n / max(1, len({r["et_date"] for r in w2["spread"]}))
    payload = {
        "label": "OUTCOME-FREE counts and MDE before any addendum-4 read",
        "addendum4_sha256": pin["rule_sha256"],
        "W1": {
            "n_games": w1_n,
            "n_dates": int(w1_dates),
            "dates": [str(h["et_date"].min()), str(h["et_date"].max())],
            "mde_note": "W1 MDE scales from W2 by sqrt(n_W2 / n_W1)",
            "mde": {m: v * math.sqrt(w2_n / w1_n) for m, v in w2_mde.items()} if w1_n else None,
        },
        "W2": {
            "n_games_spread": w2_n,
            "n_games_total": len(w2["total"]),
            "n_games_moneyline": len(w2["moneyline"]),
            "window_games": w2["n_window_games"],
            "nocall": w2["nocall"],
            "mde": w2_mde,
            "pnl_keys": {k: len(v) for k, v in w2["keys"].items()},
            "candidate_nocall_keys": {
                k: sum(1 for x in v if x["cand_p_yes"] is None) for k, v in w2["keys"].items()
            },
            "roi_mde_spread_all_keys": pnl.roi_mde([k["ask_yes"] for k in w2["keys"]["spread"]]),
        },
        "W3": {
            "settled_buildable_games_now": len(w3["spread"]),
            "required": W3_MIN_GAMES,
            "games_per_day_observed": per_day,
            "projected_date_for_200": (
                datetime(2026, 11, 26, tzinfo=UTC) + timedelta(days=math.ceil(W3_MIN_GAMES / per_day))
            )
            .date()
            .isoformat(),
            "mde_at_200": {m: v * math.sqrt(w2_n / W3_MIN_GAMES) for m, v in w2_mde.items()},
        },
        "insufficient_n_rule": f"n_games < {MIN_N} -> INSUFFICIENT-N (per family member)",
    }
    ev.write_json(OUT / "counts.json", payload)
    print(json.dumps(payload, indent=1, default=str))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("inventory", "build", "verify-pin", "counts", "read-w1", "read-w2", "read-w3"):
        p = sub.add_parser(name)
        p.add_argument("--runtime-root")
        if name == "read-w1":
            p.add_argument("--resume-after-crash", action="store_true")
        if name in ("read-w2", "read-w3"):
            p.add_argument("--allow-2026-27-outcomes", dest="allow_2026_27_outcomes", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "verify-pin":
            print(verify_addendum4())
            return 0
        if args.cmd in ("read-w2", "read-w3"):
            return cmd_read_forward(args, args.cmd[-2:].upper())
        return {"inventory": cmd_inventory, "build": cmd_build, "counts": cmd_counts, "read-w1": cmd_read_w1}[
            args.cmd
        ](args)
    except (fw.ForwardGuardError, lc.CurrentSeasonOutcomeError, lc.PinError) as exc:
        print(f"REFUSED: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
