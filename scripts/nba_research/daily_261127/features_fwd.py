"""FEATURES workstream: the phase-1 feature library extended to 2026-27 games (quick-261127-daily-nba). RESEARCH ONLY.

Phase 1 (``lab_261127``) built 86 spread / total feature candidates (V1-V9 improved families, N1-N12 new
groups, J1 / J2 joint) and screened them on prior seasons; they were NOT-BUILDABLE for 2026-27 because no
2026-27 team box was parsed. All 270 completed 2026-27 regular-season games already sit in the repo's live
summary capture (``data/availability/nba/espn_boxscores/``), so no ESPN fetch is needed: they are parsed through
the phase-1 ``build_base.parse_game`` (key allowlist: boxscore / plays / header / gameInfo) and the phase-1
``features.build_library`` is run unchanged over prior seasons + 2026-27.

Point in time: ``build_library`` scores every game of ET date D from state built on games before D. The
2026-27 past-game scores fed to it come only through the phase-2 opt-in join, and only for games with ET date
before ``score_cutoff`` (pre-pin: the first test day, so test-day outcomes never enter; at the logged read: all).
Prior-season rows must reproduce the committed phase-1 library exactly (parity gate, fail closed).

Fits: each candidate's option and ridge alpha are the ones phase 1 chose on its validation split
(``validation_screen.json``); the model is fit on the phase-1 train split (<= 2023-01-04) with the phase-1
code (``Evaluator.evaluate_option``). Nothing is re-tuned on 2026-27. The 2026-27 line is the decision-time
Polymarket line of the served first sighting, never a close.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import common as c
import numpy as np
import pandas as pd
from scipy.stats import norm

fw, lc = c.fw, c.lc
LAB = c.REPO / "scripts" / "nba_research" / "lab_261127"
sys.path.insert(0, str(LAB))
import build_base as bb
import evaluate as ev
import features as ft

SCREEN = c.REPO / "outputs" / "nba" / "lab_261127" / "validation_screen.json"
FEATURE_RULE = LAB / "rule_feature_lab_261127.json"
SEASON = fw.FORWARD_SEASON_YEAR
# N11 (official-report availability) is the one family not rebuilt here: features.build_injury_assignments
# reads prior-season report rows only, and the 2026-27 availability candidate was already built and read in
# challenger_261127 (W2: no gain over the line). Its candidates are charged there, not in this K.
EXCLUDED_FAMILIES = {"N11": "ALREADY-TESTED for 2026-27 in challenger_261127 (W2); not rebuilt here"}
PARITY_TOL = 1e-9


def file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------ 2026-27 team / player games


def forward_events() -> list[dict[str, Any]]:
    """Completed 2026-27 regular-season games (schedule fields only, no score)."""
    hist = fw.load_history_outcome_free()
    meta = {}
    for rec in lc.load_jsonl(fw.HISTORY):
        eid = str(rec.get("event_id"))
        if eid in hist:
            meta[eid] = {
                "event_id": eid,
                "season_year": SEASON,
                "season_type": "regular-season",
                "event_start_utc": str(rec["event_start_utc"]),
                "et_date": lc.et_date_of(rec["event_start_utc"]),
                "home_team_id": str(rec.get("home_team_id")),
                "away_team_id": str(rec.get("away_team_id")),
                "home": rec.get("home_team"),
                "away": rec.get("away_team"),
            }
    return sorted(meta.values(), key=lambda e: (e["et_date"], e["event_id"]))


def parse_forward_games(
    events: Sequence[Mapping[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    team_rows: list[dict[str, Any]] = []
    player_rows: list[dict[str, Any]] = []
    sources: Counter = Counter()
    for e in events:
        path = bb.LIVE_BOX / f"{e['event_id']}.json"
        if not path.is_file():
            sources["missing"] += 1
            continue
        try:
            payload = bb._read_json(path)["payload"]
            plays = payload.get("plays") or []
            teams, players, _m = bb.parse_game(e, payload, plays)
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
            sources["parse_error"] += 1
            continue
        if not teams:
            sources["no_box"] += 1
            continue
        sources["live_capture"] += 1
        team_rows += teams
        player_rows += players
    return pd.DataFrame(team_rows), pd.DataFrame(player_rows), dict(sources)


def forward_cohort(
    events: Sequence[Mapping[str, Any]], lines: Mapping[str, Mapping[str, float]]
) -> pd.DataFrame:
    """2026-27 cohort rows. line_total feeds only the referee history of PAST games (N12): the ESPN
    book-median close where held, else the served first-sighting line."""
    espn = bb.load_espn_close()
    rows = []
    for e in events:
        close = espn.get(e["event_id"], {})
        lt = close.get("espn_line_total")
        lm = close.get("espn_line_margin")
        own = lines.get(e["event_id"], {})
        rows.append(
            {
                **{
                    k: e[k] for k in ("event_id", "season_year", "et_date", "event_start_utc", "home", "away")
                },
                "home_team_id": e["home_team_id"],
                "away_team_id": e["away_team_id"],
                "line_margin": float(lm) if lm is not None else own.get("line_margin", np.nan),
                "line_total": float(lt) if lt is not None else own.get("line_total", np.nan),
                "competition_type": "STD",
            }
        )
    return pd.DataFrame(rows)


def forward_scores(events: Sequence[Mapping[str, Any]], score_cutoff: str | None) -> tuple[dict, dict]:
    """2026-27 final scores for library STATE only (games before ``score_cutoff``), via the opt-in join."""
    keep = [e for e in events if score_cutoff is None or e["et_date"] < score_cutoff]
    rows = [
        {"event_id": e["event_id"], "event_start_utc": e["event_start_utc"], "season_year": SEASON}
        for e in keep
    ]
    joined, audit = fw.join_forward_outcomes(rows, lc.load_jsonl(fw.HISTORY), allow_current_season=True)
    return {r["event_id"]: (int(r["home_score"]), int(r["away_score"])) for r in joined}, audit


def build_extended_library(
    score_cutoff: str | None, lines: Mapping[str, Mapping[str, float]]
) -> dict[str, Any]:
    prior = ft.load_inputs()  # phase-1 inputs, guarded prior-season only
    prior_scores, prior_audit = ft.past_game_scores(ft.clean_team_games(prior["team_games"]))
    injury, inj_stats = ft.build_injury_assignments(prior["cohort"], prior["player_games"])
    events = forward_events()
    tg27, pg27, sources = parse_forward_games(events)
    co27 = forward_cohort(events, lines)
    sc27, audit27 = forward_scores(events, score_cutoff)
    inputs = {
        "cohort": pd.concat(
            [prior["cohort"], co27[[c_ for c_ in co27.columns if c_ in prior["cohort"].columns]]],
            ignore_index=True,
        ),
        "team_games": pd.concat([prior["team_games"], tg27], ignore_index=True),
        "player_games": pd.concat([prior["player_games"], pg27], ignore_index=True),
        "served": prior["served"],
    }
    lib = ft.build_library(inputs, {**prior_scores, **sc27}, injury)
    committed = pd.read_parquet(ft.LIBRARY_PATH)
    parity = library_parity(lib, committed)
    if not parity["ok"]:
        raise fw.ForwardGuardError(f"extended library does not reproduce the phase-1 library: {parity}")
    fwd = lib[lib["season_year"] == SEASON].reset_index(drop=True)
    return {
        "library_2027": fwd,
        "parity": parity,
        "sources": sources,
        "score_cutoff": score_cutoff,
        "forward_score_audit": audit27,
        "prior_score_audit": prior_audit,
        "injury_prior_stats": {k: inj_stats[k] for k in ("games", "games_with_report", "match_rate")},
        "n_events": len(events),
    }


def library_parity(lib: pd.DataFrame, committed: pd.DataFrame) -> dict[str, Any]:
    prior = lib[lib["season_year"] < SEASON].sort_values("event_id").reset_index(drop=True)
    ref = committed.sort_values("event_id").reset_index(drop=True)
    if len(prior) != len(ref) or list(prior["event_id"]) != list(ref["event_id"]):
        return {"ok": False, "why": "row set differs", "n": len(prior), "n_ref": len(ref)}
    worst, bad = 0.0, []
    for col in ref.columns:
        a, b = prior[col], ref[col]
        if a.dtype.kind in "fi" and b.dtype.kind in "fi":
            x, y = a.to_numpy(float), b.to_numpy(float)
            both_nan = np.isnan(x) & np.isnan(y)
            d = np.where(both_nan, 0.0, np.abs(x - y))
            d = np.nan_to_num(d, nan=np.inf)
            m = float(d.max()) if len(d) else 0.0
            worst = max(worst, m)
            if m > PARITY_TOL:
                bad.append(col)
        elif not a.astype(str).equals(b.astype(str)):
            bad.append(col)
    return {
        "ok": not bad,
        "rows": len(ref),
        "columns": len(ref.columns),
        "max_abs_dev": worst,
        "bad_columns": bad[:10],
    }


# ------------------------------------------------------------------ frozen candidate fits (prior seasons only)


def candidate_specs() -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    rule = json.loads(FEATURE_RULE.read_text(encoding="utf-8"))
    screen = json.loads(SCREEN.read_text(encoding="utf-8"))
    chosen = {r["id"]: r for r in screen["results"]}
    keep, dropped = [], []
    for s in rule["candidates"]:
        if s["kind"] in ("calibration", "joint_coherent_ml") or s["market"] not in ("spread", "total"):
            continue
        if s["family"] in EXCLUDED_FAMILIES:
            dropped.append({"id": s["id"], "why": EXCLUDED_FAMILIES[s["family"]]})
            continue
        r = chosen[s["id"]]
        keep.append(
            s
            | {"chosen": r["chosen"], "validation_point": r["stat"]["point"], "primary_metric": r["primary"]}
        )
    return keep, rule, dropped


def prior_evaluator(rule: Mapping[str, Any]) -> ev.Evaluator:
    """The phase-1 evaluator on library rows before the phase-1 holdout (train + validation outcomes only)."""
    frames = ev.load_frames()
    base = frames["base"]
    part = base[base["et_date"] < rule["split"]["holdout_start"]]
    joined, _audit = lc.join_outcomes(
        part[["event_id", "season_year", "event_start_utc"]].to_dict("records"),
        lc.load_jsonl(ev.ft.SCOREBOARD),
    )
    return ev.Evaluator(copy.deepcopy(rule), frames, ev.attach(part, joined), draws=0)


def predict_forward(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    """frame: 2026-27 library rows merged with decision lines ``line_margin`` / ``line_total``.

    Returns per-candidate predictions (point and side-A probability) and the fit log (hash per fit)."""
    specs, rule, dropped = candidate_specs()
    e = prior_evaluator(rule)
    cols: dict[str, Any] = {"event_id": frame["event_id"].astype(str).to_numpy()}
    log = []
    for s in specs:
        train = e.rows(s, "train")
        opt = s["options"][s["chosen"]["option"]]
        line_col = "line_margin" if s["market"] == "spread" else "line_total"
        ok = frame[line_col].notna()
        fitted, pred, resid_sd, _ = e.evaluate_option(s, opt, s["chosen"]["alpha"] or 1.0, train, frame)
        point = pred if s["target"] == "a" else frame[line_col].to_numpy(float) + pred
        point = np.where(ok, point, np.nan)
        line = frame[line_col].to_numpy(float)
        if s["market"] == "spread":
            p_a = norm.cdf((point - line) / resid_sd)
        else:
            p_a = 1.0 - norm.cdf((line - point) / resid_sd)
        cols[f"{s['id']}::point"] = point
        cols[f"{s['id']}::p_a"] = np.where(ok, np.clip(p_a, 1e-6, 1 - 1e-6), np.nan)
        model = fitted[1]
        coef = getattr(model, "coef_", None)
        fit_sha = hashlib.sha256(
            json.dumps(
                {
                    "coef": None if coef is None else np.round(np.asarray(coef, float), 10).tolist(),
                    "intercept": float(getattr(model, "intercept_", 0.0)),
                    "resid_sd": round(resid_sd, 10),
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        log.append(
            {
                "id": s["id"],
                "market": s["market"],
                "target": s["target"],
                "family": s["family"],
                "chosen": s["chosen"],
                "n_train": len(train),
                "resid_sd": resid_sd,
                "validation_point_phase1": s["validation_point"],
                "phase1_primary": s["primary_metric"],
                "pit_unverified": bool(s.get("pit_unverified")),
                "fit_sha256": fit_sha,
            }
        )
    return pd.DataFrame(cols), log, {"dropped": dropped, "n_candidates": len(specs)}


def reproduce_validation(sample: int | None = None) -> dict[str, Any]:
    """Identity check: re-running each kept candidate with its phase-1 choice reproduces the phase-1
    validation point (prior seasons only; no 2026-27 row is involved)."""
    specs, rule, _ = candidate_specs()
    e = prior_evaluator(rule)
    worst, bad = 0.0, []
    for s in specs[:sample]:
        res = e.run_candidate(s, "validation", s["chosen"])
        d = abs(float(res["stat"]["point"]) - float(s["validation_point"]))
        worst = max(worst, d)
        if d > 1e-9:
            bad.append(s["id"])
    return {"n": len(specs[:sample]), "max_abs_dev": worst, "not_reproduced": bad, "ok": not bad}
