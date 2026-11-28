"""Outcome-free predictions of the pinned research model (quick 261128-64i, T2 part b-2b).

    python nf_predict.py predict          verify the spec, run the proof tests, write predictions_2025_2026.jsonl + manifest
    python nf_predict.py check            (fresh process) re-run the proof tests, audit timestamps, recompute a seeded
                                          sample of 200 games and compare with the stored rows bit for bit
    python nf_predict.py pick --in R.jsonl --out P.jsonl     ledger-pick form for a file of pick requests

Two forms, one model:

* GAME form, ``Predictor.game_row(query)``: the PIT-standard prediction of a game at its own decision time
  T_G = 09:00Z of its ET date. ``game_class`` and ``neutral`` come from the frame's labels (post-game pbp or history
  provenance; schedule facts, labelled ``class_source``). This is the set used for accuracy reads.
* PICK form, ``predict_pick(predictor, request)``: a pick row at T = min(created_at_utc, T_G). ``game_class`` and
  ``neutral`` are resolved through ``nf_pregame.pregame_query`` from the request and from ADMITTED history at T only
  (never the frame's post-game label, never ``default_false``); anything unknown is a NO_CALL_* reason code. The pick
  form never looks up the target game in the frame, so a truncated frame (the game deleted) gives the same row.

Neither form reads a result, a pnl or any outcome of the target game; history scores enter only through ``admitted``.
Raw probabilities are primary; calibrated values carry the suffix ``_cal_close_anchored`` (spec probability policy).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nf_common  # sets OPENBLAS_NUM_THREADS before numpy loads
import nf_spec
import numpy as np
from nf_common import (
    CACHE,
    OUT,
    REPO,
    SEALED_SEASONS,
    SealedError,
    assert_no_outcome_keys,
    canonical_sha256,
    clean,
    et_date,
    file_sha256,
    iso_utc,
    parse_kickoff,
    read_json,
    write_json,
)
from nf_elo import EloParams, predict_direct, walk
from nf_frame import (
    ADMIT_LAG,
    Admit,
    Frame,
    Query,
    _is_postseason,
    admitted,
    decision_time,
    load_frame,
    load_records,
)
from nf_model import CAL_SUFFIX, FeatureEngine, Fit, Model, NoCall, Prediction, universe_queries
from nf_pregame import pregame_query, resolve_game_class
from nf_ratings import LATEST, ClassTrack, PITError

PRED_PATH = OUT / "predictions_2025_2026.jsonl"
MANIFEST_PATH = OUT / "predictions_manifest_261128.json"
CHECK_PATH = OUT / "predictions_check_261128.json"
PROOF_TEST = REPO / "tests" / "research" / "test_ncaaf_model_261128_predict.py"
PROOF_OUT = CACHE / "proof_context.json"
SAMPLE_N = 200
SAMPLE_SEED = 261128

MARKETS = ("spread", "total", "moneyline")
SELECTIONS = {"spread": ("home", "away"), "moneyline": ("home", "away"), "total": ("over", "under")}
# What a pick request carries. Selections are SIDES ("home"/"away", "over"/"under"): mapping a ledger team name to a
# side is the caller's orientation guard. ``line`` is the line of the SELECTED side in the ledger convention (the
# selected margin + line > 0 wins, = 0 pushes; over wins when total > line). ``neutral_site`` must be a real bool from a
# pre-game source named in ``neutral_source``; None is NO_CALL_NEUTRAL_UNKNOWN. ``pick_id`` is echoed.
PICK_FIELDS = {
    "required": [
        "event_id",
        "event_start_utc",
        "home_id",
        "away_id",
        "neutral_site",
        "neutral_source",
        "created_at_utc",
        "market",
        "selection",
    ],
    "line": "required for spread and total (finite number), ignored for moneyline",
    "optional": ["home_name", "away_name", "season", "week", "postseason", "pick_id"],
    "forbidden": "any outcome key (result, pnl_units, margin, total, scores ...) is refused",
}


# ================================================================================================ predictor
def season_of(kickoff: datetime) -> int:
    """ESPN season year of a kickoff: January-June kickoffs (bowls, spring FCS 2020) belong to the previous year."""
    d = et_date(kickoff)
    return int(d[:4]) - 1 if int(d[5:7]) <= 6 else int(d[:4])


class Predictor:
    """One feature engine, the primary model, the V2 variant and the Elo baseline over one frame."""

    def __init__(
        self,
        frame: Frame,
        fit: Fit,
        *,
        spec_sha256: str | None,
        v2_fit: Fit | None = None,
        elo: Mapping[str, float] | None = None,
        admit: Admit = admitted,
        fe: FeatureEngine | None = None,
    ) -> None:
        self.frame, self.admit, self.spec_sha256 = frame, admit, spec_sha256
        self.fit = fit
        # ``fe``: reuse an engine built on the SAME frame (tests only: the mutation proof swaps ``admit`` without
        # paying for a second season-final chain; a non-standard admit never touches the engine's shared caches)
        self.fe = fe if fe is not None else FeatureEngine(frame, fit.rcfg)
        self.model = Model(self.fe, fit)
        self.model_v2 = None if v2_fit is None else Model(self.fe, v2_fit)  # same rating config, other heads
        self.elo = (
            None
            if elo is None
            else EloParams(elo["k"], elo["home_elo_points"], elo["regress_toward_class_mean"])
        )
        self.elo_scale = None if elo is None else float(elo["scale_points_per_elo"])

    @classmethod
    def from_spec(cls, frame: Frame, spec: Mapping[str, Any], *, admit: Admit = admitted) -> Predictor:
        v2 = spec["variants"]["V2_fit_without_2020"].get("fit")
        return cls(
            frame,
            Fit.from_dict(spec["fit"]),
            spec_sha256=canonical_sha256(spec),
            v2_fit=None if v2 is None else Fit.from_dict(v2),
            elo=spec["elo"]["params"],
            admit=admit,
        )

    # ------------------------------------------------------------------------------------ game form
    def class_view_at(self, q: Query, t: datetime) -> Any:
        """Team classes known from the games admitted at ``t`` only (never a frame-wide label)."""
        hist = self.frame.history_as_of(q, t, self.admit)
        return ClassTrack.from_games(hist).view(LATEST)

    def game_row(self, q: Query, *, elo: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """The outcome-free row of a game at T_G. ``elo`` is a precomputed Elo walk entry (bulk); else computed directly."""
        t_g = decision_time(q.et)
        row: dict[str, Any] = {
            "event_id": q.event_id,
            "season": q.season,
            "et_date": q.et,
            "T_G": iso_utc(t_g),
            "kickoff_utc": iso_utc(q.kickoff),
            "home_id": q.home_id,
            "away_id": q.away_id,
            "week": q.week,
            "postseason": q.postseason,
            "neutral": q.neutral,
            "game_class": q.game_class,
            "class_source": "frame_label_postgame_pbp_or_history",
            "neutral_source": "frame_label_postgame_pbp_or_history",
            "spec_sha256": self.spec_sha256,
            "model_id": nf_spec.SPEC_ID,
        }
        try:
            pre = self.class_view_at(q, t_g)
            row["game_class_pregame"] = resolve_game_class(pre, q.home_id, q.away_id)
        except NoCall as exc:
            row["game_class_pregame"] = str(exc.args[0])
        try:
            pred = self.model.predict(q, None, self.admit)
        except NoCall as exc:
            row["no_call"] = str(exc.args[0])
        except PITError:
            row["no_call"] = "NO_CALL_PIT_PRIOR_SEASON_NOT_ADMITTED"
        else:
            body = pred.row()
            body.pop("event_id")
            row.update(body)
            row["no_call"] = None
            if self.model_v2 is not None:
                v2 = self.model_v2.predict(q, None, self.admit)
                v2row = v2.row()
                row["v2_mu_margin"] = v2row["mu_margin"]
                row["v2_mu_total"] = v2row["mu_total"]
                row["v2_p_home_win"] = v2row["p_home_win"]
                for k in ("scale_margin", "scale_total", "nu_margin", "nu_total"):
                    row[f"v2_{k}"] = v2row[k]
        if self.elo is not None and self.elo_scale is not None:
            e = elo if elo is not None else predict_direct(self.frame, q, t_g, self.elo, self.admit)
            row["elo_mu_margin"] = self.elo_scale * e["diff"]
            row["elo_p_home_win"] = e["p_home"]
            row["elo_mu_total"] = e["total_base"]
            row["elo_min_gp"] = e["min_gp"]
        assert_no_outcome_keys(row)
        return json.loads(json.dumps(clean(row), sort_keys=True, allow_nan=False))


# ================================================================================================ pick form
def _pick_no_call(base: dict[str, Any], reason: str) -> dict[str, Any]:
    out = dict(base)
    out["no_call"] = reason
    assert_no_outcome_keys(out)
    return json.loads(json.dumps(clean(out), sort_keys=True, allow_nan=False))


def predict_pick(pr: Predictor, req: Mapping[str, Any]) -> dict[str, Any]:
    """Ledger-pick form: raw probabilities, push mass and NO_CALL reason codes for one pick request."""
    assert_no_outcome_keys(req)  # a request that carries an outcome is refused outright
    base: dict[str, Any] = {
        "pick_id": req.get("pick_id"),
        "event_id": None if req.get("event_id") is None else str(req["event_id"]),
        "market": req.get("market"),
        "selection": req.get("selection"),
        "line": req.get("line"),
        "created_at_utc": req.get("created_at_utc"),
        "neutral_source": req.get("neutral_source"),
        "home_id": req.get("home_id"),
        "away_id": req.get("away_id"),
        "home_name": req.get("home_name"),
        "away_name": req.get("away_name"),
        "spec_sha256": pr.spec_sha256,
        "model_id": nf_spec.SPEC_ID,
        "form": "pick",
    }
    if req.get("event_id") is None or not str(req["event_id"]).strip():
        return _pick_no_call(base, "NO_CALL_NO_EVENT_ID")
    market, selection = req.get("market"), req.get("selection")
    if market not in MARKETS:
        return _pick_no_call(base, "NO_CALL_BAD_MARKET")
    if selection not in SELECTIONS[market]:
        return _pick_no_call(base, "NO_CALL_BAD_SELECTION")
    line = req.get("line")
    if market != "moneyline" and (
        isinstance(line, bool) or not isinstance(line, int | float) or not math.isfinite(line)
    ):
        return _pick_no_call(base, "NO_CALL_BAD_LINE")
    kickoff = parse_kickoff(req.get("event_start_utc"))
    if kickoff is None:
        return _pick_no_call(base, "NO_CALL_NO_KICKOFF")
    created = parse_kickoff(req.get("created_at_utc"))
    if created is None:
        return _pick_no_call(base, "NO_CALL_NO_CREATED_AT")
    et = et_date(kickoff)
    t_g = decision_time(et)
    t_row = min(created, t_g)  # the row's decision time can never be later than the game's own
    given = req.get("season")
    season = given if isinstance(given, int) and not isinstance(given, bool) else season_of(kickoff)
    postseason = req["postseason"] if isinstance(req.get("postseason"), bool) else _is_postseason(None, et)
    wk = req.get("week")
    week = wk if isinstance(wk, int) and not isinstance(wk, bool) else None
    base.update(
        {
            "season": season,
            "et_date": et,
            "T_G": iso_utc(t_g),
            "T_row": iso_utc(t_row),
            "created_after_decision_day": bool(created > t_g),
            "kickoff_utc": iso_utc(kickoff),
        }
    )
    event = {
        "event_id": str(req["event_id"]),
        "event_start_utc": req.get("event_start_utc"),
        "home_id": req.get("home_id"),
        "away_id": req.get("away_id"),
        "neutral_site": req.get("neutral_site"),
    }
    try:
        # classes from the games admitted at T_row: a stub query only carries the id and ET date that admission reads
        stub = Query(
            event["event_id"],
            season,
            kickoff,
            et,
            week,
            str(event["home_id"]),
            str(event["away_id"]),
            "FBS-FBS",
            False,
            postseason,
        )
        view = pr.class_view_at(stub, t_row)
        q = pregame_query(event, view, season=season, week=week, postseason=postseason)
        pred = pr.model.predict(q, t_row, pr.admit)
    except NoCall as exc:
        return _pick_no_call(base, str(exc.args[0]))
    except PITError:
        return _pick_no_call(base, "NO_CALL_PIT_PRIOR_SEASON_NOT_ADMITTED")
    out = dict(base)
    out.update(_pick_probabilities(pred, market, selection, line))
    out.update(
        {
            "no_call": None,
            "game_class": q.game_class,
            "class_source": "admitted_history_at_T_row",
            "neutral": q.neutral,
            "min_gp": pred.point.min_gp,
            "n_admitted": pred.point.n_admitted,
            "max_admitted_kickoff": pred.point.max_admitted_kickoff,
            "mu_margin": pred.point.mu_margin,
            "mu_total": pred.point.mu_total,
            **{
                k: pred.params[k]
                for k in ("dist_family", "scale_margin", "nu_margin", "scale_total", "nu_total")
            },
        }
    )
    assert_no_outcome_keys(out)
    return json.loads(json.dumps(clean(out), sort_keys=True, allow_nan=False))


def _pick_probabilities(pred: Prediction, market: str, selection: str, line: Any) -> dict[str, Any]:
    if market == "spread":
        r = pred.p_spread(selection, float(line), calibrated=True)
    elif market == "total":
        r = pred.p_total(selection, float(line), calibrated=True)
    else:
        p_home = pred.p_home_win(False)
        p = p_home if selection == "home" else 1.0 - p_home
        r = {"p_win": p, "p_push": 0.0, "p_nopush": p}
        cal = pred.calib.get("ml")
        if cal is not None:
            c = float(cal.apply(np.array([p_home]))[0])
            r[f"p_nopush{CAL_SUFFIX}"] = c if selection == "home" else 1.0 - c
            r[f"cal_in_fitted_range{CAL_SUFFIX}"] = bool(cal.in_fitted_range(p_home))
    return {k: (bool(v) if isinstance(v, bool) else float(v)) for k, v in r.items()}


def predict_picks(pr: Predictor, reqs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [predict_pick(pr, r) for r in reqs]


# ================================================================================================ helpers for callers
GAMES_TABLE_NEUTRAL_SOURCE = "games_jsonl_is_neutral_site"


def games_table_neutral() -> dict[str, bool]:
    """event_id -> the games table's ``is_neutral_site`` where it is a real bool (about 35% of the 2026 FBS-involved games
    have none: those stay NO_CALL_NEUTRAL_UNKNOWN). A consolidated table, not timestamped per row: label picks that use
    it with ``neutral_source = GAMES_TABLE_NEUTRAL_SOURCE``. Reads the frozen snapshot only; no score is touched."""
    records, _ = load_records()
    return {
        str(r["event_id"]): r["is_neutral_site"]
        for r in records
        if r["k"] == "g" and isinstance(r.get("is_neutral_site"), bool)
    }


def load_predictor(*, deep: bool = False) -> Predictor:
    """The pinned model over the frozen frame, after a passing spec verification (raises SealedError otherwise)."""
    rep = nf_spec.verify_spec(deep=deep)
    if not rep["ok"]:
        raise SealedError("spec gate failed: " + "; ".join(rep["failures"]))
    spec = read_json(nf_spec.DEFAULT_LAYOUT.spec)
    nf_spec.log_sealed_touch("load_predictor", note="frame load, history only")
    if file_sha256(nf_common.SNAPSHOT) != spec["inputs"]["snapshot_sha256"]:
        raise SealedError("snapshot differs from the spec")
    return Predictor.from_spec(load_frame(), spec)


# ================================================================================================ io
def row_line(row: Mapping[str, Any]) -> str:
    return json.dumps(clean(row), sort_keys=True, separators=(",", ":"), allow_nan=False)


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def jsonl_content_sha(path: Path) -> str:
    """Canonical sha of the PARSED rows (git autocrlf rewrites bytes; this survives a checkout)."""
    return canonical_sha256(read_rows(path))


def _git_out(*args: str) -> str:
    got = subprocess.run(["git", "--no-optional-locks", *args], cwd=REPO, capture_output=True, check=False)
    return got.stdout.decode().strip()


def _gate() -> dict[str, Any] | None:
    rep = nf_spec.verify_spec()
    if not rep["ok"]:
        print("REFUSED: verify-spec failed:", "; ".join(rep["failures"]))
        return None
    return rep


def run_proof(label: str) -> dict[str, Any]:
    """Run the proof tests (truncation, mutation, parity, fail-closed) in a subprocess; raise unless they pass."""
    PROOF_OUT.unlink(missing_ok=True)
    env = {**os.environ, "NF_PROOF_OUT": str(PROOF_OUT), "NF_PROOF_LABEL": label}
    nf_spec.log_sealed_touch(
        f"proof tests ({label})", note="truncation and mutation proofs sample 2025/2026 games as PIT history"
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(PROOF_TEST),
            "-o",
            "addopts=",
            "-q",
            "-rs",
            "-p",
            "no:cacheprovider",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    tail = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-3:]
    print("\n".join(tail))
    if proc.returncode != 0:
        print(proc.stdout[-4000:])
        raise RuntimeError("proof tests failed; nothing is written")
    ctx = read_json(PROOF_OUT) if PROOF_OUT.exists() else {}
    return {"label": label, "pytest_tail": tail, "context": ctx}


# ================================================================================================ predict
def cmd_predict() -> int:
    rep = _gate()
    if rep is None:
        return 2
    spec = read_json(nf_spec.DEFAULT_LAYOUT.spec)
    proof = run_proof("before write")
    if proof["context"].get("fit_source") != "spec":
        print("REFUSED: the proof ran on a fit that did not come from the committed spec")
        return 3
    nf_spec.log_sealed_touch("predict", note="frame load; rows of 2025/2026 are predicted, never scored")
    frame = load_frame()
    if file_sha256(nf_common.SNAPSHOT) != spec["inputs"]["snapshot_sha256"]:
        print("REFUSED: snapshot differs from the spec")
        return 3
    pr = Predictor.from_spec(frame, spec)
    queries = sorted(universe_queries(frame, SEALED_SEASONS), key=lambda q: (q.et, q.kickoff, q.event_id))
    games = [
        frame.by_id[q.event_id] for q in queries
    ]  # Game objects only to drive the Elo walk (no score is read)
    elo = walk(frame, pr.elo, games)  # type: ignore[arg-type]
    rows: list[dict[str, Any]] = []
    for i, q in enumerate(queries):
        rows.append(pr.game_row(q, elo=elo[q.event_id]))
        if (i + 1) % 400 == 0:
            print(f"  {i + 1}/{len(queries)} rows", flush=True)
    PRED_PATH.write_text("\n".join(row_line(r) for r in rows) + "\n", encoding="utf-8", newline="\n")
    counts: dict[str, Any] = {}
    for season in SEALED_SEASONS:
        sr = [r for r in rows if r["season"] == season]
        no_call: dict[str, int] = {}
        for r in sr:
            if r["no_call"]:
                no_call[r["no_call"]] = no_call.get(r["no_call"], 0) + 1
        by_class: dict[str, int] = {}
        for r in sr:
            by_class[r["game_class"]] = by_class.get(r["game_class"], 0) + 1
        ok = [r for r in sr if not r["no_call"]]
        counts[str(season)] = {
            "rows": len(sr),
            "predicted": len(ok),
            "no_call": no_call,
            "by_class": by_class,
            "markets_available": {
                "moneyline": len(ok),
                "spread": len(ok),
                "total": len(ok),
                "note": "every predicted row carries mu_margin and mu_total with the pmf parameters, so any line of "
                "any of the three markets is recomputable; there is one row per game, not per market",
            },
            "pregame_class_disagrees_with_frame": sum(
                1
                for r in sr
                if r["game_class_pregame"] in ("FBS-FBS", "FBS-FCS", "FCS-FCS")
                and r["game_class_pregame"] != r["game_class"]
            ),
            "pregame_class_no_call": sum(
                1 for r in sr if r["game_class_pregame"] not in ("FBS-FBS", "FBS-FCS", "FCS-FCS")
            ),
        }
    head = _git_out("rev-parse", "HEAD")
    spec_commit = _git_out(
        "log", "-1", "--format=%H", "--", str(nf_spec.DEFAULT_LAYOUT.spec.relative_to(REPO).as_posix())
    )
    ancestor = (
        subprocess.run(
            ["git", "--no-optional-locks", "merge-base", "--is-ancestor", spec_commit, head],
            cwd=REPO,
            check=False,
        ).returncode
        == 0
    )
    manifest = {
        "predictions_file": PRED_PATH.relative_to(REPO).as_posix(),
        "predictions_content_sha256": canonical_sha256(rows),
        "n_rows": len(rows),
        "counts": counts,
        "spec_sha256": canonical_sha256(spec),
        "spec_commit": spec_commit,
        "head_commit": head,
        "spec_commit_is_ancestor_of_head": ancestor,
        "snapshot_sha256": spec["inputs"]["snapshot_sha256"],
        "code_sha": spec["code"]["code_sha"],
        "fit_with_calibrators_sha": spec["fit_with_calibrators_sha"],
        "variants_in_rows": ["primary", "v2_fit_without_2020 (v2_*)", "elo (elo_*)"],
        "label_provenance": "game_class and neutral are the frame's labels (post-game pbp or history, schedule facts); "
        "game_class_pregame is the class derived from admitted history at T_G for audit",
        "no_outcome_keys": True,
        "proof": proof,
        "read_log": nf_spec.READ_LOG.relative_to(REPO).as_posix(),
        "pick_interface": "nf_predict.predict_pick / predict_picks / CLI `pick --in --out` (see PICK_FIELDS)",
    }
    write_json(MANIFEST_PATH, manifest)
    print(
        json.dumps(
            {k: manifest[k] for k in ("n_rows", "spec_sha256", "head_commit", "predictions_content_sha256")},
            indent=1,
        )
    )
    print(json.dumps(counts, indent=1, sort_keys=True))
    return 0


# ================================================================================================ check
def timestamp_audit(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """max admitted kickoff + 5 h <= T_G and no row dated after its game's decision day (outcome-free)."""
    bad: list[str] = []
    checked = 0
    for r in rows:
        if r.get("no_call") or not r.get("n_admitted"):
            continue
        checked += 1
        mk = parse_kickoff(r["max_admitted_kickoff"])
        t_g = parse_kickoff(r["T_G"])
        if mk is None or t_g is None or mk + ADMIT_LAG > t_g or et_date(mk) >= r["et_date"]:
            bad.append(r["event_id"])
    return {"checked": checked, "violations": len(bad), "first_violations": bad[:5]}


def cmd_check() -> int:
    rep = _gate()
    if rep is None:
        return 2
    spec = read_json(nf_spec.DEFAULT_LAYOUT.spec)
    stored = read_rows(PRED_PATH)
    problems: list[str] = []
    for r in stored:
        try:
            assert_no_outcome_keys(r)
        except ValueError:
            problems.append(f"outcome key in {r.get('event_id')}")
            break
    spec_sha = canonical_sha256(spec)
    if {r["spec_sha256"] for r in stored} != {spec_sha}:
        problems.append("a row carries a spec sha other than the committed stamp")
    manifest = read_json(MANIFEST_PATH)
    if manifest["predictions_content_sha256"] != canonical_sha256(stored):
        problems.append("stored rows differ from the manifest's content sha")
    if manifest["spec_sha256"] != spec_sha:
        problems.append("manifest spec sha differs from the spec")
    audit = timestamp_audit(stored)
    if audit["violations"]:
        problems.append(f"timestamp audit: {audit['violations']} violations")
    proof = run_proof("after write")
    if proof["context"].get("fit_source") != "spec":
        problems.append("the proof ran on a fit that did not come from the committed spec")
    nf_spec.log_sealed_touch(
        "check", note="fresh process recomputation of a seeded sample; no outcome compared"
    )
    frame = load_frame()
    pr = Predictor.from_spec(frame, spec)
    by_id = {r["event_id"]: r for r in stored}
    qs = {q.event_id: q for q in universe_queries(frame, SEALED_SEASONS)}
    ids = sorted(by_id)
    sample = random.Random(SAMPLE_SEED).sample(ids, min(SAMPLE_N, len(ids)))
    mismatched = [e for e in sample if pr.game_row(qs[e]) != by_id[e]]  # Elo recomputed by the direct path
    if mismatched:
        problems.append(f"{len(mismatched)} of {len(sample)} sampled rows differ from a fresh recomputation")
    result = {
        "ok": not problems,
        "problems": problems,
        "sample_size": len(sample),
        "sample_seed": SAMPLE_SEED,
        "sample_bit_identical": len(sample) - len(mismatched),
        "mismatched_first": mismatched[:5],
        "timestamp_audit": audit,
        "n_rows": len(stored),
        "no_outcome_keys": not any("outcome key" in p for p in problems),
        "spec_sha256": spec_sha,
        "proof": proof,
        "head_commit": _git_out("rev-parse", "HEAD"),
    }
    write_json(CHECK_PATH, result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("ok", "problems", "sample_size", "sample_bit_identical", "timestamp_audit")
            },
            indent=1,
        )
    )
    return 0 if result["ok"] else 1


# ================================================================================================ pick CLI
def cmd_pick(src: Path, dst: Path) -> int:
    rep = _gate()
    if rep is None:
        return 2
    spec = read_json(nf_spec.DEFAULT_LAYOUT.spec)
    reqs = read_rows(src)
    nf_spec.log_sealed_touch("pick", note=f"{len(reqs)} pick requests; frame load, history only")
    pr = Predictor.from_spec(load_frame(), spec)
    out = predict_picks(pr, reqs)
    dst.write_text("\n".join(row_line(r) for r in out) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(out)} rows, {sum(1 for r in out if r['no_call'])} NO_CALL -> {dst}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["predict", "check", "pick"])
    ap.add_argument("--in", dest="src", type=Path)
    ap.add_argument("--out", dest="dst", type=Path)
    args = ap.parse_args(argv)
    if args.command == "predict":
        return cmd_predict()
    if args.command == "check":
        return cmd_check()
    if args.src is None or args.dst is None:
        ap.error("pick needs --in and --out")
    return cmd_pick(args.src, args.dst)


if __name__ == "__main__":
    raise SystemExit(main())
