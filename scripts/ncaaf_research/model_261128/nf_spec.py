"""Model spec pin, verification and the sealed-unlock gate (quick 261128-64i, T2 part b-2b).

    python nf_spec.py pin-spec           write model_spec_261128.json and its canonical-sha stamp (heavy: refits once)
    python nf_spec.py verify-spec        recompute every hash from the working tree and check the git state; exit 1 on
                                         any mismatch (``--deep`` also refits the pinned heads from the snapshot)

What the spec pins: the selected configuration and fitted parameters (fit with calibrators), the probability policy,
the ablation outcome summary, the input shas, a sha of every module the model imports (newline-normalised text:
git autocrlf rewrites bytes), the PIT and sealed-season rules, the evaluation definitions the later comparison uses and
the disclosures. The stamp is the CANONICAL sha of the spec (parsed JSON, sorted keys), not of its bytes.

The gate (``assert_gate``) is what ``nf_common.issuer()`` calls before it hands out the handle that builds an
``UnlockToken``: stamp equals the canonical sha of the spec, every pinned module and input hashes to the spec, the model
files are clean (``git status``), and the spec and stamp are COMMITTED (the blob at HEAD parses to the stamped sha).
Git is read with ``--no-optional-locks`` (other sessions commit concurrently).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nf_common  # noqa: F401  (sets OPENBLAS_NUM_THREADS before numpy loads)
from nf_common import (
    MANIFEST,
    OUT,
    REPO,
    SEALED_SEASONS,
    SNAPSHOT,
    SealedError,
    canonical_sha256,
    file_sha256,
    read_json,
    write_json,
)
from nf_lines import ESPN_LINES

SPEC_ID = "ncaaf-research-model-261128"
ENTRY_MODULES = ("nf_predict", "nf_spec", "nf_fit")  # the pinned code is the import closure of these
READ_LOG = OUT / "predict_read_log_261128.jsonl"


# ================================================================================================ layout
@dataclass(frozen=True)
class Layout:
    """Where everything lives; tests build one over a temp git repo."""

    repo: Path
    code_dir: Path
    spec: Path
    stamp: Path
    data_files: dict[str, Path] = field(default_factory=dict)  # name -> pinned input file (committed, clean)
    entries: tuple[str, ...] = ENTRY_MODULES
    snapshot: Path | None = None  # on-disk write-once snapshot (checked against the spec, never committed)
    check_fit: bool = True  # tests over toy specs switch the fit-block check off
    espn_lines: Path | None = None  # the (untracked) ESPN lines file whose sha the spec records


DEFAULT_LAYOUT = Layout(
    repo=REPO,
    code_dir=HERE,
    spec=HERE / "model_spec_261128.json",
    stamp=HERE / "model_spec_261128.sha256",
    data_files={
        "ablations": OUT / "ablations.json",
        "frame_manifest": MANIFEST,
        "tracer_elo": OUT / "tracer_elo_2024.json",
        "sensitivity_pbp_lag": OUT / "sensitivity_pbp_lag.json",
    },
    snapshot=SNAPSHOT,
    espn_lines=ESPN_LINES,
)


# ================================================================================================ hashing
def text_sha(path: Path) -> str:
    """Sha256 of the file's text with LF newlines (git autocrlf changes bytes, never this)."""
    return hashlib.sha256(path.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")).hexdigest()


def import_closure(code_dir: Path, entries: tuple[str, ...]) -> list[str]:
    """Every ``nf_*`` module reachable from ``entries`` by import statements anywhere in the file (lazy ones count)."""
    seen: set[str] = set()
    todo = list(entries)
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        path = code_dir / f"{name}.py"
        if not path.exists():
            raise FileNotFoundError(f"module {name} not found in {code_dir}")
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            todo.extend(n for n in names if n.startswith("nf_") and (code_dir / f"{n}.py").exists())
    return sorted(seen)


def module_shas(code_dir: Path, modules: list[str]) -> dict[str, str]:
    return {m: text_sha(code_dir / f"{m}.py") for m in sorted(modules)}


def code_sha(shas: dict[str, str]) -> str:
    return canonical_sha256(shas)


def spec_sha(path: Path) -> str:
    return canonical_sha256(read_json(path))


def read_stamp(path: Path) -> str:
    return path.read_text(encoding="utf-8").split()[0]


# ================================================================================================ git
def _git(layout: Layout, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "--no-optional-locks", *args],
        cwd=layout.repo,
        capture_output=True,
        check=False,
    )


def _rel(layout: Layout, path: Path) -> str:
    return path.resolve().relative_to(layout.repo.resolve()).as_posix()


def git_state(layout: Layout, files: list[Path]) -> dict[str, Any]:
    """Tracked, clean and committed state of ``files`` (scoped paths: the tree is dirty elsewhere by design)."""
    rels = [_rel(layout, p) for p in files]
    out: dict[str, Any] = {"untracked": [], "dirty": [], "missing_at_head": []}
    tracked = _git(layout, "ls-files", "--", *rels)
    at_head = _git(layout, "ls-tree", "-r", "--name-only", "HEAD", "--", *rels)
    if tracked.returncode != 0 or at_head.returncode != 0:
        out["dirty"].append("git ls-files / ls-tree failed")
    have = set(tracked.stdout.decode().split("\n"))
    head = set(at_head.stdout.decode().split("\n"))
    out["untracked"] = [r for r in rels if r not in have]
    out["missing_at_head"] = [r for r in rels if r not in head]
    status = _git(layout, "status", "--porcelain", "--untracked-files=no", "--", *rels)
    if status.returncode != 0:
        out["dirty"].append(f"git status failed: {status.stderr.decode(errors='replace')[:200]}")
    else:
        out["dirty"].extend(line[3:] for line in status.stdout.decode().splitlines() if line.strip())
    return out


def historical_code_sha(layout: Layout, commit: str, modules: list[str]) -> str:
    """``nf_fit.code_sha`` of the given modules as committed at ``commit`` (the sha recorded in ablations.json)."""
    h = hashlib.sha256()
    for name in modules:
        got = _git(layout, "show", f"{commit}:{_rel(layout, layout.code_dir / f'{name}.py')}")
        if got.returncode != 0:
            raise FileNotFoundError(f"{name} is not at {commit[:10]}")
        h.update(name.encode())
        h.update(got.stdout.decode("utf-8").replace("\r\n", "\n").encode())
    return h.hexdigest()


def head_json(layout: Layout, path: Path) -> Any:
    got = _git(layout, "show", f"HEAD:{_rel(layout, path)}")
    if got.returncode != 0:
        raise FileNotFoundError(f"{_rel(layout, path)} is not at HEAD")
    return json.loads(got.stdout.decode("utf-8"))


def head_text(layout: Layout, path: Path) -> str:
    got = _git(layout, "show", f"HEAD:{_rel(layout, path)}")
    if got.returncode != 0:
        raise FileNotFoundError(f"{_rel(layout, path)} is not at HEAD")
    return got.stdout.decode("utf-8")


# ================================================================================================ verify
class _SkipFit(Exception):
    """Internal: the layout opts out of the fit-block check."""


def verify_spec(layout: Layout = DEFAULT_LAYOUT, *, deep: bool = False) -> dict[str, Any]:
    """Recompute every pinned hash from the working tree and check git. Never raises on a mismatch: returns the report."""
    failures: list[str] = []
    checks: dict[str, Any] = {}

    def fail(msg: str) -> None:
        failures.append(msg)

    if not layout.spec.exists() or not layout.stamp.exists():
        return {"ok": False, "failures": ["spec or stamp file missing"], "checks": {}}
    spec = read_json(layout.spec)
    stamp = read_stamp(layout.stamp)
    actual = canonical_sha256(spec)
    checks["spec_canonical_sha256"] = actual
    if actual != stamp:
        fail(f"stamp {stamp[:12]} != canonical sha of the spec {actual[:12]}")

    mods = list(spec.get("code", {}).get("modules", {}))
    try:
        closure = import_closure(layout.code_dir, layout.entries) if layout.entries else mods
    except FileNotFoundError as exc:
        closure = []
        fail(str(exc))
    if layout.entries and sorted(mods) != closure:
        fail(f"import closure {sorted(set(closure) ^ set(mods))} differs from the pinned module list")
    try:
        now = module_shas(layout.code_dir, mods)
    except FileNotFoundError as exc:
        now = {}
        fail(str(exc))
    for m, want in spec.get("code", {}).get("modules", {}).items():
        if now.get(m) != want:
            fail(f"module {m} differs from the spec")
    if now:
        checks["code_sha"] = code_sha(now)
        if checks["code_sha"] != spec["code"].get("code_sha"):
            fail("code_sha differs from the spec")

    for name, path in layout.data_files.items():
        want = spec.get("inputs", {}).get("data_files", {}).get(name)
        if not path.exists() or want is None or canonical_sha256(read_json(path)) != want:
            fail(f"pinned input {name} differs from the spec or is missing")

    if layout.snapshot is not None:
        want_snap = spec.get("inputs", {}).get("snapshot_sha256")
        if not layout.snapshot.exists() or file_sha256(layout.snapshot) != want_snap:
            fail("inputs snapshot differs from the spec or is missing")

    if layout.espn_lines is not None:
        want_lines = spec.get("inputs", {}).get("espn_lines_sha256")
        if not layout.espn_lines.exists() or file_sha256(layout.espn_lines) != want_lines:
            fail("ESPN lines file differs from the spec or is missing")

    run_commit = spec.get("inputs", {}).get("ablation_run_commit")
    if run_commit is not None:
        mods_run = spec["inputs"].get("ablation_run_code_sha_modules", [])
        try:
            if historical_code_sha(layout, run_commit, mods_run) != spec["inputs"].get(
                "ablation_run_code_sha"
            ):
                fail(
                    "the modules at the ablation-run commit do not hash to the recorded ablation-run code sha"
                )
            if _git(layout, "merge-base", "--is-ancestor", run_commit, "HEAD").returncode != 0:
                fail("the ablation-run commit is not an ancestor of HEAD")
        except FileNotFoundError as exc:
            fail(f"ablation-run commit check failed: {exc}")

    try:
        if not layout.check_fit:
            raise _SkipFit
        from nf_model import Fit

        fit_cal = Fit.from_dict(spec["fit"])
        if fit_cal.sha() != spec.get("fit_with_calibrators_sha"):
            fail("fit_with_calibrators_sha differs from the pinned fit")
        bare = Fit.from_dict({**spec["fit"], "calibrators": {}})
        if bare.sha() != spec.get("fit_sha_without_calibrators"):
            fail("fit_sha_without_calibrators differs from the pinned fit")
    except _SkipFit:
        pass
    except Exception as exc:  # noqa: BLE001 - a broken fit block must fail the gate, not crash it
        fail(f"pinned fit does not load: {exc}")

    tracked = [
        layout.spec,
        layout.stamp,
        *(layout.code_dir / f"{m}.py" for m in mods),
        *layout.data_files.values(),
    ]
    g = git_state(layout, tracked)
    checks["git"] = g
    for key in ("untracked", "missing_at_head", "dirty"):
        if g[key]:
            fail(f"git {key}: {g[key][:6]}")
    if not g["untracked"] and not g["missing_at_head"]:
        try:
            committed = canonical_sha256(head_json(layout, layout.spec))
            if committed != stamp:
                fail(f"spec committed at HEAD has canonical sha {committed[:12]}, not the stamp {stamp[:12]}")
            if head_text(layout, layout.stamp).split()[0] != stamp:
                fail("stamp committed at HEAD differs from the stamp on disk")
        except (FileNotFoundError, ValueError) as exc:
            fail(f"git object check failed: {exc}")

    if deep and not failures:
        deep_report = refit_check(spec)
        checks["deep_refit"] = deep_report
        if not deep_report["ok"]:
            fail("refit from the snapshot does not reproduce the pinned fit")
    return {"ok": not failures, "failures": failures, "checks": checks, "spec_sha256": actual}


def assert_gate(layout: Layout | None = None) -> None:
    """Raise SealedError unless the spec verifies (called by ``nf_common.issuer``). Cheap: no refit."""
    rep = verify_spec(layout or DEFAULT_LAYOUT)
    if not rep["ok"]:
        raise SealedError("spec gate failed: " + "; ".join(rep["failures"]))


def refit_check(spec: dict[str, Any]) -> dict[str, Any]:
    """Deep check: refit the primary and V2 heads from the snapshot; shas must equal the pinned ones."""
    from nf_fit import FIT_SEASONS
    from nf_frame import load_frame
    from nf_model import FeatureEngine, ModelConfig, fit_pipeline
    from nf_ratings import RatingConfig

    log_sealed_touch(
        "verify-spec --deep refit", note="frame load for a refit on 2017-2023; no outcome of 2025/2026"
    )
    frame = load_frame()
    rcd = dict(spec["rating_config"])
    rc = RatingConfig(**{**rcd, "cap": tuple(rcd["cap"]) if rcd.get("cap") else None})
    mc = ModelConfig(**spec["model_config"])
    predict = (2016, *range(2017, 2025))
    fe = FeatureEngine(frame, rc)
    primary = fit_pipeline(fe, mc, fit_seasons=FIT_SEASONS, predict_seasons=predict)
    v2 = fit_pipeline(fe, mc, fit_seasons=tuple(s for s in FIT_SEASONS if s != 2020), predict_seasons=predict)
    ok_primary = primary.fit.sha() == spec["fit_sha_without_calibrators"]
    ok_v2 = v2.fit.sha() == spec["variants"]["V2_fit_without_2020"]["fit_sha"]
    return {
        "ok": bool(ok_primary and ok_v2),
        "primary_equal": bool(ok_primary),
        "v2_equal": bool(ok_v2),
        "primary_fit_sha": primary.fit.sha(),
        "v2_fit_sha": v2.fit.sha(),
    }


# ================================================================================================ read log
def log_sealed_touch(stage: str, *, note: str, files: list[Path] | None = None) -> None:
    """Append one line per sealed-season file touched. Path and schema differ from T3's ``read_log.jsonl`` on purpose
    (that one claims the single outcome read for an addendum sha; this one lists PIT-history file touches only)."""
    paths = files if files is not None else [SNAPSHOT]
    head = _git(DEFAULT_LAYOUT, "rev-parse", "HEAD").stdout.decode().strip()
    READ_LOG.parent.mkdir(parents=True, exist_ok=True)
    with READ_LOG.open("a", encoding="utf-8", newline="\n") as fh:
        for p in paths:
            fh.write(
                json.dumps(
                    {
                        "kind": "predict_stage_sealed_season_file_touch",
                        "stage": stage,
                        "file": p.relative_to(REPO).as_posix() if p.is_relative_to(REPO) else str(p),
                        "sha256": file_sha256(p) if p.exists() else None,
                        "sealed_seasons_in_file": list(SEALED_SEASONS),
                        "use": "PIT history inputs only (scores and pbp rows of games admitted by kickoff + 5 h <= T); "
                        "no 2025/2026 target outcome compared, scored or printed",
                        "note": note,
                        "head": head,
                        "at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    },
                    sort_keys=True,
                )
                + "\n"
            )


# ================================================================================================ spec content
SEALED_POLICY = {
    "sealed_seasons": list(SEALED_SEASONS),
    "rules": [
        (
            "2025 and 2026 outcomes, closes and every metric computed on them are never read, scored or printed until the "
            "comparison addendum is pinned and committed; the metric layer refuses sealed rows without an UnlockToken."
        ),
        (
            "An UnlockToken needs nf_common.issuer(), which needs a passing nf_spec.assert_gate(): stamp = canonical sha of "
            "the spec, every pinned module and input hashes to the spec, the model files are clean in git and the spec and "
            "stamp are committed (blob at HEAD parses to the stamped sha)."
        ),
        (
            "Predictions for 2025/2026 use earlier ADMITTED scores as point-in-time history only (kickoff + 5 h <= T, "
            "et_date(history) < et_date(game)); no target outcome is compared with a prediction in the prediction step."
        ),
        "Every sealed-season file touched by the prediction stages is logged in predict_read_log_261128.jsonl.",
    ],
    "accepted_limitation": "frame.games / frame.by_id / Game.home_score stay unguarded; protection there is review "
    "plus the guards on score_rows, fit_pipeline, load_closes, load_v5_replay and universe_games",
}

EVALUATION_DEFINITIONS = {
    "metrics": [
        "margin MAE and bias (actual minus projected, home perspective)",
        "total MAE and bias",
        "winner-correct %",
        "Brier",
        "log loss",
        "calibration slope",
        "ECE (10 equal-count bins)",
    ],
    "bootstrap": {"interval": "90%", "cluster": "ET date", "resamples": 2000, "seed": 0},
    "tripwires": [
        "margin MAE below the ESPN close's on lined games = LEAK-SUSPECT",
        "spread win rate above 55% on 200 or more picks = LEAK-SUSPECT",
        "a hit means LEAK-SUSPECT until the truncation tests and the timestamp audit re-pass",
    ],
    "primary_probabilities": "RAW moneyline / cover / over probabilities; calibrated values are secondary and carry "
    "the suffix _cal_close_anchored",
}

NOT_BUILT = [
    {
        "item": "V1 CFBD priors in the prior mean",
        "reason": "SKIPPED by orchestrator decision 2026-11-28: CFBD priors are revised (not as-published) data, "
        "a leak risk, and can never be primary; nf_ratings has no prior-mean hook",
    },
    {
        "item": "decision-time line stage-2 variant",
        "reason": "no timestamped line history before 2026; closes would leak",
    },
    {"item": "weather", "reason": "observed, not forecast; prior verdict DEAD"},
    {"item": "QB / injuries", "reason": "no history before 2026-11-15"},
]

DISCLOSURES = [
    (
        "T1: while exploring raw files whole first/last rows with scores of sealed-season games were printed (2026 events "
        "401858544, 401856766, 401866532, 401864545; history row 401769076, a 2025-season bowl played 2026-01-20); no "
        "aggregate or metric was computed on any 2025/2026 outcome."
    ),
    (
        "T2a: truncation, perturbation, shared-vs-direct and orientation tests call Model.predict on sampled 2025 and 2026 "
        "games (earlier admitted 2025/2026 scores as PIT history, +30/+60 perturbations on copies of records); no "
        "2025/2026 metric, residual summary or accuracy number was computed or looked at."
    ),
    (
        "T2b1: the v5 replay file is parsed line by line with 2025/2026 rows dropped by the season key before any field "
        "is kept; the Elo walk replays frame history and only 2024 rows are scored."
    ),
    (
        "T2b2a 10(a): a key-listing script printed one 2026 pbp row's rate fields (no scores) and lag statistics from "
        "fetched_at/observed_at/kickoff_utc timestamps; observed_at == fetched_at on all 3,110 2026 pbp rows (job time, "
        "an upper bound on availability, not proof); the 5 h pbp rule is unconfirmed (see sensitivity_pbp_lag)."
    ),
    (
        "T2b2a 10(b): scripts loaded the frame (scores in memory) and compared class labels, neutral flags and capture "
        "fields only; game_class and neutral come from POST-game pbp rows for 15,607 games (schedule facts, not outcomes)."
    ),
    (
        "T2b2b: the predictions use the frame's own labels for game_class and neutral for the PIT-standard 2025/2026 set "
        "(post-game provenance, labelled) and nf_pregame.pregame_query for ledger-pick rows."
    ),
    (
        "All parts: the planning-time peek of the T3 plan (14 random settled NCAAF rows with result and pnl, aggregate "
        "counts) and earlier phases' 2026 reads (wave-1 loss investigation, ncaaf_forward_*_261127) shaped the design; "
        "2026 is design-informed."
    ),
    (
        "T2b2b: nf_sens ran on 2024 validation only; the proof tests and the predictions load the frame (2025/2026 "
        "scores in memory) and use earlier admitted games as PIT history; no 2025/2026 outcome, close or metric was "
        "compared with a prediction, scored or printed. predict_read_log_261128.jsonl lists every sealed-season file "
        "touch of the prediction stages; the earlier T1-T2b2a sessions are disclosed above, not logged there."
    ),
    (
        "The 34-evaluation multiplicity understates the 2024 looks: smoke runs, the all-switches-on run and total-head "
        "alpha checks on 2024 preceded the declared rules (multiplicity.seen_before_the_declared_rules)."
    ),
]


def _summary(abl: dict[str, Any]) -> dict[str, Any]:
    """Compact ablation outcome (decisions and headline numbers) whose sha the spec pins besides the full file's."""
    return {
        "selected_arm": abl["selected"]["arm_id"],
        "kept_steps": abl["selected"]["kept_steps"],
        "dropped_steps": abl["selected"]["dropped_steps"],
        "steps": [
            {
                "step": s["step"],
                "kept": s["kept"],
                "best_candidate": s["best_candidate"],
                "incumbent_value": s["incumbent_value"],
                "candidates": s["candidates"],
            }
            for s in abl["steps"]
        ],
        "arms": {
            a: {
                "margin_mae": r["metrics"]["all"]["margin_mae"],
                "total_mae": r["metrics"]["all"]["total_mae"],
                "log_loss": r["metrics"]["all"]["log_loss"],
                "fit_sha": r["fit_sha"],
            }
            for a, r in sorted(abl["arms"].items())
        },
        "d3": {
            h: {
                "chosen": d["chosen"],
                "cross_fit_log_loss": d["selection"]["cross_fit_log_loss"],
                "strict_rejected": d["strict_rejected"],
                "raw_beats_constant": d["raw_beats_constant"],
                "chosen_beats_constant": d["chosen_beats_constant"],
            }
            for h, d in sorted(abl["d3"].items())
        },
        "fit_sha_without_calibrators": abl["selected"]["fit_sha_without_calibrators"],
        "fit_with_calibrators_sha": abl["selected"]["fit_with_calibrators_sha"],
    }


def build_spec(layout: Layout = DEFAULT_LAYOUT, *, refit: dict[str, Any] | None = None) -> dict[str, Any]:
    """The spec dict. ``refit`` carries the V2 fit (dict + sha) and the primary refit sha computed by ``pin_spec``."""
    abl = read_json(layout.data_files["ablations"])
    sel = abl["selected"]
    manifest = read_json(layout.data_files["frame_manifest"])
    tracer = read_json(layout.data_files["tracer_elo"])
    sens = read_json(layout.data_files["sensitivity_pbp_lag"])
    closure = import_closure(layout.code_dir, layout.entries)
    shas = module_shas(layout.code_dir, closure)
    unpinned = {
        m.stem: "not in the import closure of the pinned entry modules (report-only, CLI or later-task code)"
        for m in sorted(layout.code_dir.glob("nf_*.py"))
        if m.stem not in closure
    }
    summary = _summary(abl)
    headline = sens["headline_pinned_coefficients_on_lag24_features"]
    spec: dict[str, Any] = {
        "id": SPEC_ID,
        "spec_version": 1,
        "purpose": "Research-only NCAAF model (moneyline, spread, total) selected on 2024 accuracy; not registered, "
        "never promoted, touches no config, registry, ledger, buyer or runtime state.",
        "splits": {
            "burn_in": [2016],
            "fit": [2017, 2023],
            "selection": 2024,
            "sealed": list(SEALED_SEASONS),
            "note": "2025 is the holdout, 2026 the sealed set; fit and selection never see them",
        },
        "selected_arm": sel["arm_id"],
        "rating_config": sel["rating_config"],
        "model_config": sel["model_config"],
        "changes_from_B0": sel["changes_from_B0"],
        "kept_steps": sel["kept_steps"],
        "dropped_steps": sel["dropped_steps"],
        "fit_seasons": sel["fit_seasons"],
        "fit": sel["fit_with_calibrators"],
        "fit_with_calibrators_sha": sel["fit_with_calibrators_sha"],
        "fit_sha_without_calibrators": sel["fit_sha_without_calibrators"],
        "calibrators": sel["fit_with_calibrators"]["calibrators"],
        "d3_strict_rule": abl["declared"]["d3_strict_rule"],
        "probability_policy": sel["probability_policy"],
        "variants": {
            "V1_cfbd_priors": abl["variants"]["V1_cfbd_priors"],
            "V2_fit_without_2020": {
                "label": abl["variants"]["V2_fit_without_2020"]["label"],
                "fit": (refit or {}).get("v2_fit"),
                "fit_sha": (refit or {}).get("v2_fit_sha"),
                "arm_fit_sha_in_ablations": abl["variants"]["V2_fit_without_2020"]["arm"]["fit_sha"],
                "calibrators": "none (raw probabilities only; labelled variant, never primary)",
            },
        },
        "elo": {
            "params": tracer["chosen"],
            "tracer_file": "outputs/ncaaf/model_261128/tracer_elo_2024.json",
            "baseline_total": tracer["baseline_total"],
            "note": "baseline for comparison only; its total is a floor, not a competitor",
        },
        "ablation": {
            "file": "outputs/ncaaf/model_261128/ablations.json",
            "canonical_sha256": canonical_sha256(abl),
            "outcome_summary": summary,
            "outcome_summary_sha256": canonical_sha256(summary),
            "multiplicity": abl["multiplicity"],
            "selection_bias": abl["selection_bias"],
            "steps_declared_order": abl["declared"]["order"],
            "keep_rule": abl["declared"]["keep_rule"],
            "label": "SELECTION-BIASED: every 2024 number of the selected model is optimistic (34 counted evaluations "
            "on the same 919 games); the 2025 holdout is the only unbiased read",
        },
        "sensitivity_pbp_lag": {
            "file": "outputs/ncaaf/model_261128/sensitivity_pbp_lag.json",
            "canonical_sha256": canonical_sha256(sens),
            "declaration": sens["declaration"],
            "role": "reported only; the spec, the selected configuration and the primary admission rule are unchanged",
            "headline": {
                "metrics": headline["metrics"],
                "paired_vs_primary": headline["paired_vs_primary"],
            },
        },
        "inputs": {
            "snapshot_sha256": manifest["snapshot_sha256"],
            "frame_manifest_canonical_sha256": canonical_sha256(manifest),
            "espn_lines_sha256": abl["inputs"]["espn_lines_sha256"],
            "data_files": {n: canonical_sha256(read_json(p)) for n, p in sorted(layout.data_files.items())},
            "ablation_run_commit": _git(
                layout, "log", "-1", "--format=%H", "--", _rel(layout, layout.data_files["ablations"])
            )
            .stdout.decode()
            .strip(),
            "ablation_run_code_sha": abl["inputs"]["code_sha"],
            "ablation_run_code_sha_modules": abl["inputs"]["code_sha_modules"],
        },
        "code": {
            "entry_modules": list(layout.entries),
            "modules": shas,
            "code_sha": code_sha(shas),
            "hash_rule": "sha256 of the module text with LF newlines (git autocrlf rewrites bytes); code_sha = "
            "canonical sha of {module: sha}; the module list is the import closure of the entry modules",
            "unpinned": unpinned,
        },
        "pit_rules": manifest["pit_rules"],
        "definitions": {**manifest["definitions"], "subsets": abl["inputs"]["subset_definitions"]},
        "sealed_season_policy": SEALED_POLICY,
        "evaluation_definitions": EVALUATION_DEFINITIONS,
        "not_built": NOT_BUILT,
        "disclosures": DISCLOSURES,
        "prediction_interface": {
            "module": "scripts/ncaaf_research/model_261128/nf_predict.py",
            "game_form": "Predictor.game_row(query, t=None): outcome-free row at T_G from a Query",
            "pick_form": "predict_pick(predictor, request): see nf_predict.PICK_FIELDS; game_class and neutral resolve "
            "through nf_pregame.pregame_query and fail closed with NO_CALL_* reason codes",
            "T_row": "min(created_at_utc, T_G); T_G = 09:00Z of the ET date of the kickoff",
        },
    }
    return spec


def pin_spec() -> int:
    """Refit once (deep proof that the stored fit reproduces), then write the spec and its stamp."""
    from nf_fit import FIT_SEASONS
    from nf_frame import load_frame
    from nf_model import FeatureEngine, Fit, ModelConfig, fit_pipeline
    from nf_ratings import RatingConfig

    layout = DEFAULT_LAYOUT
    abl = read_json(layout.data_files["ablations"])
    sel = abl["selected"]
    log_sealed_touch(
        "pin-spec refit", note="frame load for a refit on 2017-2023 (primary and V2); no 2025/2026 outcome"
    )
    frame = load_frame()
    rcd = dict(sel["rating_config"])
    rc = RatingConfig(**{**rcd, "cap": tuple(rcd["cap"]) if rcd.get("cap") else None})
    mc = ModelConfig(**sel["model_config"])
    predict = (2016, *range(2017, 2025))
    fe = FeatureEngine(frame, rc)
    primary = fit_pipeline(fe, mc, fit_seasons=FIT_SEASONS, predict_seasons=predict)
    v2 = fit_pipeline(fe, mc, fit_seasons=tuple(s for s in FIT_SEASONS if s != 2020), predict_seasons=predict)
    stored = Fit.from_dict(sel["fit_with_calibrators"])
    problems = []
    if primary.fit.sha() != sel["fit_sha_without_calibrators"]:
        problems.append("primary refit differs from the stored fit")
    if Fit.from_dict({**sel["fit_with_calibrators"], "calibrators": {}}).sha() != primary.fit.sha():
        problems.append("stored fit (calibrators removed) differs from the refit")
    if v2.fit.sha() != abl["variants"]["V2_fit_without_2020"]["arm"]["fit_sha"]:
        problems.append("V2 refit differs from the ablation's V2 arm")
    if stored.sha() != sel["fit_with_calibrators_sha"]:
        problems.append("stored fit sha differs from its recorded sha")
    if problems:
        print("STOP:", "; ".join(problems))
        return 3
    spec = build_spec(layout, refit={"v2_fit": v2.fit.to_dict(), "v2_fit_sha": v2.fit.sha()})
    write_json(layout.spec, spec)
    sha = spec_sha(layout.spec)
    layout.stamp.write_text(f"{sha}  {layout.spec.name}\n", encoding="utf-8", newline="\n")
    print(
        f"spec sha256 {sha}; code_sha {spec['code']['code_sha']}; fit_with_calibrators_sha {spec['fit_with_calibrators_sha']}"
    )
    print(f"primary and V2 refits reproduce the stored fits; modules pinned: {list(spec['code']['modules'])}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["pin-spec", "verify-spec"])
    ap.add_argument("--deep", action="store_true", help="verify-spec: also refit from the snapshot")
    args = ap.parse_args(argv)
    if args.command == "pin-spec":
        return pin_spec()
    rep = verify_spec(DEFAULT_LAYOUT, deep=args.deep)
    print(json.dumps({k: v for k, v in rep.items() if k != "checks"}, indent=1, sort_keys=True))
    print("checks:", json.dumps(rep["checks"], sort_keys=True, default=str)[:1500])
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
