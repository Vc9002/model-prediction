"""Pin, one-read guard and CLI of the Fable ideas 1 and 2 read (quick 261129-l0u).

    python nf_fable_pin.py spec        freeze the 2018-2024 coefficients and write fable_spec_261129.json (+ stamp)
    python nf_fable_pin.py addendum    pin the decision rule, the read set and every sha into addendum_fable_261129.json (+ stamp)
    python nf_fable_pin.py verify-pin  check both stamps, every sha and the committed state; exit 1 on any failure
    python nf_fable_pin.py rehearse    the READ code path on 2024 (no token, nothing sealed)
    python nf_fable_pin.py read        the one 2025 read: pin check, rehearsal, one-read claim, token, result and report

The pin commit (spec + addendum + stamps) precedes the read commit. ``claim_read`` is keyed on the SEASON-SET, so a re-pinned
addendum can never buy a second read, and it is appended BEFORE any gated (2025) load.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nf_common
import nf_fable as fable
from nf_common import (
    OUT,
    REPO,
    SealedError,
    assert_no_american_odds,
    canonical_sha256,
    file_sha256,
    read_json,
    write_json,
)

CODE = HERE
SPEC = CODE / "fable_spec_261129.json"
SPEC_STAMP = CODE / "fable_spec_261129.sha256"
ADDENDUM = CODE / "addendum_fable_261129.json"
ADDENDUM_STAMP = CODE / "addendum_fable_261129.sha256"
READ_LOG = OUT / "read_log.jsonl"
RESULT = fable.OUTDIR / "result_fable_261129.json"
REPORT = fable.OUTDIR / "report_fable_261129.md"
COMPARE_ADDENDUM = CODE / "addendum_compare_261128.json"
REPORT_261128 = OUT / "report_261128.md"
RESULT_261128 = OUT / "result_261128.json"
NF_REPORT = CODE / "nf_report.py"
MODEL_SPEC_STAMP = CODE / "model_spec_261128.sha256"

HARNESS_MODULES = ("nf_fable", "nf_fable_pin")  # enforced at the read
INFORMATIONAL_MODULES = ("nf_fable_report",)  # rendering only: recorded, not enforced
BASE_SPEC_SHA = "7c8904f5962203279da3a906aa7320e0db33aaea4b68acaa8dabb83ad5050e8b"
PREDICTIONS_SHA = "14a038fa87c5b6c60e0ebf0289e9829493702d9305e2257ab17502320e552860"
BUGGY_CELL = "| M2 | margin_mae | M2_kappa0.8_lambda2 | 12.7701 | 12.8154 | 0.020 | kept |"

ADMISSION_RULE_TEXT = (
    "admitted_earlier(h, g) is True only when ALL hold: h.event_id != g.event_id; h.season == g.season; h.et_date < g.et_date "
    "(strictly earlier ET date); parse(h.kickoff_utc) + 5 h <= 09:00Z of g.et_date (nf_frame.ADMIT_LAG and nf_frame.decision_time). "
    "A game's own close can therefore never enter its own term."
)
FEATURE_DEFINITIONS = {
    "margin_gap": "for an admitted earlier lined game H: (-home_spread_line(H) - mu_margin(H)) for H's home team, its negative for H's "
    "away team; only when H has a spread close",
    "total_gap": "for an admitted earlier game H with a total close: total_line(H) - mu_total(H) for both teams",
    "shrunk_team_mean": "mean(gaps) * n / (n + k) with k = 2, 0.0 when n = 0; teams keyed by (season, team_id)",
    "x_m": "shrunk_margin_mean(home) - shrunk_margin_mean(away)  (home minus away)",
    "x_t": "shrunk_total_mean(home) + shrunk_total_mean(away)  (home plus away)",
    "I1M": "margin projection mu_margin + b_m * x_m",
    "I1T": "total projection mu_total + b_t * x_t",
    "I2M": "margin projection mu_margin + a + w_mu * mu_margin + w_v5 * v5_raw_margin (residual regressed on [1, mu_margin, v5_raw_margin])",
    "I12M": "margin projection mu_margin + a + w_mu * mu_margin + w_v5 * v5_raw_margin + b * x_m",
}

RULES_VERBATIM = """\
READ SET: season 2025 only. Base = predictions_2025_2026.jsonl rows with season 2025 and no_call None whose game is final with both scores, through universe_games. Closes: the lab espn_lines 2025 rows. v5: the lab replay 2025 raw values. 2026 is never read, whatever the token.
ARMS AND TESTS:
 I1M: margin, mu + b_m x_m, all base games.
 I1T: total, mu_t + b_t x_t, all base games.
 I2M: margin, mu + a + w_mu mu + w_v5 v5raw, base games with a v5 raw value.
 I12M: the same plus b x_m.
 x = 0 when no admitted earlier lined game exists. Excluded games are counted.
PAIRED GAIN per game: |actual - base| - |actual - idea|. Positive means the idea is more accurate.
INTERVAL: 90% percentile interval of 2000 bootstrap means resampling games with replacement, a fresh numpy default_rng(0) per interval, idx = rng.integers(0, n, (2000, n)). Games are ordered by (et_date, kickoff_utc, event_id) before resampling.
VERDICT per test: SURVIVES only if the lower bound > 0. An interval that includes 0, or lies wholly below 0, means KILLED.
IDEA LEVEL: Idea 1 SURVIVES only if both I1M and I1T survive; otherwise it is KILLED, naming the failing component. Idea 2 alone is decided by I2M. Idea 1+2 combined is decided by I12M. Four intervals are examined, with no multiplicity correction.
DESCRIPTIVE ONLY, never a verdict: the by-ET-date cluster interval; season halves H1 (et_date <= the pinned split date) and H2 (later); early (min_gp 0-2) and late (min_gp >= 3); FBS-FCS and FBS-FBS; Fable's five buckets: FBS-FCS, FBS gp0, gp1-2, gp3-5, gp6+.
ACCURACY per arm (base, I1, I2, I12) via nf_eval.score_rows: margin and total MAE and bias, winner %, Brier, log loss, calibration slope and ECE, with p_home = Phi(projected margin / scale_margin). Arm definitions (clarification pinned before the read): base = (mu_margin, mu_total) on every base game; I1 = (I1M margin, I1T total) on every base game; I2 = (I2M margin, base total) and I12 = (I12M margin, I1T total), both scored on the games with a v5 raw value, with the base shown on that same subset (base_v5). The consistency check uses the base arm on all games. A game counts as lined when it has a spread close.
CLOSE REFERENCE: printed as a reference only.
TRIPWIRE: an arm whose margin MAE falls below the close's on 2025 lined games is LEAK-SUSPECT, and the label goes to the top of the report.
CONSISTENCY: the base arm equals result_261128 2025 new/all (n, margin_mae, total_mae, within 1e-9).
SECONDARY PLAIN RECORD on 2025 games with a close, never a criterion: Spread: take home when the projected margin > cm (cm = minus the home spread line), away when it is < cm, and pass when equal. Totals: over when projected total > close_total, under when lower, pass when equal. Push when actual equals the line. Flat 1 unit at an assumed 50 cent price: win +1.00 U, loss -1.00 U, push 0. ROI = PnL / bets (pushes count as bets); win rate = W / (W + L). Reported for base and each arm (arms as defined under ACCURACY). Labelled: no executable 2025 prices exist, and the ledger has no NCAAF row before 2026-08-29.
ONE READ: logged under season_set fable_ideas_2025_261129 before any gated (sealed) load. The outcome-free predictions and the frame object are loaded before the claim. A second read is refused. A failure after the claim is final and never retried.
"""


# ================================================================================================ shas and git
def harness_shas() -> dict[str, str]:
    """Newline-normalised content shas of the enforced harness modules (git autocrlf rewrites bytes)."""
    return {m: _lf_sha(CODE / f"{m}.py") for m in HARNESS_MODULES}


def informational_shas() -> dict[str, str]:
    return {m: _lf_sha(CODE / f"{m}.py") for m in INFORMATIONAL_MODULES}


def _lf_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git(*args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=REPO, capture_output=True, check=False)


def head() -> str:
    return git("rev-parse", "HEAD").stdout.decode().strip()


def rel(path: Path) -> str:
    return path.resolve().relative_to(REPO).as_posix()


def committed_clean(rel_path: str) -> bool:
    """Tracked and equal to HEAD (no diff against the index or the worktree)."""
    if git("ls-files", "--error-unmatch", rel_path).returncode != 0:
        return False
    return git("diff", "--quiet", "HEAD", "--", rel_path).returncode == 0


def read_stamp(path: Path) -> str:
    return path.read_text(encoding="utf-8").split()[0]


def spec_sha(path: Path | None = None) -> str:
    return canonical_sha256(read_json(path or SPEC))


def addendum_sha(path: Path | None = None) -> str:
    return canonical_sha256(read_json(path or ADDENDUM))


def input_file_shas() -> dict[str, str]:
    """Byte shas of the untracked lab files the read loads."""
    return {"espn_lines": file_sha256(fable.LINES), "v5_replay_rows": file_sha256(fable.REPLAY)}


def predictions_sha() -> str:
    import nf_predict

    return nf_predict.jsonl_content_sha(fable.PRED)


# ================================================================================================ documents (pure)
def build_spec_document(
    *,
    coefs: Mapping[str, Any],
    table_manifest: Mapping[str, Any],
    reproduction: Mapping[str, Any],
    rehearsal: Mapping[str, Any],
    base_spec_sha: str,
    predictions_content_sha: str,
    input_shas: Mapping[str, str],
    expected_lines_sha: str,
) -> dict[str, Any]:
    return {
        "id": "ncaaf-fable-ideas-261129",
        "quick": fable.QUICK,
        "purpose": "research only, not registered, never promoted: a pre-registered single 2025 read of Fable's ideas 1 and 2",
        "base_model": {
            "spec_id": "ncaaf-research-model-261128",
            "spec_sha256": base_spec_sha,
            "heads_fit_seasons": "2017-2023 (2024 is the selection season)",
            "predictions_file": "outputs/ncaaf/model_261128/predictions_2025_2026.jsonl",
            "predictions_content_sha256": predictions_content_sha,
        },
        "training_table": {
            "path": "outputs/ncaaf/model_261128/fable_261129/oos_2018_2024.jsonl",
            "content_sha256": table_manifest["table_content_sha256"],
            "counts_by_season": table_manifest["counts_by_season"],
            "generator": "nf_fable.build_table",
            "rc_mc_equal_to_archived_oos_table": table_manifest["rc_mc_equal"],
            "scratchpad_equal": table_manifest["scratchpad_equal"],
            "scratchpad_mismatches": table_manifest["scratchpad_mismatches"],
            "id_disagreements": table_manifest["id_disagreements"],
        },
        "inputs": {
            "espn_lines_file_sha256": input_shas["espn_lines"],
            "expected_espn_lines_sha256_from_model_spec": expected_lines_sha,
            "espn_lines_equals_model_spec": input_shas["espn_lines"] == expected_lines_sha,
            "v5_replay_rows_file_sha256": input_shas["v5_replay_rows"],
        },
        "features": {
            "definitions": dict(FEATURE_DEFINITIONS),
            "admission_rule_verbatim": ADMISSION_RULE_TEXT,
            "shrink_k": fable.SHRINK_K,
        },
        "frozen_coefficients": {a: dict(c) for a, c in coefs.items()},
        "reproduction": {
            "all_points_match": reproduction.get("all_points_match"),
            "explained_by_admission_rule": reproduction.get("explained_by_admission_rule"),
            "mismatches": reproduction.get("mismatches"),
        },
        "rehearsal": {
            "matches_fable_2024_row": rehearsal.get("matches_fable_2024_row"),
            "tests_2024": {
                a: {k: v[k] for k in ("n", "point", "ci90_by_game", "verdict")}
                for a, v in rehearsal["tests"].items()
            },
            "sealed_refusals_without_token": rehearsal.get("sealed_refusals_without_token"),
        },
        "line_source": {
            "file": "data/research/ncaaf_lab_261127/inputs/espn_lines.jsonl",
            "sha256": input_shas["espn_lines"],
            "fields": "selected.home_spread_line, selected.total_line",
            "margin_close_sign": "margin close = minus selected.home_spread_line",
            "timestamped": False,
            "note": "untimestamped consensus values fetched after the fact (fetched_at_utc is the fetch time, not the line time)",
            "train_read_parity": {
                "status": "HOLDS",
                "text": "Training and this read use the same file, field and parser (nf_fable._parse_closes), proven by "
                "test_close_parse_parity_with_nf_lines and test_training_path_equals_read_path_2024.",
            },
            "serving_parity": {"status": "RISK_OPEN_UNTESTED", "text": fable.SERVING_PARITY_RISK},
        },
    }


def build_addendum_document(
    *,
    spec_sha256: str,
    harness: Mapping[str, str],
    informational: Mapping[str, str],
    base_spec_sha: str,
    predictions_content_sha: str,
    table_content_sha: str,
    input_files: Mapping[str, str],
    head_commit: str,
    split_date: str,
    candidate_counts: Mapping[str, Any],
    nf_report_decision: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "id": "ncaaf-fable-ideas-261129-addendum",
        "quick": fable.QUICK,
        "season_set": fable.SEASON_SET,
        "pins": {
            "spec_sha256": spec_sha256,
            "harness_shas": dict(harness),
            "informational_shas": dict(informational),
            "base_model_spec_sha256": base_spec_sha,
            "predictions_2025_2026_content_sha256": predictions_content_sha,
            "table_content_sha256": table_content_sha,
            "input_file_shas": dict(input_files),
            "head": head_commit,
        },
        "season_half_split_date": split_date,
        "season_half_split_rule": "lower median (sorted, index (n-1)//2) of the et_date values of 2025 prediction rows with no_call None; "
        "computed outcome-free and written as a literal",
        "candidate_counts_outcome_free": dict(candidate_counts),
        "nf_report_decision": dict(nf_report_decision),
        "rules_verbatim": RULES_VERBATIM,
        "disclosures": list(fable.DISCLOSURES),
        "bootstrap": {
            "resamples": fable.N_BOOT,
            "seed": fable.SEED,
            "level": fable.LEVEL,
            "shrink_k": fable.SHRINK_K,
        },
        "line_source_serving_parity": {"status": "RISK_OPEN_UNTESTED", "text": fable.SERVING_PARITY_RISK},
    }


# ================================================================================================ commands: spec, addendum
def cmd_spec(_args: argparse.Namespace) -> int:
    table = fable.read_table()
    man = read_json(fable.TABLE_MANIFEST)
    repro = read_json(fable.REPRODUCTION)
    reh = read_json(fable.REHEARSAL)
    if not (repro.get("all_points_match") or repro.get("explained_by_admission_rule")) or not reh.get(
        "matches_fable_2024_row"
    ):
        print("REFUSED: reproduction or rehearsal did not pass")
        return 1
    if man["table_content_sha256"] != fable.table_content_sha(fable.TABLE):
        print("REFUSED: the table changed since table_manifest.json")
        return 1
    terms = fable.lagged_terms(fable.to_base_rows(table), fable.closes_from_table(table))
    coefs = fable.fit_frozen(table, terms)
    base_spec = read_json(fable.MODEL_SPEC)
    pred_sha = predictions_sha()
    if pred_sha != PREDICTIONS_SHA:
        print(f"REFUSED: predictions content sha {pred_sha} != {PREDICTIONS_SHA}")
        return 1
    doc = build_spec_document(
        coefs=coefs,
        table_manifest=man,
        reproduction=repro,
        rehearsal=reh,
        base_spec_sha=read_stamp(MODEL_SPEC_STAMP),
        predictions_content_sha=pred_sha,
        input_shas=input_file_shas(),
        expected_lines_sha=base_spec["inputs"]["espn_lines_sha256"],
    )
    if not doc["inputs"]["espn_lines_equals_model_spec"]:
        print("REFUSED: the lab espn_lines file differs from the sha pinned in model_spec_261128.json")
        return 1
    assert_no_american_odds(json.dumps(doc))
    write_json(SPEC, doc)
    sha = spec_sha()
    SPEC_STAMP.write_text(f"{sha}  fable_spec_261129.json\n", encoding="utf-8", newline="\n")
    print(sha)
    return 0


def nf_report_decision() -> dict[str, Any]:
    """Re-verify the evidence for leaving nf_report.py untouched: its sha is the one recorded in the committed compare
    addendum, and the committed report still prints the buggy cell."""
    recorded = read_json(COMPARE_ADDENDUM)["pins"]["harness_shas"]["nf_report"]
    now = _lf_sha(NF_REPORT)
    text = REPORT_261128.read_text(encoding="utf-8")
    present = BUGGY_CELL in text
    if now != recorded or not present:
        raise RuntimeError(
            f"nf_report decision evidence changed: sha equal {now == recorded}, buggy cell present {present}"
        )
    return {
        "decision": "nf_report.py left untouched; the new report carries an errata table",
        "nf_report_lf_sha256": now,
        "recorded_in_addendum_compare_261128": recorded,
        "committed_report_261128_prints_buggy_cell": present,
        "buggy_cell": BUGGY_CELL,
    }


def candidate_counts(pred_rows: Sequence[Mapping[str, Any]], split_date: str) -> dict[str, Any]:
    """Outcome-free counts of the 2025 prediction rows per descriptive bucket."""
    c: Counter[str] = Counter()
    for r in pred_rows:
        c[f"fable_bucket: {fable.fable_bucket(r)}"] += 1
        c[f"half: {'H1' if r['et_date'] <= split_date else 'H2'}"] += 1
        c[f"early_late: {'early (min_gp 0-2)' if r['min_gp'] <= 2 else 'late (min_gp >= 3)'}"] += 1
        c[f"game_class: {r['game_class']}"] += 1
    out = {"n_prediction_rows": len(pred_rows), **dict(sorted(c.items()))}
    for family in (
        "fable_bucket",
        "half",
        "early_late",
        "game_class",
    ):  # every key family partitions the rows
        if sum(v for k, v in c.items() if k.startswith(family + ":")) != len(pred_rows):
            raise RuntimeError(f"candidate count family {family} does not sum to {len(pred_rows)}")
    return out


def cmd_addendum(_args: argparse.Namespace) -> int:
    pred_rows = fable.load_base_predictions_2025()  # outcome-free
    split = fable.lower_median([r["et_date"] for r in pred_rows])
    doc = build_addendum_document(
        spec_sha256=spec_sha(),
        harness=harness_shas(),
        informational=informational_shas(),
        base_spec_sha=read_stamp(MODEL_SPEC_STAMP),
        predictions_content_sha=predictions_sha(),
        table_content_sha=fable.table_content_sha(fable.TABLE),
        input_files=input_file_shas(),
        head_commit=head(),
        split_date=split,
        candidate_counts=candidate_counts(pred_rows, split),
        nf_report_decision=nf_report_decision(),
    )
    assert_no_american_odds(json.dumps(doc))
    write_json(ADDENDUM, doc)
    sha = addendum_sha()
    ADDENDUM_STAMP.write_text(f"{sha}  addendum_fable_261129.json\n", encoding="utf-8", newline="\n")
    print(sha)
    return 0


# ================================================================================================ pin guard
def pin_failures(*, committed_check: bool = True) -> list[str]:
    """Every reason the read must refuse. Empty list = the pin holds."""
    out: list[str] = []
    if not ADDENDUM.exists() or not ADDENDUM_STAMP.exists() or not SPEC.exists() or not SPEC_STAMP.exists():
        return ["spec, addendum or a stamp missing"]
    sha = addendum_sha()
    if sha != read_stamp(ADDENDUM_STAMP):
        out.append("addendum differs from its stamp")
    spec_now = spec_sha()
    if spec_now != read_stamp(SPEC_STAMP):
        out.append("spec differs from its stamp")
    a = read_json(ADDENDUM)
    pins = a.get("pins", {})
    if pins.get("spec_sha256") != spec_now:
        out.append("spec differs from the addendum pin")
    try:
        if (
            canonical_sha256(read_json(fable.MODEL_SPEC)) != pins.get("base_model_spec_sha256")
            or pins.get("base_model_spec_sha256") != BASE_SPEC_SHA
        ):
            out.append("base model spec differs from the addendum pin")
    except FileNotFoundError:
        out.append("base model spec missing")
    try:
        if fable.table_content_sha(fable.TABLE) != pins.get("table_content_sha256"):
            out.append("training table differs from the addendum pin")
    except (FileNotFoundError, SealedError):
        out.append("training table missing or unreadable")
    try:
        if predictions_sha() != pins.get("predictions_2025_2026_content_sha256"):
            out.append("predictions_2025_2026_content_sha256 differs from the addendum pin")
    except FileNotFoundError:
        out.append("predictions file missing")
    try:
        files_now = input_file_shas()
    except FileNotFoundError as exc:
        files_now = {}
        out.append(f"pinned input file missing: {exc}")
    for k, v in (pins.get("input_file_shas") or {}).items():
        if files_now and files_now.get(k) != v:
            out.append(f"input file {k} differs from the addendum pin")
    now = harness_shas()
    for k, v in (pins.get("harness_shas") or {}).items():
        if now.get(k) != v:
            out.append(f"harness file {k} differs from the addendum pin")
    if set(pins.get("harness_shas") or {}) != set(HARNESS_MODULES):
        out.append("addendum does not pin exactly the enforced harness modules")
    if committed_check:
        for p in (
            SPEC,
            SPEC_STAMP,
            ADDENDUM,
            ADDENDUM_STAMP,
            fable.TABLE,
            *(CODE / f"{m}.py" for m in HARNESS_MODULES),
        ):
            if not committed_clean(rel(p)):
                out.append(f"{rel(p)} is not committed clean")
    return out


# ================================================================================================ one read
def read_log_rows(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or READ_LOG
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def claim_read(
    addendum_sha256: str, *, path: Path | None = None, spec_sha: str, head: str, what: str
) -> None:
    """Append the one read of this season-set. Keyed on the SEASON-SET (not the addendum sha): a re-pinned addendum can never
    buy a second read. Refuses (``SealedError``) when the set is already logged. Existing rows are preserved byte for byte."""
    path = path or READ_LOG
    if any(r.get("season_set") == fable.SEASON_SET for r in read_log_rows(path)):
        raise SealedError(f"the one read of {fable.SEASON_SET} is already logged; refused")
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = ""
    if path.exists() and path.stat().st_size > 0 and not path.read_bytes().endswith(b"\n"):
        prefix = "\n"
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(
            prefix
            + json.dumps(
                {
                    "season_set": fable.SEASON_SET,
                    "addendum_sha256": addendum_sha256,
                    "spec_sha256": spec_sha,
                    "head": head,
                    "read_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    "what": what,
                },
                sort_keys=True,
            )
            + "\n"
        )


def issue_token() -> Any:
    """The UnlockToken, only after the whole pin holds (committed, clean, every sha equal) and the spec gate passes."""
    fails = pin_failures()
    if fails:
        raise SealedError("pin guard refused: " + "; ".join(fails))
    return nf_common.UnlockToken(addendum_sha(), issuer=nf_common.issuer())


def cmd_verify_pin(_args: argparse.Namespace) -> int:
    fails = pin_failures()
    print(
        json.dumps(
            {
                "ok": not fails,
                "failures": fails,
                "addendum_sha256": addendum_sha() if ADDENDUM.exists() else None,
                "spec_sha256": spec_sha() if SPEC.exists() else None,
            },
            indent=1,
        )
    )
    return 0 if not fails else 1


def cmd_rehearse(args: argparse.Namespace) -> int:
    return fable.cmd_rehearse(args)


def write_result_atomic(res: Mapping[str, Any], path: Path | None = None) -> None:
    """Write the result through a temp file and ``os.replace`` (a crash mid-write keeps the previous complete file)."""
    path = path or RESULT
    tmp = path.with_name(path.name + ".tmp")
    write_json(tmp, fable.result_json(res))
    os.replace(tmp, path)


def render_report(result: Mapping[str, Any]) -> str:
    import nf_fable_report

    return nf_fable_report.render(result, label="READ")


def consistency_check(result: Mapping[str, Any]) -> dict[str, Any]:
    """The base arm (all games) against the committed 2025 base accuracy. Only the ["2025"] key of result_261128 is accessed."""
    committed_all = read_json(RESULT_261128)["accuracy"]["2025"]["metrics"]["new"]["all"]
    keys = ("n", "margin_mae", "total_mae")
    ours = {k: result["accuracy"]["base"]["all"][k] for k in keys}
    committed = {k: committed_all[k] for k in keys}
    equal = all(abs(float(ours[k]) - float(committed[k])) <= 1e-9 for k in keys)
    return {"equal": bool(equal), "ours": ours, "committed": committed}


def cmd_read(_args: argparse.Namespace) -> int:
    """The one 2025 read, in this order: pin check; rehearsal; token; every UNGATED load (outcome-free predictions and the frame
    object, so a MemoryError cannot spend the only read); the one-read claim; then every GATED load and the evaluation inside one
    try. A failure after the claim is recorded in the result and never retried."""
    fails = pin_failures()
    if fails:
        print("REFUSED:", "; ".join(fails))
        return 1
    try:
        reh = fable.rehearse_result()
        if not reh.get("matches_fable_2024_row") or not all(
            (reh.get("sealed_refusals_without_token") or {}).values()
        ):
            print(
                "REFUSED: the 2024 rehearsal does not reproduce Fable's row, or a gated loader did not refuse"
            )
            return 1
        token = issue_token()
        spec_stamp = read_stamp(SPEC_STAMP)
        head_commit = head()
        coefs = read_json(SPEC)["frozen_coefficients"]
        split_date = read_json(ADDENDUM)["season_half_split_date"]
        base = fable.load_base_predictions_2025()
        bad = fable.validate_base_rows(base)
        if bad or not base:
            print("REFUSED: base rows failed validation:", "; ".join(bad[:5]) or "no rows")
            return 1
        import nf_frame

        frame = nf_frame.load_frame()
    except Exception as exc:  # noqa: BLE001 - nothing is claimed yet: a clean refusal with the read log unchanged
        print(f"REFUSED before the claim: {type(exc).__name__}: {exc}")
        return 1
    try:
        claim_read(
            token.addendum_sha,
            spec_sha=spec_stamp,
            head=head_commit,
            what="fable ideas 1 and 2: 2025 outcomes, 2025 closes, 2025 v5 raw; 2026 not read",
        )
    except SealedError as exc:  # the one read is already logged: nothing sealed was loaded
        print("REFUSED:", exc)
        return 1
    result: dict[str, Any] = {
        "season_set": fable.SEASON_SET,
        "label": "READ",
        "season": fable.READ_SEASON,
        "seasons_read": [],
        "coefs": coefs,
        "split_date": split_date,
        "pins": {"addendum_sha256": token.addendum_sha, "spec_sha256": spec_stamp, "head": head_commit},
        "errors": {},
    }
    try:
        ids = [r["event_id"] for r in base]
        outcomes = fable.load_outcomes_2025(frame, ids, token)
        closes = fable.load_closes_for([fable.READ_SEASON], token)
        v5, v5_skipped = fable.load_v5_raw([fable.READ_SEASON], token)
        res = fable.evaluate(
            base, outcomes, closes, v5, coefs, season=fable.READ_SEASON, token=token, split_date=split_date
        )
        errors = {**result["errors"], **res.pop("errors", {})}
        result.update(res)
        result["errors"] = errors
        result["load_counts"] = {
            "base_rows": len(base),
            "final_games_with_outcomes": len(outcomes),
            "closes_2025": len(closes),
            "v5_rows_2025": len(v5),
            "v5_skipped_non_finite": v5_skipped,
        }
    except Exception as exc:  # noqa: BLE001 - the claim is logged: record the failure, never retry
        result["errors"]["read"] = f"{type(exc).__name__}: {exc}"
    write_result_atomic(result)
    if "accuracy" in result:
        try:
            result["consistency_with_result_261128"] = consistency_check(result)
        except Exception as exc:  # noqa: BLE001
            result["errors"]["consistency"] = f"{type(exc).__name__}: {exc}"
        write_result_atomic(result)
    try:
        text = render_report(fable.result_json(result))
    except Exception as exc:  # noqa: BLE001
        result["errors"]["render"] = f"{type(exc).__name__}: {exc}"
        write_result_atomic(result)
        text = "\n".join(["# Fable ideas 1 and 2: READ", "", f"The report could not be rendered: {exc}", ""])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8", newline="\n")
    print("result written", RESULT, "; errors:", result["errors"] or "none")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("spec", "addendum", "verify-pin", "rehearse", "read"))
    args = ap.parse_args(argv)
    return {
        "spec": cmd_spec,
        "addendum": cmd_addendum,
        "verify-pin": cmd_verify_pin,
        "rehearse": cmd_rehearse,
        "read": cmd_read,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
