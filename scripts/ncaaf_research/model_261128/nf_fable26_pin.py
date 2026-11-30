"""Pin, one-read guard and CLI of the 2026 Fable vs production comparison (quick 261129-t1d).

    python nf_fable26_pin.py addendum    pin the rules, the read set, the outcome-free counts and every sha into
                                         addendum_fable26_261129.json (+ stamp)
    python nf_fable26_pin.py selfcheck   recount every pinned count by an independent minimal code path (--rules-only: rules text)
    python nf_fable26_pin.py verify-pin  check the stamp, every sha and the committed state; exit 1 on any failure
    python nf_fable26_pin.py read        the one 2026 read: pin check, cheap gates, ungated loads, claim, blocks, report

The pin commit precedes the read commit. ``claim_read`` is keyed on the SEASON SET, so a re-pinned addendum can never buy a
second read, and it is appended AFTER every ungated load and BEFORE any gated (2026 or 2025) load.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nf_common
import nf_compare
import nf_fable
import nf_fable26 as f26
import nf_fable_pin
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
ADDENDUM = CODE / "addendum_fable26_261129.json"
ADDENDUM_STAMP = CODE / "addendum_fable26_261129.sha256"
READ_LOG = OUT / "read_log.jsonl"
RESULT = f26.RESULT
REPORT = f26.REPORT
CSV_PATH = f26.CSV_PATH

HARNESS_MODULES = ("nf_fable26", "nf_fable26_pin")  # enforced at the read
INFORMATIONAL_MODULES = ("nf_fable26_report",)  # rendering only: recorded, committed clean, not hash-enforced
IMPORTED_HELPERS = {
    "nf_fable": CODE / "nf_fable.py",
    "nf_fable_pin": CODE / "nf_fable_pin.py",
    "nf_cmpread": CODE / "nf_cmpread.py",
    "nf_compare": CODE / "nf_compare.py",
    "nf_common": CODE / "nf_common.py",
    "nf_model": CODE / "nf_model.py",
    "nf_eval": CODE / "nf_eval.py",
    "nf_frame": CODE / "nf_frame.py",
    "forward_core": REPO / "scripts" / "ncaaf_research" / "forward_261127" / "forward_core.py",
}
FABLE_SPEC_SHA = "3bf8dad8d3e88c4fa33175df1e3d64da59685b2983906f5e820de6295221d70e"
L0U_ADDENDUM_SHA = "7a5416e4f514e707a20ca89974558d61773868f56710c10c362133de5a847fc4"
BASE_SPEC_SHA = "7c8904f5962203279da3a906aa7320e0db33aaea4b68acaa8dabb83ad5050e8b"
COMPARE_ADDENDUM_SHA = "62b2e874e8230ca9cf41db229a37731bee20d0e3b9cc49f9a18d38bb5b24f609"
PICK_PREDICTIONS_SHA = "6bbcc051d05fdfb8c95ff3e74a906b6defd9f92901a3b53029e8fcc51d2397f6"
PREDICTIONS_SHA = "14a038fa87c5b6c60e0ebf0289e9829493702d9305e2257ab17502320e552860"
INPUT_FILE_SHAS = {
    "espn_lines": "2b19a2545fb2e5f9df4c55a1b57ee9f88b11eab371828a4a7ed88e8bdfb7fa54",
    "espn_lines_20261114": "5447ef0ecf8348bac3e1fc685998085dde9928e0a8492f819269b0db20c9b31a",
    "v5_replay_rows": "68caa21f0fc0f4e39ac2fa9139f3adbc8d332a3836d11e9cb9f910a3313ce74f",
}
RULES_VERBATIM_2026 = ""  # filled in by the rules commit
INTERPRETATIONS: tuple[str, ...] = ()  # filled in by the rules commit
DISCLOSURES: tuple[str, ...] = ()  # filled in by the rules commit


# ================================================================================================ shas and git
def _lf_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def harness_shas() -> dict[str, str]:
    """Newline-normalised content shas of the enforced harness modules (git autocrlf rewrites bytes)."""
    return {m: _lf_sha(CODE / f"{m}.py") for m in HARNESS_MODULES}


def informational_shas() -> dict[str, str]:
    return {m: _lf_sha(CODE / f"{m}.py") for m in INFORMATIONAL_MODULES}


def helper_shas() -> dict[str, str]:
    return {name: _lf_sha(p) for name, p in IMPORTED_HELPERS.items()}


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


def addendum_sha(path: Path | None = None) -> str:
    return canonical_sha256(read_json(path or ADDENDUM))


def content_sha(path: Path) -> str:
    import nf_predict

    return nf_predict.jsonl_content_sha(path)


def input_file_shas() -> dict[str, str]:
    """Byte shas of the untracked data files the read loads."""
    paths = {
        "espn_lines": f26.forward_core.ESPN_LINES[0],
        "espn_lines_20261114": f26.forward_core.ESPN_LINES[1],
        "v5_replay_rows": f26.nf_cmpread.REPLAY,
    }
    return {k: file_sha256(Path(p)) for k, p in paths.items()}


def lab_file_shas() -> dict[str, str]:
    return {"lab_espn_lines": file_sha256(nf_fable.LINES), "lab_v5_replay_rows": file_sha256(nf_fable.REPLAY)}


# ================================================================================================ the addendum (pure builder)
def build_addendum_document(
    *,
    harness: Mapping[str, str],
    informational: Mapping[str, str],
    helpers: Mapping[str, str],
    projections_sha: str,
    preflight_sha: str,
    preflight: Mapping[str, Any],
    head_commit: str,
    rules: str,
    interpretations: Sequence[str],
    disclosures: Sequence[str],
    lab_shas: Mapping[str, str],
) -> dict[str, Any]:
    pf = preflight
    return {
        "id": "ncaaf-fable26-comparison-261129",
        "quick": f26.QUICK,
        "season_set": f26.SEASON_SET,
        "purpose": "research only, not registered, never promoted: a pre-registered single 2026 game-by-game comparison of the Fable "
        "combined model with production as logged",
        "pins": {
            "fable_spec_sha256": FABLE_SPEC_SHA,
            "l0u_addendum_sha256": L0U_ADDENDUM_SHA,
            "base_model_spec_sha256": BASE_SPEC_SHA,
            "compare_addendum_sha256": COMPARE_ADDENDUM_SHA,
            "pick_predictions_2026_content_sha256": PICK_PREDICTIONS_SHA,
            "predictions_2025_2026_content_sha256": PREDICTIONS_SHA,
            "input_file_shas": dict(INPUT_FILE_SHAS),
            "lab_file_shas": dict(lab_shas),
            "production_projections_content_sha256": projections_sha,
            "preflight_content_sha256": preflight_sha,
            "harness_shas": dict(harness),
            "informational_shas": dict(informational),
            "imported_helper_shas": dict(helpers),
            "head": head_commit,
        },
        "rules_verbatim": rules,
        "rules_verbatim_canonical_sha256": hashlib.sha256(rules.encode("utf-8")).hexdigest(),
        "interpretations": list(interpretations),
        "bootstrap": {
            "resamples": f26.nf_cmpread.N_BOOT,
            "seed": f26.nf_cmpread.SEED,
            "level": f26.nf_cmpread.LEVEL,
        },
        "thresholds": list(f26.THRESHOLDS),
        "scales": {"margin": f26.SCALE_MARGIN, "total": f26.SCALE_TOTAL},
        "outcome_free_counts": {
            "cohort": pf["cohort"],
            "decision_counts_by_thr": pf["decision_counts_by_thr"],
            "availability": pf["availability"],
            "t_row_admission_differences": pf["t_row_admission_differences"],
            "probability_parity": pf["probability_parity"],
            "close_parity_le_2024": pf["close_parity_le_2024"],
            "v5_parity_le_2024": pf["v5_parity_le_2024"],
            "replay_vs_live_v5": pf["replay_vs_live_v5"],
            "projections": pf["projections"],
        },
        "ledger_snapshot": {
            **pf["ledger_snapshot"],
            "label": "timestamped snapshot of a live ledger, not recounted",
        },
        "conditioning_caveat": "on the rows with no executable opposite price (492 of the 929 cohort rows at the pin) an opposite "
        "preference is excluded, so the paired difference there equals minus production's PnL on Fable's passes; results are "
        "reported by provenance",
        "disclosures": list(disclosures),
        "line_source_serving_parity": {"status": "RISK_OPEN_UNTESTED"},
    }


def cmd_addendum(_args: argparse.Namespace) -> int:
    pf = read_json(f26.PREFLIGHT)
    if pf.get("errors"):
        print("REFUSED: preflight_2026.json carries errors")
        return 1
    doc = build_addendum_document(
        harness=harness_shas(),
        informational=informational_shas(),
        helpers=helper_shas(),
        projections_sha=content_sha(f26.PROJECTIONS),
        preflight_sha=canonical_sha256(pf),
        preflight=pf,
        head_commit=head(),
        rules=RULES_VERBATIM_2026,
        interpretations=INTERPRETATIONS,
        disclosures=DISCLOSURES,
        lab_shas=lab_file_shas(),
    )
    assert_no_american_odds(json.dumps(doc))
    write_json(ADDENDUM, doc)
    sha = addendum_sha()
    ADDENDUM_STAMP.write_text(f"{sha}  addendum_fable26_261129.json\n", encoding="utf-8", newline="\n")
    print(sha)
    return 0


# ================================================================================================ pin guard
def pin_failures(*, committed_check: bool = True) -> list[str]:
    """Every reason the read must refuse. Empty list = the pin holds."""
    out: list[str] = []
    if not ADDENDUM.exists() or not ADDENDUM_STAMP.exists():
        return ["addendum or stamp missing"]
    sha = addendum_sha()
    if sha != read_stamp(ADDENDUM_STAMP):
        out.append("addendum differs from its stamp")
    a = read_json(ADDENDUM)
    pins = a.get("pins", {})

    def check(name: str, fn: Any, want: Any) -> None:
        try:
            if fn() != want:
                out.append(f"{name} differs from the pin")
        except FileNotFoundError:
            out.append(f"{name}: file missing")

    check("fable spec", lambda: canonical_sha256(read_json(f26.FABLE_SPEC)), FABLE_SPEC_SHA)
    check("fable spec (addendum pin)", lambda: pins.get("fable_spec_sha256"), FABLE_SPEC_SHA)
    check("l0u addendum", nf_fable_pin.addendum_sha, L0U_ADDENDUM_SHA)
    check("base model spec", lambda: canonical_sha256(read_json(nf_fable.MODEL_SPEC)), BASE_SPEC_SHA)
    check("compare addendum", nf_compare.addendum_sha, COMPARE_ADDENDUM_SHA)
    check("pick_predictions_2026 content", lambda: content_sha(nf_compare.PICK_PRED), PICK_PREDICTIONS_SHA)
    check("predictions_2025_2026 content", lambda: content_sha(nf_compare.PRED_2025_26), PREDICTIONS_SHA)
    check("input files", input_file_shas, INPUT_FILE_SHAS)
    check("lab files", lab_file_shas, pins.get("lab_file_shas"))
    check(
        "production_projections content",
        lambda: content_sha(f26.PROJECTIONS),
        pins.get("production_projections_content_sha256"),
    )
    check(
        "preflight content",
        lambda: canonical_sha256(read_json(f26.PREFLIGHT)),
        pins.get("preflight_content_sha256"),
    )
    check("enforced harness modules", harness_shas, pins.get("harness_shas"))
    if set(pins.get("harness_shas") or {}) != set(HARNESS_MODULES):
        out.append("addendum does not pin exactly the enforced harness modules")
    check("imported helpers", helper_shas, pins.get("imported_helper_shas"))
    check(
        "rules text",
        lambda: hashlib.sha256(RULES_VERBATIM_2026.encode("utf-8")).hexdigest(),
        a.get("rules_verbatim_canonical_sha256"),
    )
    if a.get("rules_verbatim") != RULES_VERBATIM_2026:
        out.append("rules_verbatim differs from the module's RULES_VERBATIM_2026")
    out += [f"l0u pin: {m}" for m in nf_fable_pin.pin_failures(committed_check=committed_check)]
    out += [f"compare pin: {m}" for m in nf_compare.pin_failures(committed_check=committed_check)]
    if committed_check:
        for p in (
            ADDENDUM,
            ADDENDUM_STAMP,
            f26.PROJECTIONS,
            f26.PREFLIGHT,
            *(CODE / f"{m}.py" for m in (*HARNESS_MODULES, *INFORMATIONAL_MODULES)),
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
    """Append the one read of this season set. Keyed on the SEASON SET (not the addendum sha): a re-pinned addendum can never
    buy a second read. Refuses (``SealedError``) when the set is already logged, whatever its addendum sha. Existing rows are
    preserved byte for byte."""
    path = path or READ_LOG
    if any(r.get("season_set") == f26.SEASON_SET for r in read_log_rows(path)):
        raise SealedError(f"the one read of {f26.SEASON_SET} is already logged; refused")
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = ""
    if path.exists() and path.stat().st_size > 0 and not path.read_bytes().endswith(b"\n"):
        prefix = "\n"
    row = {
        "season_set": f26.SEASON_SET,
        "addendum_sha256": addendum_sha256,
        "spec_sha256": spec_sha,
        "head": head,
        "read_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "what": what,
    }
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(prefix + json.dumps(row, sort_keys=True) + "\n")


def issue_token() -> Any:
    """The UnlockToken, only after the whole pin holds (committed, clean, every sha equal) and the spec gate passes."""
    fails = pin_failures()
    if fails:
        raise SealedError("pin guard refused: " + "; ".join(fails))
    return nf_common.UnlockToken(addendum_sha(), issuer=nf_common.issuer())


def unlock_after_claim(token: Any, *, path: Path | None = None) -> f26.Fable26Unlock:
    """The 2026 unlock, only when exactly one claim row of this season set exists and it carries the token's addendum sha."""
    path = path or READ_LOG
    rows = [r for r in read_log_rows(path) if r.get("season_set") == f26.SEASON_SET]
    if len(rows) != 1 or rows[0].get("addendum_sha256") != token.addendum_sha:
        raise SealedError(f"no matching claim row for {f26.SEASON_SET}; the 2026 unlock is refused")
    return f26.Fable26Unlock(token, f26.SEASON_SET, token.addendum_sha, path, issuer=f26.fable26_issuer())


def cmd_verify_pin(_args: argparse.Namespace) -> int:
    fails = pin_failures()
    print(
        json.dumps(
            {
                "ok": not fails,
                "failures": fails,
                "addendum_sha256": addendum_sha() if ADDENDUM.exists() else None,
            },
            indent=1,
        )
    )
    return 0 if not fails else 1


def write_result_atomic(res: Mapping[str, Any], path: Path | None = None) -> None:
    """Write the result through a temp file and ``os.replace`` (a crash mid-write keeps the previous complete file)."""
    path = path or RESULT
    tmp = path.with_name(path.name + ".tmp")
    write_json(tmp, nf_fable.result_json(res))
    os.replace(tmp, path)


def cmd_selfcheck(_args: argparse.Namespace) -> int:
    print("selfcheck: not implemented in the tracer commit")
    return 2


def cmd_read(_args: argparse.Namespace) -> int:
    print("read: not implemented in the tracer commit")
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("addendum", "selfcheck", "verify-pin", "read"))
    ap.add_argument("--rules-only", action="store_true")
    args = ap.parse_args(argv)
    return {
        "addendum": cmd_addendum,
        "selfcheck": cmd_selfcheck,
        "verify-pin": cmd_verify_pin,
        "read": cmd_read,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
