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
from collections import Counter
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
RULES_VERBATIM_2026 = """\
READ SET:
 2026: the 261128 pinned flat rows (pick_predictions_2026.jsonl, tier flat, 1229 rows) joined to the ledger's own outcomes (nf_cmpread.load_ledger_outcomes and join_outcomes; a row that drifted since the pin is excluded and counted), deduplicated by nf_cmpread.attach_dedup (the earliest created_at_utc, then key, per tier, event and market). That is the cell flat|ALL_dedup|ALL|ALL with 929 rows at the pin (moneyline 343, spread 292, total 294).
 The 2026 ESPN closes (forward_core.forward_closes), the 2026 v5 replay raw values, and the 2026 frame outcomes through universe_games.
 The 2025 descriptive inputs, already read on 2026-11-28 and 2026-11-29.
 The 585 flat rows settled after the 261128 pin are out of scope, as is the main tier.
MODEL (frozen, no refit): margin = mu + I12M . [1, mu, v5 raw margin, x_m]; total = mu_t + I1T * x_t, with the coefficients of fable_spec_261129.json (sha 3bf8dad8d3e88c4fa33175df1e3d64da59685b2983906f5e820de6295221d70e).
 mu and mu_t are the pinned row's stored base prediction at T_row = min(created_at_utc, 09:00Z of the ET date).
 p = the raw no-push probability of the logged selection (the row's frame selection at the logged line), from the base model's own integer pmfs at the constant scales exp(2.797329288399165) for the margin and exp(2.822303597112153) for the total, normal family, no key multipliers, evaluated at the Fable margin and total. The margin pmf has zero mass at 0.
LAGGED TERM: x_m = s_m(home) - s_m(away) and x_t = s_t(home) + s_t(away), where s is the shrunk mean, mean * n / (n + 2), of the team's gaps (close minus base mu) over its earlier final 2026 games.
 A game is admitted only when its ET date is strictly earlier, it is the same season and not the game itself, and kickoff + 5 h <= T_row of the row being decided.
 The margin close is minus the home spread line. Closes come from forward_core.forward_closes (fetched at or after kickoff + 5 h; ncaaf_v6/espn_lines.jsonl first, then espn_lines_20261114.jsonl).
FALLBACKS, every case counted:
 NO_CALL_LAG_CLOSE_NOT_ON_DISK: an admitted earlier final game of either team has no close row fetched after it was final. Margin and total are the base model's.
 NO_CALL_V5_RAW_MISSING: the game has no finite v5 raw value. The margin is the base margin and the total is the I1T total (I1M is not substituted: it was KILLED in 2025).
 NO_BASE_PREDICTION: no base prediction exists. The row is no_prediction and enters no pick cell.
DECISION per row, per threshold thr in {0%, 3.5%, 5%}:
 p >= 0.5: take the logged side when p - ask >= thr, else pass.
 p < 0.5: with no executable ask of the other side in the same archived two-sided snapshot the row is opp_no_price, excluded from every paired comparison and counted; otherwise take the other side when (1 - p) - ask_opp >= thr, else pass.
RETURNS: flat 1 unit at the price taken, fee-free. A win pays 1 / ask - 1, a loss pays -1, a push pays 0. ROI = PnL / bets and win rate = W / (W + L).
PRODUCTION: the logged pick at the logged ask, flat 1 unit, alongside the ledger's own units and pnl_units (as logged).
PAIRED PnL: per row, Fable PnL (0 for a pass) minus production PnL, over the rows that are neither no_prediction nor opp_no_price. The interval is nf_cmpread.boot_ratio: 2000 resamples of whole games, a fresh numpy default_rng(0) per interval, 5th and 95th percentiles.
WIN-RATE DIFFERENCE: Fable W / (W + L) over its bets minus production W / (W + L), on the same paired rows, with the same cluster bootstrap (2000 resamples of whole games, a fresh default_rng(0), 5th and 95th percentiles over the resamples with both denominators above 0).
ACCURACY LEG:
 Game set: the cohort's games (flat tier) with a final score. A game with no logged projection, no final score or no Fable prediction is excluded and counted, never filled.
 Production projection: the served projection logged in the ledger feature payload by the earliest (created_at_utc, then key) of ANY pinned flat row of the game (all 1229 flat rows, not only the dedup rows) that logged one.
 Field map: inference_inputs mu_home - mu_away and mu_home + mu_away where present; else features.calibrated_margin_home and calibrated_total (v5.1); else features.projected_margin_home and projected_total (v7.1); v6.2 and v7 rows log none. The margin is flipped to the frame's home side for reversed rows.
 Fable projection: computed by the row-level function at that same row's T_row from that row's own stored base mu, with the same fallbacks.
 Per-game gain = |actual - production served margin| - |actual - Fable margin|, and the same for the total. The interval is nf_fable.boot_by_game (2000 resamples, a fresh default_rng(0), games in ET date, kickoff, event id order).
KILL/KEEP RULE:
 BEATS PRODUCTION only when the paired PnL interval of cell flat|ALL_dedup|ALL|ALL at threshold 0% has lower bound > 0 AND the margin gain interval of the flat accuracy leg has lower bound > 0.
 Otherwise NOT SHOWN BETTER, with each component labelled better (lower bound > 0), worse (upper bound < 0) or not distinguishable.
 All three thresholds and all three markets are reported, and none of them decides.
2026 CONFIRMATION OF THE 2025 VERDICTS (accuracy, separate from the production rule):
 The paired MAE gain of I12M and of I1T against base on 2026 final games, with the lagged term at T_G. I12M needs v5. Games with a lag gap are excluded and counted.
 Each is CONFIRMED only when its lower bound > 0 (nf_fable.boot_by_game); otherwise NOT CONFIRMED. I1M and I2M are reported as descriptive.
DESCRIPTIVE, never a verdict: per market and per provenance cells; production restricted to logged edge >= thr; Fable minus base on picks; the I1 PIT-clean sensitivity (no v5 input); the flat plus main accuracy set; the 2026 all-games accuracy of base, Fable and the v5.2 reconstruction; the 2026 and 2025 assumed 50 cent records.
2025 RECONSTRUCTION COMPARISON: nf_cmpread.v52_reference_rows on 2025 (walk-forward linear maps fitted on replay seasons before 2025, labelled a reconstruction, not as logged) against the Fable I12 arm (I12M margin, I1T total) and base, on 2025 games with a lab close. nf_fable.secondary_record at an assumed 50 cent price, restricted to the common game set, plus a per-game paired record difference with nf_fable.boot_by_game. No refit; 2025 was already read.
TRIPWIRES: a Fable margin MAE below the ESPN close's on 2026 lined games, or a Fable spread win rate above 55% on 200 or more decided bets, puts LEAK-SUSPECT at the top of the report.
ONE READ: logged under season_set fable_ideas_2026_261129 after every ungated load and before any gated load. A second read is refused. A failure after the claim is final, recorded and never retried.
"""
INTERPRETATIONS: tuple[str, ...] = (
    (
        "I-1, the cohort. The planning text said 2,372 settled 2026 flat picks; that number is flat plus main (1,229 flat plus 1,143 main). "
        "The figures it quoted (production 54.0%, -3.4%, -31.6 u; the base model 48.0%, -13.0%, -72.0 u) are the cell flat|ALL_dedup|ALL|ALL: "
        "929 production bets and 553 base-model bets at 0%. That cell's 929 rows are the cohort. 585 flat rows have settled since the 261128 pin; "
        "they are out of scope, counted and disclosed, because their base-model pick predictions do not exist and regenerating them would "
        "rewrite the pinned pick_predictions_2026.jsonl."
    ),
    (
        "I-2, fallbacks. Lag gap: an admitted earlier final game of either team has no close on disk, so both heads fall back to the base model. "
        "No v5 raw value: the margin falls back to base and the total stays I1T; I1M is not substituted because it was KILLED in the 2025 read. "
        "No base prediction: no_prediction, as in 261128."
    ),
    (
        "I-3, the accuracy leg of the kill rule. Game set: the cohort's games (flat tier) with a final score. Production projection: the served "
        "projection logged in the ledger feature payload by the earliest (created_at_utc, then key) of ANY pinned flat row of the game that logged "
        "one (inference_inputs mu_home - mu_away and mu_home + mu_away; else features.calibrated_margin_home and calibrated_total; else "
        "features.projected_margin_home and projected_total; v6.2 and v7 log none), flipped to the frame's home side for reversed rows. Fable "
        "projection: computed by a row-level function at that same row's T_row from that row's own stored base mu, with the same fallbacks. A game "
        "with no logged projection is excluded and counted, never filled with a reconstruction. The flat plus main set is descriptive only."
    ),
)
DISCLOSURES: tuple[str, ...] = (
    (
        "2026 outcomes were already read once by the sealed_2025_2026 read (2026-11-28T15:17:15Z: base model 2026 accuracy and the "
        "base-vs-production pick comparison). This read is the first sight of Fable's corrections on 2026, not a fresh holdout of the base model."
    ),
    "The cohort is the 261128 pin: 585 flat rows settled since then are out of scope, and the main tier is not compared.",
    "The cohort runs from 2026-10-06 to 2026-11-27. In 2025 the I12M gain sat mostly in the first half (H2 +0.0368, interval spanning 0).",
    (
        "v5 replay PIT: the replay admits games that kicked off before the target, which is later than T_row. It was run on 2026-11-21 with the "
        "then-current code, and it differs from what production logged live (see the pinned replay-vs-live aggregate). It is kept because the "
        "coefficients were fitted on it."
    ),
    (
        "Line source: the coefficients were fitted on ESPN consensus closes. The 2026 closes are the same ESPN file family, fetched on 2026-11-15 "
        "after the fact. Ledger prices are Polymarket or ESPN consensus quotes. Serving parity stays RISK_OPEN_UNTESTED."
    ),
    "Close coverage ends at ET 2026-11-14 and v5 ends at ET 2026-11-20, hence the fallback counts.",
    (
        "Conditioning caveat: on the rows with no executable opposite price an opposite preference is excluded, so the paired difference there "
        "equals minus production's PnL on Fable's passes; results are reported by provenance."
    ),
    "The new 2026 unlock is a tripwire against accidents, not a lock: nf_cmpread's loaders accept any valid UnlockToken.",
    "The Fable design was exploratory (k = 2 chosen with sight of 2021-2024; the v5 constants were chosen with sight of 2016-2025).",
    (
        "There is no minimum-games floor. The decision family is the two production intervals plus the two confirmation intervals; everything "
        "else is descriptive."
    ),
    "Grading uses the ledger's own results, as 261128 did.",
    "Production as logged mixes models (v2 to v7.1), and v6.2 and v7 log no projection.",
)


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


# ================================================================================================ rules checks and selfcheck
REQUIRED_PHRASES = (
    "flat|ALL_dedup|ALL|ALL",
    "0%",
    "3.5%",
    "5%",
    "lower bound > 0",
    "2000",
    "default_rng(0)",
    f26.NO_CALL_LAG,
    f26.NO_CALL_V5,
    f26.NO_BASE,
    "fable_ideas_2026_261129",
)


def rules_failures(text: str) -> list[str]:
    """Required phrases present, no repeated sentence, no American odds."""
    out = [f"missing phrase {p!r}" for p in REQUIRED_PHRASES if p not in text]
    sentences = [s.strip() for chunk in text.splitlines() for s in chunk.split(". ") if len(s.strip()) > 40]
    out += [f"repeated sentence: {s[:60]!r}" for s, n in Counter(sentences).items() if n > 1]
    try:
        assert_no_american_odds(text)
    except Exception as exc:  # noqa: BLE001
        out.append(str(exc))
    return out


def _jl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _ndtr(x: float) -> float:
    import math

    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def selfcheck_counts() -> dict[str, Any]:
    """An INDEPENDENT recount of every outcome-free count in the addendum: direct jsonl scans and plain python, written here and
    sharing no function with the harness. The timestamped ledger snapshot is never recounted."""
    import math
    from collections import defaultdict
    from datetime import datetime, timedelta

    pick = _jl(nf_compare.PICK_PRED)
    flat = [r for r in pick if r["ledger_tier"] == "flat"]
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for r in flat:
        k = (r["event_id"], r["market"])
        if k not in best or (r["created_at_utc"], r["key"]) < (best[k]["created_at_utc"], best[k]["key"]):
            best[k] = r
    dedup = list(best.values())
    out: dict[str, Any] = {
        "cohort": {
            "flat_rows": len(flat),
            "dedup_rows": len(dedup),
            "by_market": dict(sorted(Counter(r["market"] for r in dedup).items())),
            "by_provenance": dict(sorted(Counter(r["provenance_rule_label"] for r in dedup).items())),
            "opp_eligible": sum(1 for r in dedup if (r.get("snapshot") or {}).get("opp_eligible")),
        }
    }

    def decide(r: dict[str, Any], thr: float) -> str:
        p = r.get("p_nopush")
        if not r.get("mapped") or r.get("new_no_call") is not None or p is None:
            return "no_prediction"
        if p >= 0.5:
            return "same" if p - r["ask"] >= thr else "pass"
        snap = r.get("snapshot") or {}
        if not snap.get("opp_eligible"):
            return "opp_no_price"
        return "opp" if (1.0 - p) - snap["ask_opp"] >= thr else "pass"

    out["decision_counts_by_thr"] = {
        f"{t:.3f}": dict(sorted(Counter(decide(r, t) for r in dedup).items())) for t in (0.0, 0.035, 0.05)
    }
    # availability from the predictions file (final approximated by predicted), the close files and the replay file
    preds = [r for r in _jl(f26.PRED) if r.get("season") == 2026 and r.get("no_call") is None]
    by_id = {str(r["event_id"]): r for r in preds}

    def kick(r: dict[str, Any]) -> datetime:
        return datetime.fromisoformat(str(r["kickoff_utc"]))

    present: set[str] = set()
    for path in f26.forward_core.ESPN_LINES:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            c = json.loads(line)
            e = str(c.get("event_id"))
            if e in by_id:
                f = datetime.fromisoformat(str(c["fetched_at_utc"]))
                if f >= kick(by_id[e]) + timedelta(hours=5):
                    present.add(e)
    v5: set[str] = set()
    for line in f26.nf_cmpread.REPLAY.read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        if c.get("season") == 2026 and all(
            isinstance(c.get(k), int | float) and math.isfinite(c[k]) for k in ("raw_margin", "raw_total")
        ):
            v5.add(str(c["event_id"]))
    team_games: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in preds:
        team_games[r["home_id"]].append(r)
        team_games[r["away_id"]].append(r)

    def admitted(g: dict[str, Any], t: datetime) -> set[str]:
        s: set[str] = set()
        for team in (g["home_id"], g["away_id"]):
            for h in team_games[team]:
                if (
                    h["event_id"] != g["event_id"]
                    and h["et_date"] < g["et_date"]
                    and kick(h) + timedelta(hours=5) <= t
                ):
                    s.add(str(h["event_id"]))
        return s

    def status(g: dict[str, Any] | None, t: datetime | None) -> str:
        if g is None or t is None:
            return "NO_BASE_PREDICTION"
        if any(e not in present for e in admitted(g, t)):
            return "LAG_GAP_BASE"
        return "FULL" if str(g["event_id"]) in v5 else "NO_V5_MARGIN_BASE"

    def t_row(r: dict[str, Any]) -> datetime:
        return datetime.fromisoformat(r["T_row"])

    coh = Counter(
        status(
            by_id.get(str(r["event_id"])) if r.get("mapped") else None, t_row(r) if r.get("mapped") else None
        )
        for r in dedup
    )
    games: Counter = Counter()
    diffs = 0
    for g in preds:
        t_g = datetime.fromisoformat(g["T_G"])
        games[status(g, t_g)] += 1
    for r in dedup:
        g = by_id.get(str(r["event_id"]))
        if r.get("mapped") and g is not None:
            t_g = datetime.fromisoformat(g["T_G"])
            diffs += int(admitted(g, t_row(r)) != admitted(g, t_g))
    names = ("FULL", "NO_V5_MARGIN_BASE", "LAG_GAP_BASE", "NO_BASE_PREDICTION")
    out["availability"] = {
        "cohort_rows": {s: coh.get(s, 0) for s in names},
        "all_2026_final_games": {s: games.get(s, 0) for s in names},
        "v5_ids_2026": len(v5),
        "base_rows_2026": len(preds),
        "closes_presence_close": len(present),
    }
    out["t_row_admission_differences"] = diffs
    # probability parity: the stored p_nopush recomputed from the stored mu with an independent erf pmf
    sm, st = math.exp(2.797329288399165), math.exp(2.822303597112153)
    worst = 0.0
    n = 0
    for r in pick:
        if not r.get("mapped") or r.get("p_nopush") is None or r.get("mu_margin") is None:
            continue
        mu, mt = r["mu_margin"], r["mu_total"]
        mp = {k: _ndtr((k + 0.5 - mu) / sm) - _ndtr((k - 0.5 - mu) / sm) for k in range(-100, 101)}
        mp[0] = 0.0
        z = sum(mp.values())
        tp = {k: _ndtr((k + 0.5 - mt) / st) - _ndtr((k - 0.5 - mt) / st) for k in range(161)}
        zt = sum(tp.values())
        sel, line = r["frame_selection"], r["line"]
        if r["market"] == "moneyline":
            ph = sum(v for k, v in mp.items() if k > 0) / z
            p = ph if sel == "home" else 1.0 - ph
        elif r["market"] == "spread":
            sg = 1 if sel == "home" else -1
            win = sum(v for k, v in mp.items() if sg * k + line > 1e-9) / z
            push = sum(v for k, v in mp.items() if abs(sg * k + line) <= 1e-9) / z
            p = win / (1.0 - push)
        else:
            over = sum(v for k, v in tp.items() if k > line + 1e-9) / zt
            under = sum(v for k, v in tp.items() if k < line - 1e-9) / zt
            push = sum(v for k, v in tp.items() if abs(k - line) <= 1e-9) / zt
            p = (over if sel == "over" else under) / (1.0 - push)
        worst = max(worst, abs(p - r["p_nopush"]))
        n += 1
    out["probability_parity_independent"] = {"n": n, "max_abs_diff": worst}
    # projections coverage from the committed projections file
    proj = {r["key"]: r for r in _jl(f26.PROJECTIONS)}
    out["projections"] = {
        "keys": len(proj),
        "by_source": dict(sorted(Counter(p["served_source"] for p in proj.values()).items())),
        "flat_games_mapped_with_projection": len(
            {r["event_id"] for r in flat if r.get("mapped") and proj[r["key"]]["served_source"] != "none"}
            & {r["event_id"] for r in dedup if r.get("mapped")}
        ),
    }
    # replay vs live v5: counts and aggregates from plain scans
    replay = {}
    for line in f26.nf_cmpread.REPLAY.read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        if c.get("season") == 2026:
            replay[str(c["event_id"])] = (c["raw_margin"], c["raw_total"])
    seen: set[tuple[str, str]] = set()
    dm: list[float] = []
    dt: list[float] = []
    for r in sorted(pick, key=lambda x: (x["created_at_utc"], x["key"])):
        if not r.get("mapped") or r["model_id"] not in (
            "cfb-structural-v5",
            "cfb-structural-v5.1",
            "cfb-structural-v5.2",
        ):
            continue
        k = (str(r["event_id"]), r["model_id"])
        if k in seen:
            continue
        seen.add(k)
        p = proj[r["key"]]
        if (
            p.get("projected_margin_home") is None
            or p.get("projected_total") is None
            or str(r["event_id"]) not in replay
        ):
            continue
        dm.append(abs(p["projected_margin_home"] - replay[str(r["event_id"])][0]))
        dt.append(abs(p["projected_total"] - replay[str(r["event_id"])][1]))
    out["replay_vs_live_v5"] = {
        "margin_n": len(dm),
        "total_n": len(dt),
        "margin_max": max(dm) if dm else None,
        "total_max": max(dt) if dt else None,
    }
    return out


def selfcheck_failures(rules_only: bool = False) -> list[str]:
    out = rules_failures(RULES_VERBATIM_2026)
    if rules_only:
        return out
    a = read_json(ADDENDUM)
    c = a["outcome_free_counts"]
    mine = selfcheck_counts()
    cmp: list[tuple[str, Any, Any]] = [
        ("cohort.flat_rows", mine["cohort"]["flat_rows"], c["cohort"]["flat_rows"]),
        ("cohort.dedup_rows", mine["cohort"]["dedup_rows"], c["cohort"]["dedup_rows"]),
        ("cohort.by_market", mine["cohort"]["by_market"], c["cohort"]["by_market"]),
        ("cohort.by_provenance", mine["cohort"]["by_provenance"], c["cohort"]["by_provenance"]),
        ("cohort.opp_eligible", mine["cohort"]["opp_eligible"], c["cohort"]["opp_eligible"]),
        ("decision_counts_by_thr", mine["decision_counts_by_thr"], c["decision_counts_by_thr"]),
        ("availability.cohort_rows", mine["availability"]["cohort_rows"], c["availability"]["cohort_rows"]),
        (
            "availability.all_2026_final_games",
            mine["availability"]["all_2026_final_games"],
            c["availability"]["all_2026_final_games"],
        ),
        ("availability.v5_ids_2026", mine["availability"]["v5_ids_2026"], c["availability"]["v5_ids_2026"]),
        (
            "availability.base_rows_2026",
            mine["availability"]["base_rows_2026"],
            c["availability"]["base_rows_2026"],
        ),
        (
            "t_row_admission_differences",
            mine["t_row_admission_differences"],
            c["t_row_admission_differences"],
        ),
        ("probability_parity.n", mine["probability_parity_independent"]["n"], c["probability_parity"]["n"]),
        ("projections.keys", mine["projections"]["keys"], c["projections"]["keys"]),
        ("projections.by_source", mine["projections"]["by_source"], c["projections"]["by_source"]),
        (
            "projections.flat_games_mapped_with_projection",
            mine["projections"]["flat_games_mapped_with_projection"],
            c["projections"]["flat_games_mapped_with_projection"],
        ),
        (
            "replay_vs_live.margin_n",
            mine["replay_vs_live_v5"]["margin_n"],
            c["replay_vs_live_v5"]["margin"]["n"],
        ),
        (
            "replay_vs_live.total_n",
            mine["replay_vs_live_v5"]["total_n"],
            c["replay_vs_live_v5"]["total"]["n"],
        ),
    ]
    for name, got, want in cmp:
        if got != want:
            out.append(f"{name}: recount {got!r} != pinned {want!r}")
    if mine["probability_parity_independent"]["max_abs_diff"] > 1e-9:
        out.append(f"independent probability parity {mine['probability_parity_independent']['max_abs_diff']}")
    if abs(mine["replay_vs_live_v5"]["margin_max"] - c["replay_vs_live_v5"]["margin"]["max"]) > 1e-9:
        out.append("replay_vs_live margin max differs")
    # the numbers the rules text states
    for needle, val in (("1229 rows", c["cohort"]["flat_rows"]), ("929 rows", c["cohort"]["dedup_rows"])):
        if needle not in RULES_VERBATIM_2026 or str(val) not in needle:
            out.append(f"rules text states {needle!r} but the recount is {val}")
    bm = c["cohort"]["by_market"]
    if f"moneyline {bm['moneyline']}, spread {bm['spread']}, total {bm['total']}" not in RULES_VERBATIM_2026:
        out.append("rules text market split differs from the recount")
    return out


def cmd_selfcheck(args: argparse.Namespace) -> int:
    if getattr(args, "rules_only", False):
        print(RULES_VERBATIM_2026)
    fails = selfcheck_failures(rules_only=bool(getattr(args, "rules_only", False)))
    print(json.dumps({"ok": not fails, "failures": fails}, indent=1))
    return 0 if not fails else 1


# ================================================================================================ the read
def cheap_gates(ctx: f26.Ctx) -> list[str]:
    """Outcome-free gates run in-process before the claim: probability parity, decision-count reproduction and the l0u 2024
    rehearsal. Any failure is a REFUSED with the read log unchanged."""
    out: list[str] = []
    diffs = [
        abs(
            f26.pick_probability(r["market"], r["frame_selection"], r["line"], r["mu_margin"], r["mu_total"])
            - r["p_nopush"]
        )
        for r in ctx.pick_rows
        if r.get("mapped") and r.get("p_nopush") is not None and r.get("mu_margin") is not None
    ]
    if not diffs or max(diffs) > 1e-12:
        out.append(f"probability parity failed (max {max(diffs) if diffs else None})")
    flat = [r for r in ctx.pick_rows if r["ledger_tier"] == "flat"]
    f26.nf_cmpread.attach_dedup(flat)
    dedup = [r for r in flat if r["dedup_first"]]
    for k, want in f26.EXPECTED_DECISIONS.items():
        got = dict(sorted(Counter(f26.nf_cmpread.decide(r, float(k))["side"] for r in dedup).items()))
        if got != want:
            out.append(f"decision counts at {k} differ from 261128: {got}")
    reh = nf_fable.rehearse_result()
    if not reh.get("matches_fable_2024_row"):
        out.append("the l0u 2024 rehearsal no longer matches Fable's row")
    return out


def dry_select(ctx: f26.Ctx) -> dict[str, Any]:
    """Outcome-free ledger status of the pinned flat keys (ledger_tier, pick_id, status only). REFUSED only when the database will
    not open or no pinned key is found; drift is a recorded fact, never a refusal."""
    keys = {r["key"] for r in ctx.pick_rows if r["ledger_tier"] == "flat"}
    con = nf_compare.connect_ledger_outcome_free(ctx.ledger_db)
    try:
        rows = con.execute(
            "SELECT ledger_tier, pick_id, status FROM ledger_records "
            f"WHERE sport = 'ncaaf' AND event_start_utc >= '{f26.LEDGER_FIRST_DAY}'"
        ).fetchall()
    finally:
        con.close()
    status = {f"{t}|{p}": s for t, p, s in rows}
    found = keys & set(status)
    if not found:
        raise RuntimeError("no pinned flat key was found in the ledger")
    return {
        "as_of_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "pinned_flat_keys": len(keys),
        "found": len(found),
        "found_settled": sum(1 for k in found if status[k] == "settled"),
        "settled_since_pin_flat": sum(
            1 for k, s in status.items() if k.startswith("flat|") and k not in keys and s == "settled"
        ),
    }


def cmd_read(_args: argparse.Namespace) -> int:
    """The one 2026 read, in this order: pin check; cheap outcome-free gates; token; every UNGATED load (so a MemoryError or a
    missing file cannot spend the only read); the one-read claim; the 2026 unlock; blocks B1 to B10 (each in its own try, an
    atomic checkpoint after each); report and CSV. A failure after the claim is recorded and never retried."""
    import nf_fable26_report

    fails = pin_failures()
    if fails:
        print("REFUSED:", "; ".join(fails))
        return 1
    try:
        token = issue_token()
        head_commit = head()
        ctx = f26.build_ctx()
        gate_fails = cheap_gates(ctx)
        if gate_fails:
            print("REFUSED:", "; ".join(gate_fails))
            return 1
        pre_claim = dry_select(ctx)
    except Exception as exc:  # noqa: BLE001 - nothing is claimed yet: a clean refusal with the read log unchanged
        print(f"REFUSED before the claim: {type(exc).__name__}: {exc}")
        return 1
    try:
        claim_read(
            token.addendum_sha,
            spec_sha=FABLE_SPEC_SHA,
            head=head_commit,
            what="fable 2026 comparison: 2026 ledger outcomes of the 261128 flat cohort, 2026 closes, 2026 v5 raw, 2026 and 2025 frame "
            "outcomes, 2025 closes and v5 raw (2025 already read)",
        )
    except SealedError as exc:  # the one read is already logged: nothing sealed was loaded
        print("REFUSED:", exc)
        return 1
    result: dict[str, Any] = {
        "season_set": f26.SEASON_SET,
        "label": "READ",
        "seasons_read": [],
        "errors": {},
        "pins": {"addendum_sha256": token.addendum_sha, "spec_sha256": FABLE_SPEC_SHA, "head": head_commit},
        "coefs": ctx.coefs,
        "interpretations": list(INTERPRETATIONS),
        "disclosures": list(DISCLOSURES),
        "pinned_facts": read_json(ADDENDUM)["outcome_free_counts"],
        "pre_claim": pre_claim,
    }
    try:
        unlock = unlock_after_claim(token)
        f26.run_blocks(ctx, f26.GatedLoaders(unlock), write_result_atomic, label="READ", result=result)
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt | SystemExit):
            raise
        result["errors"]["read"] = f"{type(exc).__name__}: {exc}"
    write_result_atomic(result)
    try:
        text = nf_fable26_report.render(nf_fable.result_json(result), label="READ")
    except Exception as exc:  # noqa: BLE001
        result["errors"]["render"] = f"{type(exc).__name__}: {exc}"
        write_result_atomic(result)
        text = "\n".join(
            ["# Fable 2026 comparison: READ", "", f"The report could not be rendered: {exc}", ""]
        )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8", newline="\n")
    print("result written", RESULT, "; errors:", result["errors"] or "none")
    return 0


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
