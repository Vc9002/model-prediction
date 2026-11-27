---
phase: quick-261127-fwd-nba
plan: 1
status: complete
subsystem: nba-research
tags: [nba, forward-test, 2026-27, v10-calibration, s2-stale-total, arm-b-refit]
completed: 2026-11-27
key-files:
  created:
    - scripts/nba_research/forward_261127/forward.py
    - scripts/nba_research/forward_261127/rule_forward_addendum_261127.json
    - scripts/nba_research/forward_261127/rule_forward_addendum_261127.sha256
    - tests/research/test_nba_forward_261127.py
    - outputs/nba/forward_261127/frozen_fits.json
    - outputs/nba/forward_261127/coverage.json
    - outputs/nba/forward_261127/coverage.md
    - outputs/nba/forward_261127/read_log.jsonl
    - outputs/nba/forward_261127/forward_results.json
    - outputs/nba/nba_forward_261127.md
decisions:
  - "Family K=3 (V10 cover, S2 stale total, ARM B vs ARM A on V10), one addendum pinned before any join (no A2 needed)"
  - "S2 ARM B not applicable: no fitted parameter; a threshold search on 2026-27 would be the banned tuning"
  - "INSUFFICIENT-N fixed outcome-free before the read: min 200 games; V10 also when MDE > 0.0155"
---

# Quick 261127-fwd (NBA): forward read of the phase-1 rules on settled 2026-27 games

All three family tests are **INSUFFICIENT-N**, a verdict fixed before the read. The descriptive numbers repeat phase 1:
- v9's served cover probability scores worse than a coin flip (Brier 0.2603). The frozen V10 shrink reaches 0.2501,
  an improvement of +0.0102 [+0.0003, +0.0215], with Holm p 0.066.
- Walk-forward in-season refitting (ARM B) changes nothing: -0.0001 [-0.0006, +0.0004].
- The S2 stale-total rule lost money on real Polymarket asks: -35.0% [-58.4%, -4.8%] ROI over 31 bets.

## Commits

| Step | Commit |
|---|---|
| Addendum pin, frozen fits, forward module, PLAN | d6650a04 |
| Outcome-free coverage, MDE, plumbing (before the read) | fb10df8c |
| One logged read + tests | 9ed70656 |
| Verdict doc + SUMMARY | (this commit) |

## Deviations

- **D1.** A `tail` of the scores file printed three 2026-11-25 final scores before the pin. This is disclosed in the
  addendum; no parameter depends on them.
- **Commit trailer.** Commits carry the executing model (`Claude Opus 5.5`), not the brief's `Sonnet 5.5`.
- **S2 ARM B** is not run; see decisions.
- **Out of scope.** No file under `lab_261127/`, `src/`, `config/`, calibrators, the ledger or buyer state was
  touched, and nothing under `outputs/ncaab/` was touched.

## Verification

- Tests: `pytest tests/research/test_nba_forward_261127.py -o addopts='' -q`: 15 passed.
- Mutation proofs: removing the opt-in fails 4 tests, and removing the cutoff fails 2. Both were restored from HEAD.
- Phase-1 integrity: `lab_common.py guard-selftest` passes, `forward.py verify-pin` passes (addendum plus all three
  phase-1 pins), and `git diff` on `lab_261127/` is empty.
- Lint: `ruff check` is clean on the touched files.

## Self-Check: PASSED

## Addendum-2: descriptive PnL read (operator request, same day)

The second and last logged read ran at 2026-11-27T20:26Z under `nba-forward-addendum-2-pnl` (sha256 f2246e23f149).
- Commits: 2ea0f825 (pin, `pnl.py`, tests), 5b01644c (outcome-free counts), then the results and doc commit.
- Verdict doc: `outputs/nba/nba_forward_pnl_261127.md`.
- Reconciliation with read 1 passed.
- Net PnL: all served models lost (v9 spread -9.6 U, v9 total -17.2 U, v9.2 -5.8 U, lr-v5 -11.5 U); V10 ARM A
  -5.8 U, ARM B -5.0 U; S2 -10.9 U; anchor first-sighting per game 31-37, -9.7 U (last pre-tip 46-22, +18.7 U).
- Feature-lab candidates: NOT-BUILDABLE (no 2026-27 team box locally).
- Tests: 23 pass across both files. Mutation proof: the one-read guard test fails when the guard is removed;
  restored from HEAD.

## Addendum-3: accuracy-only read (operator clarification, same day)

The third and last logged read ran at 2026-11-27T21:41Z under `nba-forward-addendum-3-accuracy` (sha256 ced2a964b387).
- Commits: 0458db5b (pin, bias intercepts, `accuracy.py`, tests), 8b15820a (outcome-free n and MDE), then the
  results and doc commit.
- Verdict doc: `outputs/nba/nba_forward_accuracy_261127.md`.
- Pinned family, K = 4: all INSUFFICIENT-N (MDE above the phase-1 reference effects).
- Line baseline vs v9 margin MAE: +0.68 [+0.18, +1.22] points, Holm p 0.034, K-adjusted interval above 0; reported
  descriptively.
- ARM B vs ARM A: no difference.
- Tests: 9 pass. Mutation proof: the one-read guard test fails when the guard is removed; restored from HEAD.

## Addendum-4: v9-avail-candidate research challenger (operator, same day)

- **Pin.** Addendum-4, sha256 716669dfb4ed, commit 66a7e6d7; candidate hash 4d00aa3c8196.
- **Counts.** Committed in 013f54d6 before any read.
- **Doc.** `outputs/nba/nba_challenger_261127.md`.
- **Candidate.** Line + availability correction. The PIT N11 rebuild matches the phase-1 library exactly on 400 of
  400 games.
- **W2 (primary: settled 2026-27, n 123).** P1 vs the line: −0.049 [−0.094, −0.007]. P2 vs v9: +0.66
  [+0.13, +1.25]. P3: +0.47 [−0.01, +0.96]. All INSUFFICIENT-N (n < 200).
- **W1 (2025-26 holdout, n 1,203).** P1 NO-DIFFERENCE; P2 and P3 IMPROVES-ACCURACY. Those gains come from
  starting at the line, and the served side is a replay.
- **W3.** 0 fresh games, so the read refused; about 200 games by 2026-12-24.
- **Recommendation.** No shadow wiring for this candidate.
- **Deviation.** The W1 read crashed in its reporting code before any result was written. I fixed it and re-ran once
  through a narrow resume-after-crash guard; both attempts are logged.
