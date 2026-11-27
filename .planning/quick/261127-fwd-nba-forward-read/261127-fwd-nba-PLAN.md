---
phase: quick-261127-fwd-nba
plan: 1
type: execute
autonomous: true
brief: .planning/quick/261127-fwd-forward-read-2026-27/BRIEF.md
files_modified:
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
---

# NBA forward read of the phase-1 pinned rules on settled 2026-27 games

Operator correction (2026-11-27): the settled 2026-27 games are the intended forward test. Phase-1
artifacts under `scripts/nba_research/lab_261127/` stay unedited; their guard self-test and the three
`verify_pin` checks must keep passing.

Family (K = 3, Holm): `a|cover|V10` (frozen logit-slope shrink of v9's cover probability, ARM A),
S2 stale-total (frozen thresholds, real Polymarket asks), and the operator's ARM B vs ARM A paired
test on the V10 cover shrink (walk-forward refit with strictly-prior 2026-27 outcomes, every 7 days).
Everything else is descriptive.

## Tasks (blocking order, one commit each)

1. Frozen fits from prior seasons only (`forward.py fit`): refit the phase-1 V10 logit slope with the
   identical code on the identical train rows, reproduce the phase-1 validation point exactly, record
   coefficients and fit hash. Also the descriptive all-prior fit (B0) and a transparent margin-on-line
   baseline.
2. Addendum rule JSON + sha256 stamp + `verify-pin`, committed before any 2026-27 outcome join.
3. Outcome-free coverage + MDE + fabricated-null plumbing (`forward.py coverage`), committed.
4. One logged read (`forward.py read --allow-2026-27-outcomes`): verdicts with CIs, descriptives.
5. Tests (`tests/research/test_nba_forward_261127.py`): addendum pin, guard refuses without opt-in,
   join works with it, refit uses strictly-prior outcomes; mutation proofs for opt-in and cutoff.
6. Verdict doc `outputs/nba/nba_forward_261127.md` and SUMMARY.md.
