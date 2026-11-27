---
quick_id: 261127-fwd-ncaaf-forward-read
type: execute
autonomous: true
brief: .planning/quick/261127-fwd-forward-read-2026-27/BRIEF.md
---

# NCAAF forward read of the phase-1 pinned rules on settled 2026 games

Objective: read the phase-1 NCAAF family member (a_spread V6, the beta calibration of v7.1's cover
probability) forward on settled 2026-season games, plus the operator's ARM B (weekly walk-forward refit) and
the descriptive items, under the shared brief's blocking order. Phase-1 rule JSONs, stamps and guards stay
unedited; the forward path is `scripts/ncaaf_research/forward_261127/` with an explicit opt-in token.

## Tasks (blocking order)

1. **Freeze (prior-season only).** Reproduce the phase-1 V6 beta calibrator exactly (holdout estimate
   0.0086375, n 1,642), pin its coefficients; time an ARM-B-style refit on <= 2024 scored on 2025 for the
   outcome-free A-vs-B MDE. Output `outputs/ncaaf/forward_261127/frozen_fit.json`.
2. **Addendum rule** `rule_forward_261127.json` + sha256 stamp + `verify-pin`, citing the three phase-1 rule
   shas; K = 2 (F1 V6-A confirm, F2 ARM B vs ARM A on V6 cover Brier), Holm; m = 4 sensitivity. Commit before
   any 2026 outcome join.
3. **Coverage + MDE (outcome-free)**: `coverage.json` / `coverage.md`. Commit before the join.
4. **Dry run** on synthetic 2026 outcomes (scratch dir): the whole read pipeline, rendering and the
   no-American-odds check.
5. **One logged read** (`run --opt-in <token>`): shuffle gate first, then F1, F2, D1-D5.
6. **Tests** `tests/research/test_ncaaf_forward_261127.py`: addendum pin, phase-1 guard still refuses 2026,
   opt-in required, forward join works with it, ARM B cutoff leak test (fails when the cutoff is removed).
7. **Verdict doc** `outputs/ncaaf/ncaaf_forward_261127.md` and `SUMMARY.md`. No STATE / ROADMAP / HANDOFF
   edits (the orchestrator does those).
