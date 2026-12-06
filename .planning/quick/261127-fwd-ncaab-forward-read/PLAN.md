# Quick 261127-fwd-ncaab-forward-read: NCAAB forward read of phase-1 pinned rules on settled 2026-27 games

Binding protocol: `.planning/quick/261127-fwd-forward-read-2026-27/BRIEF.md`, plus the operator addition of
ARM B (walk-forward refit) relayed by the coordinator. Operator go-ahead 2026-11-27, verbatim: "NO IM TELLING U
TO TEST ON 26-27 SETTLED GAMES".

Code: `scripts/ncaab_research/forward_261127/forward.py` (imports the phase-1 `evaluate.py`, `build_library.py`,
`lab_common.py` unchanged; never patches the lock). Outputs: `outputs/ncaab/forward_261127/`, verdict doc
`outputs/ncaab/ncaab_forward_261127.md`. Tests: `tests/research/test_ncaab_forward_261127.py`.

## Tasks (blocking order)

1. **extract** (outcome-free): first-sighting BBO Flat rows (spread v7 from 2026-11-21, total v6, v7m), Eastern
   game day <= 2026-11-26, archived-collision events dropped, ESPN id by team identity, served probability
   recomputed from the recorded mean/scale (fail closed on mismatch). Rows sha in a manifest.
2. **fits**: ARM A = the exact phase-1 train-window fits (V10 beta, N3 ridge, J1 ridge, A1 intercepts),
   reproduced to holdout.json's points; ARM B historical pools (all <= 2025-26 rows).
3. **n3-build** (`--allow-2027-history`): 2026-27 N3 rows via `build_library.Season` / `build_season_rows`,
   2026 finals from 2025-26 data, D1 set = 2025-26 D1, history cut at the decision (PIT), fail closed on null.
4. **pin**: addendum JSON + sha256 (family K = 5 incl. ARM B total-V10 contrast; verdict rules; MDE rule;
   PIT; plumbing; extras; disclosures). Commit.
5. **coverage** (outcome-free): n, dates, MDE per member. Commit before any join.
6. **tests**: addendum pin, opt-in guards refuse, join works with opt-in, ARM B uses strictly prior outcomes
   (leak test fails when the cutoff is removed). Prove the opt-in test fails without the guard. ruff clean.
7. **read** (`--allow-2027-outcomes`): one logged read (own read_log.jsonl), join, shuffled plumbing, scoring,
   ARM B, extras (calibrator, ROI, CLV). Commit.
8. **card**: verdict doc + SUMMARY.md. Commit.
