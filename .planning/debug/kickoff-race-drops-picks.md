---
status: resolved
trigger: "Daily refresh loses pregame picks when a game kicks off mid-run: pre-clear supersedes them, logging skips them as started, and _evaluated_slots (cli/commands.py) counts them as evaluated so restore never reopens them."
created: 2026-12-05
updated: 2026-12-05
---

## Symptoms
- expected: a pregame pick that a refresh cannot replace stays on the ledger and settles
- actual: it stays superseded for good and never settles
- errors: none; the run exits 0
- timeline: observed 2026-11-27 (NCAAF, three 20:30Z kickoffs, run daily-20261127T200002Z)
- repro: clear before kickoff, run the logging step after kickoff, then restore

## Current Focus
hypothesis: _evaluated_slots treats a priced event that logging rejected as started as "evaluated and dropped"
next_action: write a failing test, then fix _evaluated_slots once no daily run is active

## Evidence
- timestamp: 2026-12-04 ledger: 18:55Z rows for events 401856759, 401862838, 401864549 superseded by the 20:00Z run; its NCAAF quotes observed 20:05-20:06Z, rows written 20:34:48Z, kickoff 20:30Z
- timestamp: 2026-12-05 code: _evaluated_slots counts every priced_contracts entry; started rejections land in result skipped/errors
- timestamp: 2026-12-05 ledger scan: the only whole-game loss found is those three games, across every NCAAF model

## Eliminated
- hypothesis: the daily path never restores (it does since 0edd81e1, 2026-11-15)

## Resolution
root_cause: _evaluated_slots counted a priced event rejected as started at logging as evaluated, so restore skipped it
fix: start rejections are removed from each task's evaluated set; a count in place of a result list no longer raises
verification: ruff clean; 85 tests across the restore, event-horizon and NBA anchor files, 8 selected restore tests; new tests fail on HEAD; critical-reviewer pass, and pass again covering the count guard. Not yet exercised by a live run
files_changed: src/model_prediction/cli/commands.py, src/model_prediction/domain.py, tests/test_ncaab_restore_wiring.py
