# T1 notes (quick-261127-3kq Task 1) — uncommitted decision log

Started 2026-11-27T08:10Z. Operator asleep: conservative defaults, each logged here.

## Decisions
- D1 Commit trailer: harness attribution reminder says `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`;
  the orchestrator prompt asked for `Claude Sonnet 5.5`. The reminder yields only to the user's own CLAUDE.md /
  memory, which set no trailer, so the reminder's line is used. Reported as a deviation.
- D2 task-observer skill not invoked (subagent run, context budget). Deviation from global CLAUDE.md, logged.
- D3 Tracer vs pin: real-data tracer stops at the rule hash; the outcome-join and card legs are exercised on
  synthetic fixtures only before the pin (plan rule: no outcome join before the step-7 pin commit).
- D4 Pre-write hashes: dirty files, ncaaf_v7_work / ncaaf_v71_work, gate/prereg/v7.2 artifact hashed to the
  scratchpad (dirty_before.txt, walkcache_before.txt, protected_before.txt).

- D5 Ledger whitelist adds `sport` as a filter column (WHERE sport = 'ncaaf'); it is not an outcome field.
- D6 Loader classification: a row is dropped as current-season when EITHER its season is >= 2026 OR its kickoff is
  >= 2026-08-01 (refused only when neither marks it current and one is missing). Sources without kickoff (walks, ESPN
  lines, per_event) take the kickoff from a three-field index (event id, season, kickoff) of the v5 replay rows (+
  history snapshot for ESPN lines); that index reads no other field.
- D7 v5 second engine call: same SDs (total SD from compute_total_sd with raw_total, as in v5_arm) and the same
  per-event seed, only the lines change; asserted p_home_win == v5_arm p on all 8,746 rows (no divergence).
  Served v5 would widen the total SD against the market line; not replicated (irrelevant for v5.2: logit slope 0.0095
  pins its over probability at about 50%).
- D8 Split uses Eastern dates from start_utc (2,012 of 8,746 v5 `date` values differ from the Eastern date).
  train <= 2022-09-17 (5,292), validation <= 2024-09-07 (1,763), holdout 1,691. chronological_split agrees.
- D9 v7.1 reproduction uses the walk's own window == "train" rows (n 5,578 expected); asserted v7.project is v7.1's.
- D10 Tracer: v5 2019 run first (20 s), then all seasons (2 min 46 s, 4 workers). Export is fast (6 s) so the full
  export replaced a 2019-only export; outcome legs exercised on synthetic fixtures before the pin (D3).
- D11 Polymarket fee page read: API taker fee 0.0695 x p x (1 - p), 70% API taker rebate through 2026-12-31. The plan's
  pinned 0.07 is kept (slightly conservative); no rebate assumed.
- D12 2014-2015 never-read: first scan hit was a false positive (-4.2015 inside a number); pattern tightened; 0 hits.
- D13 CFBD: 19 calls (venues, coaches, games 2016-2025 seasonType both, 6 endpoint probes); quota 2,731 -> 2,713.
- D14 Concurrent session: scripts/ncaab_research/feature_lab_261127/build_library.py (untracked, NCAAB session) changed
  during this run; not touched by this task.

- D15 Train-window numbers are v7.1's (and v5's) own fit window: in-sample fit quality, not out-of-sample. The card
  paragraph uses the validation window. Not added to the card text after the pin (code frozen post-pin); Task 4
  should carry this caveat.

## Resume point
Task 1 COMPLETE (2026-11-27 08:43Z). Commits 8e9221de (guard), d937edd8 (pin, rule b7b84bb9...), 70f98534 (card,
status OK). Tasks 2 and 3 may start: their precondition (card commit with status OK) holds.
