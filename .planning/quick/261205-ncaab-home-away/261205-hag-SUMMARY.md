---
status: complete
quick_id: 261205-hag
date: 2026-12-05
commit: 7cc5c3da
---

# NCAAB: no pick when ESPN has a non-neutral game the other way round

Operator approval: "yes fix", then "fix", 2026-12-05 (ROADMAP section 2 row 32).

## Done
- `college_basketball_forward.py`: `_espn_home_teams` reads ESPN's home team for each non-neutral board game.
  A slate game that is not neutral and has them the other way round declines every market
  (`NO_CALL_HOME_AWAY_CONFLICT`), is never predicted, and puts all three slots in `declined_slots`. Its main
  lines are still reported for the all-games store.
- Tests added to `tests/test_ncaab_tier1_guardrails.py`; 95 passed in the three NCAAB files; two mutations
  (condition disabled, store line dropped) each make the new tests fail.
- Real data, read-only: one hit today (the known game), one in the season so far (11-07 ET).
- Review: PASS WITH NITS. Added the mixed-slate test; documented the slate-price total line and the freed
  total-cap slot. No second review pass: the follow-up changed a test and a docstring only. The simplifier
  was skipped: the change is small.
- Merged into `E:\MP` 03:36 ET with no run in progress.

## First live run (12-05 07:00 ET, exit 0)
- Both rows for event `339806` superseded, none new; the reason is logged for that event only; NCAAB row counts
  match the 00:30 run less the two reversed rows; all-games step `ok` with 1 `orientation_flipped`.

## Not part of this task
- The 10 early-November neutral games served as home games (ROADMAP section 2 row 32).

## How run
Inline, without planner or executor subagents; no separate PLAN.md (the approved rule is ROADMAP row 32).
Built in a C: checkout.
