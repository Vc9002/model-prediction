---
quick_id: 261127-daily-ncaaf
type: research
sport: NCAAF
brief: .planning/quick/261127-fwd-forward-read-2026-27/BRIEF-DAILY-PROFIT.md (+ BRIEF.md protocol)
---

# NCAAF daily (game-day) profit and accuracy rerun

Goal: judge accuracy vs actual results and PnL per game day (1U flat and live edge-scaled units) on settled 2026
games with verified Polymarket quotes (2026-10-20 on), plus the operator's FEATURES addition.

Steps (each committed before the next):
1. Prior-season feature screen (`features.py screen`): totals arm + new early-season prior group E; K counted with
   the 38 cited spread candidates; one pinned member per target and arm.
2. Outcome-free build (`daily.py build`, `coverage`): all-model first-sighting keys, PIT probabilities (served
   champion, v7.1, candidate, feature candidates), served-as-served rows, day split (60/40 by game day).
3. Rule pin (`daily.py rule`, sha256): 600-rule grid per sizing, criterion, comparators, frozen feature fits.
4. One DEV read (dev-day events only) -> pinned rules + sha, committed.
5. One TEST read: pinned rules on test days, comparators, expanding walk-forward, feature accuracy and PnL.
6. Forward scoreboard script (read-only, not scheduled), tests, doc `outputs/ncaaf/ncaaf_daily_profit_261127.md`.

Constraints: no src/config/calibrator/ledger/buyer-state edits; read-only runtime DBs; 2 workers max; no American
odds; commit by explicit pathspec; outputs/ncaab untouched; STATE.md / HANDOFF not updated (orchestrator does).
