# quick-261127-daily-nba: NBA daily-profit and accuracy rerun (+ FEATURES workstream)

Briefs (binding): `.planning/quick/261127-fwd-forward-read-2026-27/BRIEF-DAILY-PROFIT.md`, `BRIEF.md`; coordinator
addition 2026-11-27 (features workstream inside the same protocol).

Order (each step committed before the next):
1. Outcome-free universe: one decision per game and market (first sighting, both real asks from the snapshot) for
   v9 spread, served total (v9 to 11-23, v9.2 from 11-24), lr-v5 moneyline, anchor-v10 spread / total (once per game
   and market). Candidate probabilities from frozen <= 2025-26 fits. Features: the phase-1 library rebuilt over
   prior seasons + 2026-27 from the 270 held live summary captures (no fetch needed), parity with the committed
   library exact; 82 spread / total candidates fit on the phase-1 train split with their phase-1 choice.
2. Pin `scripts/nba_research/daily_261127/rule_daily_261127.json` (grid, K = 165, split, selection, sizing).
3. Development-day read (11-08 .. 11-18), shuffled plumbing check, selection -> `dev_selection.json`, commit.
4. ONE logged test-day read (11-19 .. 11-25) + walk-forward + accuracy -> `results.json`.
5. Doc `outputs/nba/nba_daily_profit_261127.md`, read-only scoreboard `scoreboard.py`, tests, SUMMARY.md.

No src / config / calibrator / ledger / buyer-state edits; nothing served or promoted; no real-money action.
