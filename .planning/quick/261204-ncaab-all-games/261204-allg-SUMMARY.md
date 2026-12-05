---
status: complete
---

# A stored prediction for every college basketball game (quick 261204-allg, ROADMAP NCAAB-1)

Operator approved it in chat on the evening of 2026-12-04. Executed inline by the lead session (no planner or
executor subagents), in a worktree on C:, with a cleanup pass and two independent review rounds.

**Built.** `src/model_prediction/ncaab_all_games.py`: at the end of each daily run, every not-yet-started game
on ESPN's Division I board is predicted by fresh instances of the serving champions and appended to
`research/research.db`, table `ncaab_game_predictions`. A Polymarket main line is used only where the forecast
priced that pairing; swapped home and away gives the total line only; a failed forecast is marked
`forecast_unavailable`. `scripts/ncaab_all_games_coverage.py` counts coverage and prints no outcome.

**Unchanged:** served numbers, ledger rows, picks, buyer, config, scheduled tasks. `production.db` is not used
(the canary's freshness and probability checks read its latest rows).

**Trials on real inputs, written to a temporary folder.** 12-04 replay: 30 of 30 served market predictions
matched (margin, total, raw probability) on the same history digest; 21 board games, 17 with a priced line.
12-03: 24 of 24 finished Division I games covered. 12-05 board: 121 games in 15.5 s, then 10.6 s, about
110 MB more working set; the 21-game runs earlier the same evening took 61 to 79 s.

**Review** (critical-reviewer): pass with minor points, then pass. Fixed: failed forecast recorded as unlisted;
calibrators re-read after the calibration step (manual runs only, scheduled dailies skip it); coverage counted
the part-covered first day; daily wiring untested.

**Not done.** No all-games accuracy report: its games are in waiting tests (`docs/research/sealed_tests.md`).
Earlier games are not backfilled. Coverage against the 98% target is unmeasured until days have accumulated.
