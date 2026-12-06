# How to quote the NCAAF-7 and NCAAF-8 results (added 2026-12-04 after an independent review)

The pin and JSON outputs are left as written. No pinned verdict changes.

## NCAAF-7 (pace by points-per-drive total term): not supported, inconclusive

- The whole net holdout gain is in FCS-involved games (+0.330 MAE [0.093, 0.567], 175 games); FBS against
  FBS is -0.006 [-0.033, 0.023] (1,516 games). This is a holdout breakdown the pin never lets select, not
  corrected for multiple looks, so it is not an established FCS effect. The term correlates 0.978 with the
  v7.1 margin: it acts as a
  margin tilt. Any follow-up on FCS or lopsided totals after 2026-11-15 would be a related look at the games
  of the pre-registered lopsided-total test (`docs/research/sealed_tests.md` A7).
- Its over probability is better than v7.1 only within noise and worse than v5.2 and a constant 50%.

## NCAAF-8 (leaky ceilings)

- **Pinned verdict for actual quarterback on margin: worth considering** (MAE gain 0.145 [0.077, 0.217] on
  v7.1; 0.178 [0.101, 0.257] on v5.2). Quarterback on totals and observed weather: not worth building.
- Exploratory, added after the results: using the first passer instead of the most-attempts passer, on the
  same 2,338 games, 0.057 [0.007, 0.109] remains on v7.1 (against 0.136) and 0.087 on v5.2 (against 0.166),
  so about 40-50%. A pregame-knowable gain of 0.10 is neither shown nor excluded. Part of the difference may
  be in-game changes, but trick plays and name-matching errors are inside it too, and its cause is not
  isolated. **Whether to build starter capture is an open decision, not a study verdict.**
- The switch-game split (0.279 against 0.034) uses flags from the top passer, so it contains in-game
  switches and is not evidence of pregame-knowable value.
- The first-passer cohort has 907 games in 2023, 899 in 2024 and only 532 in 2025.
