# NCAAF-3 and NCAAF-4: pin, written before any new comparison was computed (2026-12-04)

Research only. Nothing is promoted, served or wired. Success is accuracy against results.

## What had already been seen (this pin is not blind)

- 2025 has been read by: the research ridge's locked read with a v5.2 reconstruction (`model_261128/report_261128.md`,
  11-28); the v5.1 holdout (v5.1 against v5, from 2024-11-30); the v7 and v7.1 holdouts (from 2024-11-15, against
  v5); the phase-1 lab holdout (v7.1 against v5); the `fable_261129` read of ridge corrections.
- 2026 before the cutoff has been read by: `forward_261127` accuracy (v5.2 against v7.1), `challenger_261127` W2,
  `daily_261127`, `inv_features_261127`, `inv_linecorr_261127`, the ridge's sealed read (11-28), `fable26`.
- While orienting for this pin I read those cards, including aggregates over games kicking off after the A7 cutoff
  (challenger W2 and W3, the v7.1/v6.2 card, the ridge report's 2026 tables). I therefore already know that on
  2025 the ridge margin MAE is 12.438 against 12.889 for the v5.2 reconstruction, and that on larger 2026 sets
  ridge and v7.1 were both near 12.8-12.9 and v5.2 near 13.6. I also saw the NCAAF-4 hint (stack plus
  earlier-lines term +0.195 walk-forward 2021-24; I12M +0.159 on 2025). No figure from after the cutoff enters here.
- New here: identical-game pairing of all four arms, and v7.1 against the ridge.
- No clean window remains. Every result is exploratory and provisional. 2027 is the first clean test.

## Arms (four)

| arm | forecaster | per-game source (read from E:, unchanged) |
|---|---|---|
| v52 | `cfb-structural-v5.2`, serving champion (margin, total, winner identical to v5) | 2023-25 `baseline_predictions.parquet` `v5_mu/v5_tot/v5_p_home_win`; 2026 `v5_2026_close.jsonl` (same fields) |
| v51 | `cfb-structural-v5.1` | `cfb_v51_work/holdout_predictions.jsonl` `v5.1.mu/tmu/p_home` (exists from 2024-11-30 only) |
| v71 | `cfb-structural-v7.1`; `v7.2` differs only in the served over probability, so it is the same arm on every metric here | 2023-25 parquet `v71_*`; 2026 walk-holdout rows through the pinned `cfb_v71_spec.json` |
| ridge | research ridge `ncaaf-research-261128`, selected arm | 2025-26 `predictions_2025_2026.jsonl` `mu_margin/mu_total/p_home_win` (raw, not the close-anchored field); 2023-24 `oos_2018_2024.jsonl` |

Margins are home minus away, oriented by team id. Winner probability is the engine's own figure, before any live
calibrator. These are replays, not ledger rows.

## Population

- A7: a game enters only if its kickoff **timestamp** is known and strictly before 2026-11-15T06:28:59Z. The
  filter is applied at load, before anything else is kept from a row. Latest 2026 kickoff retained: 11-15T04:00Z.
- Primary set: games where all four arms have a prediction, season 2025 (934: 808 FBS-FBS, 126 FBS-FCS) and 2026
  before the cutoff (751: 628, 123). 1,685 games. Dropped for lack of a ridge row: 7 in 2025, 1 in 2026.
- Descriptive only: 2023 (910) and 2024 (919), three arms (no v5.1). These were validation or selection windows
  (v5 and v7.1 variants chosen on 2022-11 to 2024-11; the ridge arm chosen on 2024).
- Outcomes: one source, `ncaaf_v7_work/v5_replay_rows.jsonl`. Weeks: that file's `week`; December and January games
  coded week 1-4 (2 in 2025) are treated as postseason (week 99).
- Counts and input hashes: `coverage.json` (outcome fields not kept).

## Metrics

Margin MAE (primary), total MAE, bias for both (predicted minus actual), winner-correct (p above 50%; exactly 50%
counts half), winner Brier and log loss. Ties have no winner term. Slices: pooled, season, weeks 1-4, weeks 5+,
FBS-FBS, FBS-FCS, and each crossed with season. Closing-line error is not computed.

## Uncertainty and the rule

- Paired per-game loss difference; percentile bootstrap of the game-weighted mean resampling whole season-weeks,
  10,000 draws, seed 261204. Fewer than 6 weeks in a slice: interval marked unusable.
- A challenger (v5.1, v7.1, ridge) is **more accurate than v5.2** on margin only if the Holm-adjusted two-sided
  bootstrap p over those three is below 0.05 on the pooled primary set **and** the point difference has the same
  sign in 2025 and in 2026.
- v7.1 against the ridge is the one named new pair: same rule with its unadjusted p.
- Total MAE, Brier, log loss and winner-correct are secondary, unadjusted 95% intervals. All slices are descriptive.
- "Deserves the champion decision": more accurate than v5.2 on margin under the rule, and neither total MAE nor
  Brier worse with an interval wholly on the wrong side. If two qualify and are not separated from each other, both
  are named and the choice rests on stated non-numeric limits (input provenance, serving path).
- Caveats fixed in advance: v7.1 uses CFBD preseason inputs as revised today, not as published, which matters most
  in weeks 1-4; the v5 engine's hand-set constants were chosen with sight of 2016-2025; the ridge has no serving path.

## Load checks (run after this pin is committed, before the comparison; any failure stops the study)

1. The `v5` block inside the v5.1 file matches the champion's margin and total (within 0.01) on at least 99% of
   shared games. Seen outcome-free before this pin: 4 of 1,693 differ (largest 1.7 margin, 4.7 total); its
   winner probability differs by up to 6 points (median 0.12) because the engine variants differ.
2. 2025 walk rows through the pinned v7.1 spec equal the parquet `v71_*` within 0.001 (seen: exact, 941 games).
3. Outcomes in the walk, v5.1 and 2018-24 ridge files agree with the single outcome source.
4. Published 2025 margin MAE reproduces on 934 games within 0.0015: ridge 12.438, v5.2 12.889.

## NCAAF-4 design (fixed now, before NCAAF-3 numbers exist)

- Inputs: the three line-free margins (ridge, v7.1, v5.2). v5.1 has no history. No line and no earlier-lines term.
- Training seasons start in 2023 (v7.1's stage 2 is fitted through 2022-11-11, so earlier rows are in-sample).
  Weights for season s use seasons 2023..s-1 only. Scored: 2024, 2025, 2026 before the cutoff.
- Arms: `equal` (mean of three), `global` (OLS, intercept plus three weights), `by_games_played` (the same OLS
  separately for min games played this season 0-2, 3-5, 6+; from the ridge file's `min_gp`). No search, no shrink.
- Primary: margin MAE of `by_games_played` on 2025 plus 2026, against ridge and against v7.1. **Supported** only
  if both 95% week-bootstrap intervals of the difference lie below zero and both seasons agree in sign against each.
  Against `global` it shows whether games-played weighting adds anything. Totals, same arms, descriptive.
- Hindsight: the idea of stacking and of weighting by games played came from reading these seasons; the three base
  models were chosen with sight of overlapping windows; 2023-24 training errors are selection-window errors. A pass
  here would only justify a 2027 test.

## Run

`scripts/ncaaf_research/champions_261204/run.py coverage | check | compare | combine`, `OPENBLAS_NUM_THREADS=1`,
below-normal priority.

## Amendment 1: load check 4 named the wrong reference (written before `compare` or `combine` ran)

The first `check` run stopped on check 4: champion 2025 margin MAE 12.9637 on 934 games against the pinned 12.889
(the ridge reproduced: 12.4377). Checks 1-3 passed. Cause: the 12.889 in the ridge report is its
"v5.2 reconstruction", a linear map of the raw v5 projection refitted on seasons before 2025
(`nf_cmpread.v52_reference_rows`), not the served artifact. That is my error in the pin.
Replacement for the champion half of check 4: the served-v5 row of `cfb_v7_report.md`, 941 games of 2025, margin
MAE 12.951 and total MAE 12.873, within 0.0015. The ridge half is unchanged. The stopped run showed those two 2025
figures before this amendment. Arms, population, metrics and rules are unchanged: the champion arm stays the served
artifact.
