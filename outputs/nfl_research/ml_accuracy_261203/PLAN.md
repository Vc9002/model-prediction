# PLAN: NFL moneyline accuracy replay (roadmap F2 and F3), 2026-12-03

Written before any candidate was fitted or scored. Research only: nothing under `src/` or `config/`
changes, nothing is promoted, no commit.

## Question

Can the NFL home-win probability be predicted more accurately on replay than the serving champion
`nfl-elo-trend-lr-v4`? Success is prediction accuracy only (log loss, Brier, calibration,
winner-correct). The sportsbook line is used as a model input. No price or profit is a success test.

## What had been computed or read before this file was written

- `nfl-elo-trend-lr-v4` alone was scored on rebuilt rows over its own three windows (champion only,
  no candidate): 2024-08-18..2025-09-11: 302 games, Brier 0.2175; 2025-09-14..2025-11-17: 146,
  0.2267; 2025-11-20..2026-02-08: 121, 0.2179. The artifact records 366 / 146 / 122 games and a
  holdout Brier of 0.2047, so **the artifact's own fit does not reproduce on today's game store**.
- Data checks without outcomes: row counts, the ESPN-id join between the game store and the nflverse
  schedule (2,940 of 2,940), exact agreement of stored spread lines with the schedule (2,826 of
  2,826), start-time formats.
- Documents read: the margin challenger's recorded result (Brier 0.2071 against 0.2198 for v4 on 594
  games), the 12-03 accuracy scorecard (v4 on 128 games of 2026), roadmap section 2.3.

## Windows already read by earlier work (none of the main windows is blind)

| Window | Read by |
|---|---|
| 2025-11-20..2026-02-08 | v4's own locked holdout |
| 2024-09-22..2026-10-08 (594 games) | margin-v1 against v4 (commit 3c6c6aca) |
| 2021-2026, then 2016-2026 | v7 spread/total replays and the 11-15/16 season-forward searches (cover and over, not winner) |
| 2026 season to about 12-01 | 12-03 accuracy scorecard and pick-ledger reviews of v4 |

Only games after 2026-10-08 have not been used to compare margin-v1 with v4, and they have been seen
for v4 alone. That slice is far too small to decide anything.

## Data (all read-only under `e:\MP\data`)

- Games: `processed/nfl/games.jsonl` through `FeatureStore.load_games` (preseason and exhibitions
  excluded, duplicates by id dropped), read from a scratch copy so nothing is written under the data tree.
- Season, week, game date, kickoff (Eastern), rest, neutral site and the closing home spread: the
  newest `processed/nfl/efficiency_snapshots/*/schedule.parquet` (nflverse), joined on ESPN id.
  Start times in the game store mix Eastern clock labelled `Z` with true UTC, so they are not used for
  any cutoff inside the efficiency engine.
- Openers: `research/nfl_openers/openers_parsed.json` (about 826 games from 2023-10).
- Efficiency: `processed/nfl/team_weekly_efficiency.parquet` and `qb_weekly_efficiency.parquet`
  (seasons 2021-2025) plus the newest snapshot's 2026 player file. Not built for 2016-2020.

## Point in time

- Elo and trend features: `validation.build_walk_forward_rows(store, "nfl")`, which uses only games
  on Eastern dates before the game's date.
- Refits: the model that scores season S is fit only on rows of seasons before S.
- Efficiency inputs: nflverse stats with `gameday` strictly before the game's own `gameday`. 2026
  depth-chart and injury rows only if stamped no later than kickoff minus 6 hours. Weekly stats are
  current values, not as first published (known caveat of the earlier replay).
- Closing line: nflverse `spread_line`. It carries no capture time. The only decision time it
  supports is **at kickoff**. Serving prices hours earlier, so closing-line results are the upper end
  of what a served line-based moneyline would see.
- Opening line: timestamp unknown, earlier than kickoff by definition. Used for a sensitivity that
  brackets serving from the other side.
- Line sign is checked against the schedule's own moneyline fields, not against outcomes.

## Candidates (fixed; no additions after scoring)

| Id | What it is | Fitted | Line used |
|---|---|---|---|
| CHAMP | `nfl-elo-trend-lr-v4` artifact coefficients, raw regression output | not refit | none |
| R_ELO_TREND (F3) | logistic regression on `elo_probability`, `trend_gap` | season-forward, `validation._fit` | none |
| R_LOGIT_TREND (F3) | logistic regression on `elo_logit_probability`, `trend_gap` | same | none |
| R_LOGIT (F3) | logistic regression on `elo_logit_probability` | same | none |
| M_V7 (F2) | `nfl-moneyline-margin-v1` exactly: v7 engine `prob_home_win` (80% line, 20% structural, base-10 logistic scale 13.5, clamp 0.05-0.95); 2021 onward | nothing fitted | close |
| L_FIXED (F2) | line only: 1/(1+10^(home_line/13.5)), clamp 0.05-0.95 | nothing fitted | close |
| L_FIT (F2) | line only: logistic regression on the home line | season-forward | close |

Elo settings stay at the serving values. No grid, no threshold search. At neutral sites serving
replaces `elo_probability` with the venue-neutral Elo probability
(`learned_forward._compute_features`) and the walk-forward builder does not, so scoring applies the
serving rule to CHAMP and the F3 candidates (fits use the builder's rows unchanged).

References, not candidates: raw Elo probability; home-court only (home-win rate of earlier seasons).

## Windows

- **W1 (primary):** every scoreable game of seasons 2019-2026 (M_V7: 2021-2026), champion scored on
  the same games. The champion's coefficients were fit on 2024-08..2025-09 data, so on W1 it is
  partly in-sample and partly applied backward. That favours the champion, if anything.
- **W2 (champion out of its fit):** game date 2025-09-12 onward.
- **W3 (unread for F2):** game date after 2026-10-08. Reported, decides nothing.
- Per season, regular season only, and all of 2016-2018 are not scored beyond what is listed (training only).
- Ties are not scoreable for a two-way winner and are excluded by the repo builder.

## Metrics

All games in a window: winner-correct, Brier, log loss, calibration slope and intercept, expected
calibration error (`calibration.calibration_metrics`). Differences are candidate minus champion on
identical games, with a paired bootstrap that resamples whole game weeks (season, week), 10,000
draws, seed 261203. 95% percentile intervals. Holm adjustment over the six candidates on the primary
statistic, two-sided p from the bootstrap standard error (normal approximation).

## Pass rule

**Primary statistic: paired log-loss difference against CHAMP on W1.**

A candidate is **SUPPORTED ON REPLAY** only if all hold:

1. W1 log-loss difference below zero, 95% interval excludes zero, Holm p below 0.05;
2. W1 Brier difference below zero;
3. log-loss difference below zero in at least two thirds of the seasons in its W1;
4. W2 log-loss and Brier differences both below zero (sign only);
5. W1 calibration slope between 0.8 and 1.2.

**REJECTED:** W1 log-loss difference zero or above. **INCONCLUSIVE:** anything else.
Because no main window is blind, SUPPORTED means replay support, not forward confirmation.

## Pre-listed secondary comparisons (describe, do not decide)

- M_V7 minus L_FIXED and L_FIT minus L_FIXED on shared games: what the efficiency inputs and a fitted
  scale add beyond the line.
- Opener sensitivity: M_V7, L_FIXED, L_FIT priced on the opening line against CHAMP, and the same
  model open against close, on the games that have both. L_FIT keeps its closing-line fit.
- Reproduction gate: the recorded 594-game figures (margin 0.2071, v4 0.2198, 67.3% / 66.0%, line
  alone 0.2068, structural only 0.2277). A mismatch is reported, not tuned away.
- Parity: replayed champion probabilities against any stored v4 probabilities in the local ledger
  copies under `e:\MP\data` (probability columns only).
