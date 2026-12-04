# NBA-3 pin: width, level, postseason and shape of the distribution around the closing line

Written 2026-12-04, before this study computed any residual, error or score. Research only: nothing is
registered, promoted or served. No `src/`, `config/` or `data/` file changes.

## Question

Around a mean taken from the market line (the `nba-anchor-v10` construction), are the margin and total
distributions calibrated, and does a different width, a total level term, a postseason adjustment or a
different shape score better against results?

Reference (`config/models/nba-anchor-v10.json`): normal, sd 13.792 (margin) and 17.615 (total).

## What is not blind

Every window has been seen for point accuracy of the closing line (`nba-ml-v10` validation 2019-20 to
2022-23 and holdout 2023-05 to 2026-06). The season-phase claim (closing margin RMSE 12.24 in 2025-11,
15.58 in 2026-02) comes from the 2025-26 slices of `outputs/nba/v10_diagnosis/ERROR_DIAGNOSIS.md`
(203 and 126 games, February 16 dates), so **the held season generated the phase hypothesis**; seasons
before it are the only evidence on phase that did not. Total bias on 2025-26 validation (-0.55) is on
record too. 2026-27 summary figures quoted in the roadmap (total bias +3.86 on 85 games; live z-score sd
0.87 margin, 1.04 total) motivated the question; no 2026-27 data is opened. Before this pin only
outcome-free checks ran: row counts, season-type labels, line ranges, spread against moneyline sign, and
line agreement between the two line files.

## Data

- Primary: `data/research/nba_v10/closing_lines/nba_closing_lines_2007_2026.jsonl` (Kaggle closes and final
  scores, 2007-08 to 2025-26). Rows dated on or after 2026-07-01 are refused at load. Closes carry no
  capture time and no price pair, so the mean is the line itself. They are a benchmark: decision-time
  width is expected to be no smaller.
- Season type: `data/research/nba_v10/games/scoreboard_index.jsonl`, rows starting before 2026-07-01 only.
  Regular season, or postseason (play-in plus playoffs). Other types are dropped.
- Secondary: `data/research/nba_v10/espn_odds/espn_lines.jsonl`, 2016-17 to 2025-26 only, for (a) a
  line-disagreement flag and (b) stamped teamrankings lines 2016-17 to 2022-23: the latest movement entry
  with corrected `line_date_utc` at or before tip minus 60 minutes (spread is away-signed, so negated).
- Not opened: the live game store, any ledger, the runtime `odds/` captures, any 2026-27 file or row.
- A game with no line for a market is left out of that market.

Clarification made before any run: "away-signed, so negated" means the negated stored value is the home
spread; the home-margin line used here (positive when the home side is favoured) is the stored value, as
in `scripts/nba_research/ml_line_261204/core.py`.

## Deviation 1 (after the first development run, before the held read)

The first development run took final scores from the Kaggle file. One row (event 400278141, 2012-12-26)
reads 95-95, which cannot happen; the scoreboard index has 97-99. It made NT's development log loss
against C1 read +0.0128 [-0.0282, +0.0968]. Twelve development games differ between the two score
sources. Final scores now come from the scoreboard index for every game, and a level score is refused.
Lines, candidates, splits and rules are unchanged; development was rerun.

## Splits

- Burn-in: seasons ending 2008 to 2012.
- Development: seasons ending 2013 to 2025, walk-forward (each scored with parameters from earlier seasons
  only).
- Held: 2025-26 (season ending 2026), read once by `study.py final`, logged in `read_log.jsonl`. Without
  that command the loader drops the held season. `--dry-run` runs the final code with the held outcomes
  replaced by seeded fake ones.

## Predictive distributions

All candidates are scored as probability mass on integers (CDF at k-0.5 and k+0.5).

`s3` = root mean square of (actual - line) over all games of the three previous seasons. "Standardised
residuals" are each earlier season's residuals divided by that season's own root mean square; structural
parameters use all earlier seasons.

| id | markets | definition |
|---|---|---|
| C0 served | both | normal(line, 13.792 or 17.615). Fitted on closes from 2024-01 to 2025-11-02, so it is out of sample only from 2025-11-03; on older seasons it is not scored for any verdict |
| C1 rolling | both | normal(line, s3). **Reference for every structural candidate** |
| STD season-to-date width | both | sd^2 = (300 s3^2 + sum of r^2 over this season's earlier dates) / (300 + n) |
| PH phase width | both | sd = s3 x m(phase). Phase by days since the season's first regular-season game: early 0-41, middle 42-104, late 105 on; m = root mean square of earlier standardised residuals in that phase. Postseason keeps s3 |
| TL total-line width | both | sd = s3 x exp(a + g (T/Tbar - 1)), T the game's total line, Tbar the mean total line (training: of that season; scoring: of the three previous seasons); a, g by normal likelihood on earlier standardised residuals |
| PO postseason | both | postseason games only: normal(line + b, s3 x m); b = sum of earlier postseason residuals / (n + 300), m = sd of earlier postseason standardised residuals. Regular season equals C1 |
| TS Student-t shape | both | Student-t, location 0, degrees of freedom and scale by likelihood on earlier standardised residuals, times s3 |
| EMP empirical shape | both | earlier standardised residuals, demeaned, normal kernel bandwidth 0.15, rescaled to the same variance, times s3 |
| NT no tie | margin | C1 with the mass at margin 0 removed and the rest renormalised (an NBA game cannot end level; any gain is largely mechanical) |
| LV level term | total | normal(line + b, s3), b = sum of this season's residuals on earlier dates / (n + 300) |

Earlier dates means a strictly earlier ET date.

## Metrics

- Log loss of the observed integer (primary) and CRPS from the same mass.
- Brier of "result above threshold" at line + d: d = 0, and the mean over d in {-8, -4, +4, +8} (margin) or
  {-12, -6, +6, +12} (total). A result equal to the threshold is a push: left out, probability conditioned
  on no push. At d = 0 a symmetric candidate centred on the line gives 0.5, so only a shift or skew can
  move that figure.
- Share of results inside the central 50% and 80% intervals (the share of the observed integer's mass that
  falls inside, so the expectation of a randomised PIT).
- Bias = predicted mean minus actual.

Differences are paired on identical games, candidate minus reference, negative is better. Intervals: 95%
percentile, bootstrap of ET game dates, 4,000 draws, seed 261204.

## Decision rule

- A structural candidate is **supported** only if its log loss minus C1 has a 95% interval entirely below
  zero both on pooled development and on the held season, with the CRPS difference below zero in both.
  Interval below zero on development only: "development only". Anything else: not supported.
- PO is judged on postseason games. A held postseason is about 90 games, so it cannot be supported by
  this rule; its development result is reported and the held figure is descriptive.
- Served width: C1 against C0 on held games dated 2025-11-03 on. "Served width should change" needs the
  same interval rule there, favouring the alternative. Seasons 2022-23 to 2024-25 are descriptive.
- Season phase, co-primary: root mean square residual by phase and month on development, and the late over
  early ratio with its interval. This is the test of the phase claim on seasons that did not generate it.
- About seven candidates per market and two markets: one isolated pass is read with that in mind.
- Power: a relative width error d costs about d^2 nats per game, so one season (about 1,300 games) cannot
  resolve width differences much under 5%. A held null is weak evidence.

## Secondary and descriptive

- Sensitivity: development and held repeated without games whose two line files differ by more than 3 points
  (spread) or 5 (total), 2016-17 on (outcome-free flag).
- Stamped tip-minus-60 lines, 2016-17 to 2022-23: same candidates, parameters still from earlier closes.
- Anchor mapping (BR N4, second term) on those stamped entries: anchor mean (line - served sd x inverse
  normal of the devigged away-cover or under probability) minus quoted line, and the bias of each.
- Total level (BR N4): closing total minus actual by season; the same over each season's first 85
  regular-season games against the rest of that season. +3.86 is quoted from the roadmap only.
- Per-season tables, residual skew and excess kurtosis.
- The 2025-11 and 2026-02 month slices of the held season are reproduced only inside the final read.
