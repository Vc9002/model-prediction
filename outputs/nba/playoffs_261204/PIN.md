# NBA-4 (postseason accuracy) and NBA-5 (injury availability in the moneyline): pin

Written 2026-12-04, before any figure of this study was computed. Research only. Nothing under `src/`,
`config/`, `data/`, scheduled tasks or serving changes. Accuracy only; market lines enter as the anchor
model's input.

## Data (all read from `E:` by absolute path, never written)

Only games dated before 2026-07-01 are kept; every loader drops later rows as it reads them.

- v5 formula, warmed Elo, 2018-19 onward: `<runtime>/research/nba_moneyline_accuracy/rows_long.jsonl`.
- v5 as served (Elo cold start 2024-01), 2024-01 onward: `.../rows_serving.jsonl`.
- Closing lines 2007-08 to 2025-26 and tip-minus-60 stamped anchor means 2016-17 to 2022-23: the loaders
  of `scripts/nba_research/dist_261204/study.py`.
- NBA-5: `<runtime>/research/nba_shooting_swings/` (box tables, `tune.json`, `features.jsonl`),
  `data/research/nba_v10/player/injury_index.jsonl` (dates to 02-22) and the parsed injury report rows of
  2026-02 to 2026-04 (`data/research/nba_v10/injury_reports/rows/`).

## Already seen (no window here is blind)

- v5 by season type (playoffs 251 games Brier 0.2305, regular 0.2125; long sample playoffs 672, 0.2350).
- NBA-3: playoff margin width ratio 1.09 (development) and 1.15 (2025-26); totals no widening.
- NBA-2: line moneyline `Phi(m / 12.475780760081138)` against v5 on 2021-23, 2025-26 and 2026-27.
- NBA-5: E1_AVAIL validation figures (-0.0036 Brier against v5, [-0.0077, +0.0004]); v5 and C0_ELO on the
  period from 2026-02-23. E1_AVAIL itself has not been scored after 2026-02-22.
- Incidental, while reading the roadmap, the moneyline study, `sealed_tests.md` and two pre-registration
  files for orientation: 2026-27 aggregate accuracy lines quoted in those documents (roadmap model table,
  NBA-2 recent windows, the moneyline study's 2026-27 rows, the injury-side file's 73-game note). None is
  used in any fit, choice or verdict.
- Before this pin only counts were run (coverage of box tables, injury rows, history rows).

## Uncertainty

Percentile bootstrap resampling whole ET game dates, 4,000 draws, seed 261204. Postseason against regular
season differences resample each group's dates independently. Series dependence is not captured by dates;
the paired postseason candidates are repeated resampling whole series (season and team pair) as a
sensitivity.

## NBA-4

Postseason = play-in and playoffs (also listed apart). Descriptive tables, postseason against regular
season of the same seasons:

- moneyline (v5 long formula 2018-19 to 2025-26; v5 served 2024-2026, split at 2025-06-22 into inside and
  outside its coefficient fit; line moneyline on closing lines 2018-19 to 2025-26 and on stamped means
  2018-19 to 2022-23): games, winner-correct, Brier, log loss, mean favourite probability, "excess Brier"
  (Brier minus mean p(1-p), zero in expectation when calibrated), home bias (outcome minus p), calibration
  slope;
- anchor margin and total: MAE, RMSE, bias (predicted minus actual), mean absolute spread line.

Three candidates, scored on the postseason only, each fitted on earlier postseasons only:

| Id | Candidate | Reference | Development | Held |
|---|---|---|---|---|
| A | v5 with a slope on its log-odds (no intercept), fitted by likelihood on all earlier postseasons from 2019 (v5 long formula) | v5 | postseasons 2021-2025, long formula | 2026, v5 as served |
| B | line moneyline `Phi(m / 12.475780760081138)` | v5 | 2019-2025, closing line | 2026; also stamped 2019-2023 |
| C | `Phi(m / (12.475780760081138 c))`, `c` = RMS of (margin minus closing line) over the season's regular RMS, pooled over all earlier postseasons from 2008 | B | 2019-2025, closing line | 2026; also stamped 2019-2023 |

Supported (exploratory only) when, on development, candidate minus reference has Brier **and** log-loss
98.33% intervals (three candidates) entirely below zero, **and** both point differences are below zero on
2026, **and** for B and C also on the stamped 2019-2023 games. Otherwise not supported. v5's coefficients
were fitted on games that include the 2024 and 2025 playoffs, and the long formula is a backcast before
that; both are stated with the figures. The closing line is later than any serving decision.

Forward logger: read the code and the player artifact's coefficients; state what a season-type fix would
change in the logged records and in the injury-side test. Counts of 2026 postseason rows and box captures.
No change is made.

## NBA-5 (exploratory: the period from 2026-02-23 has been read by many studies)

One candidate, the existing `E1_AVAIL` exactly (log-odds Elo plus differences in expected missing rotation
minutes and points from the official report at tip minus 60 minutes; standardised logistic regression fit
on covered train games to 2025-06-22). The feature walk is the existing one with its end date moved from
02-23 to 07-01 and the injury index extended with the same aggregation.

- Gates before any new figure: the re-walked availability fields equal the stored ones on every game before
  02-23; the rebuilt injury index equals the stored one on 2026-02-01 to 02-22; validation E1 and C0_ELO
  reproduce the published figures.
- Held window: games from 2026-02-23 with box tables (regular season to 04-12; the 91 play-in and playoff
  games have no player box on disk and are reported as uncovered, not scored as E1).
- Primary: paired Brier and log loss, E1 minus C0_ELO, on games whose report was available (`avail_ok`).
  Also shown: against v5, against C0_ELO refitted on the same covered train games, all regular-season games
  with uncovered ones falling back to C0_ELO, winner-correct.
- Supported (exploratory) when both primary 95% intervals are below zero and validation has the same sign.
  Anything else is "not established". No serving or `ELO_CONFIG` change follows from either.
- The injury report's observation time is its header time, not a fetch time (slightly optimistic).
