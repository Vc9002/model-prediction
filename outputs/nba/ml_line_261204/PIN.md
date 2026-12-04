# NBA-2 pin: moneyline priced from the anchor spread line

Written 2026-12-04, before any line-based probability had been scored by this study. Research only: nothing
is registered, promoted or served. No `src/` or `config/` file changes.

## Question

Is `P(home wins)` read off the anchor spread line more accurate against results than
`nba-elo-trend-lr-v5` on the same games?

## What is not blind

Every window below has been seen in part. Closing lines were scored on 2019-20 to 2022-23 (ml-v10
validation) and 2023-05 to 2026-06 (ml-v10 holdout); 2025-26 closing-line moneyline against v5 is on record
(Brier 0.193 against 0.206, `outputs/nba/nba_challenger_261127.md` W1); v5 on 2026-02-23 to 11-28 was read by
the 11-29 moneyline study; anchor-v10 win probabilities on 11-21 to 12-01 are in the ml-v10 report. Not
scored before, as far as the documents show: the timestamped decision-time line converted to a win
probability, any open-line conversion, and any combination with v5.

## Data and cut-off

- No game tipping at or after 2026-12-04T00:00Z (the injury side test's cohort starts there), and none dated
  after 2026-12-03 ET.
- Tier A, 2016-17 to 2022-23: teamrankings spread movement, corrected `line_date_utc` only. Decision rule:
  the latest entry stamped at or before tip minus 60 minutes; no such entry means no call. v5 here is the v5
  formula applied backwards (`rows_long.jsonl`); it never served these games and its coefficients were fit on
  later ones.
- Tier B, 2024-01 to 2026-11-20: served-construction v5 rows rebuilt from the live game store. Lines are the
  ESPN archive medians, which carry no capture time: `open` (an early line, older than any decision time)
  and `close` (upper bound). v5 is in-sample to 2025-06-22.
- Tier C, 2026-11-21 to the cut-off: live ESPN consensus captures, the latest observed at or before tip minus
  60 minutes and at most 90 minutes old (the served anchor's age limit). v5 is the replay, checked against
  the served Flat rows.
- Polymarket spread quotes are not used.

## Anchor and candidates

The anchor mean is the served construction, `line - 13.792 x inverse-normal(P(away covers))`, with the price
pair devigged proportionally (13.792 read from `config/models/nba-anchor-v10.json`). Archive open and close
carry no spread price here, so the mean is the line. Ties do not exist in the NBA, so `P(home wins) =
P(margin > 0)`.

- Zero-fit reference: `Phi(mean / 13.792)`.
- Baseline `anchor/normal`: `Phi(mean / s)`, `s` fitted by log loss.
- Variants: `normal_shift` `Phi((mean + b) / s)`; `logistic`; `phase_sigma` (one `s` for October to
  December, January to February, March to the end of the regular season, and play-in plus playoffs); each
  also on the raw quoted line instead of the price-adjusted mean (`raw/...`).
- Combination: logistic regression on the log-odds of the chosen line probability and of v5.
- Home-court only: the home win rate of the training games.

## Splits

- Train: Tier A 2016-17 to 2018-19. Validation: 2019-20 and 2020-21, each season fitted on all earlier
  seasons. Only these outcomes are read by `study.py validate`.
- Choice rule: keep `anchor/normal` unless a variant lowers validation log loss against it by at least 0.001
  with a date-block 95% interval entirely below zero; among those that pass, the largest gain.
- Final, read once by `study.py final`:
  - A-test: 2021-22 and 2022-23, each season fitted on all earlier seasons, tip minus 60 minutes.
  - B: parameters fitted on all of Tier A, then frozen. Headline window 2025-10-21 to 2026-11-20 (outside
    v5's coefficient fit), split at v5's own validation end 2026-02-22. 2024-01 to 2025-06-22 is shown and
    marked v5 in-sample.
  - Combination on B: weights fitted on v5's validation window (never on v5's training rows) and scored on
    2026-02-23 to 11-20, separately for open and close.
  - C: line parameters from all of Tier A; combination weights from the v5 validation window with close lines.

## Metrics and decision

Brier (primary), log loss, winner-correct rate, calibration slope and intercept, expected calibration error,
reliability tables. Differences are paired on identical games with a date-block bootstrap (4,000 draws, seed
261129, `scripts/research/nba_moneyline_accuracy/common.py`).

- P1: chosen line model minus v5, A-test.
- P2: chosen line model on the open line minus v5, B headline window.
- The line-priced moneyline counts as more accurate only if P1 and P2 both have 95% intervals entirely below
  zero for Brier and for log loss.
- v5 counts as adding information to the line only if the combination minus the line model has a 95% Brier
  interval entirely below zero on A-test and on the B 2026-02-23 onward window with the open line.
- Everything else (close, Tier C, phases, lead times, frozen-train fit) is secondary or descriptive.
- A dry run (`final --dry-run`) runs the same code with outcomes replaced by seeded coin flips.
