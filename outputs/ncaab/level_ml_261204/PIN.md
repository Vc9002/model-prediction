# PIN: NCAAB-5 (total level) and NCAAB-6 (v7m moneyline probability)

Written 2026-12-04 and committed before this study scored any outcome. Research only: nothing is registered,
served or changed. Prior seasons only. Season year 2027 and any game date from 2026-07-01 are refused by
`lm_data.assert_unsealed`.

## Windows already read (every result here is exploratory)

- Total v6: total SD and pace sensitivity were selected on walk-forwards touching 2025-26. v6.1 used
  2022-11-07..2025-01-11 as train, 2025-01-12..2025-12-07 as validation and 2025-12-08 on as its holdout
  (read once, 12-02). A fixed shift near -1.8 points was scored on 2025-26 by an earlier phase. The ratings,
  residual, segment and challenger studies read 2025-26 too.
- Moneyline v7m: 2022-23 and 2023-24 are v7's fit seasons, 2024-25 was its decision window, 2025-26 shaped its
  design and has been read many times. The margin-only rule was developed on 2022-23..2025-26 and confirmed on
  the 2014-15..2019-20 and 2021-22 backcast. A later calibration study fitted on everything through 2025-26.
- Seen about 2026-27: documents opened for orientation (roadmap 4A, the v6.1 report, the ratings report, a
  calibration addendum) state summary facts about 2026-27, among them that served v6 totals run one to two
  points high. No 2026-27 game is loaded here. Treat any pull of that knowledge on the design as possible.

## What v6 and v6.1 already do about level

- v6: league scoring baseline and league tempo come from the history window (previous and current season);
  conference scoring priors and the league pace constant are static. The served mean blends the raw total with
  the line by z = sample / (sample + 4).
- v6.1: adds a static offset per sample bucket, mean = E + z * a_bucket, and flattens the over/under
  probability with a large scale multiplier.
- Already tried and not repeated as candidates: a fixed total shift, a per-bucket or segment shift, an in-season
  league level inside a ratings engine, in-season refit. A fixed shift is kept only as a labelled reference arm.

## NCAAB-5 design

- Rows: the v6.1 replay (v6 served parameters, point in time), season years 2023-2026, ESPN close as the line.
  The close is post-decision information and flatters the served mean at low samples.
- Correction: c = sum(w * (actual - R)) / (sum(w) + K); R is v6's line-free raw total; pool = D1-vs-D1 games of
  the same season dated strictly before the game's ET day. Restarts at zero each season (shrunk to zero; an
  earlier study found the season bias changes sign between seasons). Applied as mean = E + z * c.
- Variants (eight): window season-to-date, 28 days, 14 days, half-life 14 days; K = 500 or 100 games.
- Comparators: v6; v6.1's level (L2) and over/under scale (P1) refitted on earlier seasons only (none exists for
  2022-23); a fixed shift fitted on earlier seasons (reference); the frozen v6.1 artifact in 2025-26 only
  (partly inside its own selection before 12-08).
- Dispersion: level is compared with level under v6's SD (adaptive against v6, v6.1 level, fixed shift), and
  under v6.1's over/under scale against full v6.1 (arm `+v61disp`).
- Selection: lowest total MAE on lined games, 2022-23..2024-25 pooled; within 0.005 points the earlier entry of
  `lm_level.VARIANTS` (season-to-date and K = 500 first). One variant is read on 2025-26.
- Reported: total MAE, bias, RMSE; over/under log loss, Brier, calibration in the large, slope, reliability;
  line-free raw total MAE and bias on all D1-vs-D1 games; by sample bucket and month (descriptive).
- Support rule: "worth a forward test" only if on 2025-26 the selected variant's paired MAE difference against
  v6 has a 95% upper bound below zero, its MAE point difference against the walk-forward v6.1 level is below
  zero, and its over/under log loss under v6's SD is not worse than v6 by point estimate.

## NCAAB-6 design

- Games: every D1-vs-D1 game (as-of conference map), lined or not; non-D1 opponents excluded. Raw probability =
  P(margin >= 1) from v7's Student-t(8) margin, clipped to 0.0001..0.9999, from the tracked A_ml_w0 files
  (2022-23 and 2023-24 use leave-one-season-out v7; the other seasons use the served constants, which were
  fitted on 2022-23 and 2023-24 and so are not point in time for the backcast).
- Maps (five arms): raw; slope on the logit; home-site intercept plus slope; intercept plus slope (Platt);
  isotonic (output clipped to 0.001..0.999).
- Fit: for season S, all earlier seasons: 2015-16..2019-20, 2021-22 and dev seasons before S. 2014-15 is left
  out (outcomes only in a converted third-party cache). Sensitivity, not selectable: fit on 2022-23 on only.
- Selection: lowest pooled log loss, 2022-23..2024-25 walk-forward; within 0.0001 the earlier entry of
  `lm_ml.MAPS`. The selected map is read on 2025-26; if raw wins, the best non-raw map is read and labelled
  not selected.
- Reported: log loss, Brier, calibration in the large, slope, intercept, 10-bin ECE, reliability by home
  probability and by favourite probability, winner correct; by games played and venue (descriptive).
- Support rule: "worth a forward test" only if the selected map is not raw, its 2025-26 paired log loss
  difference against raw has a 95% upper bound below zero and its Brier point difference is below zero.
- Not covered: the live v7m calibrator, which is fitted on 2026-27 picks and is not opened.

## Intervals and reads

Paired differences, percentile 95% intervals, 5,000 resamples of whole ET game days, seed 20261204; 7-day
blocks as a sensitivity because the trailing correction is serially dependent. No multiplicity adjustment.
`run.py final` refuses unless this file, the code and `select.json` are committed and unchanged, and refuses a
second read once `final.json` exists. Each attempt is appended to `read_log.jsonl`.

## Amendment 1 (2026-12-04, after the 2022-23..2024-25 selection, before any 2025-26 outcome was scored)

Reading the selection result led to the served formula: raw = P(margin > 0.5), and the away side gets
1 - raw, so the whole mass between -0.5 and 0.5 (a tie, which cannot happen) goes to the away side. An even
neutral game is priced 48.3% home against 51.7% away. One reference arm with no fitted parameter is added to
NCAAB-6: `symmetric` = a / (a + b), a = P(margin > 0.5), b = P(margin < -0.5), same t(8), same clip. It is not
in `lm_ml.MAPS`: selection, the tie-break and the support rule are unchanged, and the selected map stays the
one read. Added pairs: symmetric against raw, and each map against symmetric. Because the arm was suggested by
earlier-season results, treat it as post-selection on those seasons.

