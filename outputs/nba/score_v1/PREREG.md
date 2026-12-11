# NBA own score forecast v1: pre-registration

Written 2026-12-07 about 04:20 ET, before any model below was fitted. Operator request in chat the
same night: build a better forecast, and give it real weight once it predicts final scores as well
as the line or better. This supersedes the 2026-11-28 rule against out-predicting the line for this
one study only. Research only: no ledger, champion, config, buyer or scheduled task is touched.

## Targets and inputs

- Margin (home minus away) and total points, separately.
- Inputs are our own pregame features only. No line, price or market-derived feature enters a model.
- Margin rows: `outputs/nba/ml_v13/dataset_cache.pkl` (`pure` features).
- Total rows: `outputs/nba/total_v14/dataset_cache.json` (`feat` plus its structural forecasts).

## Splits

- Fit: before 2025-11-03 only.
- Choose: 2025-11-03 to 2026-02-22 only.
- Development check, not blind (earlier studies read these games): 2026-02-23 to the end of 2025-26
  (margin only), and 2026-27 games tipping before 2026-12-04T00:00Z.
- No game from 2026-12-04 on is scored here (injury side test A2 is sealed).

## Candidates (fixed)

1. `ridge`: standardised ridge, penalty chosen by time-series folds inside the fit window.
2. `hgbr`: histogram gradient boosting, max depth 3, learning rate 0.03, 300 rounds,
   40 samples per leaf.
3. `mean_rh`: average of 1 and 2.
4. `mean_rhp`: average of 1, 2 and the current player forecast (`m_v10` / `v10_avail`).

The winner per target is the lowest mean absolute error on the choose window. Reported for it, the
current player forecast and the line: mean absolute error, RMSE, bias (predicted minus actual).
Also reported, descriptive only: the weight w in `line + w * (forecast - line)` fitted on the
choose window.

## Forward rule for real weight

- The winner's fitted parameters are frozen after this study.
- Games: regular-season tips from 2026-12-08T00:00Z. Scored by replay with pregame inputs only.
- One read, never before the A2 read, with at least 400 games.
- Pass, per target: the forecast's mean absolute error minus the line's, on the same games, is zero
  or below. RMSE, bias and a 95% interval by game date are reported beside it.
- The line is the sportsbook consensus used by the serving anchor at decision time.
- A pass does not change anything by itself. Weight moves only through
  `model_promotion promote` with the operator's yes.

## Addendum 2026-12-07 about 04:22 ET: result, after a code review

Five changes were made after a first run was seen. The review found no leak.

1. Margin "current player forecast" was the raw strength gap (no home court). It is now the fitted
   `nba-player-v10` margin. This also changes input 4 of `mean_rhp`.
2. 2026-27 lines were mostly openers. They are now the close, else the latest pre-tip consensus,
   matching the earlier windows.
3. Ridge penalty folds are now in date order and the penalty grid reaches 30000 (margin picks the top).
4. No blend figure is reported on the window the weight was fitted on.
5. The 2026-27 cutoff now excludes all games dated 12-03 ET; the first run let that day through, and
   its evening tips belong to the sealed A2 cohort.

Also: the v9-1 total inputs use a baseline length that was tuned on the choose window.

Corrections to the header above, which is left as written: the file was created at 04:13 ET, not 04:20.
"Supersedes the 2026-11-28 rule" is my reading, not the operator's words: they replied "FIX BUG AND DO
THIS" to "the fix is a better forecast; once it predicts final scores as well as the line or better, it
should get real weight". The serving spread and total champions price from the line, so the comparison
is also ROADMAP 4A's rule (more accurate than the serving champion on the same games).

Reading the table: the late 2025-26 "New" figure is `mean_rh`, not the margin winner `mean_rhp`, because
the player layer has no rows there. "Not better than the current one" means not separable: margin is
nominally lower by 0.01 and 0.02 with intervals spanning zero. Where there is no archived close, the
2026-27 line is the price-adjusted pre-tip consensus mean.

Mean absolute error, points (new / current player forecast / line):

| Target | Window | n | New | Current | Line | New minus line, 95% interval |
|---|---|---|---|---|---|---|
| margin | choose | 759 | 10.98 | 10.99 | 10.83 | -0.01 to +0.31 |
| margin | late 2025-26 | 466 | 11.47 | none | 11.09 | +0.14 to +0.61 |
| margin | 2026-27 to 12-02 | 292 | 10.98 | 11.00 | 10.90 | -0.13 to +0.27 |
| total | choose | 759 | 14.99 | 15.10 | 14.56 | +0.17 to +0.69 |
| total | 2026-27 to 12-02 | 292 | 15.09 | 15.00 | 14.17 | +0.56 to +1.28 |

Neither new forecast is better than the current one, and neither matches the line. Nothing gets weight.
No forward test is entered in `docs/research/sealed_tests.md` and no scorer was built; the forward rule
above is the bar for the next candidate. Frozen files (local, not in git): margin sha256 ef1dafc66d1e,
total 3811eb7406ec.
