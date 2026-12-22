# Independent check of the final read, nba-joint-v1

Written 2026-12-21. **All six verdicts against the champions and all three against the anchor are confirmed.**
No calculation error was found in `final.json` or the verdict tables. `RESULTS.md` has two sentences and one
standard error to correct, and several near-limit results it should mention.

## What was recomputed

A separate script, importing nothing from the study code, read `final_rows.csv.gz` (1,550 games) and rebuilt
the losses, paired differences, months, seasons, groups, moneyline slope, calibration error, ladder, bias and
rules 1-7. Outcomes were rebuilt from the scores. Intervals use 10,000 resamples of whole ET dates with a
different seed from the study's 5,000. The final window was not reloaded and `run_final` was not run.

The point figures compared with `final.json` (differences, seasons, months, ladder, bias, calibration error,
rules 5 and 6) agree to within 4e-15. The moneyline slope agrees to six decimals.

## Against the champions

Candidate minus champion, lower is better. Brackets are 95% intervals; p is after the Holm correction.

| Forecast | Market | Games | Change | My interval | Reported interval | My p | Reported p | Rules failed | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| Main | Moneyline Brier | 1,550 | -0.0042 | -0.0075, -0.0010 | -0.0076, -0.0009 | 0.025 | 0.026 | none | Pass, confirmed |
| Main | Margin MAE | 1,550 | -0.129 | -0.251, -0.009 | -0.251, -0.015 | 0.032 | 0.026 | none | Pass, confirmed |
| Main | Total MAE | 1,439 | -0.573 | -0.761, -0.378 | -0.757, -0.379 | 0.0003 | 0.0006 | none | Pass, confirmed |
| Own | Moneyline Brier | 1,550 | -0.0023 | -0.0054, 0.0007 | -0.0054, 0.0007 | 0.27 | 0.26 | 1 | Fail, confirmed |
| Own | Margin MAE | 1,550 | -0.046 | -0.154, 0.059 | -0.154, 0.056 | 0.40 | 0.36 | 1, 2, 5, 7 | Fail, confirmed |
| Own | Total MAE | 1,439 | -0.375 | -0.555, -0.201 | -0.555, -0.198 | 0.0006 | 0.0006 | 5 | Fail, confirmed |

| Rule, main forecast | Limit | Moneyline | Margin | Total |
|---|---|---|---|---|
| 2: months better (60+ games) | 6 of 8 | 7 | **6** | 8 |
| 2: change in 2025-26 / 2026-27 | both below 0 | -0.0054 / **-0.00003** | -0.138 / -0.097 | -0.579 / -0.547 |
| 3: slope interval, or largest ladder gap | contains 1 / 3 pp | 0.89 to 1.15 | 1.4 pp | 1.9 pp |
| 4: bias | 1.0 / 1.5 | n/a | -0.32 | 0.14 |
| 5: cover or over Brier change | +0.001 | n/a | **+0.00092** | +0.0005 |
| 6: change against the line | 0.001 / 0.05 / 0.07 | -0.0002 | +0.015 | -0.007 |
| 7: groups of 150+ clearly worse | none | 0 of 24 | 0 of 24 | 0 of 24 |

Bold marks a result at or near its limit.

## Against the anchor and the line

| Forecast and market | Games against the anchor | Change against the anchor | Change against the line |
|---|---|---|---|
| Main moneyline | 1,547 | -0.0006 (-0.0014, 0.0002) | -0.0002 (-0.0007, 0.0003) |
| Main margin | 1,547 | +0.004 (-0.014, 0.022) | +0.015 (-0.020, 0.051) |
| Main total | 1,546 | +0.004 (-0.018, 0.024) | -0.007 (-0.042, 0.025) |
| Own moneyline | 1,547 | +0.0013 (-0.0014, 0.0041) | +0.0017 (-0.0009, 0.0043) |
| Own margin | 1,547 | +0.087 (-0.010, 0.186) | +0.097 (-0.001, 0.196) |
| Own total | 1,546 | +0.207 (0.075, 0.341) | +0.196 (0.058, 0.334) |

"Equal to the anchor" is confirmed for the main forecast in all three. "Adds" also needed a clear gain on
2021-23, and the figures stored with the choice show none in any market (read, not recomputed). The own view is
clearly less accurate than both the anchor and the line on totals. On 1,543 shared games the winner rate is 68.3% for the main
forecast and 69.7% for the champion, as reported. That gap is not clear of zero (-1.4 points, -2.7 to +0.1).

## Findings, most serious first

1. **`RESULTS.md` is wrong that the champions do not use the line.** It is true of their point forecasts and
   the moneyline and cover chances. It is false for the total champion's over chance, which is 80% the
   60-minute quote (`PLAN.md` amendment 20). That chance is what the own total view was judged against when it
   failed rule 5, its only failed rule. Against the champion's line-free version, on the same 1,435 games, the
   own view's over Brier is 0.0022 better, not 0.0053 worse (-0.0057 to 0.0010, not clear of zero). The Fail
   stands under the binding rule, but it does not show weaker line-free modelling.
   Neither line-free chance is good: 0.254 and 0.257, both worse than the 0.250 of always saying 50%.
2. **"The gain over the champions comes with seeing the line" is overstated for totals.** The own view, which
   does not see today's line, already has 0.375 of the 0.573 gain.
3. **The spread and moneyline passes are fragile.** `RESULTS.md` names one close rule; there are more.
   - Margin rule 2 is exactly at its limit: one more losing month would fail it.
   - Margin rule 1 is clear, but its upper bound moves with the resampling seed: -0.009 here, -0.015 reported.
   - Margin rule 5 passes by 0.00008, and its interval (-0.0007 to 0.0026) reaches past the limit.
   - The moneyline shows no gain in 2026-27: -0.00003 over 322 games. Removing the single most favourable game
     turns it positive, which would fail rule 2.
   - From 2025-11-03 to 2026-02-22 alone (762 games), neither gain is clear of zero: moneyline -0.0023 (-0.0069
     to 0.0023), margin -0.063 (-0.219 to 0.090). Totals are clear both before and after that date.
4. **The total standard error at 500 games should be 0.164, not 0.170.** The reported value scales from 1,550
   games instead of 1,439. The other two (0.0030 and 0.106) are right, and no answer in that table changes.
5. **Minor.** `RESULTS.md` leaves out that the own margin view also failed rule 2 (5 of 8 months). The moneyline
   gain (0.0042) is below the range the plan predicted (0.005 to 0.010), so "the plan predicted this" holds for
   direction only.

## Checked and clean

- **`DEVIATIONS.md` is true.** `total_v14/REPORT.md` gives `base_4layer` 15.161 and `v14_blend` 15.100. The
  served code computes 0.20/0.35/0.30/0.15 (`nba_total_v14.py:1281`). That formula on the original cache matches
  the champion rows on all 759 games, and on 292 games of 2026-27.
- **Commit `8740ca64`** changes only that constant and its comment, and adds the note. It precedes `856ac4df`
  by 44 seconds. The scored rows, plan, choice and read log are unchanged since `a92e1e3f`.
- **Champion rows are out of sample for fitting.** All three were fitted on games before 2025-11-03. Games to
  2026-02-22 were their validation period, which if anything favours the champions.
- **Champion total error** on the first 759 games is 15.1607, recomputed from the rows.
- **Signs.** Every margin and total forecast correlates positively with the result, and every ladder step,
  including those 8 and 12 points out, is within 2.2 points of the observed rate.
- **One frozen version.** All rows carry one parameter checksum, the one recorded in `frozen_final.json`.
- **Not registered.** No file under `config/` or `src/` names this study.
- **Missing champion totals:** 111 games, 77 of them playoffs. Both sides are scored on the same games.
- **Price timing.** No quote is later than its decision time. Some are old: 138 total quotes are over an hour
  old, the oldest about 20 hours. With only games whose quotes are all under an hour old, all three gains hold.
- **Player-input timing.** The 10 affected games are confirmed. Without them all three gains hold.

## Not checked

- Whether the inputs behind the rows (ratings, injuries, trades, champion features) were built correctly. The
  forecasts were taken as stored. Price timing was checked from stored quote ages and the code, not raw trades.
- That nothing was bought: the ledgers were not opened.
- That no candidate figure was seen before the constant was corrected. The commit order fits that account but
  cannot prove it.
