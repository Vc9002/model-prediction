# NBA injury side test: pre-registration

Written 2026-12-03, before any game of this cohort had tipped. Research only: nothing here touches
a ledger, a Main or Flat row, `config/production.yaml`, a champion, the auto-buyer, a served price
or a scheduled task. This is a separate registration from
`outputs/nba/v10_forward/PREREG_FORWARD.md`, which is unchanged. Operator approval: 2026-12-03.

Amended 2026-12-03 after an independent code review, before any game of this cohort had tipped:
what x contains, the tip rule, the verdict order and the missing-score rule.

## Question

Is the `nba-anchor-v10` number (the consensus line, lambda 0) more accurate when half of the
player model's injury adjustment is added to it?

## What had already been seen

Exploratory looks, none of which counts here:

- 73 games of this season through 2026-12-02 (record nearest tip): mean error changed by -0.035
  margin and -0.028 total with half the adjustment; interval for the full adjustment crossed zero.
  Correlation of the adjustment with what the line missed: +0.155 margin, +0.115 total.
- 2016-23 history, line 60 minutes before tip: correlation +0.085 margin, +0.014 total; against
  the closing line +0.039 and -0.025.

## Inputs and decision record

- Source: `<runtime>/research/nba_v10_forward/player_log.jsonl`, written by the pre-tip worker.
- Player artifact hash must be
  `945d35a72f2f861bd720edc039df480c30ca0574a39120e46743aa1731a246d0`; other records are excluded.
- Tip: the earlier of `event_start_utc` of the game's latest-observed record and the start in the
  game history. A game whose history start is more than 12 hours after that logged start was
  postponed and never logged for its new date: it is excluded (`RESCHEDULED`).
- A record is usable when it has no record or variant reason, finite `avail` and `exavail` margin
  and total, and a consensus mean for both spread and total.
- Primary decision record: the latest usable record observed 30 to 120 minutes before tip (about
  when the buyer acts). Secondary, descriptive only: the latest usable record observed more than 0
  and at most 120 minutes before tip.
- L = the record's consensus mean (spread in home-minus-away margin, total in points).
  x = `avail` - `exavail` from the same record. H = L + 0.5 x. The 0.5 is fixed.
- x is called the injury adjustment, but the two variants have separately fitted coefficients, so
  x also carries that refit difference (on a total, a few tenths of a point even with nobody
  listed). It is the same quantity the earlier looks measured. A bias or error change is not all
  injuries.

## Cohort and the one read

- Games tipping at or after 2026-12-04T00:00:00Z. No earlier game counts.
- Sample: the first 850 games, in tip order, with a primary record and a final score. The read
  waits while an earlier game with a primary record is unscored and tipped less than 72 hours ago.
- If 850 are not reached, the read happens on or after 2027-05-01T00:00:00Z on all games that tipped
  before then; with fewer than 200 the verdict is INSUFFICIENT.
- Missing scores: the daily job ingests only yesterday and today. Games with a primary record and
  no score 72 hours after tip are counted, with their dates, in every run; backfill them with
  `PYTHONPATH=src .venv/Scripts/python.exe -m model_prediction.cli ingest --sport nba --date D`.
  With more than 10 of them inside the sample, nothing is read. Up to 10 (postponements) are left
  out.
- Read once. Before it, the scorer reports counts and exclusion reasons only, no error figure. The
  first result is written to `result.json` (commit it) with the commits of this file and of the
  scorer, both of which must be clean, and is not recomputed. A look the operator asks for
  earlier is logged here as descriptive and does not change the read.

## Statistics

Intervals: percentile bootstrap resampling ET game dates, 10,000 draws, seed 20261203.

- Primary, margin: OLS slope (with intercept) of (actual margin - L) on x. One-sided: the 5th
  percentile of the bootstrap slope must be above 0.
- Margin accuracy: mean absolute error of L and of H, their paired difference with a 95% interval,
  bias, winner-correct rate and how often each is closer.
- Total: the same figures, descriptive, no verdict.

Margin verdict, the first that applies:

- WORSE: the 95% interval of (error of H - error of L) is entirely above 0.
- PASS: the slope condition holds and the mean error of H is not above that of L.
- DIRECTION_ONLY: the slope condition holds but H does not reduce the mean error.
- NO_EVIDENCE: otherwise.

## What this test can and cannot show

At 850 games the slope test has about 80% power for a true correlation of 0.085 and about 40% for
0.05. The error difference itself is too small to settle: with the spread seen on 73 games, 850
games detect about 0.08 points of margin error (0.06 total) at 80% power, while the effect seen so
far is about 0.035. NO_EVIDENCE therefore does not show that the adjustment is useless.

A PASS is a reason to propose a model change with its own validation and an operator decision. It
promotes nothing by itself.

## Run

    MODEL_PREDICTION_RUNTIME_ROOT=E:/model-prediction-runtime \
    .venv/Scripts/python.exe scripts/nba_research/injury_side/report.py

## Descriptive looks requested by operator

- **2026-12-05 (operator-requested look at `2026-12-04` ET games `401909450` and `401909451`)**: Scored `nba-anchor-v11-spread`, `nba-anchor-v11-total`, and descriptive `L + 0.5 * (avail - exavail)` against final scores for those 2 games (`401909450` PHI@ATL 98-107, margin `+9`, total `205`; `401909451` SAS@DAL 129-122, margin `-7`, total `251`). Descriptive only; does not alter the cohort, frozen spec, or the single A2 read.
