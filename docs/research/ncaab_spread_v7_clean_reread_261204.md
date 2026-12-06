# Addendum: NCAAB spread v7 re-read, research ridge against the served model, 11-28 to 12-07

Written 2026-12-04. This registers the read that `docs/research/sealed_tests.md` section C calls "dated
but not pinned".

**Status: waiting for the operator's go-ahead.** Nothing runs it. If it is not approved, the file only
records what a read would have been. Nothing in this document or in the scorer's constants may change
after the read; a change before it needs a dated line here saying what changed and why.

## Question

On days no earlier phase had compared, is the research spread model (served v7 plus the `bc` ridge, spec
`scripts/ncaab_research/focus_261127/model_spec_261127.json`) more accurate against results than the
served `ncaab-spread-v7`?

## What has already been seen

- **11-27 is excluded.** The 11-28 full-cohort read published served against research spread v7 for it
  (46 games; `outputs/ncaab/ncaab_focus_261127.md`).
- Served v7 results on 11-28 to 12-03 have been reported (accuracy scorecard of 12-03, the 12-03
  calibration check and the 12-04 recorded-calibration work). The read is **not blind for the served
  model alone**.
- No document or script run found here compares the research model with served v7 on 11-28 or later; the
  focus daily report (`outputs/ncaab/focus_261127/daily_report.md`, last written 11-28 00:35) lists no
  scored day.
- The research model was built and frozen on 11-28 and is not changed here.

## Population (fixed)

- ET game dates 2026-11-28 through 2026-12-07 (ten dates).
- The full-cohort rule of the 11-28 read: per game, the earliest pre-tip served `ncaab-spread-v7` Flat
  spread row, **any quote provenance**, no quote-age, overround or edge filter; one row per ESPN game.
- The game has a completed local box and both teams are in the 2025-26 Division I set. Served rows lost
  before that (unmatched, or no completed box), non-Division-I games, rows without a research prediction
  and the ledger rows the rule sets aside are counted in the result.
- A score source holding a zero is ignored. A completed game left without a score is counted.
- **Change from the 11-28 read, made 2026-12-04 before this read:** a "Final" player box in which a side
  took no shot is an empty ESPN summary (four through 12-03). The shared history loader reads it as a
  0-0 game; this scorer leaves it out of the research history and counts it as a missing player box.
- Paired figures use the games the research model scores. Pushes count for margin error and are left out
  of the probability metrics.

## Metrics (fixed)

`fullcohort.acc_block` (unchanged since the 11-28 read): margin MAE, RMSE and bias; Brier, log loss and
hit rate at the served row's own line; paired differences with a 95% interval from resampling whole
dates (4,000 draws, seed 17). Served probabilities are recomputed from the stored mean and scale, as in
that read. Positive differences favour the research model. No other model or probability is computed
into the result.

## Decision rule (fixed)

One primary, so no multiplicity correction:

- fewer than ten dates with paired games: **INSUFFICIENT**;
- the margin MAE difference has its 95% interval above 0 and the Brier difference is not below 0:
  **RESEARCH_MORE_ACCURATE**;
- the margin MAE difference has its 95% interval below 0: **SERVED_MORE_ACCURATE**;
- anything else: **NOT_DISTINGUISHABLE**.

`RESEARCH_MORE_ACCURATE` leads to a recommendation for a walk-forward promotion study, nothing else.
Ten dates is a short window; a NOT_DISTINGUISHABLE result is expected unless the gain is large.

## Read

Once, from the live checkout `E:\MP` (the only one with the boxes), on or after 2026-12-08 ET, after the
daily job has stored the 12-07 boxes:

    .venv\Scripts\python.exe scripts\ncaab_research\focus_261127\spread_reread.py read

Before anything is scored or logged it refuses when: the date is early; a read is logged here or
committed on any branch; this file or anything under `scripts/ncaab_research`, `src/model_prediction` or
the two frozen fit files is uncommitted; the model spec or ridge artifact differs from its pin; more than
1% of the season's completed games (or 3 or more and over a quarter of one date) lack a usable player
box, which the research features are built from; a lost served game tipped within the last 14 hours; any date has
lost all its served games, or 3 or more and over a quarter; more than 3% of served games are lost
overall; more than 3% of completed games (or a whole date) lack a score; or any of the ten dates has no
game with both a research prediction and a score. A shortfall that can never be repaired needs a dated
change here before the read. The read log is then created before any figure exists. `status` prints the date count and whether the read has been taken, and
computes nothing from outcomes. Commit the result file and the read log.

## Contamination

- Totals are not read: the research total is the sealed W3 candidate.
- The V10 and other shadow spread probabilities are not computed into the result, so this does not spend
  the separate V10 calibration re-read.
- Running the focus `daily_report.py` over these dates also prints research-against-served spread
  accuracy (on its own, selective rows). Running it first makes this read a re-statement.
  Added 2026-12-04, after registration: the daily report now withholds research and shadow spread accuracy
  and spread bet records for 11-28..12-07 until this read's log exists. It has no override; if the read is
  declined, lifting that seal is a dated code change. This read's own rules are unchanged.
- The afternoon-versus-evening test (A3) scores some of the same games; this read reports no tip-time split.
