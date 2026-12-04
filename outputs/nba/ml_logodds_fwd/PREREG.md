# NBA moneyline log-odds Elo forward test: pre-registration

Written 2026-12-03, about 20:00 ET, before any game of this cohort had tipped. Roadmap item N1
(`docs/research/roadmap_brainstorm_261203.md` 2.1). Research only: nothing here touches a ledger, a
Main or Flat row, `config/`, a champion, the auto-buyer, a served price or a scheduled task. The
commit that adds this file and the scorer is the evidence of the freeze; it has to predate the first
cohort tip.

## Question

Does `C0_ELO` (log-odds Elo) predict NBA home wins with a lower log loss than the champion
`nba-elo-trend-lr-v5` on the same games? Accuracy only: no market price, quote or profit enters
anything.

## The two models, frozen

Spec hash (sha256, as canonical JSON, of the candidate, champion, Elo settings, history start,
population window, read trigger and minima, bootstrap settings and missing-game constants):
`96ad6247d3a051e4473746ff0c584fe5a23553b4f5fc2e899a18b2f58b09824e`

**Elo, shared by both.** K 20, home advantage 70, offseason regression 0.35 after a gap of more than
90 days, margin-of-victory scaling as in `features/elo_ratings.py`, every team at 1500 at the start of
the stored history on 2024-01-01 (games before that date are ignored even if backfilled).

**Candidate `C0_ELO`.** `P(home wins) = 1 / (1 + exp(-z))` with

    z = -0.1489597899 + 0.7944126764 * elo_logit_probability

`elo_logit_probability` is the log-odds of the Elo home-win probability, clamped at 1e-6.

How it was fitted: the 2026-11-29 study's own construction
(`docs/research/nba-moneyline-accuracy-2026-11-29.md`), rebuilt on 2026-12-03 from the live game
store with `validation.build_walk_forward_rows`. Logistic regression (scikit-learn defaults, C = 1,
lbfgs) on the one feature, standardised on the training rows and converted back, rounded to ten
decimals. Training rows: 2,104 games dated 2024-01-08 to 2025-06-22 (ET), which is v5's own
coefficient-fit window. Nothing after that date entered the coefficients. They were deliberately not
refitted on later games: a refit would be a model nobody has evaluated.

**Champion `nba-elo-trend-lr-v5`** (artifact hash
`4f4ad2d7dce2b4413a6956432457139a0c9ee122e361d45badb0549ab2723340`):

    z = -1.9376121604 + 3.6045522931 * elo_probability
        - 0.0017739393 * trend_gap - 0.0114561272 * defensive_trend_gap

The comparison stays against these numbers even if the NBA moneyline champion changes during the
season.

**Reproduction at the freeze** (games to 2026-11-28 only; 3,712 rows, split 2,104 / 856 / 752):

| Window | Model | Winner-correct | Brier | Log loss |
|---|---|---|---|---|
| Validation (856) | v5 | 63.8% | 0.223204 | 0.636889 |
| Validation (856) | C0_ELO | 63.7% | 0.222290 | 0.634846 |
| Locked holdout (752) | v5 | 70.5% | 0.193904 | 0.572916 |
| Locked holdout (752) | C0_ELO | 70.7% | 0.192547 | 0.567764 |

These match the study's tables. Holdout C0 minus v5: Brier -0.00136 (-0.00255 to -0.00010), log loss
-0.00515 (-0.00880 to -0.00116), study's bootstrap. v5's recorded holdout to 2026-11-11 also
reproduces (636 games, 71.9%, 0.1889, 0.5619). No game dated 2026-12-03 or later was scored while
building this test.

## What had already been seen

- C0_ELO's validation and locked-holdout figures above (through 2026-11-28). The holdout was not
  blind for the log-odds family, C0 was one of ten candidates, its validation interval includes zero,
  and neither holdout metric survives the study's ten-test correction at 99.5%. The 0.0052 log-loss
  gain is therefore likely overstated.
- v5's own settled results through 2026-12-02, in the study, the accuracy scorecard and the ledger.
- C0_ELO has not been scored on any game after 2026-11-28.

## Point in time

A game's features are built from games of earlier ET dates only (the serving cut; stricter than
"finished before its tip"). Both models are replayed from the stored history as it stands at the
read, with the listed home team given home advantage on every game. Serving v5 uses a venue-neutral
Elo on games flagged neutral-site, and may have run on a history that was then incomplete, so on such
games the replayed v5 can differ from the served number. Both models are treated alike here.

## Population and exclusions

- NBA games with a stored final, `season_type` `regular-season`, `season_year` 2027, tipping at or
  after 2026-12-04T12:00:00Z and before 2027-04-13T00:00:00Z (the stored ESPN calendar's last
  regular-season date is 2027-04-11 ET). The start is 12:00Z, not 00:00Z, so that no game of the
  2026-12-03 slate, whose result could exist at the freeze, is included.
- Every such game counts, whether or not any ledger logged it. No minimum-history, confidence or
  price filter. That includes the NBA Cup championship, which the feed labels regular-season with
  competition type CC, although it does not count in the standings.
- Excluded, and counted by reason: all-star and exhibition games; play-in and playoff games; another
  season year; an unknown season label; postponed or canceled games with no final. A postponed game
  played later inside the window counts on its new date. Preseason games never enter the history.
- A "final" with a 0 or level score is not a final.

## Read trigger

One read, at the first of:

1. 820 population games with a final: the sample is the first 820 in tip order (ties by event id).
2. On or after 2027-04-16T00:00:00Z (72 hours after the window closes), if 820 were not reached: all
   population games in the window. With fewer than 600 games or fewer than 15 game dates the verdict
   is INSUFFICIENT, no figure is reported, and the read is spent.

**Where 820 comes from.** The study's holdout interval for the log-loss difference (half-width 0.0038
on 752 games, whole dates resampled) implies a per-game standard deviation of 0.053, and
`n = (2.8 x 0.053 / 0.0052)^2` = about 820 for 80% power at a two-sided 95% level. That is a floor.
The plain per-game standard deviation of the same difference is 0.061 on the holdout and 0.059 on
validation; at 0.061 the power at 820 games is about 68%. If the true gain is the validation figure
(0.0020), power is about 20%. At 600 games the 80%-power detectable gain is about 0.0061 (at sd
0.053). About 905 regular-season games remain for this window (1,230 less 322 stored through
12-02, less the 12-03 slate), so 820 should fall near the end of the season.

**Missing games.** Every earlier game feeds both models' ratings. Each ET date from 2026-10-20 must
have a readable raw scoreboard file, and every game it lists (other than preseason, all-star,
exhibition, postponed or canceled) must have a stored final, up to the sample's last date. While one
is missing nothing is read. Before a read trigger is reached the status stays COLLECTING and the
overdue fields (`history_games_missing_overdue`, `overdue_dates`, `missing_scoreboard_dates`) are
the signal; once a trigger is reached the report says COLLECTING for 72 hours after the missing game,
then BLOCKED_MISSING_GAMES with the dates. Backfill with
`PYTHONPATH=src .venv/Scripts/python.exe -m model_prediction.cli ingest --sport nba --date D`.
There is no tolerance. A gap that ingest cannot repair (a bad row already stored, since ingest never
rewrites one, or a listing that never resolves) keeps the test blocked until an amendment is dated and
logged here.
A file that lists no games is taken at its word and does not block, and ingest does not refetch a past
date whose file is empty. Every report lists such dates up to today: run the report before the trigger
can be reached and check them. Fewer than 3,750 stored games dated 2026-12-02 or earlier (3,803 at the freeze) blocks the
report as a truncated history.

## Verdict

Primary and only verdict statistic: the mean over sample games of (log loss of C0_ELO - log loss of
v5), probabilities clamped at 1e-6. Interval: percentile 95% bootstrap resampling whole ET dates,
10,000 draws, seed 20261203.

- **C0_BETTER**: the interval is entirely below 0.
- **C0_WORSE**: the interval is entirely above 0.
- **NOT_CONFIRMED**: otherwise.
- **INSUFFICIENT**: under the minimum at the end-date read.

Descriptive only, no verdict: Brier and winner-correct rate of both models and their paired
differences with the same kind of interval. At 820 games the Brier difference is not expected to
resolve (the roadmap's arithmetic asks for about 1,225).

## What may be seen before the read

Counts, dates and exclusion reasons only: games with and without a final, missing and empty
scoreboard dates, history size, the spec hash. The scorer computes no probability before the read.
No probability, outcome, error figure or winner rate for this cohort.

Other work will look at the same games: the accuracy scorecard reports the served v5, and the study's
forward rule (its section 8.5, from 400 games after 2026-11-28) replays v5 against
`nba-elo-logit-v11` and `nba-elo-topband-v5.1`. v11 is a close relative of C0_ELO. Those reads are
separate, leave this registration unchanged, and must not be used to move this candidate, trigger,
population or verdict. Any score of C0_ELO itself on cohort games before the read has to be logged in
this file.

## At the read

- The scorer first reruns both models on a fixed synthetic history built into it. If the numbers
  differ from the frozen ones, the code has drifted: BLOCKED_CODE_DRIFT, nothing is read. The block
  clears by restoring the feature code's behaviour, or by an amendment dated and logged here that
  re-pins those numbers after showing that the 752-game holdout figures above (games through
  2026-11-28 only) still reproduce under the new code.
- It records `history_reproduces_study_holdout`: whether the stored history still reproduces the
  752-game holdout figures above. `false` means history or code was revised since the freeze (a
  governed backfill can do that); it is reported with the result and does not block it.
- The result is written once to `result.json`, with the commits of this file and of the scorer (both
  must be committed and clean), the spec hash and a hash of the sample (an INSUFFICIENT result records
  only the sample's size and number of dates). Commit it. It is never recomputed: the scorer also
  refuses if any branch already holds a commit of `result.json`, or if this file no longer carries the
  scorer's spec hash.

## After the read

- C0_BETTER is a reason to propose an NBA moneyline change. It promotes nothing: serving would need
  an artifact, the validation contract in `docs/ARCHITECTURE.md` and the operator's explicit
  approval through `model_promotion promote`.
- C0_WORSE or NOT_CONFIRMED: v5 stays and the C0_ELO lead is recorded as not confirmed. No extension,
  no second read, no re-cut of this sample in search of a pass.
- INSUFFICIENT: nothing is concluded.

## Run

From the live checkout (it holds `data/`), once these files are committed there:

    .venv/Scripts/python.exe scripts/nba_research/ml_logodds_fwd/report.py

Nothing schedules it.
