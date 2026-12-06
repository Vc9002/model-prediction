# NCAAB-3 pin: re-judge two set-aside candidates (and row 13) on result accuracy

Written 2026-12-04, before any number of this study was computed. Research only. Roadmap 4A, NCAAB-3.

**What the writer already knew.** The deltas of all three candidates are published
(`outputs/ncaab/research_261120/`, `outputs/ncaab/feature_lab_261127/`,
`outputs/ncaab/ncaab_improvement_phase1_261127.md`, `docs/DEBUG.md`): P2 margin RMSE -0.025 and winner log
loss -0.0010; P1 confirmation RMSE -0.010; J1 holdout margin MAE -0.066, RMSE 11.453 to 11.353. Every window
below has been read before. The rule here was therefore **not** written blind, and every verdict is
provisional until a forward test.

## Candidates, exactly as previously defined (nothing refit, nothing tuned)

| id | definition | predictions used |
|---|---|---|
| P2 returning production | v7 mean + max(0, 1 - games/10) x (c1 dR + c2 dG), OLS, leave one season out over 2023-2026 (addendum v4) | stored `P2_returning_production_early.jsonl` |
| P1 availability (row 13) | v7 mean + b1 dA + b2 dL; same folds; confirmation 2018-2020 and 2022 with the pooled 2023-2026 coefficients (addendum v5) | stored `P1_player_availability.jsonl` and `confirmation_v5_preds.jsonl` |
| J1 joint ridge | ridge, alpha 10, grid `single`, all retained N-group spread columns, fit on cohort dates before 2023-12-18 (rule sha `58833750...`, amendment A1) | refit from the pinned `library.parquet` with `evaluate.py`'s own functions; deterministic |

No walk-forward (expanding window) refit is done: it would be a new object. No study script that writes a
read log or an output is called.

## Data

Prior seasons only, through 2025-26. Season 2027 and Eastern dates from 2026-07-01 are refused by the
existing loaders before a score field is used. Files are read from `E:\MP` and checked by sha256:
the protocol 261120 pinned inputs (`grader.verify_pinned_inputs`), the library
(`bbca9a5dd909ad6afdfa8968896a322cf931c307ba3a65444f33380fd5eb012b`), the stored prediction files (LF
sha256 for the two development files against their `.meta.json`; byte sha256
`70c6248e69ae31ebdf0c3e490c59c171c3e23ab7b5c7e66642b0ca740f376173` for the confirmation file). Confirmation
outcomes come from the two research scoreboard archives through `evaluate.load_outcomes`.

## Windows

| candidate | primary window(s) | games |
|---|---|---|
| P2 | development 2023-2026, **all** D1-vs-D1 games (lined or not) | the stored file's rows with a final |
| P1 | development 2023-2026 and confirmation 2018-2020 + 2022, each on all D1-vs-D1 games | same |
| J1 | chronological holdout, dates from 2025-02-09 to the end of 2025-26; library rows only (the library holds lined games only and is not rebuilt; unlined D1 games left out are counted) | library rows |

Like-for-like row (secondary): all three on J1's holdout games. P1 and P2 coefficients there come from other
seasons including later ones; J1's is chronological.

## Comparator

Raw served v7: `grader.baseline_predictions(...)["v7_served"]` for 2023-2026; `mu_v7` of the confirmation file
for 2018-2022; the library's `served_mu_margin` for J1 (must equal the former on shared games). Same scale and
t(8) distribution in both arms. J1 is also shown against v7 plus its train-window mean residual (the baseline
its published numbers use).

## Metrics (candidate minus v7 on identical games; negative is better, except winner rate)

- Primary: margin MAE, margin RMSE, home-winner log loss and Brier. Winner probability is the serving v7m
  rule, `P(margin >= 1)` from the margin mean, in both arms.
- Secondary: the same winner metrics under the older 0.5 Elo blend (P2 and P1 as first submitted); winner
  rate; bias (actual minus predicted); mean home probability and logistic calibration slope; per season;
  games with fewer than 10 prior games against the rest; the share of games the candidate changes.
- Descriptive: J1 against P1 and against P2 on the like-for-like games.

## Uncertainty

Bootstrap that resamples whole game dates, 4,000 draws, seed 17, same draws for both arms. 95% two-sided
intervals, and 98.33% intervals (Bonferroni over three candidates). Earlier reads of the same windows are not
otherwise corrected for.

## Reproduction gates (a failure stops the run; no tuning to pass)

1. P2, 22,947 lined games: margin RMSE delta -0.02522 and blend moneyline log loss delta -0.00104
   (each within 0.00001).
2. P1 confirmation, lined games (n 20,826): margin RMSE delta -0.010280 (within 0.00001).
3. J1 holdout, spread rows (n 7,407): against v7 plus intercept, MAE improvement 0.066 (within 0.0005) and
   RMSE 11.453 to 11.353 (within 0.0005).

## Rule: "supported (provisional)"

On every primary window of the candidate, against raw served v7 (J1: also against v7 plus intercept):

1. margin RMSE delta 98.33% interval entirely below 0, and the MAE delta point below 0;
2. winner log loss delta 98.33% interval entirely below 0, and the Brier delta point below 0;
3. margin RMSE delta point below 0 in every season of the window.

Otherwise **partly supported** if 1 holds without the interval or season conditions on every primary window
(both points below 0), else **not supported**. Serving, promotion and registration are separate operator
decisions whatever the verdict.

## Which candidate gets the draft forward registration

Among "supported" candidates whose forward population could begin in 2026-27 (P2 acts only below 10 games
played and 2026-27 player rows are not held, so it cannot), the one with the largest margin RMSE gain on the
like-for-like games. If none is supported, no draft is written.

Sample size for the draft: from the date-bootstrap standard error of the margin MAE delta on the candidate's
primary window(s) (pooled), scaled by 1/sqrt(games), the number of games giving 80% power for a 95% two-sided
interval below 0 when the true effect is 75% of the measured one.
