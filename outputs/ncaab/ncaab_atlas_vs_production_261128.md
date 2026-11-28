# ncaab-atlas vs the production NCAAB models: accuracy on the same games, 2026-11-28

> **Correction (2026-11-28, later):** three 11-27 rows (Northeastern @ Northwestern spread and total, Penn State @ Mississippi State spread) were scored here against 0-0 player-box "finals" with empty points. Win/loss and PnL are unaffected (0-0 gives the same result as the real 65-61 / 63-68 scores on those bets), but the Northwestern total inflated every model's total MAE by about 0.2. The corrected numbers are in `ncaab_atlas_fixed_261128.md`.

Written for Vincent. This compares accuracy only: how close each model's prediction came to the actual result. There
is no profit, no bet record and no market framing in it. Nothing served was changed.

## The answer

**Neither model is reliably more accurate than the other yet.** Atlas was a little closer on all three markets, by
amounts that are well inside the noise.

| Market | Games (dates) | Production model | Atlas | Verdict |
|---|---|---|---|---|
| Total | 608 (20) | total v6 off by 13.19 points on average | off by 13.03 | atlas better by 0.16 [-0.23, +0.55]: **NO-DIFFERENCE** |
| Spread (home margin) | 300 (7) | spread v7 off by 10.07 | off by 10.04 | atlas better by 0.03 [-0.19, +0.16]: **INSUFFICIENT-N** (7 dates; 10 needed) |
| Moneyline (who wins) | 123 (7) | v7m log-loss 0.667, picked the winner 56.1% | 0.654, 57.7% | atlas better by 0.013 [-0.023, +0.046]: **INSUFFICIENT-N** |

What these numbers mean:

- **What atlas actually predicts.** For totals and spreads, atlas's prediction is the posted line at the moment the
  production row was made. Adding the new pre-game factors did not change that (Part 1).
- **So this comparison is plainly** "how close was total v6 / spread v7 to the result" against "how close was the
  posted line to the result".
- **The posted line was a touch closer**, mostly because total v6 has been predicting too high: on average
  actual - prediction = -1.86 for v6 against -0.75 for atlas.
- **The total edge is almost all on the first day.** About 85% of atlas's small total advantage comes from 11-08,
  the first served day, when v6 was off by 17.1 points on average against 13.9. On the other 19 days the two are even
  (0.03 points apart).
- **Spread and moneyline cover only 7 game dates**, because spread v7 and moneyline v7m have rows only from 11-21. They
  need about 3 more dates before a verdict is allowed.
- **Every day here was already read** by earlier phases for the production models, so all of it is PROVISIONAL.
  Atlas itself had never been scored.

**Part 1, the new pre-game factors.** None of the factors improves prediction on prior seasons, so atlas is unchanged
(spec `f8e672e28ce1`). That means arm (c), "atlas without the new factors", is the same model as (b).

- **What was tested.** 13 factors per market (81 tests in all): rest and back-to-backs, travel and road trips,
  schedule density, previous-game player availability, early-season instability, recent form, tempo mismatch,
  neutral site and conference games.
- **Four tested places:** the line-anchored prediction, the SD, the engine-only fallback and the moneyline.
- **No factor moves the line-anchored base.** Not one improved total or margin error on prior seasons.
- **The few validation passes did not survive:**
  - travel in the spread engine-only fallback;
  - rest, recent-form and tempo in the moneyline.

  All of them failed the holdout check. About two false passes are expected by chance out of 81 tests.
- **Travel helped only the fallback,** and not significantly on the holdout (+0.002 points [-0.013, +0.016]).

## Accuracy table (same games, both models predicted every one)

| Metric | Total: v6 | Total: atlas | Spread: v7 | Spread: atlas | Moneyline: v7m | Moneyline: atlas |
|---|---|---|---|---|---|---|
| Games | 608 | 608 | 300 | 300 | 123 | 123 |
| Mean absolute error (points) | 13.19 | **13.03** | 10.07 | **10.04** | - | - |
| RMSE (points) | 17.49 | **17.25** | 12.59 | **12.43** | - | - |
| Bias (actual - prediction) | -1.86 | **-0.75** | **-0.76** | -0.99 | - | - |
| Winner-correct | - | - | **69.8%** (298) | 68.5% (298) | 56.1% | **57.7%** |
| Win log-loss / Brier | - | - | - | - | 0.667 / 0.239 | **0.654 / 0.235** |
| P(over / home covers the posted line): Brier | 0.254 | 0.250 | 0.251 | 0.250 | - | - |
| SD check: share inside its own 68% range (ideal 68%) | 75.8% (too wide) | **70.6%** | 62.3% (too narrow) | **64.7%** | - | - |
| SD check: share inside its own 95% range (ideal 95%) | 96.9% | **95.6%** | **95.0%** | 92.7% | - | - |
| Mean predictive negative log density (lower is better) | 4.295 | **4.265** | 3.967 | **3.945** | - | - |
| Average SD (points) | 19.2 | 17.1 | 10.7 | 11.6 | - | - |

**Moneyline calibration** (predicted vs observed win rate, in bins of 5 or more games):

| Model | Bin | Games | Predicted | Observed |
|---|---|---|---|---|
| v7m | 50-60% | 17 | 55.6% | 29.4% |
| v7m | 70-80% | 16 | 74.6% | 43.8% |
| Atlas | 50-60% | 29 | 57.3% | 44.8% |
| Atlas | 70-80% | 13 | 76.7% | 53.8% |

On 123 games both models overrate favourites, atlas a little less.

**Pre-registered family** (Holm, K = 3; CIs clustered by game date). A positive number means atlas was closer.

| Member | Atlas minus production [95% CI] | Holm p | Dates | Label |
|---|---|---|---|---|
| Total MAE | +0.157 [-0.227, +0.555] | 1.00 | 20 | NO-DIFFERENCE |
| Margin MAE | +0.029 [-0.192, +0.164] | 1.00 | 7 | INSUFFICIENT-N |
| Win log-loss | +0.013 [-0.023, +0.046] | 1.00 | 7 | INSUFFICIENT-N |

**Minimum detectable MAE difference** at 80% power, from the outcome-free 2025-26 daily spread:

| Market | MDE | Observed |
|---|---|---|
| Total | 0.59 points | 0.16 |
| Spread | 0.65 points | 0.03 |

Both observed gaps are far below what this sample can detect.

## Where atlas was better or worse, in plain words, with examples

**Total.**

- **Where atlas was better:** where v6 sat far from the posted total. This was mostly early in the season, when v6
  ran high. The posted total was closer.
- **Where atlas was worse:** where v6's higher number turned out right.

| Day | Game | Line | v6 | Actual | Closer |
|---|---|---|---|---|---|
| 11-08 | Saint Peter's @ NJIT | 131.5 | 142.5 | 106 | atlas by 11.0 |
| 11-08 | Idaho State @ Air Force | 160.5 | 151.1 | 171 | atlas by 9.4 |
| 11-08 | Merrimack @ UAlbany | 135.5 | 144.0 | 133 | atlas by 8.5 |
| 11-20 | Georgia State @ Jacksonville State | 136.5 | 145.4 | 159 | v6 by 8.9 |
| 11-12 | Oklahoma State @ Texas A&M | 178.5 | 170.3 | 157 | v6 by 8.2 |
| 11-25 | Pacific @ Jacksonville State | 133.5 | 141.4 | 159 | v6 by 7.9 |

**Spread.** In the table, the line is the expected home margin and positive means home favoured.

- **Where atlas was better:** games where v7 disagreed with the line by several points and the line was closer.
- **Where atlas was worse:** big-favourite games where v7's smaller margin was right.
- **Overall it is even** (10.07 vs 10.04).

| Day | Game | Line | v7 | Actual | Closer |
|---|---|---|---|---|---|
| 11-24 | BYU @ Ole Miss | +10.5 | -1.5 | +10 | atlas by 11.0 |
| 11-23 | UNC Greensboro @ Pepperdine | +10.5 | +5.0 | +27 | atlas by 5.5 |
| 11-24 | Lipscomb @ Auburn | +24.5 | +19.3 | +35 | atlas by 5.2 |
| 11-23 | Denver @ Kansas | +36.5 | +28.0 | +17 | v7 by 8.5 |
| 11-26 | San Diego State @ Maryland | +4.5 | -1.5 | -4 | v7 by 6.0 |
| 11-25 | Bellarmine @ Northern Kentucky | +6.5 | +1.4 | -14 | v7 by 5.0 |

**Moneyline** (probabilities are P(home win)).

- **Where atlas was better:** where v7m's margin went against the spread line and the line's favourite won.
- **Where atlas was worse:** where v7m had the right underdog.

| Day | Game | v7m | Atlas | Result | Better |
|---|---|---|---|---|---|
| 11-24 | BYU @ Ole Miss | 42.9% | 82.9% | home by 10 | atlas |
| 11-24 | Michigan @ Creighton | 14.9% | 27.6% | home by 26 | atlas |
| 11-24 | Kent State @ Wyoming | 87.5% | 78.0% | away by 3 | atlas |
| 11-26 | San Diego State @ Maryland | 42.7% | 66.1% | away by 4 | v7m |
| 11-23 | Georgia Southern @ Northern Kentucky | 45.5% | 63.0% | away by 5 | v7m |
| 11-26 | Utah State @ USC | 45.2% | 62.7% | away by 4 | v7m |

## Coverage: games each model skipped

| Market | Settled D1 games with a production row | No local final | Production skipped | Atlas skipped | Scored (both) |
|---|---|---|---|---|---|
| Total | 609 | 1 | 0 | 0 | 608 |
| Spread | 301 | 1 | 0 | 0 | 300 |
| Moneyline | 123 | 0 | 0 | 0 | 123 |

- **Rows outside the cohort.** 4 total, 2 spread and 0 moneyline production rows did not map to a settled D1 game,
  so they are not scored.
- **The moneyline cohort is small** (123 games): v7m has rows only from 11-21.
- **Engine-only fallback.** 3 moneyline games had no point-in-time spread line, so atlas used its engine-only
  fallback.

## How this was run (pre-registered, one read)

- **Pre-registration.** It was committed before any 2026-27 outcome was read: addendum `e29e6632c705`, in commits
  115045b1 and cc3baf82.
- **One correction made before the read.** The first pin (`5d9783b82210`) used an outcome shuffle within each date as
  its false-positive check.
  - A dry run on made-up outcomes showed that check flags 53% of differences, because the two models' predictions
    differ in spread.
  - It was replaced by a per-game random swap of the two models' predictions.
  - No real outcome had been read.
- **One logged read:** 2026-11-28 08:19Z, in `outputs/ncaab/total_261128/compare_read_log.jsonl`.
- **Null check, passed.**
  - With outcomes shuffled, both models' errors rose on every seed (the join is aligned).
  - With the two models' predictions swapped at random, 5% of seed x market tests came out Holm-significant; the stop
    line was 10%.
- **Part 1 factor search.**
  - Code: `scripts/ncaab_research/total_261128/fm_factors.py`.
  - Results: `outputs/ncaab/total_261128/factors_discovery.json` and `factors_confirmation.json`.
  - My call, made after seeing the validation passes: I required them to also clear the holdout with the same
    lower-bound gate. The check could only remove factors, never add them.
  - **DATA GAPS:**
    - dated pre-game injury reports (only previous-game availability is stored);
    - venue details beyond the travel and elevation proxies.
- **Full numbers:** `outputs/ncaab/total_261128/compare_result.json`, including by-day errors and the examples.
- **Commands:**

  ```
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_factors.py discover | confirm
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_compare.py build --allow-2027-history
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_compare.py pin
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_compare.py read --allow-2027-outcomes
  ```

  The read now refuses: it has already been logged for this addendum.

## What would settle it

**Spread and moneyline** become decidable once there are 10 game dates. At about 40 spread games a day that is
roughly 12-01 (the first read could add 11-28 onward).

**Totals** already have 20 dates. The detectable difference there is about 0.6 points, and the observed gap is 0.16.
Telling them apart would take several times more days, unless v6's high bias keeps growing.

**The forward check that does not reuse these days:** `fm_shadow_logger.py` logs atlas predictions before tip from
11-28. Scoring those rows later gives fresh, never-read days.
