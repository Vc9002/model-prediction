# ncaab-atlas with the new data vs production: accuracy and PnL on the same games, 2026-11-28

Written for Vincent. This is research only. Nothing served changed, nothing was written to the ledger, and no
real-money action was taken. Prices are in cents. PnL is flat 1U of cost at the ask plus the fee
0.07 x p x (1 - p).

## The answer

**The new data does not make atlas better. On the 2026-27 games it is no more accurate and no more profitable than
the production models, and nothing here is distinguishable from luck.**

- **Prior seasons (the build test).** Tested on 2017-18 .. 2025-26 only:
  - the AP and Coaches polls (points, rank, ranked or not, and a poll prior for early season);
  - the head coach (a change last season, which is point-in-time, and a change this season, which is not and was
    tested only as a labelled sensitivity).

  None of the 32 tests improved predictions, whether in the line-anchored prediction, in atlas's own engine or in the
  moneyline. Atlas's specs are unchanged: `f8e672e28ce1` line-anchored, `dc287c08befd` engine.
- **"Atlas with the new data" (arm D3)** is still shown as a labelled sensitivity. It is the engine plus every poll
  and coach feature, fitted on prior seasons only and not adopted. On prior seasons it moved MAE by at most 0.016
  points in either direction against the engine without it.
- **The 2026-27 read** (one, pre-registered, addendum `a32c09278d7b`): all 6 family tests came out NO-DIFFERENCE or
  INSUFFICIENT-N, with every Holm p = 1.0.

  | Market | Production every game | Atlas D3 (new data) | Real-ask vs proxy split for D3 |
  |---|---|---|---|
  | Total | -0.6% ROI | +0.4% | +4.1% on real-ask rows, -5.2% on proxy rows |
  | Spread | -7.2% | -6.7% | - |
  | Moneyline | -12.3% | -11.2% | - |

- **Data that exists only for 2026-27** (previous-game starters, previous referee crews, the 2026-27 roster) cannot be
  fitted on prior seasons, and fitting on 2026-27 outcomes is not allowed. It was used only as pre-registered groups:
  - **Lineup change.** A "starting lineup changed" game (either team started 2+ different players last game) is rare:
    14 totals, 6 spreads, 2 moneylines. Too few to say anything.
  - **Referee crew.** No crew effect was estimable without fitting, so crew data is reported as coverage only: 98-100%
    of games had both teams' previous crew known.
  - **Roster height.** Grouped by height difference, labelled NOT point-in-time (snapshot taken 11-28). There is no
    consistent pattern.
- **Injuries are empty and were ignored.**

## PnL and win rate per arm (every game, same games for every arm)

| Market | Arm | Bets | W-L | Win rate [95% CI] | Break-even | Net U | ROI [95% CI] | Positive days |
|---|---|---|---|---|---|---|---|---|
| **Total** (609, 20 dates) | A production as served | 609 | 321-288 | 52.7% [48.4, 57.9] | 53.2% | -5.59 | -0.9% [-8.9, +8.6] | 10/20 |
| | A, real ask (367) / proxy (242) | | 197-170 / 124-118 | 53.7% / 51.2% | 53.5 / 52.7% | +1.21 / -6.80 | +0.3% / -2.8% | |
| | B production every game | 609 | 322-287 | 52.9% [48.5, 57.6] | 53.2% | -3.77 | -0.6% [-8.8, +8.1] | 10/20 |
| | B, real ask / proxy | | 197-170 / 125-117 | 53.7% / 51.7% | 53.5 / 52.8% | +1.21 / -4.99 | +0.3% / -2.1% | |
| | C atlas as pinned | 0 | NO BET (P = 50%) | | | | | |
| | D old engine | 609 | 314-295 | 51.6% | 53.2% | -19.73 | -3.2% [-9.6, +3.0] | 11/20 |
| | D2 fixed engine | 609 | 323-286 | 53.0% [49.8, 56.7] | 53.4% | -4.97 | -0.8% [-6.6, +5.7] | 10/20 |
| | **D3 engine + new data** | 609 | 327-282 | **53.7% [50.4, 57.3]** | 53.4% | **+2.56** | **+0.4% [-5.4, +6.8]** | 11/20 |
| | D3, real ask / proxy | | 206-161 / 121-121 | 56.1% / 50.0% | 53.8 / 52.8% | +15.16 / -12.60 | +4.1% / -5.2% | 9/14 / 3/9 |
| **Spread** (301, 7 dates) | A served | 301 | 150-151 | 49.8% [43.8, 55.3] | 53.8% | -21.56 | -7.2% [-18.2, +3.3] | 2/7 |
| | B every game | 301 | 150-151 | 49.8% | 53.8% | -21.58 | -7.2% [-17.8, +3.3] | 2/7 |
| | B, real ask (286) / proxy (15) | | 142-144 / 8-7 | 49.7% / 53.3% | 53.9 / 52.6% | -21.80 / +0.22 | -7.6% / +1.5% | |
| | C atlas as pinned | 0 | NO BET | | | | | |
| | D old engine | 301 | 163-138 | 54.2% | 53.9% | +1.10 | +0.4% [-7.5, +9.2] | 2/7 |
| | D2 fixed engine | 301 | 152-149 | 50.5% | 53.8% | -18.10 | -6.0% [-10.1, -0.8] | 1/7 |
| | **D3 engine + new data** | 301 | 151-150 | 50.2% [49.3, 50.9] | 53.8% | -20.20 | -6.7% [-8.7, -5.1] | 0/7 |
| | D3, real ask / proxy | | 144-142 / 7-8 | 50.3% / 46.7% | 53.8 / 52.8% | -18.47 / -1.73 | -6.5% / -11.5% | |
| **Moneyline** (123, 7 dates) | A served | 123 | 67-56 | 54.5% | 63.7% | -18.38 | -14.9% [-24.1, -10.3] | 0/7 |
| | B every game | 123 | 69-54 | 56.1% | 64.0% | -15.11 | -12.3% [-15.8, -8.1] | 1/7 |
| | C atlas as pinned | 123 | 71-52 | 57.7% | 65.9% | -15.94 | -13.0% [-27.1, -2.7] | 2/7 |
| | D old engine | 123 | 64-59 | 52.0% | 64.0% | -25.17 | -20.5% | 0/7 |
| | D2 fixed engine | 123 | 74-49 | 60.2% | 65.0% | -8.39 | -6.8% [-29.4, +11.9] | 2/7 |
| | **D3 engine + new data** | 123 | 71-52 | 57.7% [43.6, 67.5] | 64.9% | -13.82 | -11.2% [-31.3, +4.0] | 1/7 |

On the moneyline, 121 of the 123 games in every arm were priced at a real ask; the other 2 used the proxy and went
1-1 (-0.42U) in every arm.

## Accuracy (same games)

| Market | Measure | Production | Atlas line-anchored | Old engine (D) | Fixed engine (D2) | **D3 new data** |
|---|---|---|---|---|---|---|
| Total (609) | Mean absolute error | 12.96 | **12.81** | 13.18 | 12.96 | 12.95 |
| | Bias (actual - prediction) | -1.65 | -0.53 | -0.02 | +0.68 | +0.65 |
| Spread (301) | Mean absolute error | 10.11 | **10.08** | 10.12 | 10.15 | 10.20 |
| | Winner-correct | **69.4%** | 68.1% | 69.1% | 68.8% | 68.8% |
| Moneyline (123) | Win log-loss | 0.667 | **0.654** | 0.690 | 0.678 | 0.677 |
| | Brier | 0.239 | **0.235** | 0.249 | 0.244 | 0.244 |
| | Winner-correct | 56.1% | 57.7% | 52.0% | **60.2%** | 57.7% |

**Pre-registered family** (K = 6, Holm; CIs clustered by game date). A positive number means D3 is better than
production.

| Member | D3 vs production [95% CI] | Holm p | Dates | Label |
|---|---|---|---|---|
| Total error | +0.018 [-0.299, +0.334] | 1.00 | 20 | NO-DIFFERENCE |
| Margin error | -0.091 [-0.444, +0.109] | 1.00 | 7 | INSUFFICIENT-N |
| Win log-loss | -0.010 [-0.050, +0.022] | 1.00 | 7 | INSUFFICIENT-N |
| Total PnL per game (D3 - B) | +0.010U [-0.068, +0.081] | 1.00 | 20 | NO-DIFFERENCE |
| Spread PnL per game | +0.005U [-0.104, +0.117] | 1.00 | 7 | INSUFFICIENT-N |
| Moneyline PnL per game | +0.010U [-0.212, +0.182] | 1.00 | 7 | INSUFFICIENT-N |

**How often D3 and production take opposite sides:**

| Market | Games | Production right | D3 right | Net U, production vs D3 |
|---|---|---|---|---|
| Total | 153 | 74 | 79 | -12.24 vs -5.90 |
| Spread | 95 | 47 | 48 | -7.16 vs -5.78 |
| Moneyline | 22 | 10 | 12 | -1.15 vs +0.13 |

Every game, side by side for all six arms, is in `ncaab_atlas_newdata_games_261128.md`. That file has the
opposite-side games, cumulative net U by date, and the full per-game table.

## How it was run

- **Prior-season test** (`fm_newdata.py discover`).
  - **Gates.** Each feature was fitted on train and passes only if the validation gain has a 95% lower bound above 0,
    then a holdout check. MAE is the measure for the location and engine places, win log-loss for the moneyline.
  - **Point-in-time rules** come from `data_261128/nd_pit.py`, unchanged: polls by their release time (37 fail-closed
    polls excluded); coach values safe only for the next season.
  - **K = 32.** Results are in `outputs/ncaab/total_261128/newdata_discovery.json`.
  - **One coding fix before any result.** The Coaches poll is labelled `usa` in the data, so the first run had no
    Coaches poll values.
- **D3** is fitted on prior seasons in `d3_fit.json`. It is not adopted.
- **The 2026-27 read.** Addendum `a32c09278d7b` was committed in 43b6abce before any outcome was read, with its own
  log `read4_log.jsonl`.
  - **Finals guard:** the ledger's settled score and/or the ESPN box, both teams above 0. The three 0-0 player-box rows
    took the ledger score. No game was excluded.
  - **Null checks, all passed:**
    - arms A-D2 reproduce read 3 on every game (0 mismatches);
    - the actual result tracks the line (correlation 0.50 total, 0.65 spread);
    - the random-swap null gave 5% Holm-significant results against a 10% stop line.
- **Every day is PROVISIONAL.** These games were read by reads 1-3.
- **Commands:**

  ```
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_newdata.py discover | fit-d3
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_read4.py build --allow-2027-history | pin | read --allow-2027-outcomes | render
  ```

  The read now refuses, because it is already logged.
- **Files:**
  - `scripts/ncaab_research/total_261128/fm_newdata.py`, `fm_read4.py`;
  - `outputs/ncaab/total_261128/newdata_discovery.json`, `d3_fit.json`, `read4_coverage.json`, `read4_result.json`,
    `read4_per_game.csv`, `read4_log.jsonl`;
  - `outputs/ncaab/ncaab_atlas_newdata_games_261128.md`.
