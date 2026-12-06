# NCAAB forward PnL on settled 2026-27 games: features, and this season's games vs previous seasons (quick 261127-fwd-ncaab-forward-read, addendum-2)

Written 2026-11-27 from `outputs/ncaab/forward_pnl_261127/pnl_result.json`: one logged read, at
2026-11-27T20:29:15Z, under addendum-2 (sha `a658aa1295b0`). **Everything here is DESCRIPTIVE**: there is no
verdict. Prices are in percent or cents.

## How to read this

- **PnL basis.** PnL is 1U flat at the real executable Polymarket ask, net of the taker fee
  0.07 x p x (1 - p). That puts break-even at about 52.7% at a 51c ask.
- **Pushes.** A push pays 0 and is left out of n and ROI.
- **CIs.** 95%, bootstrapped and clustered by game date.
- **Sample size.** Spread covers 5 game dates (11-22..11-26), total 12 (11-10..11-26).
- **ROI MDE.** The smallest true ROI difference a rule could detect: two-sided 5%, 80% power, per-bet SD at the
  ask. At 140 bets the MDE is about **22 ROI points**; at 10-30 bets it is 50-100 points.
- **Bottom line.** No ROI below is distinguishable from 0 or from any other rule. These are the numbers the
  operator asked for. They are not evidence of edge.

## PnL table (headline)

| Rule | n | W-L | hit | units net | units gross | ROI net [95% CI] | ROI gross | MDE |
|---|---|---|---|---|---|---|---|---|
| **Served** spread v7, every first sighting | 228 | 115-113 | 50.4% | -14.23 | -7.05 | -6.2% [-16.1, +3.1] | -3.1% | 17 |
| Served spread v7, ledger edge >= 0 | 191 | 97-94 | 50.8% | -9.28 | -3.13 | -4.9% [-13.3, +6.4] | -1.6% | 19 |
| Served spread v7, edge 5-12% (live cohort band) | 73 | 42-31 | 57.5% | +6.00 | +8.68 | +8.2% [-5.4, +26.4] | +11.9% | 31 |
| **Served** total v6, every first sighting | 203 | 104-99 | 51.2% | -6.87 | -0.18 | -3.4% [-17.3, +15.3] | -0.1% | 18 |
| Served total v6, ledger edge >= 0 | 184 | 95-89 | 51.6% | -3.38 | +2.84 | -1.8% [-17.3, +19.9] | +1.5% | 20 |
| Served total v6, edge 5-12% (live cohort band) | 92 | 40-52 | 43.5% | -15.79 | -13.17 | -17.2% [-41.7, +18.9] | -14.3% | 28 |
| **Served** moneyline v7m, every first sighting | 115 | 64-51 | 55.7% | -14.36 | -11.69 | -12.5% [-15.7, -8.4] (5 clusters) | -10.2% | 20 |
| Served v7m, edge 5-12% | 48 | 28-20 | 58.3% | -1.45 | -0.10 | -3.0% [-12.8, +16.7] | -0.2% | 33 |
| **V10 spread** (PP), arm A | 10 | 4-6 | 40.0% | -1.96 | -1.66 | -19.6% [-75.4, +52.3] | -16.6% | 89 |
| V10 spread, arm B (with 2026-27) | 8 | 3-5 | 37.5% | -1.93 | -1.71 | -24.1% [-100, +52.3] | -21.3% | 100 |
| **V10 total** (PP), arm A | 31 | 16-15 | 51.6% | +0.34 | +1.45 | +1.1% [-25.3, +28.5] | +4.7% | 49 |
| V10 total, arm A_full | 12 | 4-8 | 33.3% | -4.08 | -3.79 | -34.0% [-82.1, +19.4] | -31.6% | 81 |
| V10 total, arm B (with 2026-27) | 9 | 2-7 | 22.2% | -5.02 | -4.88 | -55.8% [-100, 0.0] | -54.2% | 93 |
| **N3 total** (PP), arm A | 141 | 72-69 | 51.1% | -4.19 | +0.52 | -3.0% [-16.7, +15.9] | +0.4% | 22 |
| N3 total, arm B (with 2026-27) | 148 | 74-74 | 50.0% | -7.31 | -2.47 | -4.9% [-20.2, +19.2] | -1.7% | 22 |
| N3 total, arm A, edge 5-12% band | 71 | 35-36 | 49.3% | -4.11 | -1.79 | -5.8% [-21.7, +12.1] | -2.5% | 32 |
| **J1 spread** (PP) | 0 | - | - | - | - | NO_CALL: data gap (see below) | - | - |
| Best of the rest: a:spread N1, arm A | 139 | 80-59 | 57.6% | +10.92 | +16.00 | +7.9% [-3.9, +24.1] | +11.5% | 22 |
| Worst of the rest: b:total N5, arm A | 179 | 79-100 | 44.1% | -29.70 | -24.59 | -16.6% [-31.6, -2.4] | -13.7% | 20 |

PP = phase-1 provisional passer. The best and worst rows are picked after the fact from 59 rules, so they are
exactly what chance alone produces at this n.

## The rules (all fixed in addendum-2 before the join)

- **Served.** Every first-sighting key exactly as served, at its ledger ask. There is one row per (model, event,
  market, selection), from the earliest `archived_two_sided_bbo` row. Spread is `ncaab-spread-v7` from 2026-11-21
  only.
- **Phase-1 (a) cell and V10.** Phase 1 pinned no edge rule, so addendum-2 defines one:
  - The candidate's home or over probability is the V10 beta map of the served probability, or (for ridge
    candidates) the served mean plus the candidate's adjustment, evaluated at the served scale on the row's own
    line.
  - The rule bets the side with the larger p_side - (ask_side + fee), if that value is >= 0.
  - V10 and N3 also use the [5%, 12%) band on p_side - ask. That is the operator's live cohort band; phase 1 had
    no pinned band.
- **Phase-1 (b) cell.** The phase-1 pinned rule: bet when |predicted (actual - line)| >= the candidate's pinned
  validation threshold, on the side of the sign. The line is the Polymarket decision line here, where phase 1 used
  the ESPN close.
- **Decision points.** The alternative rules bet at most once per (game, market): at the earliest first-sighting
  key's time and line, priced from the latest archived snapshot of that market at or before the decision.
  - That is 204 spread and 203 total decision points; 402 of 407 have both sides quoted.
  - The served side's snapshot ask equals the ledger ask on all 402.
- **Arms** (same estimator, pinned grid/alpha/threshold; no tuning on 2026-27):
  - **A:** the phase-1 train-window fit, game date < 2023-12-18.
  - **A_full:** every row through 2025-26, frozen.
  - **B:** A_full's pool plus 2026-27 decision points whose game had ended (tip + 3 h + 3 h buffer) by the daily
    09:00 UTC refit. It is refit daily and never includes the scored game: 5 spread and 15 total refits.

## This season's games vs previous seasons (operator's question)

- **Adding this season's games changed almost nothing.** Arm B and arm A_full bet the same side on 95-100% of
  decision points for every rule, and the B - A_full unit gap is 0 for most rules (largest: -3.9U on b:total V6).
  The reason is scale: B's pool holds at most 184-204 2026-27 rows against 23,000-39,000 rows through 2025-26.
- **What does differ is how many past seasons are used.** The B - A column is mostly the effect of adding
  2023-12 through 2025-26 history (A_full vs A), not of this season's games. For example:
  - a:total N1: B - A = -11.5U, B - A_full = 0;
  - b:total N3: +10.0U and -1.0U.
- **V10 is the one place a refit moved the bets.** On totals, A bet 31 rows and B only 9. With more data the map
  pulls even closer to 50%, so it almost never clears the fee. The paired difference:
  - 8 rows both arms bet: -4.0U each;
  - 23 rows only A bet: +4.4U;
  - 1 row only B bet: -1.0U;
  - B - A = -5.4U overall, per-decision-point CI [-0.064, +0.002].
- **Verdict.** None of this is a usable difference. To learn whether this season's games help, the refit would
  need to weight 2026-27 rows heavily (for example recency weights or a season term). That is a different model
  and needs its own pin.

### Paired A vs B for the headline rules

Each cell gives the decision points in that category and the units won by A and by B on them.

| Rule | both, same side | opposite sides | A only | B only | B - A units (all decision points) |
|---|---|---|---|---|---|
| V10 spread | 6: A -1.94 / B -1.94 | 0 | 4: A -0.02 | 2: B +0.01 | +0.03 |
| V10 total | 8: A -4.02 / B -4.02 | 0 | 23: A +4.36 | 1: B -1.00 | -5.36 |
| N3 total | 130: A -3.41 / B -3.41 | 0 | 12: A -0.78 | 19: B -3.90 | -3.12 |
| N1 spread | 135: A +11.05 / B +11.05 | 0 | 4: A -0.13 | 0 | +0.13 |

### Cumulative net units by game date

| Date (2026) | served spread v7 | served total v6 | served v7m | V10 total A | V10 total B | N3 total A | N3 total B | N1 spread A |
|---|---|---|---|---|---|---|---|---|
| 11-10 | | +2.7 | | | | +1.8 | +1.8 | |
| 11-11 | | -3.4 | | -2.0 | -2.0 | -0.4 | -1.4 | |
| 11-15 | | -3.6 | | -1.0 | -1.0 | -1.4 | -2.4 | |
| 11-18 | | +0.9 | | +1.8 | -2.0 | -0.4 | +0.4 | |
| 11-20 | | -1.2 | | +0.8 | -3.0 | -3.5 | -2.6 | |
| 11-22 | +2.3 | +9.0 | -2.1 | +2.7 | -3.0 | +4.0 | +7.7 | +8.8 |
| 11-23 | -2.2 | +6.8 | -2.9 | +1.6 | -3.0 | +5.0 | +4.0 | +6.5 |
| 11-24 | -3.3 | 0.0 | -9.0 | +1.6 | -3.0 | -1.3 | -2.3 | +8.0 |
| 11-25 | -15.6 | -5.6 | -11.8 | +1.4 | -4.0 | -5.6 | -8.6 | +7.1 |
| 11-26 | -14.2 | -6.9 | -14.4 | +0.3 | -5.0 | -4.2 | -7.3 | +10.9 |

Selected dates only: the 11-14 and 11-17 rows are omitted (served total v6 -1.6 / -4.3, V10 total A 11-17 +0.9). The full series per rule is in the JSON
(`cumulative_units_net_by_date`).

## Every buildable phase-1 candidate (descriptive)

Cells give W-L, net units and net ROI [95% CI]. "B - A" and "B - A_full" are paired unit differences over all
decision points. **(PP)** marks a phase-1 provisional passer.

| Rule | Arm A (train fit) | Arm A_full (all <= 2025-26) | Arm B (walk-forward with 2026-27) | B - A units | B - A_full units | ROI MDE (A) |
|---|---|---|---|---|---|---|
| a:spread:V10 **(PP)** | 4-6, -1.96U, -19.6% [-75.4, +52.3] | 3-5, -1.93U, -24.1% [-100.0, +52.3] | 3-5, -1.93U, -24.1% [-100.0, +52.3] | +0.03 | +0.00 | 89 |
| a:spread:N1 | 80-59, +10.92U, +7.9% [-3.9, +24.1] | 78-57, +11.05U, +8.2% [-1.2, +23.4] | 78-57, +11.05U, +8.2% [-1.2, +23.4] | +0.13 | +0.00 | 22 |
| a:spread:N10 | 77-68, -0.38U, -0.3% [-11.6, +18.3] | 76-69, -2.06U, -1.4% [-12.5, +17.3] | 76-70, -3.06U, -2.1% [-12.5, +16.4] | -2.68 | -1.00 | 22 |
| a:spread:N11 | 79-65, +4.10U, +2.8% [-8.8, +20.6] | 80-65, +5.29U, +3.6% [-10.0, +21.6] | 81-64, +7.11U, +4.9% [-9.4, +22.7] | +3.01 | +1.83 | 22 |
| a:spread:N2 | 80-61, +9.39U, +6.7% [-6.6, +34.0] | 82-62, +10.15U, +7.1% [-5.9, +32.0] | 82-62, +10.15U, +7.1% [-5.9, +32.0] | +0.77 | +0.00 | 22 |
| a:spread:N3 | 79-66, +3.06U, +2.1% [-11.6, +24.5] | 79-65, +4.14U, +2.9% [-10.4, +24.0] | 79-64, +5.14U, +3.6% [-8.8, +24.9] | +2.07 | +1.00 | 22 |
| a:spread:N4 | 80-63, +7.14U, +5.0% [-8.3, +22.2] | 79-65, +4.13U, +2.9% [-10.5, +22.2] | 79-65, +4.13U, +2.9% [-10.5, +22.2] | -3.01 | +0.00 | 22 |
| a:spread:N5 | 78-62, +6.16U, +4.4% [-10.8, +22.7] | 78-62, +6.16U, +4.4% [-10.8, +22.7] | 78-62, +6.16U, +4.4% [-10.8, +22.7] | +0.00 | +0.00 | 22 |
| a:spread:N9 | 76-62, +4.40U, +3.2% [-5.9, +18.6] | 77-63, +4.23U, +3.0% [-5.9, +17.7] | 77-63, +4.23U, +3.0% [-5.9, +17.7] | -0.17 | +0.00 | 22 |
| a:spread:V1 | 78-64, +4.17U, +2.9% [-11.2, +22.1] | 79-63, +6.00U, +4.2% [-10.4, +21.6] | 79-63, +6.00U, +4.2% [-10.4, +21.6] | +1.83 | +0.00 | 22 |
| a:spread:V2 | 78-63, +5.06U, +3.6% [-13.9, +20.9] | 79-63, +5.92U, +4.2% [-9.2, +20.0] | 79-63, +5.92U, +4.2% [-9.2, +20.0] | +0.86 | +0.00 | 22 |
| a:spread:V3 | 79-63, +5.92U, +4.2% [-9.2, +20.0] | 79-63, +5.88U, +4.1% [-8.3, +20.5] | 79-64, +4.88U, +3.4% [-8.7, +20.5] | -1.04 | -1.00 | 22 |
| a:spread:V4 | 78-62, +6.16U, +4.4% [-12.1, +20.9] | 79-62, +6.95U, +4.9% [-11.5, +20.9] | 79-62, +6.95U, +4.9% [-11.5, +20.9] | +0.79 | +0.00 | 22 |
| a:spread:V5 | 75-62, +3.68U, +2.7% [-10.8, +22.7] | 75-62, +3.68U, +2.7% [-10.8, +22.7] | 75-62, +3.68U, +2.7% [-10.8, +22.7] | +0.00 | +0.00 | 22 |
| a:spread:V7 | 70-55, +6.57U, +5.3% [-6.7, +24.1] | 70-55, +6.71U, +5.4% [-7.9, +25.6] | 70-55, +6.71U, +5.4% [-7.9, +25.6] | +0.14 | +0.00 | 24 |
| a:spread:V8 | 77-68, -0.73U, -0.5% [-11.1, +16.4] | 78-67, +1.38U, +1.0% [-11.0, +18.3] | 77-67, +0.41U, +0.3% [-11.1, +19.3] | +1.14 | -0.97 | 22 |
| a:total:N3 **(PP)** | 72-69, -4.19U, -3.0% [-16.7, +15.9] | 74-74, -7.31U, -4.9% [-20.2, +19.2] | 74-74, -7.31U, -4.9% [-20.2, +19.2] | -3.12 | +0.00 | 22 |
| a:total:V10 **(PP)** | 16-15, +0.34U, +1.1% [-25.3, +28.5] | 4-8, -4.08U, -34.0% [-82.1, +19.4] | 2-7, -5.02U, -55.8% [-100.0, +0.0] | -5.36 | -0.94 | 49 |
| a:total:N1 | 71-66, -2.20U, -1.6% [-18.3, +22.4] | 69-76, -13.72U, -9.5% [-24.7, +13.0] | 69-76, -13.72U, -9.5% [-24.7, +13.0] | -11.53 | +0.00 | 23 |
| a:total:N10 | 68-69, -7.74U, -5.7% [-19.2, +12.6] | 81-80, -6.87U, -4.3% [-18.7, +18.1] | 80-80, -7.69U, -4.8% [-20.1, +18.1] | +0.05 | -0.83 | 23 |
| a:total:N11 | 72-64, +1.02U, +0.7% [-15.1, +29.2] | 78-77, -6.77U, -4.4% [-19.3, +21.8] | 78-77, -6.77U, -4.4% [-19.3, +21.8] | -7.79 | +0.00 | 23 |
| a:total:N2 | 68-69, -7.46U, -5.4% [-21.5, +16.7] | 73-75, -8.97U, -6.1% [-20.2, +14.2] | 72-75, -9.79U, -6.7% [-21.5, +14.1] | -2.34 | -0.83 | 23 |
| a:total:N4 | 66-69, -9.60U, -7.1% [-23.1, +12.8] | 68-70, -8.76U, -6.3% [-24.7, +21.4] | 68-70, -8.76U, -6.3% [-24.7, +21.4] | +0.84 | +0.00 | 23 |
| a:total:N5 | 77-73, -3.42U, -2.3% [-18.7, +24.8] | 82-79, -5.11U, -3.2% [-18.6, +21.8] | 82-79, -5.11U, -3.2% [-18.6, +21.8] | -1.69 | +0.00 | 22 |
| a:total:N9 | 79-74, -2.73U, -1.8% [-18.6, +25.5] | 80-75, -2.71U, -1.7% [-18.0, +23.9] | 81-75, -1.78U, -1.1% [-17.7, +24.9] | +0.96 | +0.93 | 21 |
| a:total:V1 | 74-79, -12.29U, -8.0% [-25.1, +11.8] | 76-82, -13.35U, -8.4% [-24.7, +10.3] | 76-82, -13.35U, -8.4% [-24.7, +10.3] | -1.06 | +0.00 | 21 |
| a:total:V2 | 79-78, -6.76U, -4.3% [-20.6, +13.3] | 75-80, -12.32U, -7.9% [-25.0, +12.1] | 75-80, -12.32U, -7.9% [-25.0, +12.1] | -5.56 | +0.00 | 21 |
| a:total:V4 | 80-79, -6.91U, -4.3% [-19.4, +18.2] | 90-83, -1.94U, -1.1% [-14.9, +21.2] | 90-83, -1.94U, -1.1% [-14.9, +21.2] | +4.97 | +0.00 | 21 |
| a:total:V6 | 81-77, -3.79U, -2.4% [-16.7, +19.2] | 81-84, -10.86U, -6.6% [-21.3, +15.0] | 81-84, -10.86U, -6.6% [-21.3, +15.0] | -7.07 | +0.00 | 21 |
| a:total:V7 | 72-69, -3.98U, -2.8% [-19.4, +21.9] | 69-70, -7.37U, -5.3% [-20.7, +18.7] | 70-70, -6.48U, -4.6% [-19.1, +19.6] | -2.50 | +0.90 | 22 |
| a:total:V8 | 79-70, +1.34U, +0.9% [-16.2, +28.9] | 79-75, -3.57U, -2.3% [-18.6, +26.1] | 78-75, -4.43U, -2.9% [-19.0, +25.6] | -5.77 | -0.86 | 22 |
| b:spread:N1 | 13-7, +3.42U, +17.1% [-14.6, +30.5] | 16-9, +4.90U, +19.6% [-2.2, +33.3] | 17-9, +5.73U, +22.0% [-2.2, +37.7] | +2.31 | +0.83 | - |
| b:spread:N10 | 0 bets | 0 bets | 0 bets | +0.00 | +0.00 | - |
| b:spread:N11 | 6-4, +1.24U, +12.4% [-100.0, +64.6] | 5-3, +1.41U, +17.7% [-100.0, +71.8] | 5-3, +1.41U, +17.7% [-100.0, +71.8] | +0.17 | +0.00 | 83 |
| b:spread:N2 | 22-17, +1.64U, +4.2% [-19.1, +23.0] | 22-15, +3.58U, +9.7% [-28.5, +49.9] | 22-14, +4.58U, +12.7% [-24.2, +50.5] | +2.93 | +1.00 | - |
| b:spread:N3 | 12-19, -7.43U, -24.0% [-52.3, +1.0] | 1-6, -5.03U, -71.9% [-100.0, +18.2] | 1-6, -5.03U, -71.9% [-100.0, +18.2] | +2.40 | +0.00 | - |
| b:spread:N4 | 6-10, -4.79U, -29.9% [-82.4, -2.3] | 2-0, +1.76U, +87.8% [+86.1, +89.6] | 2-0, +1.76U, +87.8% [+86.1, +89.6] | +6.54 | +0.00 | 64 |
| b:spread:N5 | 0 bets | 1-0, +0.79U, +79.4% [+79.4, +79.4] | 1-0, +0.79U, +79.4% [+79.4, +79.4] | +0.79 | +0.00 | - |
| b:spread:N9 | 1-1, -0.03U, -1.5% [-100.0, +97.0] | 0 bets | 0 bets | +0.03 | +0.00 | 188 |
| b:spread:V1 | 7-12, -6.72U, -35.4% [-71.8, +35.1] | 0 bets | 0 bets | +6.72 | +0.00 | - |
| b:spread:V2 | 4-4, -0.41U, -5.2% [-66.7, +31.7] | 0 bets | 0 bets | +0.41 | +0.00 | - |
| b:spread:V3 | 0 bets | 0 bets | 0 bets | +0.00 | +0.00 | - |
| b:spread:V4 | 0 bets | 0 bets | 0 bets | +0.00 | +0.00 | - |
| b:spread:V5 | 6-7, -1.58U, -12.1% [-27.5, +23.0] | 0-2, -2.00U, -100.0% [-100.0, -100.0] | 0-2, -2.00U, -100.0% [-100.0, -100.0] | -0.42 | +0.00 | 74 |
| b:spread:V7 | 22-22, -1.46U, -3.3% [-42.7, +19.0] | 27-27, -2.22U, -4.1% [-35.2, +16.6] | 27-27, -2.22U, -4.1% [-35.2, +16.6] | -0.76 | +0.00 | - |
| b:spread:V8 | 6-7, -1.89U, -14.5% [-68.4, +4.8] | 3-2, +0.62U, +12.3% [-62.8, +87.5] | 3-2, +0.62U, +12.3% [-62.8, +87.5] | +2.50 | +0.00 | 73 |
| b:total:N1 | 4-5, -1.34U, -14.9% [-76.3, +43.2] | 1-2, -1.14U, -38.0% [-100.0, +86.1] | 1-2, -1.14U, -38.0% [-100.0, +86.1] | +0.20 | +0.00 | 86 |
| b:total:N10 | 33-50, -21.14U, -25.5% [-43.4, -12.4] | 32-50, -22.01U, -26.8% [-47.1, -9.6] | 32-50, -22.01U, -26.8% [-47.1, -9.6] | -0.86 | +0.00 | 29 |
| b:total:N11 | 8-9, -1.94U, -11.4% [-40.5, +21.1] | 9-10, -2.08U, -10.9% [-34.7, +26.4] | 9-10, -2.08U, -10.9% [-34.7, +26.4] | -0.14 | +0.00 | 64 |
| b:total:N2 | 11-11, -1.17U, -5.3% [-53.1, +44.6] | 4-4, -0.52U, -6.5% [-72.9, +63.8] | 4-4, -0.52U, -6.5% [-72.9, +63.8] | +0.66 | +0.00 | 56 |
| b:total:N3 | 62-84, -28.77U, -19.7% [-39.5, -2.5] | 60-71, -17.78U, -13.6% [-37.2, +4.5] | 60-72, -18.78U, -14.2% [-37.4, +3.6] | +9.99 | -1.00 | 22 |
| b:total:N4 | 61-76, -21.92U, -16.0% [-37.1, +3.8] | 57-74, -23.40U, -17.9% [-40.3, +2.3] | 57-74, -23.40U, -17.9% [-40.3, +2.3] | -1.48 | +0.00 | 22 |
| b:total:N5 | 79-100, -29.70U, -16.6% [-31.6, -2.4] | 76-94, -26.21U, -15.4% [-30.6, -0.5] | 76-94, -26.21U, -15.4% [-30.6, -0.5] | +3.49 | +0.00 | 20 |
| b:total:N9 | 0 bets | 0 bets | 0 bets | +0.00 | +0.00 | - |
| b:total:V1 | 63-72, -15.91U, -11.8% [-27.2, +5.9] | 57-69, -18.43U, -14.6% [-30.0, +2.5] | 57-69, -18.43U, -14.6% [-30.0, +2.5] | -2.53 | +0.00 | 23 |
| b:total:V2 | 11-14, -4.21U, -16.8% [-37.2, +8.4] | 11-13, -3.14U, -13.1% [-32.9, +17.9] | 11-12, -2.14U, -9.3% [-28.3, +18.5] | +2.07 | +1.00 | 51 |
| b:total:V4 | 76-93, -25.07U, -14.8% [-29.9, +1.9] | 74-82, -15.83U, -10.1% [-27.4, +8.5] | 74-82, -15.83U, -10.1% [-27.4, +8.5] | +9.24 | +0.00 | 20 |
| b:total:V6 | 70-90, -27.81U, -17.4% [-31.8, -3.0] | 66-84, -25.33U, -16.9% [-30.2, -2.9] | 65-87, -29.26U, -19.2% [-32.6, -5.0] | -1.45 | -3.93 | 21 |
| b:total:V7 | 69-79, -17.88U, -12.1% [-26.2, +3.0] | 62-70, -15.27U, -11.6% [-27.2, +6.5] | 62-72, -17.27U, -12.9% [-27.5, +4.0] | +0.61 | -2.00 | 22 |
| b:total:V8 | 9-10, -1.85U, -9.8% [-31.7, +31.9] | 7-10, -3.72U, -21.9% [-47.9, +18.7] | 7-10, -3.72U, -21.9% [-47.9, +18.7] | -1.86 | +0.00 | 61 |

**Not buildable for 2026-27 from local data without new scraping** (no PnL; NO_CALL):

| Groups | Reason |
|---|---|
| V9, N7, N8, N12 (and N6) | They need 2026-27 P1/P2 player-feature rows (`pit_player_features`), which do not exist for 2027. N6's `star_dep` column needs the P1 `top1_out_prev1` field. |
| N13, N15 | CBBD 2027 roster and AP poll are not cached; fetching them would be new scraping (operator decision). |
| J1, J2 (joint) | Their design includes all of the above. J1 therefore has no forward PnL. |

**Buildable and built:** V1-V8, N1-N5, N9-N11, plus V10. They were built with the phase-1 `build_library` code on
local 2026-27 ESPN boxes:

- ledger home/away orientation;
- D1 set = the 2025-26 D1 set;
- history cut so every history game ended before the decision.

Row-level nulls follow the phase-1 preprocessing rule (train mean + `miss_` indicator). Examples are travel on a
neutral floor (about half of decision points) and early-season home/away splits (N10, about 36%).

## Caveats

- **Second look.** This is a second read of the 2026-27 window that was spent once under addendum-1. Its aggregate
  outcomes (Brier, first-sighting ROI) were already seen. 59 rules x 3 arms were scored, so the best and worst rows
  are selection-biased. Nothing here is confirmatory.
- **Missing control.** The (a)-cell spread rules (V1-V8, N1-N11) all show +2% to +8% net, while served v7 shows
  -4.9% to -6.2%. The comparison that would attribute that gap was **not run**: the same edge rule with the
  candidate adjustment set to 0 (served probability, same decision points, same fee hurdle). The gap may come from
  the rule rather than the features:
  - one bet per game at the earliest key, versus every key;
  - a fee hurdle on the edge.

  It cannot be computed without another outcome join. A labelled supplement is the orchestrator's call.
- **Defect fixed after the read.** A (b)-cell bet on a side with no executable ask was counted as a graded W/L with
  0 PnL.
  - Units and the paired unit differences are unaffected.
  - n and W-L include 1-2 such bets in arm A of b:spread V1 (1), V2 (2), V7 (1), N1 (1), N2 (1), N3 (1), and in
    arm A_full of b:spread V7 (1) and N2 (1). Their ROI denominators are inflated by that much.
  - Arm B can have at most 5 such bets, since only 5 decision points lack a side.
  - The code is fixed and tested (`test_block_skips_a_side_without_an_ask`). The stored result was not recomputed,
    because that would need another outcome join.
- **Line used.** The (b) rules were validated against the ESPN close but are applied here at the Polymarket
  decision line. Their intercept (the train mean residual versus the close) need not carry over.
- **Clusters.** Spread has 5 date clusters. Any spread CI here is too narrow to trust, most of all the moneyline
  -12.5% [-15.7, -8.4].
- **Bankroll framing.** Losses are 1U-flat paper arithmetic, not a bankroll simulation.

## Provenance

- **Code:** `scripts/ncaab_research/forward_261127/forward_pnl.py`, which imports `forward.py` and the phase-1
  modules unchanged.
- **Pins:**
  - addendum-2 `addendum_pnl_261127.json` (sha a658aa12), committed in 1c24b7ab;
  - the guard was restored in ad7a121b, because 1c24b7ab committed a mutation-test copy. The read ran on the
    restored code: the read log records forward_pnl.py sha 49dea31a, which is the CRLF working copy of the ad7a121b blob.
- **Outcome-free files committed before the read:** features manifest, decision quotes, coverage.
- **Read:** `outputs/ncaab/forward_pnl_261127/read_log.jsonl` (one line).
- **Untouched:** addendum-1 and A2 are not edited, and `outputs/ncaab/research_261120/read_log.jsonl` is not
  touched.
