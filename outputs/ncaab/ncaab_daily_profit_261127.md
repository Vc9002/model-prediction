# NCAAB daily profit and accuracy rerun, 2026-11-27 (quick 261127-daily-ncaab)

Written for Vincent. Operator goal: be more accurate against actual results, and be profitable **every day**,
on 1U flat or on the live edge-scaled sizing.

- **Source.** One logged read, 2026-11-28T03:31Z, under addendum sha `f6d2d6c3c3f0`. The pin was committed in
  c7c85617 before any test-day outcome was joined.
- **Markets.** Spread is `ncaab-spread-v7` rows from 2026-11-21 only, total is v6, moneyline is v7m.
- **Prices.** Every price is the real two-sided Polymarket ask plus the taker fee 0.07 x p x (1 - p).
- **Research only.** Nothing served, promoted, configured, calibrated, ledgered or bought was changed.

## 1. Accuracy: served vs the best candidate (decision points, one per game and market)

Read "> 0" as "the candidate is more accurate". CIs are 95%, bootstrapped by game day.

| Market | Window (games / days) | Served | Best candidate | Change [95% CI] |
|---|---|---|---|---|
| Total | all (201 / 12) | MAE 12.67, bias **-1.97** (predicts too many points), over Brier 0.2570 | **bc ridge** (served v6 + N1/N3/N5 ridge, frozen train fit): MAE 12.34, bias -0.06, Brier 0.2506 | MAE +0.335 [-0.04, +0.66]; Brier +0.0064 [-0.0014, +0.0135] |
| Total | all (201 / 12) | as above | **A1 shift** (served - 1.79 points): MAE 12.38, Brier 0.2518 | MAE **+0.298 [+0.04, +0.57]**; Brier +0.0053 [-0.0003, +0.0110] |
| Total | test (141 / 5) | MAE 13.55, bias -1.73 | bc ridge: MAE 13.09 | MAE +0.462 [+0.09, +0.78] (5 days: INSUFFICIENT-N) |
| Spread | test = all (203 / 5) | MAE 9.64, bias -0.86, cover Brier 0.2511, hit 50.7% | **bc ridge** (served v7 + V7 3P%/FT% regression + N1): MAE 9.57, Brier 0.2476, hit 52.7% | MAE +0.079 [-0.02, +0.14]; Brier +0.0035 [-0.0008, +0.0062] |
| Moneyline | test = all (115 / 5) | home-win Brier 0.2374, winners 55.7% | **M6** (served margin blended with the spread line): Brier 0.2350, winners 57.1% | Brier +0.0018 [-0.014, +0.016] |

- **What's real.** The total shift is real this season: served v6 runs about 2 points high. The rest is noise at
  5 spread/moneyline days.
- **Same direction as before.** On the game-level cohort, the challenger and inv reads found A1 +0.185 MAE on 495
  games, against +0.298 here on the 201 decision points.

## 2. Daily PnL: served as served vs the pinned rules

- **Day.** A day is the Eastern game day.
- **Development days.** Game days <= 11-20. These are 7 days, and all of them are totals-only.
- **Test days.** 11-22..11-26: 5 days, all three markets.
- **Edge-scaled sizing.** This is the served chain, read from the code:
  - **Ledger units:** 1 + (edge - 3.5%)/4.5%, kept in [1, 2]U, with 1.0U when p >= 80%.
  - **Buyer:** stake x (0.5 + 0.5 x clip((edge - 3.5%)/8.5%)), within a $25 (5U) per-game cap shared across
    markets, a 100U daily spend cap and a 10U daily loss stop.
  - **Check against the ledger:**
    - With the ledger's rounded American odds, the chain reproduces stored units on 2,928 of 2,933
      archived-BBO spread/total rows.
    - `core.py`, used for rule bets, prices at the exact ask. It matches 2,886 of 3,152 rows to 0.005U (spread,
      total, and moneyline from 11-25 12Z), with a maximum difference of 0.13U and a mean of 0.001U.
    - Moneyline rows before 11-25 match only 150 of 558. Their stored units reflect the 1.0U moneyline cap that
      was removed on 11-25 (13 of 219 rows after it differ by <= 0.02U), so served rows use their stored units.
  - **Cohort passes:** they build their config from the same state (min_edge 3.5%, max_edge 12%), so the 0.5-1.0
    scaling bounds are the same. The buyer scales on the refreshed live-ask edge; here it is the decision-time
    edge.

**TEST days (11-22..11-26), 1U flat**

| Rule | Bets | Net U | ROI | Mean/day [95% CI] | Median/day | Positive days | Worst day | Max DD |
|---|---|---|---|---|---|---|---|---|
| Served spread v7, every key | 228 | -14.23 | -6.2% | -2.85 [-7.81, +1.22] | -1.15 | 2/5 | -12.25 | 17.85 |
| Served total v6, every key | 143 | -5.68 | -4.0% | -1.14 [-5.43, +4.77] | -2.29 | 1/5 | -6.77 | 15.91 |
| Served moneyline v7m, every key | 115 | -14.36 | -12.5% | -2.87 [-4.61, -1.45] | -2.53 | 0/5 | -6.12 | 14.36 |
| Live cohort spread v7 5-12% (served) | 73 | +6.00 | +8.2% | +1.20 [-1.14, +3.23] | +2.25 | 4/5 | -3.40 | 3.40 |
| Live cohort total v6 5-8% (IN-SAMPLE: band set on these days) | 36 | -2.14 | -5.9% | -0.43 [-4.12, +3.71] | -1.07 | 2/5 | -6.31 | 9.52 |
| Paper cohort v7m >= 12% (served) | 10 | +2.81 | +28.1% | +0.56 [-0.11, +1.23] | +0.79 | 3/5 | -0.34 | 0.34 |
| **PINNED** prior pick total (V10 beta, edge after fee >= 0) | 18 | -0.46 | -2.5% | -0.09 [-0.87, +0.90] | -0.16 | 1/5 | -1.07 | 2.32 |
| **PINNED** dev pick total (A1 shift, edge after fee >= 0) | 116 | -4.03 | -3.5% | -0.81 [-7.51, +6.38] | -0.68 | 2/5 | -11.05 | 18.07 |
| **PINNED** prior pick moneyline (M6, edge after fee >= 0) | 36 | -10.35 | -28.8% | -2.07 [-3.89, -0.17] | -2.74 | 1/5 | -5.35 | 10.35 |
| **PINNED** portfolio of prior picks (total V10 + moneyline M6) | 54 | -10.81 | -20.0% | -2.16 [-3.16, -0.93] | -2.80 | 1/5 | -3.48 | 10.81 |
| **PINNED** day-by-day walk-forward, all markets | 196 | -8.60 | -4.4% | -1.72 [-11.78, +5.59] | +3.63 | 3/5 | -20.91 | 20.91 |

Spread has no pinned pick. On prior seasons every spread rule lost at the proxy price, so the pinned rule
**abstains** (section 4).

**TEST days, edge-scaled (ledger units + buyer caps)**

| Rule | Bets | Staked U | Net U | ROI | Mean/day [95% CI] | Positive days | Worst day | Max DD |
|---|---|---|---|---|---|---|---|---|
| Served spread v7, every key | 228 | 237.7 | -1.59 | -0.7% | -0.32 [-4.90, +5.23] | 2/5 | -6.85 | 13.94 |
| Served total v6, every key | 143 | 148.9 | -14.01 | -9.4% | -2.80 [-9.02, +4.99] | 1/5 | -11.46 | 25.90 |
| Served moneyline v7m, every key | 115 | 79.7 | -6.70 | -8.4% | -1.34 [-3.28, +0.23] | 2/5 | -5.19 | 7.85 |
| Live cohort spread v7 5-12% | 73 | 103.8 | +7.65 | +7.4% | +1.53 [-1.60, +4.24] | 4/5 | -4.51 | 4.51 |
| Live cohort total v6 5-8% (IN-SAMPLE) | 36 | 41.1 | -2.89 | -7.0% | -0.58 [-4.64, +4.17] | 2/5 | -6.96 | 11.38 |
| Paper cohort v7m >= 12% | 10 | 13.0 | +2.47 | +19.0% | +0.49 [-0.24, +1.23] | 3/5 | -0.68 | 0.68 |
| **PINNED** prior pick total (V10) | 18 | 11.7 | -0.40 | -3.4% | -0.08 [-0.58, +0.56] | 2/5 | -0.71 | 1.53 |
| **PINNED** dev pick total (A1) | 116 | 112.9 | -3.71 | -3.3% | -0.74 [-6.07, +4.73] | 2/5 | -8.71 | 13.53 |
| **PINNED** prior pick moneyline (M6) | 36 | 22.1 | -6.39 | -28.9% | -1.28 [-2.56, -0.09] | 1/5 | -3.56 | 6.39 |
| **PINNED** portfolio of prior picks | 54 | 33.7 | -6.78 | -20.1% | -1.36 [-2.05, -0.59] | 1/5 | -2.42 | 6.78 |
| **PINNED** walk-forward, all markets | 172 | 237.0 | +3.09 | +1.3% | +0.62 [-8.54, +8.15] | 3/5 | -17.50 | 17.50 |

**DEVELOPMENT days (<= 11-20, totals only, 7 days), 1U flat**

| Rule | Bets | Net U | Mean/day [95% CI] | Positive days |
|---|---|---|---|---|
| Served total v6, every key | 60 | -1.19 | -0.17 [-2.75, +2.37] | 3/7 |
| Live cohort total 5-8% (IN-SAMPLE) | 12 | -0.47 | -0.07 [-0.91, +0.65] | 3/7 |
| PINNED dev pick total (A1) (chosen here) | 36 | +0.40 | +0.06 [-0.87, +0.92] | 5/7 |
| PINNED prior pick total (V10) | 13 | +0.79 | +0.16 [-1.20, +1.34] | 3/5 bet days |

- **Edge-scaled sizing does not rescue a losing rule.** It shrinks small-edge bets, which helped served spread
  (-14.2U to -1.6U). It upsizes the large-edge total bets, which lose (served total -5.7U to -14.0U).
- **Full tables.** Every rule, the full window, the risk controls and the rebated-fee runs are in
  `outputs/ncaab/daily_261127/doc_tables.md` and `read_result.json`.

## 3. Daily series for the best pinned rule

- **Choice.** prior pick total: `total|v10|t0|capnone|all`. It bets the side whose V10-calibrated probability beats
  the ask plus fee.
- **Why this one.** It is the only pinned rule whose full-window mean daily PnL is above zero (+0.03U/day). Picking
  it by that number is descriptive, not a selection.
- **Units.** Staked units are cost units.

| Game day | Bets | Staked U flat | PnL flat | Cum flat | Staked U edge | PnL edge | Cum edge |
|---|---|---|---|---|---|---|---|
| 2026-11-10 | 0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 2026-11-11 | 2 | 2.0 | -2.00 | -2.00 | 1.31 | -1.31 | -1.31 |
| 2026-11-14 | 0 | 0.0 | 0.00 | -2.00 | 0.00 | 0.00 | -1.31 |
| 2026-11-15 | 1 | 1.0 | +1.01 | -0.99 | 0.71 | +0.72 | -0.59 |
| 2026-11-17 | 4 | 4.0 | +1.87 | +0.88 | 2.59 | +1.19 | +0.59 |
| 2026-11-18 | 3 | 3.0 | +0.94 | +1.82 | 1.95 | +0.55 | +1.14 |
| 2026-11-20 | 3 | 3.0 | -1.03 | +0.79 | 1.84 | -0.51 | +0.63 |
| 2026-11-22 (test) | 2 | 2.0 | +1.86 | +2.66 | 1.22 | +1.14 | +1.77 |
| 2026-11-23 (test) | 3 | 3.0 | -1.03 | +1.63 | 1.94 | -0.65 | +1.12 |
| 2026-11-24 (test) | 4 | 4.0 | -0.06 | +1.57 | 2.64 | +0.02 | +1.14 |
| 2026-11-25 (test) | 6 | 6.0 | -0.16 | +1.41 | 3.92 | -0.19 | +0.95 |
| 2026-11-26 (test) | 3 | 3.0 | -1.07 | +0.34 | 1.95 | -0.71 | +0.24 |

- **Activity.** 31 bets in 12 days, about 3 a day.
- **Mean.** +0.03U per day, 95% CI [-0.75, +0.83].
- **Positive days.** 4 of 10 days with a bet (40%, CI 10-70%).
- **Worst day.** -2.00U.
- **Max drawdown.** 2.32U.

The series for the A1 dev pick and the walk-forward portfolio are in `doc_tables.md`.

## 4. Honest verdict

- **Profitable?** No.
  - **Pinned rules.** No pinned rule is profitable.
    - Two lose at face value: the moneyline M6 pick (-2.07 U/day [-3.89, -0.17]) and the prior-pick portfolio
      (-2.16 [-3.16, -0.93]). Their CIs lie wholly below zero, but they rest on 5 day clusters.
    - The rest are not distinguishable from zero.
    - The confirm family has K = 5: prior pick total, prior pick moneyline, dev pick total, prior-pick portfolio
      and walk-forward portfolio.
    - Every member has 5 test days, under the pinned 10-day minimum, so each is **INSUFFICIENT-N**. Holm p = 1.0
      for all five.
    - The one-sided p for a positive mean day runs from 0.59 to 0.9998.
  - **The served models lose on these days**, both flat and edge-scaled. The one exception is served spread
    edge-scaled, which is about break-even (-0.7%).
  - **The served moneyline lost every one of its 5 days**: -12.5%, CI [-4.61, -1.45] U/day. Its 5 clusters make
    that CI too narrow to trust.
- **Profitable every day?** No rule here comes close. Positive-day rates are 0-60% for the served and pinned
  rules. Only the live spread cohort and the walk-forward totals leg reach 80% (4/5).
  - On 5 days, a 4/5 positive record has a 95% CI of 40-100%.
  - With n bets a day at a coin-flip hit rate and a 51c ask, P(positive day) is 50% at 5 bets/day and falls to
    41% at 20 and 32% at 40. More bets a day makes a positive day *less* likely when there is no edge.
  - At the served spread's 50.4% hit and 46 bets/day it is 35%. At the live spread cohort's 57.5% hit and
    15 bets/day it would be 72%, if that hit rate were real.
- **Days of data needed** (two-sided 5%, 80% power, at each rule's observed daily SD):

  | Rule | Daily SD (U) | Days to detect +1U/day | Days to detect +0.25U/day |
  |---|---|---|---|
  | Served spread, every key (46 bets/day) | 5.87 | 270 | 4,324 |
  | Served total, every key (17 bets/day) | 4.94 | 192 | 3,067 |
  | Live spread cohort 5-12% (15 bets/day) | 2.96 | 69 | 1,101 |
  | Live total cohort 5-8% (4 bets/day) | 3.03 | 72 | 1,150 |
  | Pinned prior pick total (3 bets/day) | 1.34 | 14 | 226 |

  That is far beyond a single season for the served models. Only a low-volume rule like the prior pick total
  could resolve +1U/day within weeks, and it averages +0.03U/day.
- **The two positive served cohorts are not evidence.**
  - Spread 5-12%: +6.0U flat, +8.2%, 4/5 days.
  - Moneyline >= 12% paper: 10 bets, +2.8U.
  - Both bands were set by the operator on 11-25, in view of part of these days. Their CIs cross zero, and they are
    2 of many bands that could have been looked at.
  - The total 5-8% band was narrowed on 11-26 using these same days, so its numbers are in-sample.
- **Prior seasons say the same.** At the proxy price, 51c each side plus fee at the ESPN close, served spread lost
  -6.8% (validation) / -4.2% (holdout) over about 5,400-5,900 bets each, and served total lost -6.1% / -4.9%. That
  is about 200 days each, with only 37-38% of days positive.
  - No spread rule among the 30 in the grid made money on validation, so spread abstains.
  - The totals picks (V10, C4) make 0-3 bets a day around 0% ROI. The moneyline M6 pick went +12.8% on validation
    and -18.2% on holdout, which is noise.

### Accuracy vs profit, the main finding

- **Totals.** The A1 shift and the bc ridge are more accurate (MAE +0.30 to +0.46 points, Brier +0.005 to +0.007),
  but betting their edge still loses: the dev pick lost -4.0U on test.
  - Every total feature ridge beats the same betting rule on the served probability on test, by +3.4 to +11.0U.
    That is because the served-probability control loses -9.4U.
  - In absolute terms they are -6.0U to +1.6U.
- **Spread.** Feature ridges barely change accuracy (-0.04 to +0.06 MAE). The served-probability control
  (p - ask - fee >= 0, one bet per game) made +8.8U on test, and 13 of 15 spread features made *less* than that.
  - The challenger read found the same thing: the spread gain over served-as-served comes from the betting rule
    (one bet per game, fee hurdle), not the features.
- **Bottom line.** Accuracy gains here are mostly the totals mean-bias fix. They make the model closer to the line,
  not better than the market, so they don't turn into profit.

## 5A. Player-level feature additions (addendum-2, SECOND-LOOK, PROVISIONAL)

These features were built after the first handback. They sit under their own addendum,
`addendum_players_261127.json` (sha `17aef631e9e2`), which was committed in 800a2d84 before any outcome was
joined. The first addendum is not edited.

- **One logged read** (second line of `read_log.jsonl`). It is a **second look at the same days**: dev <= 11-20,
  test 11-22..11-26.
- **Results:** `outputs/ncaab/daily_261127/players_read_result.json`.
- **Code:** `scripts/ncaab_research/daily_261127/players.py`.

**What was built** (local boxes only, PIT: earlier Eastern days plus the complete previous season):

1. **2026-27 PIT player rows.** The phase-1 pipeline (`player_features_261121`) was run over the 2025-26 research
   player boxes and the 2026-27 serving boxes, giving 2,894 team-game rows:
   - availability: top-7 availability, minutes share out, star (top-1) out last game;
   - returning production / continuity / transfers-in minutes and game-score shares.
   - With those rows, the phase-1 player groups are now built for every 2026-27 decision point:
     - N6 roster structure / star dependence;
     - N7 availability;
     - N8 continuity;
     - N12 returning prior;
     - V9 cross-season carry.
   - Missing shares: 0% on spread and moneyline; 0.5-7.9% on totals.
2. **NEW group SC** (all seasons):
   - starter continuity: the share of this season's starts made by players who started at least 5 games for the
     team last season;
   - lineup experience: the top-5 starters' minutes last season;
   - transfer-in minutes share.

**Discovery** (prior seasons only):

- **Windows:** phase-1 train (< 2023-12-18), validation (to 2025-02-09), holdout (PROVISIONAL).
- **Player groups:** phase-1 already screened them (36 of its 97 screen tests are player or joint groups).
- **SC:** screened here, K 8 (2 markets x 4 alphas), with the alpha chosen on validation.
- **Selection:** per market, the best one or two player-only candidates by validation MAE gain over the A1
  intercept, keeping only positive gains.
- **Picks:** spread N8 (+0.016) and N7 (+0.006); total V9 (+0.041) and SC (+0.0005, holdout -0.004);
  moneyline N7@spread-fit (phase-1's own validation shortlist).
- **Prior evidence is weak.** None of these validation CIs excludes 0.

**Accuracy on the same 2026-27 days** (served - candidate, > 0 = better; day-bootstrap CI)

| Market | Window (games / days) | Candidate | MAE | dMAE [95% CI] | Brier | dBrier [95% CI] |
|---|---|---|---|---|---|---|
| Spread | test (203 / 5) | served | 9.64 | - | 0.2511 | - |
| Spread | test | **N8 continuity** | 9.70 | -0.050 [-0.165, +0.029] | 0.2517 | -0.0006 |
| Spread | test | **N7 availability** | 9.64 | -0.000 [-0.023, +0.040] | 0.2511 | -0.0000 |
| Spread | test | (first addendum) bc ridge | 9.57 | +0.079 [-0.022, +0.138] | 0.2476 | +0.0035 |
| Total | dev (60 / 7) | served | 10.61 | - | 0.2546 | - |
| Total | dev | **V9 carry** | 11.03 | **-0.417 [-0.671, -0.243]** | 0.2644 | -0.0099 |
| Total | dev | **SC** | 10.37 | +0.243 [-0.435, +0.875] | 0.2494 | +0.0051 |
| Total | test (141 / 5) | served | 13.55 | - | 0.2581 | - |
| Total | test | **V9 carry** | 13.50 | +0.054 [-0.230, +0.400] | 0.2552 | +0.0029 |
| Total | test | **SC** | 13.22 | +0.326 [+0.037, +0.597] | 0.2526 | +0.0055 |
| Total | test | (first addendum) A1 shift | 13.23 | +0.318 [+0.042, +0.597] | 0.2529 | +0.0052 |
| Moneyline | test (115 / 5) | served | - | - | 0.2374 | - |
| Moneyline | test | **N7@spread-fit** | - | - | 0.2371 | +0.0003 [-0.0016, +0.0019] |
| Moneyline | test | (first addendum) M6 | - | - | 0.2350 | +0.0018 [-0.0141, +0.0160] |

**Family verdict** (K = 5, Holm): every member is **INSUFFICIENT-N** (5 test days < 10).

- Test-day accuracy p values:
  - N8: 0.49;
  - N7: 0.88;
  - V9: 0.70;
  - SC: 0.014, which becomes 0.068 after Holm;
  - moneyline N7: 0.72.
- **SC's gain is the A1 shift, not the new features.** The ridge intercept carries the season mean shift, and SC
  bets the same 116 totals as the A1 rule.

**Daily PnL on TEST days** (fixed rule p - ask - fee >= 0, one bet per game-market; moneyline served side)

| Market | Rule | Flat bets | Flat net U | Flat mean/day | Positive days | Edge-scaled staked / net U |
|---|---|---|---|---|---|---|
| Spread | served as served (every key) | 228 | -14.23 | -2.85 | 2/5 | 237.7 / -1.59 |
| Spread | control: same rule on served p | 141 | +8.81 | +1.76 | 3/5 | 187.8 / +14.51 |
| Spread | **N8** | 144 | -3.00 | -0.60 | 3/5 | 177.0 / +8.42 |
| Spread | **N7** | 141 | +7.25 | +1.45 | 2/5 | 189.0 / +14.32 |
| Spread | A1 / bc (first addendum sources) | 140 / 127 | +6.16 / +8.06 | +1.23 / +1.61 | 3/5 / 4/5 | +12.45 / +17.98 |
| Total | served as served | 143 | -5.68 | -1.14 | 1/5 | 148.9 / -14.01 |
| Total | control | 110 | -9.43 | -1.89 | 1/5 | 131.8 / -16.24 |
| Total | **V9** | 119 | **+1.80** | +0.36 | 3/5 | 150.1 / -0.73 |
| Total | **SC** | 116 | -4.03 | -0.81 | 2/5 | 112.4 / -2.63 |
| Total | first-addendum dev pick (A1) / prior pick (V10) | 116 / 18 | -4.03 / -0.46 | -0.81 / -0.09 | 2/5 / 1/5 | -3.71 / -0.40 |
| Moneyline | served as served | 115 | -14.36 | -2.87 | 0/5 | 79.7 / -6.70 |
| Moneyline | control | 85 | -4.76 | -0.95 | 2/5 | 96.6 / +0.24 |
| Moneyline | **N7@spread-fit** | 83 | -3.16 | -0.63 | 1/5 | 94.7 / +1.39 |
| Moneyline | first-addendum prior pick (M6) | 36 | -10.35 | -2.07 | 1/5 | 22.1 / -6.39 |

**Paired against the control** (test days, flat):

| Candidate | Rule - control | p |
|---|---|---|
| spread N8 | -11.8U | 0.18 |
| spread N7 | -1.6U | 0.68 |
| total V9 | +11.2U | 0.14 |
| total SC | +5.4U | 0.63 |
| moneyline N7 | +1.6U | 0.55 |

**Dev days (totals only):**

| Candidate | Flat net U | Edge-scaled net U |
|---|---|---|
| V9 | -1.01 | -5.76 |
| SC | -0.50 | -1.75 |
| served control | -0.76 | -3.32 |

**Reading it.**

- **No player feature improves accuracy.** On spread, N8 and N7 are flat or slightly worse.
- **V9 carry is unstable.** It was clearly *worse* on the dev days (-0.42 MAE, CI below 0) and about even on test.
  Its +1.8U test PnL against -9.4U for the control is not supported by its own accuracy or by the dev days.
- **No player feature is profitable or distinguishable from zero.** Profit here is the betting rule's, not the
  features'. The control already makes the spread money, and the player features do not add to it.
- **Flags.**
  - The SC prior-season holdout was significantly *worse* (-0.004 MAE, p 0.009). It was pinned anyway because
    the pinned selection rule used validation only.
  - Moneyline `N7@spread-fit` shifts the served probability by the change in P(margin > 0) implied by the
    spread-fit adjustment at the served margin scale.
- **Not built (or not available):**
  - **CBBD groups** (N13 roster/experience, N15 AP poll, and J1/J2 which contain them): there is no 2026-27 CBBD
    cache, and the CBBD-key presence check was refused by the session's permission guard, so it was skipped as
    instructed.
  - **Coach:** phase-1 DATA-GAP.
  - **Referee crews:** no local officials data.
  - **Conference tier:** not attempted beyond N10's conference-game term.
  - **Dated injury reports:** no local source. Availability is inferred from boxes (N7).

## 5. Features workstream (operator addition)

**K_feat = 29**: every buildable phase-1 (a)-cell ridge, 15 spread and 14 total. Each was frozen on the phase-1
train window.

**Scope of this first stage.** No new feature was built here and nothing was fetched. This stage is covered by
the 29 frozen phase-1 ridges plus the carry-over grid extension. The player-level additions came later, in
section 5A.

- **Evaluation.** Each feature is scored on accuracy and on PnL under one fixed rule: p - ask - fee >= 0, one bet
  per game-market, flat. PnL is paired against the same rule with adjustment 0.
- **Holm.** Over the 29 test-day dMAE tests:
  - Three spread features come out *worse* at Holm p 0.01: N10 -0.042, V2 -0.006, V4 -0.010.
  - Nothing comes out better.
  - With 5 day clusters those p-values are not trustworthy, so every feature is INSUFFICIENT-N.

| Feature | Prior-season validation dMAE vs served (vs A1) | Test dMAE [95% CI] | Test PnL rule / control (U) | Rule - control U, test | Helps |
|---|---|---|---|---|---|
| spread N1 four factors, offense | +0.021 (+0.021) | +0.043 [-0.006, +0.080] | +10.92 / +8.81 | +2.11 | accuracy + PnL vs control |
| spread N2 four factors, defense | +0.009 | +0.024 [-0.033, +0.066] | +9.39 / +8.81 | +0.57 | accuracy + PnL vs control |
| spread V7 3P%/FT% regression | +0.021 | +0.058 [-0.005, +0.110] | +6.57 / +8.81 | -2.25 | accuracy only |
| spread V1 opponent-adjusted efficiency | +0.004 | +0.004 [-0.016, +0.028] | +4.17 / +8.81 | -4.65 | accuracy only |
| spread V2 recency, V3 margin caps, V4 EB carry-over, V5 team home court, V8 rest/travel, N3 shot profile, N4 defensive style, N5 tempo, N9 form/close-luck/SOS, N10 splits/neutral, N11 schedule/travel/altitude | +0.000 to +0.015 | -0.042 to -0.001 | -0.73 to +7.14 / +8.81 | -9.55 to -1.67 | neither |
| total N1 / N2 / N3 / N4 / N5 (four factors, shot profile, defensive style, tempo) | +0.118 to +0.154 (vs A1 +0.017 to +0.053) | +0.33 to +0.47 | -4.71 to -0.71 / -9.43 | +4.7 to +8.8 | accuracy + PnL vs control |
| total N9 / N10 / N11 (form, splits, travel) | +0.079 to +0.108 (vs A1 -0.023 to +0.007) | +0.25 to +0.39 | -6.0 to +0.73 / -9.43 | +3.4 to +10.2 | accuracy + PnL vs control |
| total V1 / V2 / V4 / V6 / V7 / V8 (efficiency, recency, carry-over, tempo-adjusted totals, 3P regression, rest) | +0.100 to +0.154 (vs A1 -0.002 to +0.053) | +0.22 to +0.43 | -5.37 to +1.59 / -9.43 | +4.1 to +11.0 | accuracy + PnL vs control |

Per-feature numbers are in `doc_tables.md` (section Features).

- **Total features vs the shift.** Every total feature's prior-season gain over the A1 shift alone is
  -0.02 to +0.05 points. Their 2026-27 gain is mostly the intercept that A1 already carries.
- **Spread features.** No spread feature beats served by more than +0.06 MAE.
- **Overall.** No feature turns a loss into a reliable profit.

**Extended early-season carry-over grid.** Prior seasons only; K = 102 (78 spread + 24 total), via
`carryover.py`. The old grid's optimum was not bracketed, so the grid was extended past it.

| Market | Old best | Extended best | Bracketed? | Validation early gain vs served [CI] | Holdout gain (PROVISIONAL) |
|---|---|---|---|---|---|
| Spread | ridge lam0 5, rho 0.8 (9.626) | ridge **lam0 20**, rho 1.0 (9.609) | lam0 interior (35 worse), rho at its natural max 1.0 | +0.021 [+0.002, +0.040] | -0.006 [-0.018, +0.005] |
| Total | points lam0 5, rho 0.8, 30-day decay, frozen league mean (13.130) | points **lam0 8**, same (13.128) | lam0 interior (5 / 12 worse) | +0.133 [+0.013, +0.264] | +0.066 [+0.009, +0.122] |

- **The optimum is now bracketed.** Stronger carry-over helps a hair on spread validation and nothing on the
  holdout.
- **Total.** The best is practically the old candidate, which was already read on 2026-27: it was 0.21 MAE
  *worse* there (inv-ratings doc).
- **Nothing new was pinned forward.**

**Feature triage** (the operator's list):

- **Already in the phase-1 library**, carried as the frozen fits above:
  - better decay/recency: V2;
  - opponent-adjusted efficiency: V1;
  - tempo-adjusted four factors and pace/total: N1, N2, N5, V6;
  - home court and neutral terms: V5, N10;
  - schedule strength: N9 (sos5);
  - rest/travel and back-to-back: V8, N11 (games last 7, travel km, time zone);
  - altitude: N11 (elevation difference; V5 keeps it in served);
  - early-season shrinkage: V4, plus the carry-over grid above;
  - margin caps: V3;
  - 3PT% luck shrinkage: V7;
  - free-throw rate: N1 (ftr) and N3 (ft points);
  - turnover/rebound rates: N1, N2;
  - close-game luck: N9;
  - day-of-week and conference effects: the inv-segments read, no stable bias.
- **Not attempted in the first stage** (built in section 5A, except CBBD):
  - player availability (N7), roster structure (N6 star dependence), returning production and transfer
    continuity (V9, N8, N12):
    - No 2027 `pit_player_features` rows exist.
    - Local raw material does exist: 2026-27 ESPN player boxes for 25 days (`data/features/ncaab/player_boxes`),
      and prior-season player events under `data/research/ncaab_external/{espn_player_boxes,player_events_v5}`.
    - So a PIT rebuild for 2027 looks possible.
    - `data/research/ncaab_market/raw_stats` is team-level only.
  - CBBD roster/experience and the AP poll (N13, N15):
    - There is a `data/research/ncaab_external/cbbd` cache, but its 2027 coverage was not checked.
    - The `.env` key was not checked, because the secret-file guard blocks reading it.
- **NOT RUN, with no local source:**
  - coach effects;
  - referee/crew tendencies;
  - dated public injury reports (a new ESPN fetch was authorised, but there was no time to build and validate a
    PIT-safe injury source in this run).

## 6. Risk controls (descriptive; prior-pick portfolio)

On the prior-pick portfolio, all days:

- max 10 bets/day: -5.3U flat, -3.5U edge;
- one bet per game across markets: -8.0U flat / -4.9U edge;
- a 15U/day exposure cap: -9.0U flat / -6.2U edge;
- skipping wide quotes (ask sum > 104c): -11.0U flat / -6.9U edge;
- no loss stop: -6.2U edge.

Against the base of -10.0U flat / -6.2U edge, the controls trim the loss and the worst day (to about -2.4U). They
cannot make a losing rule positive.

The rebated API fee (0.0695 x 30% = 0.021 coefficient) adds bets but does not change any sign:

- dev pick total: -2.9% on test;
- prior pick total: -3.0%;
- moneyline M6: -30.2%.

## 7. Forward scoreboard (the only clean days from here)

`scripts/ncaab_research/daily_261127/scoreboard.py` is read-only. For each completed Eastern game day from
2026-11-27, it scores:

- the pinned picks;
- the prior-pick portfolio;
- served-as-served;
- the live and paper cohort bands.

It scores each on flat and edge-scaled sizing and appends one record per (date, rule, sizing) to
`outputs/ncaab/daily_scoreboard_261127.jsonl`. It is idempotent.

It refuses:

- days <= 11-26;
- days not yet over;
- days with no local box directory;
- days with a missing final, or with a first-sighting key that has no local ESPN box yet (`--allow-partial`
  overrides both; the count is recorded).

It is not scheduled. Run it after the daily ingest:

```
.venv\Scripts\python scripts\ncaab_research\daily_261127\scoreboard.py --day 2026-11-27
.venv\Scripts\python scripts\ncaab_research\daily_261127\scoreboard.py --through 2026-12-20
```

- **Plumbing checks.**
  - A dev-day dry run on 11-20 reproduced the read exactly:
    - dev pick -2.10U flat / -1.57U edge on 6 bets;
    - prior pick -1.03U / -0.51U on 3 bets.
  - The outcome-free frame builder, run on 11-22..11-26, matches the pinned inputs exactly for every decision
    point in every market:
    - row counts;
    - asks;
    - `p_served`, `p_v10`, `p_a1` and moneyline `p_m6`, which also confirms the box-file neutral flag.
- **Not scored here.** The walk-forward rule needs the feature-library rebuild (its bc / feature sources), so the
  scoreboard does not score it.

## Protocol, K and caveats

- **Order.** The work ran in this order:
  1. prior-season discovery (proxy-price rule grid, carry-over grid);
  2. outcome-free 2026-27 inputs (content sha `inputs_manifest.json`);
  3. development-day selection, with the finals index stopped at 11-20 and test rows dropped before the join;
  4. pin, committed in c7c85617;
  5. one test read (`read_log.jsonl`, one line).
- **Rule grid.** K_rule = 84:
  - sources: spread served/A1/C4/V10/bc, total the same, moneyline served/M6;
  - edge after fee >= 0, 2% or 4%;
  - edge cap none or 12%;
  - moneyline price filter all or 35-65c.
- **Selection.** The best mean daily flat PnL, abstaining if <= 0.
- **Multiple comparisons.** Bonferroni over 84 would demand p < 0.0006 per rule. Nothing comes close, so no
  deflated-Sharpe correction is needed to reject.
- **Feature family.** K_feat = 29, Holm. The 102 carry-over specs were prior-only.
- **Plumbing.** Served counts and units reconcile exactly with the earlier reads:
  - spread 228 / -14.23U;
  - total 203 / -6.87U;
  - moneyline 115 / -14.36U.
- **The test window is not blind (PROVISIONAL).** These 5 days were read by addenda 1-4 and the inv reads, and
  the per-date PnL was visible in earlier docs. The grid was built mechanically as a cross-product to limit that
  bias.
- **Spread and moneyline have no development day**, so their picks came only from prior seasons at a proxy price:
  - the ESPN close at 51c both sides;
  - moneyline at the spread-implied fair + 1c.
- **Edge-scaled caveat.** Served moneyline rows before 11-25 carry the then-current 1.0U moneyline cap, so served
  rows use their stored units. The buyer's cohort windows and whitelist are not replayed. Edge-scaled shows "what
  this rule would stake under the chain", not what the buyer actually bought.
- **11-26 is thin locally** (21 box files), so a few late games may lack finals.
- **Commit trailer.** Commits are signed `Claude Opus 5.5`, the model that actually ran this. The brief asked
  for Sonnet 5.5.

## Provenance

- **Code** in `scripts/ncaab_research/daily_261127/`:
  - `core.py`: sizing, daily stats;
  - `daily.py`: stages prior / inputs / dev / pin / read;
  - `carryover.py`;
  - `report.py`;
  - `scoreboard.py`.
- **Tests:** `tests/research/test_ncaab_daily_261127.py` (64). They cover:
  - sizing parity with `src` `units.edge_scaled_units`;
  - buyer caps;
  - day stats;
  - the dev-join leak guard;
  - the one-read guard, plus a monkeypatch mutation proof;
  - the scoreboard refusals and idempotence.
- **Outputs** in `outputs/ncaab/daily_261127/`: prior_proxy, coverage, inputs_manifest, dev_selection,
  carryover_discovery, read_result, read_log, doc_tables.
- **Untouched:** `outputs/ncaab/research_261120/read_log.jsonl` and every earlier addendum.
