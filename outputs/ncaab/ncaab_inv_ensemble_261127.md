# NCAAB line-anchored rebuild and ensemble (quick 261127-inv-ncaab-line-ensemble)

Written 2026-11-27 from `outputs/ncaab/inv_ensemble_261127/discovery.json` (prior seasons) and `read_result.json`
(one logged read of settled 2026-27 games, 2026-11-27T23:02:58Z, addendum sha `7d26f053bfc8`). Research only:
nothing served, promoted, wired or written to src/, config, calibrators, ledger or buyer state. Prices are in
percent or cents.

**Bottom line.**

- **Nothing beats the ESPN close.** No blend of served + line and no line + ridge/GBM residual beats the close on
  prior-season out-of-sample accuracy by more than noise.
- **The served models add nothing beyond the close.** The blend weight on served falls to zero or below by
  2025-26.
- **On settled 2026-27 games, the close (and close + k) is more accurate than served** on every market, but no
  pinned test clears Holm.
- **Most of the totals gap is the known -2.0 point v6 bias.** Served v6 + the frozen S0 shift matches the close
  (-0.011 MAE).
- **The decision-time version (market-implied centre from the Polymarket quote + k)** gains +0.29 MAE points on
  totals, with a CI spanning 0.
- **PnL: nothing.** Line-anchored rules barely fire.

## Served vs candidate on settled 2026-27 games (PRIMARY; game days <= 2026-11-26)

Positive change = more accurate than served. Brackets are 95% CIs clustered by game date. "Tip-time" rows use the
ESPN close, which is stamped at tip, after every served decision, so they are a ceiling, not a deployable forecast.
Probabilities are scored at the served row's own (Polymarket) line.

**Total (served v6 cohort, 495 scored games, 16 dates)**

| Model | MAE | Change vs served [95% CI] | RMSE | Bias (actual - pred) | Over Brier | Log-loss | Over/under hit |
|---|---|---|---|---|---|---|---|
| Served total v6 | 12.829 | - | 16.202 | -2.01 | 0.2486 | 0.6905 | 53.9% |
| Served v6 + frozen S0 shift (-1.79) | 12.643 | +0.185 [+0.031, +0.328] | 16.078 | -0.22 | 0.2456 | 0.6842 | 58.6% |
| ESPN close, raw (tip-time) | 12.619 | +0.210 [-0.129, +0.549] | 15.962 | -0.27 | 0.2436 | 0.6801 | 55.6% |
| **Candidate: close + k (+0.72), normal pmf (tip-time)** | 12.655 | **+0.174 [-0.144, +0.500]** | 15.990 | -0.99 | 0.2447 | 0.6825 | 55.6% |
| Blend B1: close + 0.08 x (served - close) (tip-time) | 12.682 | +0.146 [-0.133, +0.447] | 16.003 | -1.41 | 0.2453 | 0.6836 | 55.6% |
| **Decision-time: Polymarket-implied centre + k** (201 keys, 12 dates) | n/a | **+0.291 [-0.257, +0.696]** | n/a | n/a | n/a | n/a | n/a |

The decision-time row is scored on its own 201 games (earliest quoted total key per game). The read stored only
the paired difference, so its MAE level is not shown.

**Spread (served v7 cohort from 2026-11-21, 254 games, 6 dates: INSUFFICIENT-N by the < 10 dates rule)**

| Model | MAE | Change vs served [95% CI] | RMSE | Bias | Cover Brier | Log-loss | Cover hit |
|---|---|---|---|---|---|---|---|
| Served spread v7 | 9.890 | - | 12.422 | -0.85 | 0.2508 | 0.6944 | 50.0% |
| Served v7 + S0 (+0.07) | 9.900 | -0.010 [-0.015, -0.006] | 12.427 | -0.91 | 0.2511 | 0.6950 | 50.0% |
| ESPN close, raw (tip-time) | 9.736 | +0.154 [-0.077, +0.415] | 12.207 | -0.83 | 0.2454 | 0.6837 | 56.7% |
| Close + k (+0.12) (tip-time) | 9.751 | +0.139 [-0.090, +0.393] | 12.216 | -0.95 | 0.2459 | 0.6847 | 53.1% |
| **Candidate RS_a1: close + ridge(served gap, library) (tip-time)** | 9.749 | **+0.141 [-0.053, +0.350]** | 12.189 | -0.77 | 0.2438 | 0.6803 | 54.7% |
| Blend B1: close + 0.13 x (served - close) | 9.746 | +0.143 [-0.054, +0.374] | 12.211 | -0.95 | 0.2456 | 0.6840 | 54.3% |

**Win (served moneyline v7m cohort, 120 games, 6 dates: INSUFFICIENT-N)**

| Model | Margin MAE | Change [95% CI] | Win Brier | Change [95% CI] | Log-loss | Accuracy |
|---|---|---|---|---|---|---|
| Served v7m (expected margin, served probability) | 9.459 | - | 0.2388 | - | 0.6678 | 55.8% |
| Candidate: close + k, normal pmf at 0 (tip-time) | 9.055 | +0.403 [+0.141, +0.807] | 0.2344 | +0.0044 [-0.0075, +0.0126] | 0.6539 | 58.3% |
| ESPN moneyline close-fair price (118 games) | - | - | 0.2362 | +0.0067 vs served [-0.0100, +0.0165] | 0.6599 | 56.7% |

**Against the line on the ESPN cohort (1,125 rated D1 games with a close and a final, 25 dates; descriptive)**

| Market | Close raw MAE / RMSE | Close + k: change vs raw | Best-L residual model on validation: change vs raw |
|---|---|---|---|
| Margin | 9.488 / 11.945 | -0.006 [-0.013, +0.000] | RL_a1000 (ridge over 15 groups + line terms): -0.012 [-0.080, +0.058] |
| Total | 13.108 / 16.801 | -0.021 [-0.067, +0.029] | LX (line-level OLS): -0.001 [-0.028, +0.024] |
| Win (Brier) | close + k pmf 0.1487 | ESPN moneyline close-fair beats it by 0.0025 [0.0010, 0.0036] on the 1,040 shared games | RL_a1000 pmf: +0.0005 vs close + k |

**Calibration on 2026-27** (probability bin: n, mean predicted % vs observed %; at the served row's line)

| Cohort | Served | Candidate |
|---|---|---|
| Total v6 (over) | 30-40%: 7, 36.0 vs 57.1; 40-50%: 180, 47.0 vs 39.4; 50-60%: 255, 55.1 vs 50.6; 60-70%: 53, 62.2 vs 49.1 | close + k: 30-40%: 17, 38.2 vs 17.6; 40-50%: 212, 47.2 vs 42.0; 50-60%: 246, 53.5 vs 50.4; 60-70%: 20, 63.2 vs 70.0 |
| Spread v7 (home cover) | 30-40%: 40, 36.5 vs 47.5; 40-50%: 89, 45.2 vs 43.8; 50-60%: 90, 54.7 vs 40.0; 60-70%: 29, 63.5 vs 48.3 | RS_a1: 30-40%: 15, 38.7 vs 40.0; 40-50%: 75, 45.8 vs 36.0; 50-60%: 157, 52.0 vs 46.5; 60-70%: 6, 61.6 vs 66.7 |
| Moneyline v7m (home win) | 40-50%: 26, 44.7 vs 57.7; 50-60%: 15, 55.3 vs 26.7; 60-70%: 21, 65.8 vs 66.7; 70-80%: 16, 74.6 vs 43.8 | close + k: 40-50%: 26, 44.2 vs 42.3; 50-60%: 31, 57.4 vs 54.8; 60-70%: 26, 65.8 vs 42.3; 70-80%: 10, 76.5 vs 80.0 |

Bins with fewer than 5 games are omitted.

- **Totals:** served v6 is overconfident on overs, and the close + k bins sit closer to observed in the two big
  bins.
- **Spread:** the 50-60% bin of the candidate still over-predicts covers (52.0 vs 46.5).
- **Moneyline:** every bin holds 10-31 games, so these are noise-level.

**Reproduction check.** The served rows reproduce the earlier forward reads exactly:

- total v6: MAE 12.829, bias -2.01, Brier 0.2486;
- S0: +0.185 [+0.031, +0.328];
- ESPN cohort close + k: 9.494 / 13.129;
- total control: 76-79, -10.19U.

### Pinned family (K = 6, Holm, two-sided; every label PROVISIONAL: the <= 11-26 window was read before for other candidates)

| Member | n / dates | Served loss - candidate loss [95% CI] | p | Holm p | MDE (iid, Holm K) | Verdict |
|---|---|---|---|---|---|---|
| F1 total MAE, close + k vs served v6 | 495 / 16 | +0.174 [-0.144, +0.500] | 0.30 | 1.000 | 0.61 | **NO-DIFFERENCE** |
| F2 total MAE, close + k vs served v6 + S0 | 495 / 16 | -0.011 [-0.343, +0.326] | 0.97 | 1.000 | 0.68 | **NO-DIFFERENCE** |
| F3 margin MAE, RS_a1 vs served v7 | 254 / 6 | +0.141 [-0.053, +0.350] | 0.17 | 1.000 | 0.53 | **INSUFFICIENT-N** |
| F4 win Brier, close + k pmf vs served v7m | 120 / 6 | +0.0044 [-0.0075, +0.0126] | 0.41 | 1.000 | 0.019 | **INSUFFICIENT-N** |
| F5 over Brier at the served line, close + k vs served v6 | 495 / 16 | +0.0039 [-0.0034, +0.0113] | 0.30 | 1.000 | 0.014 | **NO-DIFFERENCE** |
| F6 total MAE, decision-time centre + k vs served v6 | 201 / 12 | +0.291 [-0.257, +0.696] | 0.26 | 1.000 | 0.96 | **NO-DIFFERENCE** |

- **MDE caveat.** Every point estimate is below its MDE. The MDEs use the prior-season per-game SD and are iid,
  not date-clustered, so they understate the true MDE.
- **F2 is the cleanest reading.** Once the known v6 bias is removed, the close and served v6 are equally accurate
  on these 495 games.

### PnL (descriptive only; first-sighting keys at the real two-sided ask, 1U flat, net of 0.07 x p x (1 - p))

The line-anchored rules use a decision-time anchor: the market-implied centre backed out of the key's own quote.
The ESPN close is never used here.

| Market | Rule | Bets | W-L | Units net | ROI net [95% CI] | ROI MDE |
|---|---|---|---|---|---|---|
| Spread (199 keys, 5 dates) | Served as served | 199 | 101-97 | -9.76 | -4.9% [-20.9, +10.3] | 18 |
| | CONTROL: served probability - ask - fee >= 0 | 141 | 80-61 | +8.81 | +6.3% [-6.9, +22.1] | 22 |
| | ANCHOR: (centre + k) probability - ask - fee >= 0 | 0 | - | 0 | - | - |
| | CANDIDATE: RS_a1 at the centre | 59 | 39-20 | +14.24 | +24.1% [+8.3, +45.9] | 34 |
| Total (203 keys, 12 dates) | Served as served | 203 | 104-97 | -4.87 | -2.4% [-17.0, +17.2] | 19 |
| | CONTROL | 156 | 76-79 | -10.19 | -6.6% [-22.7, +16.5] | 21 |
| | ANCHOR = CANDIDATE (close + k) at the centre | 0 | - | 0 | - | - |

Paired against the control, per key (no bet = 0):

- **Spread candidate:** +5.42U, +0.027 [-0.076, +0.117] per key.
- **Spread anchor:** -8.81U (no bets, so this is just minus the control's PnL).
- **Total anchor/candidate:** +10.19U, +0.051 [-0.119, +0.180] per key. Also no bets: it is minus the control's
  -10.19U.

**Why these rows differ from `ncaab_challenger_261127.md`.** The challenger doc shows served spread at 228 bets
and -14.23U, and served total at 104-99 and -6.87U. This table counts only keys with a two-sided decision quote
(`decision_quotes.jsonl`: 199 of 229 spread keys and 203 of 205 total keys), because the anchor needs both asks.
It is the same ledger and the same asks, over a smaller set of keys.

**Not built: moneyline PnL.** The moneyline keys have no extracted decision quotes.

**Stale-close filter.** It does not apply. As in addendum-1, `clv_exclusions` acts on stored Polymarket closes,
and no read here uses one: the anchors are the ESPN close (accuracy) and the decision-time quote (PnL).

**Reading the PnL.**

- **Mostly no bets.** A line-anchored probability sits within about 1-2c of the market fair. The fee is about
  1.75c and the half-spread about 1c, so the rule almost never clears the ask.
- **Totals.** The anchor gives the selection about 1.2c less than the ask on average, and 0 of 203 keys qualify.
- **The spread candidate's +24% is not evidence.**
  - It rests on 59 bets over 5 game dates, and a 5-cluster bootstrap is unreliable.
  - The ROI MDE is 34 points, and the candidate - control difference includes 0.
  - Several rules were looked at.

## Prior seasons: discovery and the honest check

### Protocol

- **Data:** the phase-1 library (39,346 games, seasons 2019, 2020, 2022-2026) joined to <= 2025-26 outcomes through
  the guarded phase-1 path.
- **Fits:** the phase-1 train window (< 2023-12-18).
  - L specs (no served input) use every train row with a close: 23,843.
  - S specs need the served mean: 23,843 for spread, but only 7,449 for totals (served totals exist from 2023).
- **Spec choice:** validation only (2023-12-18 .. 2025-02-09, 8,091 games). The rule takes the lowest validation
  MAE, then falls back to L0 (close + k) unless the date-clustered 95% lower bound of the gain vs L0 is > 0.
- **Honest check:** the phase-1 holdout (>= 2025-02-09; 7,407 spread / 7,412 total games, 203 dates). It was
  already read in phase 1, so this is PROVISIONAL.

### Chosen specs

| Market | L family (no served) | S family (may use served) | pmf |
|---|---|---|---|
| Spread / margin | L0 (best RL_a1000 +0.018 [-0.000, +0.035]: fell back) | RS_a1 (+0.021 [+0.002, +0.041] on validation) | normal, SD 11.13 / 11.08 |
| Total | L0 (best LX +0.002 [-0.010, +0.013]) | L0 (every S spec was worse than L0) | normal, SD 16.72 |

**Honest check on the holdout (PROVISIONAL).** MAE is shown; RMSE is in brackets.

| Arm | Spread MAE (RMSE) | Total MAE (RMSE) |
|---|---|---|
| ESPN close, raw | 8.845 (11.161) | 13.198 (16.736) |
| Close + k | 8.846 (11.162) | 13.217 (16.724) |
| B1 blend (train weight: spread 0.126, total 0.077) | 8.847 (11.170) | 13.234 (16.730) |
| RS_a1 (chosen S spread) | 8.847 (11.174) | n/a |
| Served (v7 margin / v6 total) | 9.031 (11.454) | 13.606 (17.222) |

- **Spread:**
  - RS_a1 vs close + k: -0.001 [-0.023, +0.020]. Its validation pass did not hold.
  - B1 vs close + k: -0.001 [-0.009, +0.006].
- **Totals:**
  - B1 is worse than close + k by 0.017 [0.008, 0.027].
  - Close + k is worse than the raw close by 0.019 [0.001, 0.037]: the train k = +0.72 did not carry.
- **Multiplicity.**
  - RS_a1 was the only one of 34 mean specs whose validation gain over L0 cleared a plain 95% bound, which is about
    what chance gives at 34 looks.
  - Only L0, B1, the chosen specs and the raw / served baselines were scored on the holdout. The RL / GS / GL / B2
    / B3 verdicts rest on validation alone.
- **Best blend's gain vs served** (holdout): spread +0.184 [+0.129, +0.247], total +0.372 [+0.286, +0.462]. The
  close alone gives the same: +0.185 / +0.390. **The gain is the line, not the blend.**
- **Answer to question (4).** Nothing beats the line on prior-season out-of-sample accuracy by more than noise.

### Blend weight on served

The weight w is the gap coefficient in close + w x (served - close).

| Season | Spread w, fitted in season | Spread w, walk-forward (seasons < s) | Walk-forward MAE gain vs close + k | Total w in season | Total w walk-forward (gain) |
|---|---|---|---|---|---|
| 2019 | 0.32 | - | - | - | - |
| 2020 | -0.01 | 0.32 | -0.016 | - | - |
| 2022 | 0.12 | 0.18 | -0.003 | - | - |
| 2023 | 0.03 | 0.16 | -0.008 | 0.04 | - |
| 2024 | 0.08 | 0.13 | -0.001 | 0.17 | 0.04 (+0.005) |
| 2025 | -0.08 | 0.12 | -0.003 | -0.01 | 0.10 (-0.001) |
| 2026 | -0.09 | 0.08 | -0.001 | 0.04 | 0.07 (+0.010) |

- **Spread:** the walk-forward blend lost to close + k in every season.
- **Served sources by season:**
  - 2019-2022: `confirmation_v5_preds`.
  - 2023-2024: the v7 export. Outcome-free check: these equal the leave-one-season-out preds, so they are out of
    season, not in-sample.
  - 2025-2026: out of sample.
- **Totals:** the served export already shrinks toward the ESPN close. Live v6 shrinks toward the Polymarket mid,
  so the total weight would not transfer anyway.

### pmf

A normal was kept for both markets, chosen on validation by mean Brier at the close +- {0, 3, 6, 10} points plus
win Brier for spread:

- the |line|-bucket x early-season normal and the empirical residual quantiles improved this by at most 0.0002,
  with CIs including 0;
- the t8 was worse.

Validation criteria (mean Brier at offsets / win Brier), spread L:

| pmf | Offsets | Win |
|---|---|---|
| normal | 0.20431 | 0.17766 |
| t8 | 0.20445 | 0.17806 |
| empirical | 0.20425 | 0.17770 |
| bucket | 0.20427 | 0.17762 |

Totals, offset Brier: normal 0.22523, t8 0.22515, empirical 0.22504, bucket 0.22523.

**On the holdout (PROVISIONAL), normal pmf:**

| Market | Family | Brier at close | Brier at offsets | Win Brier |
|---|---|---|---|---|
| Spread | L (= close + k) | 0.25006 | 0.20571 | 0.17566 |
| Spread | S (RS_a1) | 0.25023 | 0.20587 | 0.17606 |
| Total | L = S | 0.25050 | 0.22773 | n/a |

On spread S, RS_a1 is worse than close + k on every measure: -0.00017 [-0.00094, +0.00060],
-0.00015 [-0.00063, +0.00032] and -0.0004 [-0.0010, +0.0002].

The ESPN moneyline close-fair price is a better win probability than any pmf off the spread. On 1,040 2026-27
ESPN-cohort games it beats close + k by 0.0025 Brier [0.0010, 0.0036]. On the 118-game v7m cohort it is ahead of
served v7m by 0.0067 [-0.0100, +0.0165], which is not distinguishable from 0 over 6 dates.

## Log of ideas tried (discovery K = 50, all on <= 2025-26)

- **34 mean specs** (17 per market), validation MAE gain vs L0:
  - **L0** (close + train mean residual).
  - **LX:** close + OLS on line level, |line|, early-28-day flag, 1/(1 + n games), neutral, neutral x line.
  - **Blends:**
    - B1, the precision-weighted blend: close + w x (served - close).
    - B2: B1 with a line slope.
    - B3: B1 with gap x early and gap x 1/(1 + n) interactions.
  - **RL_a{1,10,100,1000}:** ridge over the 15 (spread) / 14 (total) buildable phase-1 groups (V1-V8, N1-N5,
    N9-N11, at their phase-1 validation grids) + the LX terms.
  - **RS_a{1,10,100,1000}:** RL + the gap terms.
  - **GL_g1/g2, GS_g1/g2:** HistGradientBoosting on the same designs, 2 configs.
- **Spread results:**
  - RS (+0.021) and RL (+0.017) were best on validation.
  - GBMs ranged -0.020 to +0.009.
  - Blends ranged -0.004 to +0.002.
- **Total results:**
  - Every S spec was worse than L0 (B1 -0.015, RS -0.04 to -0.07, GS -0.06 to -0.26).
  - The best L was LX at +0.002.
- **16 pmf specs:** normal / t8 / empirical / bucket for each market and family.
- **New features tried:**
  - the line level and |line|;
  - sample-size and early-season interactions with the served-minus-line gap;
  - neutral x line;
  - "rating minus line" gaps for every rating-type family (V1-V4, V6), through the target-b transform.
- **Not rebuilt from raw boxes:** four factors (N1/N2), adjusted efficiency (V1), tempo (N5/V6), rest/travel
  (V8/N11) and schedule strength (N9 SOS5) are already PIT library columns.
- **Not buildable for 2026-27:**
  - V9, N6, N7, N8, N12 (2026-27 player-feature rows absent);
  - N13 (CBBD roster), N15 (AP poll not fetched);
  - J1/J2;
  - shot zones and garbage time (play-by-play; ESPN terms decision pending);
  - KenPom / Torvik / EvanMiya (no account);
  - a timestamped decision-time ESPN line. The ESPN open has no timestamp, is absent before 2024, and shows sign
    swings, so it is not used.

## Protocol notes and disclosures

1. **Pin history.**
   - The first addendum (sha `07f6b6d6`, commit 738d5deb) was superseded **before the read** by sha `7d26f053`
     (commit 4bd4b38c). No outcome was read under the first.
   - The amendment replaced the plumbing check: the first one was never run.
   - Why it was replaced:
     - The first check was a level-neutral plain shuffle with 5 seeds over 4 testable members. 3 false passes in
       20 trip 10%.
     - A plain shuffle favours the arm with less within-date spread: served total v6 7.8 points vs the close
       10.2.
   - **The new check: a symmetric null.** actual* = the midpoint of the two arms + the residual from the midpoint,
     centred by date and permuted within date, over 400 seeds.
   - **Stop line: max(10%, null baseline + 5 points) = 14.25%.** An outcome-free dry run on synthetic actuals
     measured the null baseline at 9.25%: few-cluster bootstrap undercoverage.
   - The amendment also added the construction check and NaN-on-unrated (fail-closed) for RS_a1.
   - The stop margin was first set at +3 points (12.25%) and raised to +5 points (14.25%) before the final pin.
     The reason: a real leak drives the share toward 100%. The 10.5% read clears either line.
2. **Plumbing on the real read: NO_LEAK.**
   - The stop share is 10.5% (F1 11.25%, F6 9.75%; F2 9.75%, F5 10.25% reported).
   - **Under the first pin's literal 10% line, 10.5% would have been a STOP.** The line was moved pre-read, on the
     outcome-free null measurement above.
   - Construction check: PASS. Every family arm was fingerprinted before the join and was identical after it.
3. **Joins.**
   - Outcomes come from the locally ingested 2026-27 boxes (no new fetch). Joined: served 869, ESPN 1,125, keys
     431. In each, 2 games had conflicting sources and 1 had no local final.
   - The ESPN close is put in ledger orientation by espn_event_id, with a sign flip on the reversed
     neutral-site rows (65 spread, 65 total, 46 moneyline). Outcome-free checks: corr(served mu, close) 0.97 spread and 0.96 total; served line vs
     close 0.99.
4. **Cohorts.** These are the committed addendum-3 extracts (served rows, ESPN cohort, PIT features) and the
   addendum-1/2 keys and quotes, sha-pinned. Game days from 11-27 are left to addendum-4's W3.
5. **Untouched.** `outputs/ncaab/research_261120/read_log.jsonl` and all earlier addenda and modules (imported
   only).

## Recommendation (no action taken)

- **For accuracy, treat the ESPN close as the forecast to beat, and stop trying to beat it with this library.**
  - Prior seasons: served v6 trails the close by 0.39 MAE on totals, served v7 by 0.18 on margins.
  - 2026-27: the close is ahead on every market but not significantly, and once the -2.0 v6 total bias is removed
    the gap closes.
  - Nothing beyond the close moved accuracy on 23k-40k prior games.
- **The one deployable, like-for-like idea is the decision-time market-implied centre** from the key's own
  Polymarket quote, + k. It is +0.29 MAE on totals now, with the CI spanning 0. It is worth a shadow log, not a
  change.
- **Win probabilities: benchmark against the ESPN moneyline close-fair price.**
  - It beats our spread-derived pmf on 1,040 games (CI excludes 0).
  - It is ahead of served v7m, but only on 6 dates (CI includes 0).
- **No betting change.** A line-anchored model has no reason to disagree with the market, so it does not bet.
  The spread candidate's 59-bet result is descriptive noise until it survives a fresh window.

## Shadow-wiring plan (a plan only; no code was changed)

1. **Research logger.** A standalone script beside this module (not `cli/daily.py`), run manually or as its own
   `run_supervisor` task.
   - **Reads:** the runtime ledger (`mode=ro`), for new first-sighting ncaab-total-v6 and ncaab-spread-v7 keys.
   - **Computes per key:**
     - the market-implied centre from the key's two-sided quote (`implied_centre` with the frozen normal pmf);
     - centre + k;
     - the RS_a1 mean at the centre, NO_CALL on unrated rows.
   - **Writes** these beside the served mean and probability to `<runtime_root>/research/ncaab_line_shadow/<date>.jsonl`,
     with `observed_at_utc`, the quote snapshot time, pick_id and the addendum sha.
   - Outcome-free.
2. **Untouched.** `production.yaml`, `model.yaml`, the calibrators and `auto_buyer_state.json`.
3. **Fresh read.** One read on game days >= 2026-11-27 once >= 700 total games are logged, under a new addendum
   with the same F6 test. This keeps it separate from addendum-4's W3, which is the bias-correction candidate.

## Provenance

| Artifact | Path | sha / commit |
|---|---|---|
| Code | `scripts/ncaab_research/inv_ensemble_261127/ensemble.py` | read under file sha `5dc97cf9...` (commit 4bd4b38c) |
| Addendum | `scripts/ncaab_research/inv_ensemble_261127/addendum_inv_ensemble_261127.json` | `7d26f053bfc8...` (4bd4b38c); supersedes `07f6b6d6` (738d5deb) |
| Discovery / frozen fits | `outputs/ncaab/inv_ensemble_261127/discovery.json`, `frozen_fits.json` | 738d5deb |
| Coverage + MDE (outcome-free) | `outputs/ncaab/inv_ensemble_261127/coverage_mde.json` | 738d5deb |
| Null dry run (synthetic actuals) | `outputs/ncaab/inv_ensemble_261127/plumbing_null_dryrun.json` | 4bd4b38c |
| Read log / result / plumbing | `outputs/ncaab/inv_ensemble_261127/read_log.jsonl`, `read_result.json`, `plumbing.json` | one line, 2026-11-27T23:02:58Z |
| Tests | `tests/research/test_ncaab_inv_ensemble_261127.py` | 8 pass. Removal proofs: (1) the opt-in test fails ("reached guard without the opt-in") with the opt-in check removed; (2) the one-read test fails ("DID NOT RAISE SystemExit") with the refusal in `append_read_line` removed. Both were restored byte-identical (clean vs HEAD). |
