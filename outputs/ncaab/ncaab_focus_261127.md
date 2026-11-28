# NCAAB focus, 2026-11-28 (quick 261127-ncaab-focus)

Written for Vincent. You asked for two things: focus on NCAAB, aiming to be profitable every day on edge-scaled or
1U flat sizing; and fix and complete the research model, then compare it with served on the same settled games.

- **Research only.** Nothing served, promoted, configured, calibrated, ledgered or bought was changed, and no real-money
  action was taken.
- **Prices.** Every price is the real two-sided Polymarket ask plus the taker fee 0.07 x p x (1 - p).

## 0. Is NCAAB profitable day by day so far?

**No.** None of the three views below is profitable day by day.

1. **Real money.**
   - All 24 live fills were on the 2026-11-25 game day. Cost was $177.01, and the result was **-$74.90, or -42%**,
     fees included.
   - None of the rows below was a real-money fill after the cohorts went LIVE OFF on 11-26.
2. **Served as served.** All markets together, 1U flat, one bet per game and market:
   - Total: **-30.4U on 519 bets** over 12 game days.
   - 4 of 12 days positive (33%, CI 8-58%).
   - Worst day -23.7U (11-25).
3. **The research model.** Same rule as served, all markets:
   - Total: -1.4U on 103 bets.
   - 5 of 11 bet days positive (45%, CI 18-73%).
   - Worst day -3.6U.
   - It loses less because it bets about a fifth as often. It does not win.

**No clean day exists yet.** The Eastern clock was 23:55 on 11-27 when this ran, and there is no local 11-27 box
directory. So `daily_report.py` correctly refuses 11-27, and **everything below is PROVISIONAL**: every game day up to
11-26 was read by earlier phases.

**Actual buyer results by Eastern game day.** Fees come from the ledgers' own net PnL. Manual exits are listed apart.

| Game day | Book | Cohort | Fills | Cost | Avg price | W-L (open) | Fee | Model PnL | Manual exits (PnL) |
|---|---|---|---|---|---|---|---|---|---|
| 11-25 | **LIVE (real money)** | spread v7 (saved edge 5-12%) | 16 | $111.01 | 50.1c | 5-10 | $3.63 | **-$44.53** | 1 (-$0.70) |
| 11-25 | **LIVE (real money)** | total v6 (5-12% at the time) | 8 | $66.00 | 49.5c | 2-5 | $1.97 | **-$28.57** | 1 (-$1.10) |
| 11-25 | paper | moneyline v7m (legacy whitelist) | 3 | $30.00 | 53.2c | 2-1 | n/a | +$5.10 | 0 |
| 11-26 | paper | moneyline v7m >= 12% | 2 | $20.00 | 46.6c | 1-1 | $0.69 | +$7.09 | 0 |
| 11-26 | paper | spread v7 5-12% (paper twin) | 6 | $44.25 | 51.1c | 3-3 | $1.52 | -$0.92 | 0 |
| 11-26 | paper | total v6 5-12% (paper twin) | 5 | $39.45 | 50.1c | 3-2 | $1.38 | -$0.84 | 0 |
| 11-27 | paper | spread v7 5-12% | 17 | $125.10 | 50.8c | 10-6 (1 open) | $4.07 | +$19.51 | 0 |
| 11-27 | paper | total v6 5-8% | 3 | $16.55 | 51.2c | 0-3 | $0.57 | -$17.12 | 0 |

- **Paper by day:** +$5.10 (11-25), +$5.33 (11-26), +$2.39 (11-27, one fill open).
- **Real money:** -$74.90, all on 11-25.
- **Reconciliation:**
  - 45 settled buyer fills match their SQLite ledger result.
  - 12 buyer fills have ledger rows that are still unsettled; they are mostly 11-27 games.
  - Every settled, non-manual fill with a local final (38 of 38) grades the same against the local ESPN box score.
  - The 19 fills on 11-27 cannot be checked locally yet.
- **One manual exit was a winner.** Pick 630c191a was sold manually for -$0.70; its ledger row settled as a win.
- **The 11-27 paper results are the buyer's own settlement**, not yet verifiable locally.
- **The "flat v7/v6 tier"** is the served-as-served row in every table below.

## 1. Side by side: served vs ncaab-research-model-261127 (same games, every day PROVISIONAL)

**What the research model is.** One `predict(game_row, decision_time)` (`scripts/ncaab_research/focus_261127/model.py`),
with spec sha `a6335dc1bc74`, committed in e5a48aa2 before any 2026-27 outcome was read:

- **Total:** served v6 + the bc ridge (N1, N3, N5). The ridge intercept is the frozen -1.79 shift.
- **Spread:** served v7 + the bc ridge (V7, N1).
- **Probabilities at the line:** the heteroscedastic line-anchored SD form. On prior-season validation it beat every SD
  centred on the model mean (section 3, defect 2).
- **Moneyline:** M6, the served margin blended with the point-in-time spread line, with a heteroscedastic SD.

**Accuracy** on identical called games with a final. "> 0" means the research model is better; CIs are by game date.

| Market | Games / dates | Served MAE, bias | Research MAE, bias | dMAE [95% CI] | Served Brier / hit | Research Brier / hit | dBrier [95% CI] | Verdict (Holm, K = 9) |
|---|---|---|---|---|---|---|---|---|
| Spread (v7 from 11-21) | 203 / 5 | 9.645, -0.86 | 9.566, -0.74 | +0.079 [-0.022, +0.138] | 0.2511 / 50.7% | 0.2490 / 50.2% | +0.0021 [-0.0119, +0.0092] | INSUFFICIENT-N (< 10 dates) |
| Total (v6) | 201 / 12 | 12.674, **-1.97** | 12.339, -0.06 | **+0.335** [-0.040, +0.664] | 0.2570 / 51.7% | 0.2521 / 44.8% | +0.0049 [-0.0080, +0.0138] | NOT-DISTINGUISHABLE (Holm p 0.70) |
| Total, test days only | 141 / 5 | 13.550, -1.73 | 13.088, +0.12 | +0.462 [+0.092, +0.781] | 0.2581 | 0.2522 | +0.0059 | (inside the family above) |
| Moneyline (v7m) | 112 / 5 | margin 9.251 | M6 point 8.958 | +0.292 [-0.091, +0.614] | 0.2368 / 56.2% | 0.2350 / 57.1% | +0.0018 [-0.0141, +0.0160] | INSUFFICIENT-N |

**More accurate.**

- **Total:** the research model, by about 0.3 points of MAE. Almost all of that is removing served v6's -2.0 point bias.
  The CI touches zero and it does not survive Holm.
- **Spread and moneyline:** the research model by point estimate, but only 5 dates, so this is noise.

**Profitability:** same games, 1U flat, the rule p - ask - fee >= 0, one bet per game and market. Edge-scaled is the
ledger chain plus buyer caps.

| Market | Rule | Bets | W-L | Net U flat | ROI | Mean/day [95% CI] | Positive days | Worst day | Max DD | Edge-scaled staked / net U |
|---|---|---|---|---|---|---|---|---|---|---|
| Spread | Served as served (one per game-market) | 203 | 103-100 | -11.17 | -5.5% | -2.23 [-9.06, +3.23] | 3/5 | -15.34 | 19.07 | 223.4 / +1.26 |
| Spread | Control (served p, same rule) | 131 | 75-56 | **+9.87** | +7.5% | +1.97 [-1.77, +5.72] | 3/5 | -3.04 | 3.19 | 177.1 / +16.66 |
| Spread | **Research** | 15 | 9-6 | +2.74 | +18.3% | +0.69 [-1.00, +2.37] | 2/4 | -1.00 | 1.00 | 9.4 / +1.74 |
| Total | Served as served | 201 | 104-97 | -4.87 | -2.4% | -0.41 [-3.08, +2.52] | 4/12 | -6.77 | 14.91 | 204.4 / -16.60 |
| Total | Control | 144 | 70-74 | -10.40 | -7.2% | -0.87 [-3.15, +1.54] | 5/12 | -6.07 | 16.35 | 168.9 / -17.73 |
| Total | **Research** | 52 | 30-22 | **+6.21** | +11.9% | +0.56 [-0.48, +1.48] | 7/11 | -3.00 | 3.00 | 33.8 / +3.92 |
| Total, test days | **Research** | 29 | 17-12 | +3.93 | +13.6% | +0.79 [-0.38, +2.01] | 3/5 | -1.14 | 1.14 | 19.2 / +2.83 |
| Moneyline | Served as served | 115 | 64-51 | -14.36 | -12.5% | -2.87 [-4.61, -1.45] | 0/5 | -6.12 | 14.36 | 79.7 / -6.70 |
| Moneyline | Control | 85 | 50-35 | -4.76 | -5.6% | -0.95 [-2.60, +0.70] | 2/5 | -3.20 | 6.62 | 96.6 / +0.24 |
| Moneyline | **Research (M6)** | 36 | 17-19 | **-10.35** | -28.8% | -2.07 [-3.89, -0.17] | 1/5 | -5.35 | 10.35 | 22.1 / -6.39 |

**Paired daily difference, research minus control (flat):**

| Market | Difference | p | MDE |
|---|---|---|---|
| Spread | -1.43 U/day [-6.09, +3.10] | 0.60 | 7.4 |
| Total | +1.38 [-0.47, +3.33] | 0.14 | 2.8 |
| Moneyline | -1.12 [-4.28, +0.80] | 0.55 | 4.3 |

Every point estimate is below its MDE (80% power, two-sided 5%). None is distinguishable from noise.

**Most profitable, per market.**

- **Spread:** the control, the served probability under the fee hurdle. One bet per game and market, rather than the
  served cohort logic, is what turns -11U into +10U. Paired against served, that is +4.21 U/day [+1.67, +8.52] on
  5 days, but it is PROVISIONAL: the same days were read when this rule was first found.
- **Total:** the research model (+6.2U, 7 of 11 bet days positive), but read this with care:
  - **All 52 bets are overs**, at an average over ask of 49.6c. They went 30-22 while overs as a whole hit 44.8%.
  - **The bets come from price, not game-level signal.** The research P(over) sits between 50.3% and 53.8% on every
    game (SD 0.008), so the rule is effectively "bet the over when its ask is about 50c or less".
  - **The same `t0` rule lost on the prior-season holdout:** -99.4U on 2,452 bets at the 51c proxy, because the
    line-anchored intercept drifts.
  - **It was chosen on the development days inside this window.** On test days alone it is +3.9U on 29 bets, with a
    CI crossing 0.
- **Moneyline:** nothing makes money. The research M6 loses most.

**Rebated-fee sensitivity** (API taker 0.0695 x 30%):

- Research spread rises to +10.2U on 62 bets.
- Research total falls to -3.8U on 112 bets.
- Moneyline stays near -30%.
- The fee choice moves the verdict, so none of this is robust.

**Daily series, all markets together** (1U flat):

| Day | Served as served | Control | Research (bets) |
|---|---|---|---|
| 11-10 (dev) | +2.7 | +2.7 | +1.8 (2) |
| 11-11 (dev) | -6.1 | -6.1 | -3.0 (3) |
| 11-14 (dev) | +1.8 | +1.8 | +0.9 (1) |
| 11-15 (dev) | -2.0 | -2.0 | 0.0 (0) |
| 11-17 (dev) | -0.7 | +0.4 | +1.7 (8) |
| 11-18 (dev) | +5.2 | +3.6 | +1.9 (4) |
| 11-20 (dev) | -2.1 | -2.1 | -1.1 (5) |
| 11-22 | +14.5 | +17.5 | -3.6 (14) |
| 11-23 | -7.1 | -8.9 | +2.9 (10) |
| 11-24 | -12.5 | -5.7 | 0.0 (25) |
| 11-25 | -23.7 | -11.1 | -0.3 (23) |
| 11-26 | -0.3 | +4.5 | -2.7 (8) |
| **Total** | **-30.4** | **-5.3** | **-1.4** |

Mean per day, with positive days:

- Served: -2.53 [-7.87, +2.43]; 33% of days positive.
- Control: -0.44 [-4.30, +3.79]; 50%.
- Research: -0.13 [-1.40, +1.15]; 45% of bet days.

The edge-scaled versions are -22.0U, -0.8U and -0.7U. Their buyer caps are applied per market here, not shared across
markets.

Per-market series, the per-window tables, every probability source and the calibration bins are in
`outputs/ncaab/focus_261127/doc_tables.md`. `side_by_side.csv` has one row per game and market (522 rows), with both
predictions, both asks, the outcome and both rules' flat PnL.

## 2. Honest verdict

- **Profitable every day: no.** No served rule, cohort or research rule has a positive-day rate whose CI excludes 50%.
- **Low volume means low variance, not edge.** The research model's best property is that it rarely bets: about 4-5
  spread and total bets a day against served's 17-41.
  - On spread and total that cuts daily variance about two- to fourfold: daily SD 1.7-2.0U against 4.3-8.1U.
  - Not on moneyline: research 2.46U against served 1.99U.
  - All markets together, the worst day is -3.6U against -23.7U.
  - That is what "smoother days" looks like here. It is not evidence of edge.
- **Days needed to detect +1U/day** (two-sided 5%, 80% power, at the observed daily SD):

  | Rule | Days for +1U/day | Days for +0.25U/day |
  |---|---|---|
  | Research total | 24 | 378 |
  | Research spread | 31 | 492 |
  | Control spread | 184 | - |
  | Served spread | 515 | - |

  Only the low-volume research rules can resolve a +1U/day edge this season, and their observed means are +0.6 and
  +0.7U/day.
- **The real-money day was the worst day.** -$74.90 on 11-25 matches served's own -23.7U, its worst day. Both bands that
  traded live (spread 5-12%, total 5-12%) were set in view of part of these days.

## 3. Defects: fixed, checked or found

1. **No-ask bets graded as W/L with 0 PnL.**
   - **Fixed structurally:** `model.apply_rule` needs a finite ask on the chosen side, and served-as-served (fixed)
     needs a finite stored ask. A test pins it.
   - **Checked:** 0 such rows exist among NCAAB served keys (`legacy_no_ask_graded_rows = 0`), so the fix changes no
     NCAAB number.
2. **"V10 over-shrink": the evidence says this is calibration, not a defect.** I fitted three SDs centred on the
   research mean (the served scale, one sigma, and a heteroscedastic sigma on |line|, early28, neutral and log days).
   On prior-season validation (8,091 games, ESPN close as the line) they reach:

   | Market | Centred SDs: log-loss | Calibration slope | Coin flip (ln 2) |
   |---|---|---|---|
   | Spread | 0.7050-0.7068 | 0.04-0.05 | 0.6931 |
   | Total | 0.7054-0.7079 | 0.001-0.009 | 0.6931 |

   - **Coin flip beats them.** The research mean's distance from the line carries almost no information about the
     cover or the over.
   - **What won.** Among the research-mean forms (K_sd = 4 per market), the line-anchored heteroscedastic one won:
     N(L + c + w(mu - L), s(covariates)), with validation log-loss 0.6934 (spread) and 0.6945 (total). It is what the
     model now uses.
   - **V10 itself was marginally better** on the same validation (0.6933 and 0.6935). V10 was a reference, not a K
     member, because it uses no research mean. So the V10 shrink is, if anything, the best-calibrated thing on the
     shelf.
   - **Its probabilities are close to 50%,** with an SD of 0.014 and 0.009. That is why it bets 15 spread and 52 total
     games, not 115-125.
   - **The unshrunk version is kept as a labelled sensitivity** (`research_unshrunk`): spread +7.5U on 115 bets, total
     -4.9U on 125 bets.
   - **Bottom line.** A model that bets more needs real skill against the line, and nothing here has shown it. That
     conflicts with the request to "fix" V10, and the evidence decides it.
3. **CRLF/LF sha mismatches.**
   - Every pin (`model_spec_261127.json`, `rule_pin_261127.json`) is hashed on canonical JSON content and written LF.
   - A test proves that a CRLF copy hashes the same.
   - Git's autocrlf still rewrites the working copy, but the content hash is immune.
4. **Plumbing that differed across stages.**
   - **One path.** One frame builder (`frame.build`) and one predict path serve the gate, the read, the logger and the
     daily report.
   - **Gate** (`gate.json`):
     - It reproduces the frozen daily inputs with max |diff| 0.0 on asks, served p, bc mean, V10, A1 and M6, across
       407 + 115 decision points.
     - It reproduces the legacy served-as-served totals exactly: 228 / -14.23U spread, 203 / -6.87U total,
       115 / -14.36U moneyline.
   - **Dry runs.** The daily report's dry run on 11-20 and 11-24 reproduces the read and the earlier scoreboard: dev
     pick -2.10U / -1.57U on 6 bets.
5. **Early season.**
   - Every 2026-27 game so far is early: under 28 days since the 11-02 opener.
   - The research SD and M6 carry the early28 and log-days terms.
   - The extended carry-over grid is **not** stacked. Its validated gain was against served alone, not against served
     plus bc. It is a ratings rebuild, and its predecessor read 0.21 MAE worse on 2026-27.
6. **One bet per game and market.**
   - Served as served now has a deduped version: spread 228 → 203 rows, -14.23U → -11.17U.
   - Every rule bets the earliest first-sighting decision point.
7. **Stale and wide quotes.**
   - The filters were fixed a priori, not tuned: quote age <= 30 minutes (the NCAAB freshness window) and overround
     <= 6c.
   - Of 407 spread/total decision points, 0 were stale, 43 were wide and 5 were one-sided.
   - That is why the control spread here is 131 / +9.87U against the earlier docs' 141 / +8.81U.
8. **Found: a PIT leak in phase-1 V4 columns.**
   - Built with box history through 11-26, the V4 early-season carry-over columns of the 11-10 decision points moved
     by up to 0.215 against a build cut at 11-10.
   - The research model does not use V4: its ridge columns did not move on any day.
   - The frame now cuts history at each decision day.
   - Earlier reads that used V4 on 11-10 points carry the leak, but that is 5 of 407 points.
9. **Found: a reporting bug.** The rebated-fee table reuses the 0.07 fee for the two served-as-served rows
   (`compare.served_bets` takes no fee argument). Those two rows are not a rebated-fee result.
10. **Found: null caveat.**
    - Under the line-centred null, the research moneyline rule shows +0.08U/day, because M6 is line-based and the null
      is too.
    - Overall, 3.8% of rule-seeds passed (stop line 10%).

## 4. The forward engine (what to run each day)

All of it is standalone and read-only: not in `cli/daily.py`, not scheduled.

```
# 1. Before tips, once or more per game day (after the daily forecast run has written the day's NCAAB rows):
.venv\Scripts\python scripts\ncaab_research\focus_261127\shadow_logger.py

# 2. After the next morning's ingest, score every complete day after 11-26 and rebuild the cumulative table:
.venv\Scripts\python scripts\ncaab_research\focus_261127\daily_report.py
.venv\Scripts\python scripts\ncaab_research\focus_261127\daily_report.py --through 2026-12-20

# 3. Real buyer results (live + paper ledgers, by game day):
.venv\Scripts\python scripts\ncaab_research\focus_261127\buyer_results.py
```

**`shadow_logger.py`**

- **Decision time first.** It captures the decision time T, then reads only rows created at or before T, snapshots
  observed at or before T, and boxes from Eastern days before T's day.
- **What it logs.** For every pre-tip spread v7, total v6 and moneyline v7m game it appends one row per (event, market)
  to `outputs/ncaab/focus_261127/shadow_log.jsonl`:
  - research mean, SD and P at the line;
  - the served row;
  - the candidates: A1 shift, V10, M6, Polymarket centre + k and unshrunk;
  - the real two-sided ask, with its snapshot time and age;
  - every source's bet under the fixed and pinned rules, with ledger units.
- **Rules.**
  - Append-only.
  - The first row per (event, market) wins.
  - No row is written once its game has started.
  - Missing identity, features, quote or line becomes a NO_CALL, still logged.
- **Replay.** `--replay-at <UTC>` is a dry-run PIT replay. At 11-26 22:00Z it logged 23 rows, all called.
- **When to run it.** Run it after each daily forecast run on a game day, the last time 1-2 hours before the late
  tips. First-row-wins makes re-runs safe: keys already logged are skipped, and keys served later get picked up. A
  single early run would miss later-served keys, and it locks in early quotes for the keys it does log.

**`daily_report.py`**

- **What it writes.** It appends per (day, section, rule, sizing) to `daily_report.jsonl` and rewrites `daily_report.md`
  with mean and median per day, positive days with CI, worst day, max DD, a running Holm-free forward z, and
  cumulative accuracy. Its sections are:
  - research vs served;
  - shadow-log bets;
  - the daily_261127 pinned rules and cohort bands;
  - actual buyer fills.
- **Refusals.** It refuses:
  - days up to 11-26;
  - days not yet over;
  - days with no local box directory;
  - incomplete days.
- **W3 collision.** The research total accuracy on clean days is **withheld** until the addendum-4 W3 gate (>= 700
  games, not before 2026-12-20). The research total is that pinned W3 candidate, and reporting it daily would spend the
  one read. Your brief asked for daily accuracy; this is the one place I did not follow it.

## 5. NCAAB next ideas, ranked (expected information on accuracy and on daily profit, and cost)

| # | Idea | Information gain | Cost | Decidable when |
|---|---|---|---|---|
| 1 | **Run the shadow logger every game day** (more settled games, logged before tip) | High: it is the only clean forward evidence, and it feeds every read below | ~1 min per run, manual | Continuous |
| 2 | **W3: total accuracy, research vs served** (pinned, one read) | High for accuracy. The total bias fix is the one real accuracy gain (+0.3 MAE provisional) | None | >= 700 clean total games and not before **2026-12-20**. At ~31 total games a day from 11-27 that is about 12-20; check `w3_coverage` |
| 3 | **Maker experiment step 0 (paper poller)**, applied to NCAAB. NCAAB quotes refresh about 7 times per contract in 117 min (~17 min), and decision quotes were 10-14 min old | High for profit. The taker cost (2-3c overround + 1.75c fee) is about the edge being chased; the control spread's +7.5% ROI is within it | Moderate: read-only poller, no orders. Step 1 (tiny live) only with your approval | ~2 weeks of keys (>= 30% fill rate and mark-out drift < 1c, per the NCAAF proposal) |
| 4 | **Control spread rule forward** (served p, one bet per game-market, fee hurdle) | Medium for profit: the only rule positive on spread, but found on these days | None (already scored daily) | +1U/day needs ~184 days; only a large effect resolves this season |
| 5 | **Per-market sizing and exposure rules** (max bets/day, per-day exposure cap, one bet per game across markets) | Low-medium: smooths days, never flips a sign (daily-profit doc section 6) | Low | Descriptive any time |
| 6 | **5-12% edge band refit forward** | Low: the bands were set in view of these days; paper spread 5-12% was +$19.51 on 11-27 by its own settlement | None | ~70 days for +1U/day at SD 3.0 |
| 7 | **Early-season handling** | Low-medium: the early28 flag flips off on 11-30. Watch whether the SD and calibration change | Low | ~10 days after 11-30 |
| 8 | **Line-implied moneyline as a shadow** | Low: M6 is already line-blended and lost -28.8%. The one-sided moneyline ask also blocks a two-sided implied centre. ESPN moneyline close-fair is the benchmark to beat, but it is tip-time only | Low | 10 dates (~12-07) |
| 9 | **Data not held** (CBBD key: roster and experience N13, AP poll N15; dated injuries; referees; coaches) | Low: no feature so far moved spread MAE by more than +0.06. Player availability was small and behind the market | High: new PIT sources, fetches, validation | Weeks of build first |

**Spread confirmatory reads** need >= 10 dates. Spread v7 has 5 provisional dates, so the first clean 10-date read is
about 12-06 to 12-07 if games run daily.

## Provenance

- **Code** in `scripts/ncaab_research/focus_261127/`:
  - `model.py`: fit, spec, `predict` / `pit_check` / `predict_frame`;
  - `frame.py`;
  - `gate.py`;
  - `compare.py`: dev, pin-rule, plumbing, read;
  - `report.py`;
  - `shadow_logger.py`;
  - `daily_report.py`;
  - `buyer_results.py`;
  - `focus_common.py`.
  Earlier phase modules are imported unchanged.
- **Pins:**
  - model spec `a6335dc1bc74`, in e5a48aa2;
  - rule pin `dddca08e403e`, in 49a9fc96;
  - plumbing, in 760b1d6f;
  - **one logged read** at 2026-11-28 (`outputs/ncaab/focus_261127/read_log.jsonl`), in d3db0142;
    the commit message says 516 decision points, but the correct count is 522 (204 spread, 203 total,
    115 moneyline);
  - logger, report and tests, in 1498794e.
- **Rule K.** K_rule = 24 (spread 6, total 6, moneyline 12). Totals were chosen on the 7 development days and pinned
  `t0|all|capnone`; the same rule at the prior proxy lost on holdout (-0.54U/day, -99.4U on 2,452 bets). Spread was
  pinned `t0|all|capnone` on the prior proxy: +0.11U/day on validation, -0.01 on holdout.
  Moneyline was pinned `t0|all|cap10`: +1.01U/day on validation, -0.27 on holdout.
- **Family.** K = 9 (3 markets x MAE, Brier, PnL vs control), Holm. No member is distinguishable from noise.
- **Tests:** `tests/research/test_ncaab_focus_261127.py`, 22 passing (`pytest <file> -o addopts='' -q`).
  - They include a mutation proof for the one-read guard and a revert proof for the post-tip refusal. Ruff is clean.
  - Run research test files one at a time. The NBA, NCAAF and NCAAB daily test files already collide on the bare module
    names `forward` and `daily` when collected together, and this file imports the NCAAB `daily`. It passes together
    with the NCAAB daily file (91 passed).
- **Rehearsal.** I rehearsed tomorrow's run end to end on 11-26, writing to the scratchpad only:
  - The logger at 22:00Z logged 23 rows; a re-run added 0.
  - `daily_report.score_day`, `append` (idempotent), `cumulative` and `render` all ran.
  - The box-file identity path that clean days use reproduced the gate frame for all 52 points of 11-26
    (`mu_r` / `p_r` max diff below 1e-13).
  - 11-26 itself is refused without `--allow-partial`: 2 rows have no local final.
- **Untouched:** `outputs/ncaab/research_261120/read_log.jsonl`, the phase-1 scripts and every earlier addendum.
- **Commit trailer.** Commits carry the `Claude Sonnet 5.5` trailer, as the brief asked. The model that ran this was
  Claude Opus 5.5.
