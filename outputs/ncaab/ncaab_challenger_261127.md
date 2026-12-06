# NCAAB total bias-correction challenger "total-v6-bc-candidate" vs current served total v6 (quick 261127-fwd-ncaab-forward-read, addendum-4)

Written 2026-11-27 from `outputs/ncaab/challenger_261127/result_W1.json` and `result_W2.json`. Each window was
read once under addendum-4 (sha `f0d010e6b170`), and the addendum was committed (0b23a5ae) before either read.

**This is research only.** Nothing is served or promoted, no job is wired up, and no src/, config, calibrator,
ledger or state file was changed. Prices are in percent or cents.

## PRIMARY test set: settled 2026-27 games (W2)

The primary test set is every 2026-27 game settled locally, through Eastern game day **2026-11-26** (the latest
date with local finals): 497 served v6 games over 16 dates for accuracy, and 205 first-sighting keys over 12 dates
for PnL.

These games are **out-of-sample for the candidate**. It is frozen on phase-1 train data (before 2023-12-18), with
its spec chosen on 2023-12..2025-02 validation.

"Provisional" means only two things:

- earlier reads (addenda 1-3) looked at these games for the *old* models and rules;
- the candidate's spec was informed by phase-1 findings.

The fresh W3 games are an additional confirmation, not a replacement.

**Accuracy, total, settled 2026-27 games (497 games, 16 dates).** In the change columns, > 0 means more accurate
than served v6.

| Model | MAE | Change in MAE vs served [95% CI] | RMSE (change) | Bias, actual - predicted | Over Brier (change [95% CI]) | Log-loss (change) | Over/under hit |
|---|---|---|---|---|---|---|---|
| **Served total v6 (current)** | 12.829 | - | 16.202 | **-2.01** | 0.2486 | 0.6905 | 53.9% |
| **total-v6-bc-candidate** | 12.664 | **+0.164 [-0.047, +0.344]** (p 0.13) | 16.094 (+0.108) | -0.20 | 0.2458 (+0.0028 [-0.0014, +0.0064]) | 0.6847 (+0.0059) | 56.2% |
| Shift only (-1.79 pts, same freeze) | 12.643 | +0.185 [+0.031, +0.328] (p 0.02) | 16.078 (+0.124) | -0.22 | 0.2456 (+0.0031 [-0.0003, +0.0062]) | 0.6842 (+0.0063) | 58.6% |

**PnL, total, settled 2026-27 games** (first-sighting keys at the real two-sided ask, 1U flat, net of the
0.07 x p x (1 - p) fee; 205 keys, 12 dates):

| Rule | n | W-L | Units net / gross | ROI net [95% CI] | ROI MDE |
|---|---|---|---|---|---|
| Served v6 as served (every key) | 203 | 104-99 | -6.87 / -0.18 | -3.4% [-17.3, +15.3] | 18 |
| Served v6, edge 5-12% band | 92 | 40-52 | -15.79 / -13.17 | -17.2% [-41.7, +18.9] | 28 |
| **CONTROL**: served probability - ask - fee >= 0 | 155 | 76-79 | -10.19 / -5.19 | -6.6% [-22.7, +16.5] | 21 |
| S0 shift: shifted probability - ask - fee >= 0 | 148 | 76-72 | -3.53 / +1.44 | -2.4% [-20.0, +25.9] | 22 |
| **CANDIDATE**: candidate probability - ask - fee >= 0 | 125 | 62-63 | -7.15 / -3.09 | -5.7% [-20.5, +19.2] | 24 |
| Candidate, edge 5-12% band | 74 | 42-32 | +6.10 / +8.86 | +8.2% [-7.4, +24.4] | 31 |

Paired PnL against the control (per key; no bet counts as 0). Neither difference is distinguishable from 0:

| Rule | Units vs control | Per key [95% CI] | Keys both bet | Rule only | Control only |
|---|---|---|---|---|---|
| Candidate | +3.04U | +0.015 [-0.070, +0.111] | 105 | 21 | 51 |
| S0 shift | +6.66U | +0.033 [-0.079, +0.161] | 121 | 28 | 35 |

### Secondary windows

| Window | Games / dates | Served v6 MAE / bias | Shift only: change in MAE [95% CI] | Candidate: change in MAE [95% CI] | Candidate: change in over Brier [95% CI] |
|---|---|---|---|---|---|
| W1 phase-1 holdout (2025-02..2026-04), read in phase 1 | 7,412 / 203 | 13.606 / +0.26 | -0.021 [-0.063, +0.020] | +0.052 [-0.001, +0.105] | +0.0013 [+0.0001, +0.0026] |
| W3 fresh, game days from 11-27 (additional confirmation) | 0 settled locally now (29 served on 11-27) | - | - | not read: pinned for >= 700 games, not before 2026-12-20 | - |

### Reading the headline

1. **The bias correction is real this month, but it is not stable across seasons.**
   - Served v6 over-predicts 2026-27 totals by about 2.0 points (bias -2.01), and the shift fixes that:
     W2 MAE +0.185.
   - On the phase-1 holdout, the same frozen shift made things *worse* (-0.021), because served totals then ran
     slightly low (bias +0.26).
   - The -1.79 intercept was fit on the 2019-2023 research export of v6, which used the ESPN line. Live v6 shrinks
     toward the Polymarket mid, a related but not identical series. So the W2 match may be partly coincidence.
2. **The candidate is the more robust choice across both windows.** The ridge over the N1/N3/N5 features was
   chosen on validation only, and its intercept carries the shift. It improves MAE on both W1 (+0.052) and W2
   (+0.164) and over Brier on both. Neither CI clears 0 cleanly for MAE: W1's lower bound is -0.001.
3. **PnL.**
   - **No rule's ROI is distinguishable from 0 or from any other rule.** ROI MDE is 18-31 points.
   - **The control answers the earlier open question.** In the addendum-2 read, the spread feature rules looked
     better than served (+2% to +8% vs -5% to -6%). The same probability-minus-ask rule with *no* correction gives
     spread +4.1% (below), so that gap came from the betting rule, not the features.
   - On totals, the candidate rule and the control differ by +3.0U, with a CI from -14U to +23U across 205 keys.

## Exploratory arms (labelled; no verdict)

**Spread** ("spread-v7-bc-exploratory": served v7 margin + V7 (3P%/FT% regression) + N1 ridge, alpha 1, chosen on
validation). Its frozen shift is +0.066 points, so the v7 bias of -0.85 is not corrected.

| Window | Games / dates | Served v7 MAE / bias | Candidate dMAE [95% CI] | Candidate dBrier (cover) [95% CI] |
|---|---|---|---|---|
| W1 phase-1 holdout | 7,407 / 203 | 9.031 / +0.13 | +0.041 [+0.025, +0.057] | +0.0016 [+0.0010, +0.0022] |
| W2 2026-27 <= 11-26 | 255 / 6 | 9.890 / -0.85 | +0.090 [+0.015, +0.138] | +0.0034 [+0.0003, +0.0057] |

W2 spread PnL (229 keys, 5 dates):

| Rule | Bets | Net units | ROI net [95% CI] |
|---|---|---|---|
| Served as served | 228 | -14.23U | -6.2% [-16.1, +3.1] |
| Control | 151 | +6.26U | +4.1% [-7.8, +22.2] |
| Candidate rule | 130 | +4.81U | +3.7% [-10.7, +24.3] |
| S0 shift rule | 151 | +2.61U | +1.7% |

- Candidate minus control: -1.45U [-0.028, +0.022] per key.
- The spread arm is the most consistent accuracy signal in this work: it improves on W1 with a tight CI and on W2.
  It is still exploratory, and W2 spread has only 6 date clusters.

**Moneyline.** No arm was built: phase-1 a:moneyline found NO-IMPROVEMENT, so there was nothing plausible to pin.

## Calibration (W2, total; bin: n, mean predicted % vs observed %)

| Bin | Served v6 | Candidate |
|---|---|---|
| 20-30% | - | 2: 28.5 vs 0.0 |
| 30-40% | 7: 36.0 vs 57.1 | 23: 37.1 vs 39.1 |
| 40-50% | 180: 47.0 vs 39.4 | 261: 45.7 vs 42.1 |
| 50-60% | 255: 55.1 vs 50.6 | 196: 54.1 vs 53.6 |
| 60-70% | 53: 62.2 vs 49.1 | 13: 61.7 vs 46.2 |

Served v6 is overconfident on overs. The candidate moves most games below 50% and tracks the observed rate more
closely in the two big bins.

Other W2 total metrics:

| Model | Brier | Log-loss | Accuracy |
|---|---|---|---|
| Served v6 | 0.2486 | 0.6905 | 53.9% |
| Candidate | 0.2458 | 0.6847 | 56.2% |
| S0 shift | 0.2456 | 0.6842 | 58.6% |

## Spec and protocol (addendum-4)

- **Fit.** Phase-1 train window (game date < 2023-12-18) on the served residual (actual minus the served v6
  total).
- **Spec choice.** Made on the phase-1 validation window only (2023-12-18..2025-02-09). The pinned rule took the
  lowest validation MAE among:
  - S0, the shift alone;
  - ridge-with-intercept specs over N1/N3/N5/V8/N11 subsets x alpha {1, 10, 100, 1000}.

  S0 would have been kept unless the best spec's 95% lower bound against it was above 0.
- **Total result.** Best spec N1+N3+N5 at alpha 100: validation MAE 13.055 vs S0 13.109, gain +0.054
  [+0.017, +0.090].
- **Spread result.** Best spec V7+N1 at alpha 1: validation MAE gain +0.036 [+0.019, +0.054].
- **Artifacts** (hashed; the file shas are in addendum-4):
  - `outputs/ncaab/challenger_261127/total_v6_bc_candidate.json`: coefficients, scaler, intercept, k0 and
    `artifact_sha256`.
  - `spread_v7_bc_exploratory.json`.
- **Probability.** The served scale and distribution (total normal, spread t8) around the corrected mean, at the
  row's own line.
- **Windows:**
  - **W1:** phase-1 holdout, already read in phase 1, so PROVISIONAL. Accuracy only: there are no historical
    Polymarket asks.
  - **W2:** read three times before, so PROVISIONAL and head-to-head only. Accuracy uses the addendum-3 cohort
    (one row per game). PnL uses the addendum-1 first-sighting keys (one row per key).
  - **W3:** see the next section.

## The confirmatory read (W3)

- **Cohort.** Served total v6 games on Eastern game days from 2026-11-27, at the earliest pre-tip row, scored on
  local finals.
- **Primary test.** Total MAE of the candidate against served v6, two-sided 5%, date-clustered. Secondary: over
  Brier.
- **Labels.** IMPROVES-ACCURACY / NO-DIFFERENCE / WORSE.
- **Gate.**
  - At least 700 games settled locally, and not before **2026-12-20**. The code refuses W3 until then.
  - 700 games gives an MAE MDE of about 0.19 points, the size of the W2 gain, at the holdout per-game SD of 1.76.
  - At the W2 pace of about 31 served v6 games a day, 700 games arrive around 2026-12-20.
- **Now (outcome-free).** 29 served v6 games on 11-27, none settled locally yet.
- **Still to build.** The W3 read needs an extract-and-features step for game days >= 11-27. This is the same code
  path as addendum-3, with the window moved. Running it is one read under the same addendum-4 sha.

## Recommendation (no action taken)

- **Do not promote anything now.**
  - Every result is provisional: W1 was already read, and W2 has been read four times.
  - The PnL evidence is nil.
- **The total candidate is worth a shadow forward log.** It is the only accuracy improvement that holds in both
  windows. Its biggest piece, the shift, is era-dependent, which W3 can settle.
- **The spread V7+N1 arm deserves the same shadow treatment, labelled exploratory.**
- **If W3 confirms:** run the governed path. That means a walk-forward ablation through
  `production_feature_ablation` / `roadmap_challenger`, then `python -m model_prediction.model_promotion promote
  ...`, both run by the operator.

## Proposed shadow wiring (a plan only; no code was changed)

1. **Research logger.** A standalone script, `scripts/ncaab_research/challenger_261127/shadow_log.py`, reads:
   - the runtime ledger (`mode=ro`): new ncaab-total-v6 and ncaab-spread-v7 Flat rows, pre-tip;
   - the local ESPN box trees.

   It computes PIT features with the phase-1 code (the `forward_pnl.build_features` path) and appends the
   candidate mean and probability beside the served ones to `<runtime_root>/research/ncaab_bc_shadow/<date>.jsonl`.
   Every record carries `artifact_sha256`, the served `pick_id`, `observed_at_utc` and the feature hash. It reads
   no outcome.
2. **Scheduling.** A separate Windows task run through `run_supervisor`, or a manual daily run, after the daily
   job's first slate. It is not part of `cli/daily.py`, and `production.yaml`, `model.yaml`, the calibrators and
   `auto_buyer_state.json` stay untouched.
3. **Fail-closed.** A missing box history or an unrated team produces a NO_CALL record, never a guess.
4. **W3 read.** On or after 2026-12-20, `challenger.py read --window W3 --allow-2027-outcomes`, after the W3
   extract is added and committed, and only once 700 or more games have settled locally.

## Caveats

- **No historical PnL.** W1 has no Polymarket prices, so PnL exists only on W2: 205 total keys over 12 dates and
  229 spread keys over 5 dates.
- **Line definitions differ.** W1 lines are the ESPN close. W2 accuracy uses the served row's Polymarket line.
- **Selection sample.** The candidate spec was chosen on a validation window that phase 1 had already screened
  (97 tests).
- **Untouched files.** `outputs/ncaab/research_261120/read_log.jsonl` was not touched, and earlier addenda were
  not edited.
