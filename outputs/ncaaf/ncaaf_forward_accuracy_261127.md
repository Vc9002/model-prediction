# NCAAF 2026: which model predicts results most accurately (no market, no PnL)

Written 2026-11-27 from `outputs/ncaaf/forward_261127/acc_result.json`: one logged read under addendum-3 (sha
`a2ca79ffcf7c`, 2026-11-27T21:39:30Z). The cohort is **764 settled 2026 games, kickoffs 2026-08-29 to
2026-11-21T01:00Z, one row per game**. 747 of them have an ESPN close, which the cover and over metrics need.

**The cohort ends at 2026-11-21.** The local 2026 play-by-play ends at kickoff 2026-11-21T01:00Z and the v5 replay
rows at 02:00Z. So neither v7.1 nor the served v5 engine can be produced point-in-time for later games from local
data, and nothing was scraped.

## Accuracy table (same games; lower is better except accuracy)

| Model | Margin MAE | Margin RMSE | Margin bias | Total MAE | Total RMSE | Total bias | Winner accuracy % | ML Brier | ML log-loss | Cover accuracy % | Cover Brier | Over Brier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **v5.2 (served champion; v5 engine)** | 13.74 | 17.17 | +2.51 | 12.91 | 16.04 | -0.88 | 73.7 | 0.173 | 0.515 | 48.3 | 0.283 | 0.250 |
| **v7.1 ARM A (frozen through 2025)** | 12.93 | 16.16 | -1.53 | 12.90 | 15.91 | -0.28 | 74.5 | 0.162 | 0.484 | 49.8 | 0.266 | 0.261 |
| v7.1 ARM B (weekly refit; pmf held) | 12.93 | 16.15 | -1.47 | 12.95 | 15.93 | -0.70 | 74.2 | 0.162 | 0.484 | 50.6 | 0.266 | 0.263 |
| V6 calibrated v7.1 (A) | | | | | | | 74.5 | 0.162 | 0.488 | 49.4 | **0.250** | **0.250** |
| V6 (B) | | | | | | | 74.2 | 0.163 | 0.488 | 48.6 | 0.250 | 0.251 |
| V5 week-calibrated margin (A) | 12.92 | 16.17 | -1.55 | | | | 74.5 | 0.162 | 0.484 | | | |
| V5 (B) | 12.91 | 16.15 | -1.44 | | | | 74.3 | 0.162 | 0.483 | | | |
| V7 pace x points per drive total (A) | | | | **12.78** | 15.78 | -0.62 | | | | | | |
| V7 (B) | | | | 12.82 | 15.80 | -1.09 | | | | | | |
| V5 vs close, margin (b cell) | 11.84 | 14.94 | +0.57 | | | | | | | | | |
| V7 vs close, total (b cell) | | | | 12.30 | 15.31 | +0.18 | | | | | | |
| ESPN close (reference, 747 games) | 11.87 | 14.96 | +0.70 | 12.25 | 15.28 | +0.56 | | | | | | |

Bias is mean actual minus predicted, in home-margin points (positive: the home side did better than predicted).
Empty cells are metrics the candidate does not change. The b cells and the close need an ESPN line; they are reported
on their 747 games, and the other rows on all 764.

## Pinned family (K = 5, Holm; paired per game, comparator loss minus candidate loss, so positive = more accurate)

MDE (outcome-free, committed in 14333dbf before the read): K1 0.71 points, K2 0.45 points, K3 0.013 Brier, K4 0.077
points, K5 0.114 points.

| Member | n | Estimate | 95% CI, week (primary) | 95% CI, date / game | Holm p | MDE | Verdict |
|---|---|---|---|---|---|---|---|
| K1 v7.1 vs v5.2, margin MAE | 764 | **+0.815** | [0.244, 1.461] | [0.269, 1.371] / [0.272, 1.352] | 0.006 | 0.708 | **IMPROVES-ACCURACY** (PROVISIONAL) |
| K2 v7.1 vs v5.2, total MAE | 764 | +0.011 | [-0.268, 0.305] | [-0.272, 0.311] / [-0.253, 0.276] | 1.000 | 0.448 | **INSUFFICIENT-N** (PROVISIONAL) |
| K3 V6 vs raw v7.1, cover Brier | 737 | **+0.0161** | [0.0093, 0.0223] | [0.0083, 0.0229] / [0.0065, 0.0264] | 0.0025 | 0.0131 | **IMPROVES-ACCURACY** (PROVISIONAL) |
| K4 V5 vs v7.1, margin MAE | 764 | +0.006 | [-0.024, 0.033] | [-0.017, 0.030] / [-0.025, 0.040] | 1.000 | 0.077 | **NO-DIFFERENCE** |
| K5 V7 vs v7.1, total MAE | 764 | **+0.115** | [0.040, 0.186] | [0.060, 0.175] / [0.050, 0.181] | 0.006 | 0.114 | **IMPROVES-ACCURACY** (first read) |

K1, K2 and K3 are PROVISIONAL because these games were read before:
- v7.1 vs v5.2 was scored on them by the 2026-11-22 v7.1 holdout read and again by today's forward read (D1).
- K3 is the forward read's F1 on the same games.

K4 and K5 were never read on 2026.

## What it says

- **v7.1 predicts game margins better than the served v5.2**, by 0.8 points of MAE on the same 764 games. It also
  picks the winner slightly more often (74.5% vs 73.7%) with a better moneyline Brier: v5.2 minus v7.1 is +0.0109
  [0.0034, 0.0193].
- **On totals v7.1 and v5.2 are level** (12.90 vs 12.91). The test cannot rule out a 0.45-point difference either
  way.
- **V7 (pace x points per drive) makes v7.1's total forecast better**, by 0.115 points of MAE, about 1%. It passes
  its pre-pinned bound, but the effect is small and about the size of its MDE. This is the one new or improved
  feature that improved forecast accuracy on 2026. In phase 1, V7 did not pass the validation screen into the
  holdout.
- **V5 (week-calibrated margin) does nothing** (+0.006 points).
- **V6 makes v7.1's probabilities at the close better calibrated** (cover Brier +0.016; over Brier also improves,
  A minus V6 = +0.0113 [0.0029, 0.0192]). It does this by pulling them to about 50% (cover calibration bins: 643 of
  737 games predicted 40-50%, realised 52%). It leaves the moneyline essentially unchanged: ML Brier is 0.0007
  worse, CI [0.0002, 0.0012].
- **Training on this season's games (ARM B) changes no accuracy metric**:

  | Metric | A minus B | 95% CI |
  |---|---|---|
  | Margin MAE | +0.002 | [-0.028, 0.032] |
  | Total MAE | -0.048 | [-0.122, 0.025] |
  | ML Brier | -0.0002 | [-0.0005, 0.0002] |
  | Cover Brier | +0.0001 | [-0.0007, 0.0009] |
  | Over Brier | -0.0016 | [-0.0036, 0.0001] |

  The same holds for V6, V5 and V7 under ARM B. **ARM B is a partial refit:** stage 2, total SDs, heads and
  calibrators are refit weekly, but the margin pmf is held at ARM A's fit.
- **The closing line is still more accurate than every model** on margin (11.87) and total (12.25). Adding the close
  is what moves accuracy: the b cells (close + feature residual) score 11.84 and 12.30, about equal to the close
  itself. v7.1 trails the close by 1.02 [0.60, 1.41] margin points and 0.64 [0.31, 0.94] total points.
- **Bias:**
  - v5.2 under-predicts the home side by 2.5 points; v7.1 over-predicts it by 1.5.
  - Totals are near zero for v7.1 (-0.3), and V7 is -0.6.
  - The ML calibration bins of v5.2 and v7.1 are roughly diagonal. Both show a soft spot in the 50-60% bin: v7.1
    predicted 55% there and realised 43% (n 84).

## Served models as actually served (ledger moneyline probability, descriptive)

| Model | Games | Winner accuracy % | ML Brier | Served minus v7.1 Brier on shared games [95% CI] |
|---|---|---|---|---|
| college-football-v1 (Aug to early Oct) | 254 | 70.1 | 0.208 | +0.062 [0.030, 0.083] (n 254, 6 weeks): v7.1 better |
| cfb-structural-v2 | 75 | 65.3 | 0.218 | -0.015 [-0.037, 0.023] (n 75) |
| cfb-structural-v3 | 98 | 67.3 | 0.206 | +0.005 [-0.005, 0.015] (n 98) |
| cfb-structural-v4 | 108 | 64.8 | 0.207 | +0.008 [0.001, 0.064] (n 108) |
| cfb-structural-v5 | 127 | 73.2 | 0.199 | +0.024 (n 70, 2 weeks: CI not usable) |
| cfb-structural-v6.2 | 59 | 76.3 | 0.168 | no shared cohort games (served from 11-21) |

- v5.2 has served only since 2026-11-24, so it has fewer than 10 settled served games; that is why the table above
  uses the v5 engine replay for v5.2.
- The served-ledger rows include games after the cohort end, graded on the local finals.

## Protocol and disclosures

| Commit | What |
|---|---|
| 14333dbf | Addendum-3, the prior-season MDE proxy (`acc_proxy.json`, phase-1 holdout) and the outcome-free coverage, before the read |
| 1cc52b7c | The read results |

- The first commit attempt collided with a concurrent session's commit and did not land. The `run` guard then
  refused, with no read claimed. The read ran after the commit.
- **Built point-in-time for 2026:** V5, V7 and V6 only. Not built: V1-V4, N1-N12 and J1/J2; the reasons are in
  `ncaaf_forward_pnl_261127.md`.
- **Clustering:** the week-clustered bootstrap rests on 12 clusters, so date- and game-clustered intervals are shown
  alongside. Every family verdict holds under all three.
- **Not touched:** earlier addenda, A1, A2, addendum-2, R1, `outputs/ncaab`, and anything served or promoted. The
  ARM B pool stayed at 2 workers.
- **Tests:** `tests/research/test_ncaaf_forward_accuracy_261127.py` covers loss arithmetic, verdict labels,
  calibration bins, the one-read guard and the opt-in.
