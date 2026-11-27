# NBA forward accuracy on settled 2026-27 games (quick-261127-fwd, addendum-3, ACCURACY ONLY)

This is the third and last logged read of 2026-27 outcomes (`outputs/nba/forward_261127/accuracy/read_log.jsonl`,
2026-11-27T21:41Z). It ran under addendum-3 (`nba-forward-addendum-3-accuracy`, sha256 `ced2a964b387`, commit
0458db5b). The frozen bias intercepts were committed in 0458db5b and the outcome-free n and MDE in 8b15820a, both
before the read. It has no PnL, no market asks, no fees and no S2.

Unit: every settled game with a served prediction, using the earliest pre-game ledger row per (game, model, market).
- 129 v9 spread games, 2026-11-08 to 11-25.
- 129 served-total games: v9 for 107, v9.2 for 22.
- 96 lr-v5 moneyline games.
- 34 anchor-v10 games.

**PROVISIONAL.** The earliest pre-game v9 row of every one of the 129 games is a quoted row, so reads 1 and 2 had
already joined outcomes for essentially these games.

## Accuracy table (pinned family, K = 4, Holm)

Improvement = per-game loss of the reference minus loss of the candidate, so > 0 means the candidate is more accurate.
Intervals are bootstrap, clustered by game date (d = number of dates).

| Test | n games (d) | Reference / candidate | Improvement [95%] | K-adjusted [99.4%] | Holm p | MDE (pre-read) | Pinned label |
|---|---|---|---|---|---|---|---|
| V10 cover shrink vs served v9 (cover Brier) | 129 (18) | 0.2614 / 0.2502 | +0.0112 [-0.0006, +0.0248] | [-0.0035, +0.0290] | 0.210 | 0.0337 vs ref 0.0155 | **INSUFFICIENT-N** |
| Line baseline vs served v9 (margin MAE, points) | 129 (18) | 11.25 / 10.57 | **+0.68 [+0.18, +1.22]** | **[+0.05, +1.41]** | **0.034** | 1.18 vs ref 0.50 | **INSUFFICIENT-N** (see note) |
| Bias-shifted vs served total (total MAE, points) | 129 (18) | 15.24 / 15.10 | +0.14 [-0.16, +0.43] | [-0.27, +0.49] | 0.700 | 0.65 vs ref 0.11 | **INSUFFICIENT-N** |
| anchor-v10 vs v9 (cover Brier at the v9 line) | 34 (5) | 0.2567 / 0.2474 | +0.0093 [-0.0128, +0.0358] (unreliable, 5 dates) | [-0.0142, +0.0411] | 0.700 | 0.0547 vs ref 0.0155 | **INSUFFICIENT-N** |

- **How INSUFFICIENT-N was decided.** The rule was fixed before the read: a test is INSUFFICIENT-N when its MDE
  (from fabricated null scores, K-adjusted, 80% power) exceeds the effect phase 1 found on prior seasons. All four
  tests failed it on n alone, so the labels are INSUFFICIENT-N.
- **Line baseline vs v9: the data say more than the label.** A line baseline (home margin = −0.06 + 0.963 × the
  served line) predicted the final margin 0.68 points better per game than v9. That clears Holm (p 0.034) and the
  K-adjusted interval excludes 0. It matches phase 1, where v9 trailed the close by 0.50 to 0.66 points in every
  prior season. The pinned label stays INSUFFICIENT-N, because the MDE (1.18) was larger than the 0.50 reference
  effect, so the test was underpowered before the read. In plain words: **v9's margin forecast is less accurate than
  the betting line it is compared to, now on new games as well as old ones.**
- **V10.** v9's cover probability (Brier 0.2614) is worse than a coin flip (0.2500). V10 shrinks it to about 49.4%
  on every game and scores 0.2502, so it gains calibration, not information.
- **Bias shift.** On the total, the shift is +2.48 points for v9 and +0.77 for v9.2, frozen from the prior-season
  replay. It helped v9's games and hurt v9.2's: served v9 bias +1.96, served v9.2 bias −2.41. Net there is no clear
  change.
- **anchor-v10.** It anchors to the DraftKings consensus, and on its 34 games it is slightly more accurate than v9.
  This is unreliable: 5 dates.

## Descriptive accuracy (no verdicts)

**Margin (129 v9 games).** Bias = mean of actual − prediction.

| Forecast | MAE | RMSE | Bias |
|---|---|---|---|
| Served v9 margin | 11.25 | 14.34 | +0.37 |
| Bias-shifted v9 (+0.13) | 11.26 | 14.34 | +0.24 |
| Line baseline ARM A (frozen) | 10.57 | 13.88 | +0.46 |
| Line baseline ARM B (weekly refit) | 10.60 | 13.90 | +0.52 |
| The served line itself | 10.59 | 13.90 | +0.37 |

On the 34 anchor games: anchor-v10 9.06, served line 9.15, v9 9.43 MAE.

**Cover at the v9 line (129 games; home covered 51.2%).**

| Forecast | Brier | Log loss | Accuracy | Mean prediction |
|---|---|---|---|---|
| Served v9 | 0.2614 | 0.718 | 48.8% | 50.0% |
| V10 ARM A | 0.2502 | 0.6935 | 48.8% | 49.4% |
| V10 ARM B | 0.2503 | 0.6937 | 46.5% | 49.6% |
| Line baseline A | 0.2494 | 0.692 | 54.3% | 49.7% |
| Line baseline B | 0.2502 | 0.6935 | 48.8% | 49.6% |
| Coin flip 50% | 0.2500 | 0.6931 | n/a | 50% |

Served v9 cover calibration (predicted / observed, n per bin):

| Bin | 0.2-0.3 | 0.3-0.4 | 0.4-0.5 | 0.5-0.6 | 0.6-0.7 | 0.7-0.8 |
|---|---|---|---|---|---|---|
| Predicted | 27% | 36% | 46% | 55% | 64% | 72% |
| Observed | 43% | 57% | 53% | 48% | 56% | 57% |
| n | 7 | 21 | 32 | 44 | 16 | 7 |

The observed rate is flat at about 50% across all bins: the served probability does not separate games.

**Total (129 served-total games).**

| Forecast | MAE | RMSE | Bias |
|---|---|---|---|
| Served total (v9 / v9.2) | 15.24 | 19.26 | +1.21 |
| v9 only (107 games) | 15.29 | 19.42 | +1.96 |
| v9.2 only (22 games) | 15.00 | 18.48 | −2.41 |
| Bias-shifted served total | 15.10 | 19.20 | −0.97 |
| Served line | 14.85 | 18.90 | +0.85 |

- Over at the served line: served Brier 0.2485, log loss 0.690, accuracy 52.7%, against a coin flip at 0.2500
  (over rate 51.9%). Calibration bins: 38% predicted → 36% observed (n 14); 46% → 52% (n 63); 54% → 51% (n 43);
  63% → 78% (n 9).
- Anchor games, over: anchor Brier 0.2522 vs served 0.2602. Points: anchor MAE 16.90 vs served 17.71.

**Moneyline (lr-v5, 96 games).** Winner accuracy 62.5%, against 53.1% for always picking home. Brier 0.2222, log loss
0.635.

| Predicted | 18% | 25% | 34% | 45% | 54% | 65% | 75% | 81% |
|---|---|---|---|---|---|---|---|---|
| Observed | 25% | 27% | 40% | 64% | 50% | 57% | 68% | 86% |
| n | 4 | 15 | 15 | 11 | 8 | 14 | 22 | 7 |

This is the one served model whose probabilities sort outcomes. No market comparison is made here, by design.

## Training with this season's games (ARM B) vs prior seasons only (ARM A)

- **Refits.** 00:00 ET on 11-08, 11-15 and 11-22, using 0, 45 and 96 in-season games, each settled strictly before
  the cutoff.
  - Line slope: 1.0015, 1.0021, 1.0005.
  - V10 slope: −0.029, −0.027, −0.029.
- **Paired B − A, on the same 129 games** (> 0 means B more accurate):
  - V10 cover Brier: −0.0001 [−0.0007, +0.0004].
  - Line baseline cover Brier: −0.0008 [−0.0023, +0.0006].
  - Line baseline margin MAE: −0.03 [−0.08, +0.02] points.
- **No difference.** Adding up to 96 games from this season to about 10,600 prior-season games barely moves either
  fit. ARM B's small deficit on the line baseline comes from its all-prior-season fit (slope ≈ 1.00 vs the train
  split's 0.963), not from this season's games.
- **Not refit:** v9, v9 / v9.2 totals, lr-v5 and anchor-v10. The replay failed phase-1 parity, and anchor's lambda is
  fixed.

## Disclosures

- **Power check.** On fabricated scoreboards centred on the served line, the K-adjusted intervals excluded 0 in 6, 7,
  1 and 7 of 50 runs. This is not a leak test. In that fabricated world the line is exactly right, so V10, the line
  baseline and anchor really are better there. The counts show how rarely this n detects even a true effect.
- **Bias intercepts come from a replay.** They are fit on the phase-1 prod-root replay (2024-01-29 to 2026-04-12,
  n 3,008), not on served history. That replay failed deep parity and has no live availability term.
- **What the line is.** The served line is the Polymarket contract line on the earliest v9 row (an executable quote
  at a price near 50 c), not a closing line.
- **Edits.** Nothing under `lab_261127/`, `src/`, `config/`, `outputs/ncaab/` or the earlier addenda was edited.
  This is the last read the addendum-3 guard allows.
