# Fable combined model vs production as logged, 2026 game by game: READ

## 1. Verdict and tripwires

**Verdict by the pinned rule: NOT SHOWN BETTER**

| component | interval (90%, by game) | label |
|---|---|---|
| paired PnL per pick, pooled flat dedup cell at 0% | [-0.0917, +0.0470] | not distinguishable |
| margin MAE gain vs production's logged projection (flat leg) | [-0.3170, +0.4834] | not distinguishable |

BEATS PRODUCTION needs both lower bounds above 0; otherwise NOT SHOWN BETTER. All three thresholds and all three markets are reported below and none of them decides.

Tripwires: spread win rate on ALL: 0 decided bets, n/a, hit=False; spread win rate on ALL_dedup: 189 decided bets, 45.5%, hit=False
Fable margin MAE vs the ESPN close on 747 lined 2026 games: 12.8438 vs 11.8675, hit=False

## 2. What was pinned

- addendum sha256: `106bdf6f701d9ea8b52c436127459ffaa142723e0ce2c77d16b33df7b59e08a4`
- fable spec sha256: `3bf8dad8d3e88c4fa33175df1e3d64da59685b2983906f5e820de6295221d70e`
- head at the read: `6cdac428f2e01745c89c1e0f810a04b7f5b10dbc`
- season set `fable_ideas_2026_261129`; seasons read [2025, 2026]
- model: margin = mu + I12M . [1, mu, v5 raw margin, x_m]; total = mu_t + I1T x_t; frozen coefficients, no refit.
- I12M [-0.447812, -0.306328, 0.441931, 0.523487], I1T [0.74936]
- interpretation: I-1, the cohort. The planning text said 2,372 settled 2026 flat picks; that number is flat plus main (1,229 flat plus 1,143 main). The figures it quoted (production 54.0%, -3.4%, -31.6 u; the base model 48.0%, -13.0%, -72.0 u) are the cell flat|ALL_dedup|ALL|ALL: 929 production bets and 553 base-model bets at 0%. That cell's 929 rows are the cohort. 585 flat rows have settled since the 261128 pin; they are out of scope, counted and disclosed, because their base-model pick predictions do not exist and regenerating them would rewrite the pinned pick_predictions_2026.jsonl.
- interpretation: I-2, fallbacks. Lag gap: an admitted earlier final game of either team has no close on disk, so both heads fall back to the base model. No v5 raw value: the margin falls back to base and the total stays I1T; I1M is not substituted because it was KILLED in the 2025 read. No base prediction: no_prediction, as in 261128.
- interpretation: I-3, the accuracy leg of the kill rule. Game set: the cohort's games (flat tier) with a final score. Production projection: the served projection logged in the ledger feature payload by the earliest (created_at_utc, then key) of ANY pinned flat row of the game that logged one (inference_inputs mu_home - mu_away and mu_home + mu_away; else features.calibrated_margin_home and calibrated_total; else features.projected_margin_home and projected_total; v6.2 and v7 log none), flipped to the frame's home side for reversed rows. Fable projection: computed by a row-level function at that same row's T_row from that row's own stored base mu, with the same fallbacks. A game with no logged projection is excluded and counted, never filled with a reconstruction. The flat plus main set is descriptive only.

## 3. Production as logged vs Fable on identical picks

### Threshold 0%

| market | arm | bets | W-L-P | win rate | ROI | PnL (u) |
|---|---|---|---|---|---|---|
| moneyline | production, flat 1u at logged ask | 343 | 221-122-0 | 64.4% | 2.0% | +6.99 |
| moneyline | production, as logged (ledger units) | 343 | 221-122-0 | 64.4% | 0.9% | +3.33 |
| moneyline | base model | 117 | 73-44-0 | 62.4% | -10.7% | -12.50 |
| moneyline | **Fable** | 105 | 64-41-0 | 61.0% | -8.9% | -9.35 |
| spread | production, flat 1u at logged ask | 292 | 145-142-5 | 50.5% | -1.4% | -4.12 |
| spread | production, as logged (ledger units) | 292 | 145-142-5 | 50.5% | 0.2% | +0.73 |
| spread | base model | 195 | 85-107-3 | 44.3% | -13.3% | -25.92 |
| spread | **Fable** | 192 | 86-103-3 | 45.5% | -10.7% | -20.56 |
| total | production, flat 1u at logged ask | 294 | 133-161-0 | 45.2% | -11.7% | -34.49 |
| total | production, as logged (ledger units) | 294 | 133-161-0 | 45.2% | -9.6% | -34.07 |
| total | base model | 241 | 106-135-0 | 44.0% | -13.9% | -33.58 |
| total | **Fable** | 226 | 104-122-0 | 46.0% | -10.0% | -22.54 |
| ALL | production, flat 1u at logged ask | 929 | 499-425-5 | 54.0% | -3.4% | -31.61 |
| ALL | production, as logged (ledger units) | 929 | 499-425-5 | 54.0% | -2.7% | -30.01 |
| ALL | base model | 553 | 264-286-3 | 48.0% | -13.0% | -72.01 |
| ALL | **Fable** | 523 | 254-266-3 | 48.8% | -10.0% | -52.45 |

### Threshold 3.5%

| market | arm | bets | W-L-P | win rate | ROI | PnL (u) |
|---|---|---|---|---|---|---|
| moneyline | production, flat 1u at logged ask | 343 | 221-122-0 | 64.4% | 2.0% | +6.99 |
| moneyline | base model | 55 | 30-25-0 | 54.5% | -12.5% | -6.90 |
| moneyline | **Fable** | 47 | 27-20-0 | 57.4% | -3.2% | -1.51 |
| spread | production, flat 1u at logged ask | 292 | 145-142-5 | 50.5% | -1.4% | -4.12 |
| spread | base model | 129 | 50-76-3 | 39.7% | -22.0% | -28.32 |
| spread | **Fable** | 119 | 49-67-3 | 42.2% | -16.5% | -19.69 |
| total | production, flat 1u at logged ask | 294 | 133-161-0 | 45.2% | -11.7% | -34.49 |
| total | base model | 178 | 73-105-0 | 41.0% | -19.8% | -35.17 |
| total | **Fable** | 147 | 64-83-0 | 43.5% | -14.9% | -21.95 |
| ALL | production, flat 1u at logged ask | 929 | 499-425-5 | 54.0% | -3.4% | -31.61 |
| ALL | base model | 362 | 153-206-3 | 42.6% | -19.4% | -70.39 |
| ALL | **Fable** | 313 | 140-170-3 | 45.2% | -13.8% | -43.16 |

### Threshold 5%

| market | arm | bets | W-L-P | win rate | ROI | PnL (u) |
|---|---|---|---|---|---|---|
| moneyline | production, flat 1u at logged ask | 343 | 221-122-0 | 64.4% | 2.0% | +6.99 |
| moneyline | base model | 43 | 20-23-0 | 46.5% | -23.7% | -10.19 |
| moneyline | **Fable** | 35 | 17-18-0 | 48.6% | -14.6% | -5.10 |
| spread | production, flat 1u at logged ask | 292 | 145-142-5 | 50.5% | -1.4% | -4.12 |
| spread | base model | 102 | 39-61-2 | 39.0% | -23.3% | -23.80 |
| spread | **Fable** | 86 | 32-51-3 | 38.6% | -23.4% | -20.09 |
| total | production, flat 1u at logged ask | 294 | 133-161-0 | 45.2% | -11.7% | -34.49 |
| total | base model | 147 | 61-86-0 | 41.5% | -18.8% | -27.70 |
| total | **Fable** | 108 | 48-60-0 | 44.4% | -13.4% | -14.46 |
| ALL | production, flat 1u at logged ask | 929 | 499-425-5 | 54.0% | -3.4% | -31.61 |
| ALL | base model | 292 | 120-170-2 | 41.4% | -21.1% | -61.69 |
| ALL | **Fable** | 229 | 97-129-3 | 42.9% | -17.3% | -39.64 |

Production as logged is the same rows at every threshold (shown once). ROI = PnL / bets; win rate = W / (W + L).

## 4. Paired differences

| market | thr | pairs | Fable minus production, PnL per pick (u) | 90% by game | games | win-rate difference | 90% by game | descriptive: Fable minus base, PnL per pick |
|---|---|---|---|---|---|---|---|---|
| moneyline | 0% | 312 | -0.0398 | [-0.1834, +0.0739] | 312 | -0.0507 | [-0.1221, +0.0160] |  |
| moneyline | 3.5% | 312 | -0.0147 | [-0.1575, +0.1015] | 312 | -0.0858 | [-0.2003, +0.0273] |  |
| moneyline | 5% | 312 | -0.0262 | [-0.1724, +0.0892] | 312 | -0.1745 | [-0.3054, -0.0353] |  |
| spread | 0% | 229 | -0.0702 | [-0.1801, +0.0480] | 229 | -0.0450 | [-0.1068, +0.0209] |  |
| spread | 3.5% | 229 | -0.0665 | [-0.1644, +0.0363] | 229 | -0.0776 | [-0.1478, -0.0069] |  |
| spread | 5% | 229 | -0.0682 | [-0.1667, +0.0328] | 229 | -0.1145 | [-0.2003, -0.0313] |  |
| total | 0% | 252 | +0.0487 | [-0.0354, +0.1319] | 252 | +0.0197 | [-0.0249, +0.0635] |  |
| total | 3.5% | 252 | +0.0511 | [-0.0343, +0.1420] | 252 | -0.0051 | [-0.0614, +0.0530] |  |
| total | 5% | 252 | +0.0808 | [-0.0052, +0.1705] | 252 | +0.0040 | [-0.0635, +0.0725] |  |
| ALL | 0% | 793 | -0.0205 | [-0.0917, +0.0470] | 353 | -0.0558 | [-0.0904, -0.0218] | +0.0273 [-0.0035, +0.0611] |
| ALL | 3.5% | 793 | -0.0087 | [-0.0789, +0.0577] | 353 | -0.0927 | [-0.1394, -0.0457] | +0.0347 [+0.0070, +0.0611] |
| ALL | 5% | 793 | -0.0043 | [-0.0748, +0.0599] | 353 | -0.1151 | [-0.1705, -0.0579] | +0.0277 [+0.0016, +0.0531] |

Rows are the picks both can be scored on (a prediction exists and the opposite price exists where Fable prefers the other side). 2000 resamples of whole games, a fresh default_rng(0).
On the rows with no executable opposite price an opposite preference is excluded, so the paired difference there equals minus production's PnL on Fable's passes; see the provenance cells in section 10.

## 5. Disagreement games

### Disagreement subsets at 0% (production = flat 1u at the logged ask)

| scope | flag | rows | production W-L-P | win rate | PnL (u) | ROI | Fable W-L-P | Fable PnL (u) |
|---|---|---|---|---|---|---|---|---|
| ALL | AGREE | 420 | 206-211-3 | 49.4% | -43.01 | -10.2% | 206-211-3 | -43.01 |
| ALL | OPPOSITE_PRICED | 103 | 55-48-0 | 53.4% | +10.85 | 10.5% | 48-55-0 | -9.45 |
| ALL | OPPOSITE_NO_PRICE | 133 | 68-63-2 | 51.9% | +5.62 | 4.2% | 63-68-2 |  |
| ALL | FABLE_PASS | 270 | 169-101-0 | 62.6% | -4.08 | -1.5% | Fable passes: no bet |  |
| ALL | NO_PREDICTION | 3 | 1-2-0 | 33.3% | -1.00 | -33.3% |  |  |
| moneyline | AGREE | 92 | 58-34-0 | 63.0% | -6.65 | -7.2% | 58-34-0 | -6.65 |
| moneyline | OPPOSITE_PRICED | 13 | 7-6-0 | 53.8% | +5.04 | 38.8% | 6-7-0 | -2.70 |
| moneyline | OPPOSITE_NO_PRICE | 30 | 15-15-0 | 50.0% | +4.93 | 16.4% | 15-15-0 |  |
| moneyline | FABLE_PASS | 207 | 141-66-0 | 68.1% | +4.67 | 2.3% | Fable passes: no bet |  |
| moneyline | NO_PREDICTION | 1 | 0-1-0 | 0.0% | -1.00 | -100.0% |  |  |
| spread | AGREE | 138 | 63-72-3 | 46.7% | -12.20 | -8.8% | 63-72-3 | -12.20 |
| spread | OPPOSITE_PRICED | 54 | 31-23-0 | 57.4% | +8.03 | 14.9% | 23-31-0 | -8.36 |
| spread | OPPOSITE_NO_PRICE | 62 | 32-28-2 | 53.3% | +1.36 | 2.2% | 28-32-2 |  |
| spread | FABLE_PASS | 37 | 19-18-0 | 51.4% | -0.30 | -0.8% | Fable passes: no bet |  |
| spread | NO_PREDICTION | 1 | 0-1-0 | 0.0% | -1.00 | -100.0% |  |  |
| total | AGREE | 190 | 85-105-0 | 44.7% | -24.16 | -12.7% | 85-105-0 | -24.16 |
| total | OPPOSITE_PRICED | 36 | 17-19-0 | 47.2% | -2.22 | -6.2% | 19-17-0 | +1.62 |
| total | OPPOSITE_NO_PRICE | 41 | 21-20-0 | 51.2% | -0.67 | -1.6% | 20-21-0 |  |
| total | FABLE_PASS | 26 | 9-17-0 | 34.6% | -8.44 | -32.5% | Fable passes: no bet |  |
| total | NO_PREDICTION | 1 | 1-0-0 | 100.0% | +1.00 | 100.0% |  |  |

### Disagreement subsets at 3.5% (production = flat 1u at the logged ask)

| scope | flag | rows | production W-L-P | win rate | PnL (u) | ROI | Fable W-L-P | Fable PnL (u) |
|---|---|---|---|---|---|---|---|---|
| ALL | AGREE | 265 | 123-139-3 | 46.9% | -28.33 | -10.7% | 123-139-3 | -28.33 |
| ALL | OPPOSITE_PRICED | 48 | 31-17-0 | 64.6% | +14.63 | 30.5% | 17-31-0 | -14.83 |
| ALL | OPPOSITE_NO_PRICE | 133 | 68-63-2 | 51.9% | +5.62 | 4.2% | 63-68-2 |  |
| ALL | FABLE_PASS | 480 | 276-204-0 | 57.5% | -22.54 | -4.7% | Fable passes: no bet |  |
| ALL | NO_PREDICTION | 3 | 1-2-0 | 33.3% | -1.00 | -33.3% |  |  |
| moneyline | AGREE | 41 | 24-17-0 | 58.5% | -0.81 | -2.0% | 24-17-0 | -0.81 |
| moneyline | OPPOSITE_PRICED | 6 | 3-3-0 | 50.0% | +0.76 | 12.7% | 3-3-0 | -0.70 |
| moneyline | OPPOSITE_NO_PRICE | 30 | 15-15-0 | 50.0% | +4.93 | 16.4% | 15-15-0 |  |
| moneyline | FABLE_PASS | 265 | 179-86-0 | 67.5% | +3.11 | 1.2% | Fable passes: no bet |  |
| moneyline | NO_PREDICTION | 1 | 0-1-0 | 0.0% | -1.00 | -100.0% |  |  |
| spread | AGREE | 95 | 41-51-3 | 44.6% | -11.68 | -12.3% | 41-51-3 | -11.68 |
| spread | OPPOSITE_PRICED | 24 | 16-8-0 | 66.7% | +7.90 | 32.9% | 8-16-0 | -8.01 |
| spread | OPPOSITE_NO_PRICE | 62 | 32-28-2 | 53.3% | +1.36 | 2.2% | 28-32-2 |  |
| spread | FABLE_PASS | 110 | 56-54-0 | 50.9% | -0.69 | -0.6% | Fable passes: no bet |  |
| spread | NO_PREDICTION | 1 | 0-1-0 | 0.0% | -1.00 | -100.0% |  |  |
| total | AGREE | 129 | 58-71-0 | 45.0% | -15.84 | -12.3% | 58-71-0 | -15.84 |
| total | OPPOSITE_PRICED | 18 | 12-6-0 | 66.7% | +5.97 | 33.2% | 6-12-0 | -6.11 |
| total | OPPOSITE_NO_PRICE | 41 | 21-20-0 | 51.2% | -0.67 | -1.6% | 20-21-0 |  |
| total | FABLE_PASS | 105 | 41-64-0 | 39.0% | -24.96 | -23.8% | Fable passes: no bet |  |
| total | NO_PREDICTION | 1 | 1-0-0 | 100.0% | +1.00 | 100.0% |  |  |

### Disagreement subsets at 5% (production = flat 1u at the logged ask)

| scope | flag | rows | production W-L-P | win rate | PnL (u) | ROI | Fable W-L-P | Fable PnL (u) |
|---|---|---|---|---|---|---|---|---|
| ALL | AGREE | 197 | 87-107-3 | 44.8% | -27.04 | -13.7% | 87-107-3 | -27.04 |
| ALL | OPPOSITE_PRICED | 32 | 22-10-0 | 68.8% | +12.66 | 39.6% | 10-22-0 | -12.60 |
| ALL | OPPOSITE_NO_PRICE | 133 | 68-63-2 | 51.9% | +5.62 | 4.2% | 63-68-2 |  |
| ALL | FABLE_PASS | 564 | 321-243-0 | 56.9% | -21.85 | -3.9% | Fable passes: no bet |  |
| ALL | NO_PREDICTION | 3 | 1-2-0 | 33.3% | -1.00 | -33.3% |  |  |
| moneyline | AGREE | 30 | 15-15-0 | 50.0% | -3.61 | -12.0% | 15-15-0 | -3.61 |
| moneyline | OPPOSITE_PRICED | 5 | 3-2-0 | 60.0% | +1.76 | 35.2% | 2-3-0 | -1.49 |
| moneyline | OPPOSITE_NO_PRICE | 30 | 15-15-0 | 50.0% | +4.93 | 16.4% | 15-15-0 |  |
| moneyline | FABLE_PASS | 277 | 188-89-0 | 67.9% | +4.92 | 1.8% | Fable passes: no bet |  |
| moneyline | NO_PREDICTION | 1 | 0-1-0 | 0.0% | -1.00 | -100.0% |  |  |
| spread | AGREE | 70 | 27-40-3 | 40.3% | -14.09 | -20.1% | 27-40-3 | -14.09 |
| spread | OPPOSITE_PRICED | 16 | 11-5-0 | 68.8% | +5.93 | 37.0% | 5-11-0 | -6.00 |
| spread | OPPOSITE_NO_PRICE | 62 | 32-28-2 | 53.3% | +1.36 | 2.2% | 28-32-2 |  |
| spread | FABLE_PASS | 143 | 75-68-0 | 52.4% | +3.69 | 2.6% | Fable passes: no bet |  |
| spread | NO_PREDICTION | 1 | 0-1-0 | 0.0% | -1.00 | -100.0% |  |  |
| total | AGREE | 97 | 45-52-0 | 46.4% | -9.34 | -9.6% | 45-52-0 | -9.34 |
| total | OPPOSITE_PRICED | 11 | 8-3-0 | 72.7% | +4.97 | 45.2% | 3-8-0 | -5.12 |
| total | OPPOSITE_NO_PRICE | 41 | 21-20-0 | 51.2% | -0.67 | -1.6% | 20-21-0 |  |
| total | FABLE_PASS | 144 | 58-86-0 | 40.3% | -30.45 | -21.1% | Fable passes: no bet |  |
| total | NO_PREDICTION | 1 | 1-0-0 | 100.0% | +1.00 | 100.0% |  |  |

### Every disagreement row at 0% (509 rows, by date)

| date | game | market | line | prod pick | prod prob % | prod ask c | prod result | prod PnL u | Fable side | Fable pick | Fable prob % | Fable result | Fable PnL u | flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-10-06 | Southern Miss Golden Eagles at Troy Trojans | moneyline |  | home | 60.1 | 80.4 | win | +0.24 | pass |  | 70.8 |  | +0.00 | FABLE_PASS |
| 2026-10-07 | Jacksonville State Gamecocks at Kennesaw State Owls | spread | -3.0 | away | 58.1 | 51.2 | loss | -1.00 | pass |  | 51.1 |  | +0.00 | FABLE_PASS |
| 2026-10-07 | Jacksonville State Gamecocks at Kennesaw State Owls | total | 48.5 | over | 53.4 | 53.5 | win | +0.87 | opp_no_price |  | 47.0 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-07 | New Mexico State Aggies at Florida International Panthers | moneyline |  | home | 57.1 | 71.0 | win | +0.41 | pass |  | 59.9 |  | +0.00 | FABLE_PASS |
| 2026-10-10 | Hawai'i Rainbow Warriors at Arizona State Sun Devils | moneyline |  | home | 52.0 | 94.3 | win | +0.06 | pass |  | 86.0 |  | +0.00 | FABLE_PASS |
| 2026-10-10 | Hawai'i Rainbow Warriors at Arizona State Sun Devils | total | 51.5 | over | 50.5 | 51.9 | loss | -1.00 | pass |  | 51.0 |  | +0.00 | FABLE_PASS |
| 2026-10-15 | Colorado State Rams at Texas State Bobcats | moneyline |  | home | 77.1 | 86.7 | win | +0.15 | pass |  | 82.2 |  | +0.00 | FABLE_PASS |
| 2026-10-15 | Colorado State Rams at Texas State Bobcats | spread | 14.5 | away | 52.4 | 52.8 | loss | -1.00 | opp_no_price |  | 48.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-15 | East Carolina Pirates at UAB Blazers | moneyline |  | away | 57.8 | 66.4 | loss | -1.00 | pass |  | 65.6 |  | +0.00 | FABLE_PASS |
| 2026-10-15 | East Carolina Pirates at UAB Blazers | spread | 4.5 | home | 51.9 | 51.9 | win | +0.93 | opp_no_price |  | 44.1 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-15 | East Carolina Pirates at UAB Blazers | total | 49.5 | over | 52.2 | 51.9 | loss | -1.00 | pass |  | 50.5 |  | +0.00 | FABLE_PASS |
| 2026-10-16 | Memphis Tigers at Tulane Green Wave | moneyline |  | away | 53.4 | 72.1 | loss | -1.00 | pass |  | 65.0 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Auburn Tigers at Georgia Bulldogs | moneyline |  | home | 86.4 | 93.1 | loss | -1.00 | pass |  | 89.7 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Auburn Tigers at Georgia Bulldogs | spread | 19.5 | away | 50.9 | 52.4 | win | +0.91 | opp_no_price |  | 47.4 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Mississippi State Bulldogs at LSU Tigers | moneyline |  | home | 70.2 | 89.5 | win | +0.12 | pass |  | 75.7 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Mississippi State Bulldogs at LSU Tigers | total | 55.5 | under | 52.3 | 51.9 | win | +0.93 | opp_no_price |  | 35.2 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Missouri Tigers at Ole Miss Rebels | moneyline |  | home | 61.5 | 64.9 | win | +0.54 | pass |  | 57.6 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Missouri Tigers at Ole Miss Rebels | spread | -4.0 | home | 51.3 | 51.9 | win | +0.93 | opp_no_price |  | 48.9 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Kentucky Wildcats at Oklahoma Sooners | moneyline |  | home | 62.2 | 72.1 | loss | -1.00 | pass |  | 63.2 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Alabama Crimson Tide at Tennessee Volunteers | moneyline |  | away | 50.9 | 77.3 | loss | -1.00 | pass |  | 68.3 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Florida Gators at Texas Longhorns | moneyline |  | home | 78.6 | 81.5 | loss | -1.00 | pass |  | 79.9 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Notre Dame Fighting Irish at BYU Cougars | moneyline |  | away | 59.3 | 79.8 | loss | -1.00 | pass |  | 76.5 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Notre Dame Fighting Irish at BYU Cougars | spread | 10.5 | home | 64.7 | 52.4 | win | +0.91 | opp_no_price |  | 46.3 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Arizona State Sun Devils at Texas Tech Red Raiders | moneyline |  | home | 86.3 | 88.2 | win | +0.13 | pass |  | 87.5 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Cincinnati Bearcats at West Virginia Mountaineers | moneyline |  | home | 51.5 | 55.0 | win | +0.82 | opp_no_price |  | 47.9 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Kansas Jayhawks at Kansas State Wildcats | total | 55.5 | under | 55.7 | 53.5 | loss | -1.00 | pass |  | 52.4 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | TCU Horned Frogs at Baylor Bears | moneyline |  | home | 67.2 | 66.4 | loss | -1.00 | pass |  | 63.7 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Florida State Seminoles at Miami Hurricanes | moneyline |  | home | 83.8 | 94.1 | win | +0.06 | pass |  | 90.0 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Georgia Tech Yellow Jackets at Virginia Tech Hokies | moneyline |  | home | 66.9 | 77.3 | win | +0.29 | pass |  | 69.3 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Louisville Cardinals at Syracuse Orange | moneyline |  | away | 78.3 | 86.2 | win | +0.16 | pass |  | 75.1 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Louisville Cardinals at Syracuse Orange | total | 55.5 | under | 55.4 | 51.9 | loss | -1.00 | opp_no_price |  | 43.2 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Virginia Cavaliers at SMU Mustangs | moneyline |  | home | 67.8 | 77.3 | win | +0.29 | pass |  | 65.5 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Virginia Cavaliers at SMU Mustangs | total | 51.5 | over | 51.6 | 53.5 | loss | -1.00 | pass |  | 51.7 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Wake Forest Demon Deacons at California Golden Bears | moneyline |  | away | 76.5 | 79.8 | win | +0.25 | pass |  | 79.0 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Wake Forest Demon Deacons at California Golden Bears | total | 53.5 | under | 52.5 | 52.4 | win | +0.91 | pass |  | 50.5 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Rutgers Scarlet Knights at Maryland Terrapins | moneyline |  | home | 57.5 | 68.6 | loss | -1.00 | pass |  | 60.5 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Rutgers Scarlet Knights at Maryland Terrapins | spread | 5.5 | away | 55.6 | 52.4 | win | +0.91 | pass |  | 51.9 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Penn State Nittany Lions at Michigan Wolverines | moneyline |  | home | 53.9 | 69.7 | win | +0.43 | pass |  | 62.6 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Northwestern Wildcats at Michigan State Spartans | moneyline |  | away | 73.0 | 74.9 | win | +0.34 | pass |  | 70.8 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Nebraska Cornhuskers at Oregon Ducks | moneyline |  | home | 55.0 | 72.1 | win | +0.39 | pass |  | 62.9 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Washington State Cougars at Oregon State Beavers | moneyline |  | home | 73.5 | 90.9 | win | +0.10 | pass |  | 87.4 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Florida Atlantic Owls at Army Black Knights | total | 55.5 | under | 57.0 | 54.1 | loss | -1.00 | pass |  | 50.9 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Charlotte 49ers at Temple Owls | moneyline |  | home | 76.6 | 93.1 | loss | -1.00 | pass |  | 88.7 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Navy Midshipmen at UTSA Roadrunners | moneyline |  | home | 63.7 | 71.0 | win | +0.41 | pass |  | 69.0 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Navy Midshipmen at UTSA Roadrunners | spread | 6.5 | away | 51.2 | 51.2 | win | +0.95 | opp_no_price |  | 45.3 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Tulsa Golden Hurricane at Rice Owls | moneyline |  | away | 60.9 | 66.4 | win | +0.51 | pass |  | 65.0 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Kent State Golden Flashes at South Florida Bulls | moneyline |  | home | 82.4 | 93.5 | win | +0.07 | pass |  | 89.6 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Nevada Wolf Pack at North Dakota State Bison | moneyline |  | home | 82.8 | 87.5 | win | +0.14 | pass |  | 78.3 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Northern Illinois Huskies at Wyoming Cowboys | moneyline |  | home | 64.4 | 75.3 | win | +0.33 | pass |  | 66.5 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Northern Illinois Huskies at Wyoming Cowboys | spread | 7.5 | away | 52.8 | 51.9 | loss | -1.00 | pass |  | 50.6 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | San José State Spartans at UTEP Miners | moneyline |  | away | 74.9 | 73.5 | win | +0.36 | pass |  | 67.4 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | UNLV Rebels at Air Force Falcons | moneyline |  | away | 52.2 | 51.2 | loss | -1.00 | opp_no_price |  | 42.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | UNLV Rebels at Air Force Falcons | spread | 1.5 | away | 55.8 | 52.4 | loss | -1.00 | opp_no_price |  | 45.3 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Ball State Cardinals at Bowling Green Falcons | total | 46.5 | over | 56.2 | 53.5 | win | +0.87 | opp_no_price |  | 49.7 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Massachusetts Minutemen at Buffalo Bulls | moneyline |  | home | 69.5 | 71.4 | win | +0.40 | opp_no_price |  | 49.3 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Massachusetts Minutemen at Buffalo Bulls | spread | -6.5 | home | 55.8 | 52.8 | win | +0.89 | opp_no_price |  | 34.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Western Michigan Broncos at Central Michigan Chippewas | moneyline |  | away | 57.4 | 74.4 | win | +0.34 | pass |  | 64.4 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Toledo Rockets at Eastern Michigan Eagles | moneyline |  | away | 73.5 | 72.1 | win | +0.39 | pass |  | 57.6 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Ohio Bobcats at Sacramento State Hornets | moneyline |  | away | 67.1 | 87.5 | win | +0.14 | pass |  | 81.5 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Akron Zips at Miami (OH) RedHawks | spread | 9.5 | away | 54.5 | 51.9 | loss | -1.00 | opp_no_price |  | 41.0 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Arkansas State Red Wolves at Southern Miss Golden Eagles | moneyline |  | away | 51.1 | 68.6 | win | +0.46 | pass |  | 62.2 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Louisiana Tech Bulldogs at UL Monroe Warhawks | moneyline |  | away | 71.6 | 85.7 | win | +0.17 | pass |  | 81.6 |  | +0.00 | FABLE_PASS |
| 2026-10-20 | Middle Tennessee Blue Raiders at Florida International Panthers | moneyline |  | home | 59.7 | 78.5 | loss | -1.00 | pass |  | 76.5 |  | +0.00 | FABLE_PASS |
| 2026-10-20 | Middle Tennessee Blue Raiders at Florida International Panthers | spread | 10.0 | away | 61.7 | 51.2 | win | +0.95 | opp_no_price |  | 45.0 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-20 | Missouri State Bears at Delaware Blue Hens | spread | 3.0 | away | 52.1 | 52.4 | loss | -1.00 | opp_no_price |  | 44.6 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-20 | South Alabama Jaguars at Marshall Thundering Herd | spread | 2.5 | home | 51.0 | 52.4 | win | +0.91 | opp_no_price |  | 46.3 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-20 | South Alabama Jaguars at Marshall Thundering Herd | total | 65.5 | under | 74.6 | 51.2 | win | +0.95 | opp_no_price |  | 49.9 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-22 | East Carolina Pirates at Memphis Tigers | moneyline |  | home | 55.7 | 78.0 | win | +0.28 | pass |  | 74.6 |  | +0.00 | FABLE_PASS |
| 2026-10-22 | East Carolina Pirates at Memphis Tigers | spread | 10.5 | away | 67.5 | 50.5 | win | +0.98 | opp | home | 48.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-10-22 | East Carolina Pirates at Memphis Tigers | total | 53.5 | under | 52.2 | 50.0 | loss | -1.00 | opp | over | 47.0 | win | +0.96 | OPPOSITE_PRICED |
| 2026-10-22 | James Madison Dukes at App State Mountaineers | moneyline |  | away | 75.5 | 78.5 | loss | -1.00 | pass |  | 77.4 |  | +0.00 | FABLE_PASS |
| 2026-10-22 | Liberty Flames at Kennesaw State Owls | total | 50.5 | over | 50.7 | 51.0 | loss | -1.00 | opp | under | 43.5 | win | +1.00 | OPPOSITE_PRICED |
| 2026-10-23 | Duke Blue Devils at Virginia Cavaliers | moneyline |  | away | 60.6 | 46.7 | win | +1.14 | opp_no_price |  | 47.3 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-23 | Duke Blue Devils at Virginia Cavaliers | total | 47.5 | over | 58.8 | 50.0 | loss | -1.00 | opp | under | 48.3 | win | +0.96 | OPPOSITE_PRICED |
| 2026-10-23 | Massachusetts Minutemen at UConn Huskies | moneyline |  | home | 85.2 | 85.0 | win | +0.18 | pass |  | 79.2 |  | +0.00 | FABLE_PASS |
| 2026-10-23 | Air Force Falcons at Wyoming Cowboys | spread | 5.5 | home | 54.1 | 51.0 | win | +0.96 | opp | away | 38.9 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-10-24 | Texas A&M Aggies at Alabama Crimson Tide | moneyline |  | home | 61.9 | 83.5 | win | +0.20 | pass |  | 81.3 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Texas A&M Aggies at Alabama Crimson Tide | spread | 13.5 | away | 70.6 | 50.0 | win | +1.00 | opp | home | 47.3 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-10-24 | LSU Tigers at Auburn Tigers | moneyline |  | away | 62.5 | 72.0 | win | +0.39 | pass |  | 71.7 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Vanderbilt Commodores at Kentucky Wildcats | spread | 10.5 | away | 61.3 | 49.5 | loss | -1.00 | opp | home | 39.6 | win | +0.96 | OPPOSITE_PRICED |
| 2026-10-24 | Texas Tech Red Raiders at Cincinnati Bearcats | moneyline |  | away | 77.4 | 80.0 | loss | -1.00 | pass |  | 79.1 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | West Virginia Mountaineers at TCU Horned Frogs | moneyline |  | home | 70.4 | 77.5 | loss | -1.00 | pass |  | 76.8 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | California Golden Bears at SMU Mustangs | moneyline |  | home | 87.8 | 90.0 | win | +0.11 | pass |  | 85.6 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | California Golden Bears at SMU Mustangs | spread | -19.5 | home | 51.1 | 49.5 | win | +1.02 | opp | away | 44.8 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-10-24 | Boston College Eagles at Georgia Tech Yellow Jackets | moneyline |  | home | 52.8 | 69.0 | loss | -1.00 | pass |  | 66.4 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Boston College Eagles at Georgia Tech Yellow Jackets | spread | 5.5 | away | 60.4 | 47.4 | win | +1.11 | opp | home | 45.6 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-10-24 | Boston College Eagles at Georgia Tech Yellow Jackets | total | 50.5 | over | 50.5 | 51.9 | win | +0.93 | opp | under | 43.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-10-24 | Pittsburgh Panthers at Miami Hurricanes | moneyline |  | home | 77.3 | 92.0 | win | +0.09 | pass |  | 90.0 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Pittsburgh Panthers at Miami Hurricanes | spread | 20.5 | away | 68.3 | 51.0 | loss | -1.00 | opp | home | 49.2 | win | +1.02 | OPPOSITE_PRICED |
| 2026-10-24 | Oregon Ducks at Illinois Fighting Illini | moneyline |  | away | 66.0 | 77.5 | loss | -1.00 | pass |  | 72.8 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Indiana Hoosiers at Michigan Wolverines | moneyline |  | away | 69.3 | 74.9 | win | +0.34 | pass |  | 73.0 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Iowa Hawkeyes at Minnesota Golden Gophers | moneyline |  | home | 50.8 | 28.0 | win | +2.57 | pass |  | 29.2 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Iowa Hawkeyes at Minnesota Golden Gophers | spread | 7.5 | home | 68.2 | 51.5 | win | +0.94 | opp | away | 45.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-10-24 | Rutgers Scarlet Knights at Northwestern Wildcats | moneyline |  | home | 84.4 | 87.0 | win | +0.15 | pass |  | 85.9 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Boise State Broncos at Washington State Cougars | moneyline |  | away | 77.3 | 84.0 | win | +0.19 | pass |  | 83.2 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Rice Owls at Florida Atlantic Owls | total | 54.5 | under | 53.9 | 51.9 | loss | -1.00 | opp | over | 47.5 | win | +1.04 | OPPOSITE_PRICED |
| 2026-10-24 | North Texas Mean Green at Navy Midshipmen | spread | 3.5 | home | 53.2 | 52.6 | loss | -1.00 | opp | away | 47.2 | win | +1.08 | OPPOSITE_PRICED |
| 2026-10-24 | UTSA Roadrunners at Tulane Green Wave | moneyline |  | home | 54.4 | 42.6 | loss | -1.00 | pass |  | 46.4 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Hawai'i Rainbow Warriors at Northern Illinois Huskies | moneyline |  | away | 60.6 | 62.0 | win | +0.61 | pass |  | 60.3 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | North Dakota State Bison at New Mexico Lobos | spread | 4.5 | away | 51.2 | 50.5 | loss | -1.00 | opp | home | 40.1 | win | +1.00 | OPPOSITE_PRICED |
| 2026-10-24 | San José State Spartans at Nevada Wolf Pack | moneyline |  | away | 64.6 | 30.0 | loss | -1.00 | pass |  | 35.6 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Akron Zips at Kent State Golden Flashes | total | 47.5 | over | 52.4 | 51.0 | win | +0.96 | opp | under | 49.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-10-24 | Sacramento State Hornets at Ball State Cardinals | moneyline |  | away | 52.3 | 16.5 | loss | -1.00 | pass |  | 24.5 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Miami (OH) RedHawks at Central Michigan Chippewas | moneyline |  | home | 51.9 | 38.5 | loss | -1.00 | pass |  | 42.1 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Miami (OH) RedHawks at Central Michigan Chippewas | spread | 3.5 | home | 60.2 | 49.5 | win | +1.02 | pass |  | 49.5 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Louisiana Ragin' Cajuns at Southern Miss Golden Eagles | total | 52.5 | under | 53.0 | 51.9 | loss | -1.00 | opp | over | 49.9 | win | +1.04 | OPPOSITE_PRICED |
| 2026-10-24 | Old Dominion Monarchs at Louisiana Tech Bulldogs | moneyline |  | home | 69.2 | 83.0 | win | +0.20 | pass |  | 71.2 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | UL Monroe Warhawks at Troy Trojans | total | 50.5 | under | 51.3 | 51.0 | win | +0.96 | opp | over | 45.6 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-10-27 | Delaware Blue Hens at Western Kentucky Hilltoppers | moneyline |  | away | 59.2 | 50.5 | win | +0.98 | opp | home | 40.4 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-10-27 | Sam Houston Bearkats at Missouri State Bears | moneyline |  | home | 60.0 | 69.2 | win | +0.44 | pass |  | 62.5 |  | +0.00 | FABLE_PASS |
| 2026-10-27 | Sam Houston Bearkats at Missouri State Bears | spread | 6.0 | away | 52.3 | 52.4 | loss | -1.00 | pass |  | 51.1 |  | +0.00 | FABLE_PASS |
| 2026-10-28 | Jacksonville State Gamecocks at New Mexico State Aggies | moneyline |  | away | 59.2 | 60.8 | win | +0.65 | pass |  | 60.3 |  | +0.00 | FABLE_PASS |
| 2026-10-28 | Kennesaw State Owls at Middle Tennessee Blue Raiders | total | 50.5 | under | 52.8 | 52.8 | loss | -1.00 | pass |  | 50.7 |  | +0.00 | FABLE_PASS |
| 2026-10-30 | Kent State Golden Flashes at Sacramento State Hornets | moneyline |  | away | 55.3 | 73.5 | loss | -1.00 | pass |  | 71.6 |  | +0.00 | FABLE_PASS |
| 2026-10-30 | Kent State Golden Flashes at Sacramento State Hornets | spread | 7.5 | home | 61.6 | 53.5 | win | +0.87 | opp_no_price |  | 44.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-30 | Kent State Golden Flashes at Sacramento State Hornets | total | 47.5 | over | 50.9 | 53.5 | loss | -1.00 | opp_no_price |  | 45.6 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Missouri Tigers at Arkansas Razorbacks | moneyline |  | home | 42.4 | 25.3 | loss | -1.00 | opp_no_price |  | 30.5 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Florida Gators at Georgia Bulldogs | moneyline |  | home | 68.5 | 81.5 | win | +0.23 | pass |  | 77.8 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Florida Gators at Georgia Bulldogs | total | 56.5 | under | 50.7 | 51.9 | win | +0.93 | opp_no_price |  | 41.5 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Auburn Tigers at Ole Miss Rebels | moneyline |  | home | 76.8 | 82.5 | win | +0.21 | pass |  | 75.9 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Auburn Tigers at Ole Miss Rebels | spread | -11.5 | home | 51.5 | 52.4 | win | +0.91 | pass |  | 50.5 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | South Carolina Gamecocks at Oklahoma Sooners | moneyline |  | home | 63.4 | 63.0 | loss | -1.00 | pass |  | 61.4 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Mississippi State Bulldogs at Texas Longhorns | moneyline |  | home | 77.9 | 93.5 | win | +0.07 | pass |  | 84.7 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Arizona Wildcats at Texas Tech Red Raiders | moneyline |  | home | 53.9 | 64.3 | win | +0.56 | pass |  | 57.9 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Arizona Wildcats at Texas Tech Red Raiders | total | 54.5 | over | 50.2 | 51.2 | win | +0.95 | opp_no_price |  | 48.7 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Arizona State Sun Devils at BYU Cougars | moneyline |  | home | 75.1 | 88.9 | win | +0.12 | pass |  | 81.0 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Kansas Jayhawks at TCU Horned Frogs | moneyline |  | away | 37.1 | 34.1 | loss | -1.00 | opp_no_price |  | 35.1 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Kansas Jayhawks at TCU Horned Frogs | spread | 6.0 | away | 50.0 | 52.4 | push | +0.00 | opp_no_price |  | 48.5 | push |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Kansas Jayhawks at TCU Horned Frogs | total | 45.5 | over | 69.5 | 52.4 | loss | -1.00 | opp_no_price |  | 49.1 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Kansas State Wildcats at Colorado Buffaloes | moneyline |  | home | 25.7 | 60.8 | win | +0.65 | opp_no_price |  | 32.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Oklahoma State Cowboys at Iowa State Cyclones | moneyline |  | home | 50.4 | 25.6 | win | +2.91 | opp_no_price |  | 27.3 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Utah Utes at Cincinnati Bearcats | spread | 7.0 | home | 37.2 | 52.4 | loss | -1.00 | opp_no_price |  | 38.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | California Golden Bears at NC State Wolfpack | spread | -9.5 | home | 61.8 | 52.8 | win | +0.89 | pass |  | 50.4 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | California Golden Bears at NC State Wolfpack | total | 56.5 | under | 60.0 | 51.9 | win | +0.93 | opp_no_price |  | 45.0 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | SMU Mustangs at Syracuse Orange | spread | -9.5 | away | 66.4 | 53.5 | loss | -1.00 | pass |  | 53.2 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | SMU Mustangs at Syracuse Orange | total | 58.5 | under | 61.5 | 53.5 | win | +0.87 | pass |  | 53.0 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Clemson Tigers at Florida State Seminoles | moneyline |  | away | 45.9 | 36.0 | win | +1.78 | opp_no_price |  | 34.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Georgia Tech Yellow Jackets at Pittsburgh Panthers | moneyline |  | away | 26.8 | 29.2 | loss | -1.00 | opp_no_price |  | 24.0 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Georgia Tech Yellow Jackets at Pittsburgh Panthers | spread | 7.5 | away | 42.5 | 52.4 | loss | -1.00 | opp_no_price |  | 39.6 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Miami Hurricanes at North Carolina Tar Heels | moneyline |  | away | 81.7 | 85.7 | win | +0.17 | pass |  | 85.0 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Miami Hurricanes at North Carolina Tar Heels | total | 53.5 | under | 53.5 | 52.4 | loss | -1.00 | opp_no_price |  | 46.6 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Stanford Cardinal at Louisville Cardinals | moneyline |  | home | 73.1 | 95.5 | win | +0.05 | pass |  | 94.5 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Stanford Cardinal at Louisville Cardinals | spread | 22.5 | away | 75.7 | 51.9 | loss | -1.00 | opp_no_price |  | 41.9 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Virginia Cavaliers at Wake Forest Demon Deacons | moneyline |  | home | 80.3 | 83.9 | win | +0.19 | pass |  | 82.0 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Virginia Cavaliers at Wake Forest Demon Deacons | total | 47.5 | over | 64.9 | 53.5 | win | +0.87 | opp_no_price |  | 49.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Minnesota Golden Gophers at Indiana Hoosiers | moneyline |  | home | 74.2 | 93.5 | win | +0.07 | pass |  | 91.3 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Minnesota Golden Gophers at Indiana Hoosiers | spread | 20.5 | away | 70.8 | 51.9 | win | +0.93 | opp_no_price |  | 46.0 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Wisconsin Badgers at Iowa Hawkeyes | spread | -2.5 | home | 54.6 | 53.5 | win | +0.87 | pass |  | 50.1 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Washington Huskies at Nebraska Cornhuskers | moneyline |  | away | 39.4 | 29.6 | win | +2.38 | opp_no_price |  | 25.2 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Washington Huskies at Nebraska Cornhuskers | total | 49.5 | over | 55.4 | 53.5 | loss | -1.00 | pass |  | 52.1 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Northwestern Wildcats at Oregon Ducks | moneyline |  | home | 45.8 | 64.3 | win | +0.56 | pass |  | 64.2 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Northwestern Wildcats at Oregon Ducks | spread | 3.5 | away | 61.8 | 50.5 | loss | -1.00 | opp_no_price |  | 43.0 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Purdue Boilermakers at Penn State Nittany Lions | moneyline |  | away | 21.7 | 25.6 | loss | -1.00 | opp_no_price |  | 24.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Michigan Wolverines at Rutgers Scarlet Knights | moneyline |  | away | 69.8 | 87.5 | win | +0.14 | pass |  | 76.0 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Nevada Wolf Pack at UCLA Bruins | moneyline |  | home | 90.9 | 94.7 | win | +0.06 | pass |  | 93.7 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Ohio State Buckeyes at USC Trojans | moneyline |  | home | 34.2 | 33.4 | win | +1.99 | opp_no_price |  | 23.7 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Ohio State Buckeyes at USC Trojans | spread | 6.5 | home | 49.0 | 51.9 | win | +0.93 | opp_no_price |  | 36.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Notre Dame Fighting Irish at Navy Midshipmen | moneyline |  | away | 81.9 | 97.5 | win | +0.03 | pass |  | 97.0 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Texas State Bobcats at Boise State Broncos | moneyline |  | home | 73.0 | 81.5 | win | +0.23 | pass |  | 69.8 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Colorado State Rams at Utah State Aggies | moneyline |  | away | 45.2 | 28.9 | loss | -1.00 | opp_no_price |  | 37.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Oregon State Beavers at Fresno State Bulldogs | moneyline |  | home | 55.9 | 34.8 | win | +1.87 | opp_no_price |  | 40.7 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Army Black Knights at Memphis Tigers | moneyline |  | away | 50.0 | 36.0 | loss | -1.00 | opp_no_price |  | 41.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Temple Owls at East Carolina Pirates | spread | 4.0 | away | 41.0 | 53.5 | loss | -1.00 | opp_no_price |  | 41.6 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | New Mexico Lobos at San José State Spartans | moneyline |  | away | 68.2 | 86.7 | win | +0.15 | pass |  | 85.5 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | New Mexico Lobos at San José State Spartans | spread | 14.5 | home | 63.5 | 51.2 | win | +0.95 | opp_no_price |  | 43.2 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Northern Illinois Huskies at UNLV Rebels | moneyline |  | home | 83.1 | 95.5 | win | +0.05 | pass |  | 93.0 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Northern Illinois Huskies at UNLV Rebels | spread | 22.5 | away | 63.4 | 52.8 | win | +0.89 | opp_no_price |  | 46.6 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | UTEP Miners at North Dakota State Bison | moneyline |  | home | 83.0 | 96.6 | win | +0.04 | pass |  | 94.9 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Bowling Green Falcons at Western Michigan Broncos | moneyline |  | home | 81.7 | 83.5 | win | +0.20 | pass |  | 80.0 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Bowling Green Falcons at Western Michigan Broncos | spread | -13.5 | home | 53.5 | 52.6 | loss | -1.00 | pass |  | 50.9 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Bowling Green Falcons at Western Michigan Broncos | total | 45.5 | over | 59.8 | 49.0 | loss | -1.00 | opp_no_price |  | 46.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | App State Mountaineers at Georgia Southern Eagles | moneyline |  | away | 53.8 | 35.2 | loss | -1.00 | opp_no_price |  | 36.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | App State Mountaineers at Georgia Southern Eagles | spread | 6.0 | away | 65.1 | 52.4 | loss | -1.00 | pass |  | 50.3 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Florida International Panthers at Liberty Flames | total | 45.5 | over | 64.8 | 51.2 | win | +0.95 | opp_no_price |  | 49.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Southern Miss Golden Eagles at UL Monroe Warhawks | moneyline |  | away | 55.3 | 62.4 | win | +0.60 | pass |  | 57.9 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Southern Miss Golden Eagles at UL Monroe Warhawks | spread | 3.5 | home | 52.7 | 52.8 | loss | -1.00 | opp_no_price |  | 49.5 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Marshall Thundering Herd at Old Dominion Monarchs | moneyline |  | away | 51.3 | 58.7 | win | +0.70 | opp_no_price |  | 47.5 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Louisiana Tech Bulldogs at South Alabama Jaguars | moneyline |  | home | 44.7 | 34.8 | loss | -1.00 | opp_no_price |  | 38.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Louisiana Tech Bulldogs at South Alabama Jaguars | total | 57.5 | under | 59.8 | 51.2 | win | +0.95 | opp_no_price |  | 47.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-03 | Ohio Bobcats at Akron Zips | moneyline |  | away | 79.4 | 84.6 | win | +0.18 | pass |  | 81.4 |  | +0.00 | FABLE_PASS |
| 2026-11-03 | Buffalo Bulls at Miami (OH) RedHawks | moneyline |  | home | 60.3 | 72.6 | loss | -1.00 | pass |  | 71.8 |  | +0.00 | FABLE_PASS |
| 2026-11-03 | Buffalo Bulls at Miami (OH) RedHawks | spread | 7.0 | away | 54.8 | 54.1 | win | +0.85 | opp_no_price |  | 43.2 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-04 | Ball State Cardinals at Massachusetts Minutemen | total | 48.5 | under | 52.4 | 51.2 | loss | -1.00 | opp_no_price |  | 47.2 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-04 | Central Michigan Chippewas at Eastern Michigan Eagles | moneyline |  | away | 59.8 | 59.7 | win | +0.68 | opp_no_price |  | 41.0 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-04 | Central Michigan Chippewas at Eastern Michigan Eagles | spread | -3.0 | away | 51.5 | 51.2 | win | +0.95 | opp_no_price |  | 34.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-04 | Central Michigan Chippewas at Eastern Michigan Eagles | total | 44.5 | under | 47.6 | 51.9 | win | +0.93 | opp_no_price |  | 47.2 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-04 | Toledo Rockets at Sacramento State Hornets | moneyline |  | away | 71.6 | 97.0 | win | +0.03 | pass |  | 92.4 |  | +0.00 | FABLE_PASS |
| 2026-11-04 | Toledo Rockets at Sacramento State Hornets | total | 52.5 | over | 53.5 | 51.9 | loss | -1.00 | opp_no_price |  | 47.6 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-05 | UTSA Roadrunners at Florida Atlantic Owls | moneyline |  | away | 65.7 | 70.5 | loss | -1.00 | pass |  | 63.9 |  | +0.00 | FABLE_PASS |
| 2026-11-05 | UTSA Roadrunners at Florida Atlantic Owls | spread | 7.5 | home | 51.2 | 53.5 | win | +0.87 | pass |  | 53.3 |  | +0.00 | FABLE_PASS |
| 2026-11-05 | James Madison Dukes at Southern Miss Golden Eagles | moneyline |  | away | 66.6 | 84.5 | win | +0.18 | pass |  | 80.0 |  | +0.00 | FABLE_PASS |
| 2026-11-05 | James Madison Dukes at Southern Miss Golden Eagles | total | 57.5 | under | 60.4 | 50.0 | loss | -1.00 | opp | over | 47.8 | win | +0.96 | OPPOSITE_PRICED |
| 2026-11-06 | TCU Horned Frogs at Arizona Wildcats | moneyline |  | home | 67.4 | 73.0 | win | +0.37 | pass |  | 69.4 |  | +0.00 | FABLE_PASS |
| 2026-11-06 | TCU Horned Frogs at Arizona Wildcats | spread | 6.5 | away | 48.5 | 50.5 | win | +0.98 | opp_no_price |  | 44.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-06 | Virginia Tech Hokies at SMU Mustangs | spread | 5.5 | away | 52.4 | 49.0 | loss | -1.00 | opp | home | 44.5 | win | +0.94 | OPPOSITE_PRICED |
| 2026-11-06 | Nebraska Cornhuskers at Illinois Fighting Illini | moneyline |  | home | 50.9 | 38.5 | win | +1.60 | opp_no_price |  | 39.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-06 | Nebraska Cornhuskers at Illinois Fighting Illini | spread | 4.5 | home | 61.6 | 53.5 | win | +0.87 | opp_no_price |  | 49.7 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-06 | New Mexico Lobos at Nevada Wolf Pack | moneyline |  | away | 77.7 | 80.4 | win | +0.24 | pass |  | 74.6 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Arkansas Razorbacks at Auburn Tigers | moneyline |  | home | 62.9 | 79.8 | win | +0.25 | pass |  | 74.0 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Arkansas Razorbacks at Auburn Tigers | spread | 10.5 | away | 62.3 | 52.4 | win | +0.91 | opp_no_price |  | 49.4 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Oklahoma Sooners at Florida Gators | moneyline |  | home | 62.5 | 65.8 | loss | -1.00 | pass |  | 61.4 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Oklahoma Sooners at Florida Gators | spread | 4.0 | away | 45.8 | 52.4 | win | +0.91 | opp_no_price |  | 47.1 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Alabama Crimson Tide at LSU Tigers | moneyline |  | home | 59.9 | 69.2 | loss | -1.00 | pass |  | 62.8 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Alabama Crimson Tide at LSU Tigers | spread | 6.0 | away | 53.5 | 52.4 | win | +0.91 | pass |  | 50.8 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Alabama Crimson Tide at LSU Tigers | total | 53.5 | over | 58.9 | 51.9 | loss | -1.00 | pass |  | 51.3 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Georgia Bulldogs at Ole Miss Rebels | moneyline |  | away | 57.3 | 63.6 | win | +0.57 | pass |  | 57.1 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Georgia Bulldogs at Ole Miss Rebels | spread | 3.5 | home | 50.7 | 51.9 | loss | -1.00 | pass |  | 50.4 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Georgia Bulldogs at Ole Miss Rebels | total | 56.5 | over | 62.5 | 52.4 | loss | -1.00 | pass |  | 51.0 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Vanderbilt Commodores at Mississippi State Bulldogs | spread | 3.0 | away | 51.0 | 53.5 | win | +0.87 | opp_no_price |  | 33.3 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Texas Longhorns at Missouri Tigers | spread | 2.5 | home | 50.0 | 50.5 | loss | -1.00 | opp_no_price |  | 41.0 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Texas A&M Aggies at South Carolina Gamecocks | moneyline |  | home | 54.7 | 71.4 | win | +0.40 | pass |  | 64.1 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Texas A&M Aggies at South Carolina Gamecocks | spread | 6.5 | away | 60.9 | 51.2 | loss | -1.00 | pass |  | 50.6 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Texas A&M Aggies at South Carolina Gamecocks | total | 52.5 | over | 57.7 | 51.9 | loss | -1.00 | pass |  | 50.6 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Kentucky Wildcats at Tennessee Volunteers | moneyline |  | home | 66.6 | 67.2 | win | +0.49 | pass |  | 65.9 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Kentucky Wildcats at Tennessee Volunteers | spread | 6.0 | away | 45.8 | 51.9 | loss | -1.00 | opp_no_price |  | 47.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | BYU Cougars at Utah Utes | total | 49.5 | over | 65.1 | 51.2 | loss | -1.00 | pass |  | 50.1 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | UCF Knights at Kansas Jayhawks | moneyline |  | home | 58.5 | 68.6 | loss | -1.00 | pass |  | 64.5 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | UCF Knights at Kansas Jayhawks | spread | 5.5 | away | 54.7 | 52.4 | win | +0.91 | opp_no_price |  | 47.7 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Cincinnati Bearcats at Houston Cougars | moneyline |  | home | 73.2 | 80.4 | win | +0.24 | pass |  | 80.4 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Iowa State Cyclones at Baylor Bears | spread | 10.0 | away | 50.2 | 52.4 | loss | -1.00 | opp_no_price |  | 36.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Iowa State Cyclones at Baylor Bears | total | 51.5 | over | 55.0 | 50.5 | win | +0.98 | opp_no_price |  | 49.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Oklahoma State Cowboys at Kansas State Wildcats | moneyline |  | home | 62.5 | 33.3 | loss | -1.00 | opp_no_price |  | 43.0 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Oklahoma State Cowboys at Kansas State Wildcats | total | 63.5 | under | 62.0 | 52.8 | loss | -1.00 | pass |  | 52.5 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | West Virginia Mountaineers at Texas Tech Red Raiders | moneyline |  | home | 73.0 | 88.2 | win | +0.13 | pass |  | 84.3 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | West Virginia Mountaineers at Texas Tech Red Raiders | spread | 16.5 | away | 64.4 | 52.8 | win | +0.89 | pass |  | 50.1 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Clemson Tigers at Syracuse Orange | moneyline |  | away | 62.4 | 56.5 | win | +0.77 | pass |  | 55.7 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Clemson Tigers at Syracuse Orange | spread | -2.5 | away | 56.2 | 51.2 | win | +0.95 | pass |  | 50.8 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Clemson Tigers at Syracuse Orange | total | 49.5 | under | 51.7 | 52.4 | win | +0.91 | opp_no_price |  | 48.1 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Duke Blue Devils at NC State Wolfpack | moneyline |  | away | 63.0 | 65.8 | win | +0.52 | pass |  | 61.1 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Duke Blue Devils at NC State Wolfpack | spread | 4.0 | home | 45.6 | 51.9 | loss | -1.00 | opp_no_price |  | 47.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Louisville Cardinals at Georgia Tech Yellow Jackets | moneyline |  | away | 76.4 | 86.7 | win | +0.15 | pass |  | 84.2 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Louisville Cardinals at Georgia Tech Yellow Jackets | spread | 14.5 | home | 55.2 | 52.4 | loss | -1.00 | opp_no_price |  | 45.3 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Florida State Seminoles at Boston College Eagles | moneyline |  | home | 53.5 | 33.3 | loss | -1.00 | opp_no_price |  | 37.3 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Florida State Seminoles at Boston College Eagles | spread | 6.5 | home | 68.7 | 52.4 | loss | -1.00 | pass |  | 52.0 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Merrimack Warriors at Wake Forest Demon Deacons | spread | 46.5 | away | 83.8 | 52.4 | loss | -1.00 | opp_no_price |  | 36.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Miami Hurricanes at Notre Dame Fighting Irish | moneyline |  | home | 62.9 | 74.4 | win | +0.34 | pass |  | 67.7 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Miami Hurricanes at Notre Dame Fighting Irish | spread | 7.5 | away | 54.7 | 54.1 | win | +0.85 | opp_no_price |  | 49.2 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | North Carolina Tar Heels at UConn Huskies | moneyline |  | home | 67.5 | 29.9 | loss | -1.00 | opp_no_price |  | 38.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | North Carolina Tar Heels at UConn Huskies | total | 54.5 | over | 53.2 | 53.5 | win | +0.87 | opp_no_price |  | 43.5 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Michigan State Spartans at Michigan Wolverines | moneyline |  | home | 77.1 | 85.7 | loss | -1.00 | pass |  | 80.8 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Michigan State Spartans at Michigan Wolverines | spread | 14.0 | away | 55.3 | 51.9 | win | +0.93 | opp_no_price |  | 49.1 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Michigan State Spartans at Michigan Wolverines | total | 39.5 | under | 49.5 | 50.5 | win | +0.98 | opp_no_price |  | 43.5 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | UCLA Bruins at Minnesota Golden Gophers | spread | 4.0 | home | 42.2 | 52.4 | loss | -1.00 | opp_no_price |  | 36.6 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Oregon Ducks at Ohio State Buckeyes | spread | 7.5 | away | 47.4 | 51.2 | win | +0.95 | opp_no_price |  | 39.7 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Maryland Terrapins at Purdue Boilermakers | moneyline |  | home | 53.4 | 67.2 | loss | -1.00 | pass |  | 65.1 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Maryland Terrapins at Purdue Boilermakers | spread | 5.5 | away | 59.7 | 53.5 | win | +0.87 | opp_no_price |  | 47.1 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Penn State Nittany Lions at Washington Huskies | moneyline |  | home | 57.1 | 57.4 | loss | -1.00 | pass |  | 55.8 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Penn State Nittany Lions at Washington Huskies | spread | -2.5 | home | 50.7 | 51.2 | loss | -1.00 | pass |  | 50.9 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Rutgers Scarlet Knights at Wisconsin Badgers | moneyline |  | home | 73.5 | 91.7 | win | +0.09 | pass |  | 84.1 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Boise State Broncos at Colorado State Rams | moneyline |  | away | 75.2 | 88.9 | win | +0.12 | pass |  | 88.3 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Texas State Bobcats at Oregon State Beavers | moneyline |  | home | 64.5 | 68.6 | loss | -1.00 | pass |  | 58.3 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Charlotte 49ers at UAB Blazers | spread | 8.5 | away | 47.8 | 52.4 | loss | -1.00 | opp_no_price |  | 35.0 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Temple Owls at Navy Midshipmen | moneyline |  | home | 58.5 | 73.0 | win | +0.37 | pass |  | 69.9 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Temple Owls at Navy Midshipmen | spread | 7.0 | away | 57.3 | 51.9 | push | +0.00 | opp_no_price |  | 45.4 | push |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Rice Owls at North Texas Mean Green | total | 64.5 | over | 51.7 | 52.8 | win | +0.89 | opp_no_price |  | 43.9 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Tulsa Golden Hurricane at Tulane Green Wave | moneyline |  | home | 52.5 | 45.5 | loss | -1.00 | opp_no_price |  | 44.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Tulsa Golden Hurricane at Tulane Green Wave | spread | 3.0 | home | 58.4 | 54.1 | loss | -1.00 | pass |  | 51.1 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Tulsa Golden Hurricane at Tulane Green Wave | total | 50.5 | over | 52.2 | 51.9 | win | +0.93 | opp_no_price |  | 49.7 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Air Force Falcons at Army Black Knights | moneyline |  | home | 57.2 | 64.9 | loss | -1.00 | pass |  | 58.5 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Air Force Falcons at Army Black Knights | spread | 4.0 | away | 51.7 | 52.4 | win | +0.91 | pass |  | 50.2 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Hawai'i Rainbow Warriors at UTEP Miners | total | 48.5 | over | 60.8 | 52.8 | loss | -1.00 | pass |  | 51.7 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Northern Illinois Huskies at San José State Spartans | moneyline |  | home | 75.9 | 81.5 | win | +0.23 | pass |  | 76.5 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Northern Illinois Huskies at San José State Spartans | spread | -12.5 | home | 50.2 | 51.2 | loss | -1.00 | opp_no_price |  | 48.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Georgia State Panthers at App State Mountaineers | moneyline |  | home | 63.4 | 69.7 | loss | -1.00 | pass |  | 57.3 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Georgia State Panthers at App State Mountaineers | total | 53.5 | under | 50.2 | 51.2 | loss | -1.00 | opp_no_price |  | 44.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | UL Monroe Warhawks at Arkansas State Red Wolves | moneyline |  | home | 80.2 | 87.5 | loss | -1.00 | pass |  | 86.5 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | UL Monroe Warhawks at Arkansas State Red Wolves | spread | 14.5 | away | 50.1 | 52.4 | win | +0.91 | opp_no_price |  | 41.5 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | UL Monroe Warhawks at Arkansas State Red Wolves | total | 52.5 | under | 52.2 | 51.9 | win | +0.93 | opp_no_price |  | 49.9 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Old Dominion Monarchs at Coastal Carolina Chanticleers | moneyline |  | home | 65.6 | 71.4 | loss | -1.00 | pass |  | 67.2 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Old Dominion Monarchs at Coastal Carolina Chanticleers | spread | 6.5 | away | 50.1 | 50.5 | win | +0.98 | opp_no_price |  | 47.3 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Old Dominion Monarchs at Coastal Carolina Chanticleers | total | 44.5 | over | 66.9 | 51.2 | loss | -1.00 | pass |  | 50.4 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Marshall Thundering Herd at Georgia Southern Eagles | moneyline |  | home | 61.4 | 75.6 | win | +0.32 | pass |  | 72.2 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Marshall Thundering Herd at Georgia Southern Eagles | spread | 7.0 | away | 53.8 | 50.0 | loss | -1.00 | opp_no_price |  | 42.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | South Alabama Jaguars at Louisiana Ragin' Cajuns | spread | 7.0 | away | 39.7 | 51.2 | win | +0.95 | opp_no_price |  | 39.2 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | South Alabama Jaguars at Louisiana Ragin' Cajuns | total | 57.5 | over | 51.2 | 51.2 | loss | -1.00 | opp_no_price |  | 48.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Liberty Flames at New Mexico State Aggies | moneyline |  | away | 76.9 | 87.5 | win | +0.14 | pass |  | 87.1 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Liberty Flames at New Mexico State Aggies | spread | 14.5 | home | 55.6 | 51.9 | loss | -1.00 | opp_no_price |  | 40.3 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Delaware Blue Hens at Kennesaw State Owls | moneyline |  | away | 55.8 | 52.8 | loss | -1.00 | opp_no_price |  | 49.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Delaware Blue Hens at Kennesaw State Owls | spread | -1.5 | away | 52.3 | 50.0 | loss | -1.00 | opp_no_price |  | 47.3 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Missouri State Bears at Florida International Panthers | moneyline |  | away | 58.7 | 37.0 | loss | -1.00 | opp_no_price |  | 40.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Missouri State Bears at Florida International Panthers | spread | 4.5 | away | 67.7 | 51.9 | win | +0.93 | pass |  | 50.3 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Missouri State Bears at Florida International Panthers | total | 49.5 | over | 68.7 | 53.5 | loss | -1.00 | pass |  | 53.0 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Sam Houston Bearkats at Jacksonville State Gamecocks | total | 45.5 | under | 51.2 | 51.9 | loss | -1.00 | opp_no_price |  | 45.3 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Western Kentucky Hilltoppers at Middle Tennessee Blue Raiders | moneyline |  | home | 68.3 | 45.5 | win | +1.20 | opp_no_price |  | 48.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Western Kentucky Hilltoppers at Middle Tennessee Blue Raiders | total | 53.5 | over | 54.2 | 51.9 | win | +0.93 | pass |  | 51.5 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Louisiana Tech Bulldogs at Troy Trojans | moneyline |  | away | 69.7 | 71.0 | win | +0.41 | pass |  | 63.4 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Louisiana Tech Bulldogs at Troy Trojans | spread | 6.5 | home | 44.8 | 51.9 | loss | -1.00 | pass |  | 51.3 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Louisiana Tech Bulldogs at Troy Trojans | total | 47.5 | under | 60.1 | 51.9 | loss | -1.00 | opp_no_price |  | 46.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-10 | Western Michigan Broncos at Akron Zips | moneyline |  | away | 74.0 | 85.5 | win | +0.17 | pass |  | 79.5 |  | +0.00 | FABLE_PASS |
| 2026-11-10 | Western Michigan Broncos at Akron Zips | total | 48.5 | under | 52.2 | 51.0 | loss | -1.00 | opp | over | 49.7 | win | +1.00 | OPPOSITE_PRICED |
| 2026-11-10 | Kent State Golden Flashes at Bowling Green Falcons | moneyline |  | home | 52.6 | 65.5 | win | +0.53 | pass |  | 63.9 |  | +0.00 | FABLE_PASS |
| 2026-11-10 | Kent State Golden Flashes at Bowling Green Falcons | spread | 5.5 | away | 61.5 | 51.0 | win | +0.96 | opp | home | 48.3 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-10 | Kent State Golden Flashes at Bowling Green Falcons | total | 44.5 | over | 52.0 | 49.0 | win | +1.04 | opp | under | 43.9 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-10 | Ohio Bobcats at Miami (OH) RedHawks | total | 47.5 | over | 65.5 | 49.0 | win | +1.04 | pass |  | 48.4 |  | +0.00 | FABLE_PASS |
| 2026-11-11 | Buffalo Bulls at Ball State Cardinals | moneyline |  | away | 60.9 | 54.1 | win | +0.85 | pass |  | 53.3 |  | +0.00 | FABLE_PASS |
| 2026-11-11 | Buffalo Bulls at Ball State Cardinals | spread | -1.5 | away | 57.5 | 51.2 | win | +0.95 | pass |  | 50.8 |  | +0.00 | FABLE_PASS |
| 2026-11-11 | Buffalo Bulls at Ball State Cardinals | total | 52.5 | over | 51.2 | 51.9 | loss | -1.00 | opp_no_price |  | 48.9 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-11 | Sacramento State Hornets at Central Michigan Chippewas | moneyline |  | home | 69.9 | 91.7 | win | +0.09 | pass |  | 85.3 |  | +0.00 | FABLE_PASS |
| 2026-11-11 | Sacramento State Hornets at Central Michigan Chippewas | spread | 17.5 | away | 69.7 | 54.1 | loss | -1.00 | pass |  | 50.9 |  | +0.00 | FABLE_PASS |
| 2026-11-11 | Massachusetts Minutemen at Toledo Rockets | moneyline |  | home | 86.8 | 85.7 | win | +0.17 | pass |  | 82.2 |  | +0.00 | FABLE_PASS |
| 2026-11-11 | Massachusetts Minutemen at Toledo Rockets | total | 52.5 | over | 57.4 | 51.2 | loss | -1.00 | opp_no_price |  | 44.1 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-12 | Memphis Tigers at South Florida Bulls | moneyline |  | home | 57.9 | 39.1 | loss | -1.00 | pass |  | 44.4 |  | +0.00 | FABLE_PASS |
| 2026-11-12 | Memphis Tigers at South Florida Bulls | total | 50.5 | under | 54.1 | 51.0 | loss | -1.00 | opp | over | 46.7 | win | +1.00 | OPPOSITE_PRICED |
| 2026-11-12 | Louisiana Ragin' Cajuns at UL Monroe Warhawks | total | 47.5 | over | 58.8 | 52.4 | win | +0.91 | opp_no_price |  | 49.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-13 | Florida State Seminoles at Pittsburgh Panthers | moneyline |  | home | 74.0 | 60.9 | loss | -1.00 | pass |  | 60.7 |  | +0.00 | FABLE_PASS |
| 2026-11-13 | Illinois Fighting Illini at UCLA Bruins | moneyline |  | home | 83.0 | 79.5 | win | +0.26 | pass |  | 76.6 |  | +0.00 | FABLE_PASS |
| 2026-11-13 | Illinois Fighting Illini at UCLA Bruins | total | 48.5 | under | 55.2 | 53.1 | win | +0.88 | pass |  | 50.7 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Arizona State Sun Devils at UCF Knights | moneyline |  | home | 60.4 | 61.5 | loss | -1.00 | pass |  | 55.6 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Arizona State Sun Devils at UCF Knights | spread | -3.5 | home | 51.6 | 49.5 | loss | -1.00 | opp | away | 48.1 | win | +0.94 | OPPOSITE_PRICED |
| 2026-11-14 | Baylor Bears at BYU Cougars | moneyline |  | home | 50.8 | 74.5 | win | +0.34 | pass |  | 58.7 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Baylor Bears at BYU Cougars | total | 49.5 | under | 51.4 | 51.0 | win | +0.96 | pass |  | 50.7 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Cincinnati Bearcats at Iowa State Cyclones | moneyline |  | home | 60.2 | 59.7 | win | +0.68 | opp_no_price |  | 49.6 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Cincinnati Bearcats at Iowa State Cyclones | spread | -3.0 | home | 51.6 | 51.9 | win | +0.93 | opp_no_price |  | 43.2 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Cincinnati Bearcats at Iowa State Cyclones | total | 58.5 | over | 56.8 | 50.5 | loss | -1.00 | opp_no_price |  | 44.0 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Kansas State Wildcats at TCU Horned Frogs | moneyline |  | home | 66.6 | 83.9 | win | +0.19 | pass |  | 71.4 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Texas Tech Red Raiders at Oklahoma State Cowboys | moneyline |  | away | 60.1 | 38.0 | win | +1.63 | pass |  | 40.9 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Texas Tech Red Raiders at Oklahoma State Cowboys | spread | 3.5 | away | 68.1 | 49.0 | win | +1.04 | opp | home | 48.3 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-14 | Missouri Tigers at Georgia Bulldogs | moneyline |  | home | 88.9 | 88.9 | win | +0.12 | pass |  | 87.3 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Florida Gators at Kentucky Wildcats | moneyline |  | home | 59.7 | 60.0 | loss | -1.00 | pass |  | 54.5 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Texas Longhorns at LSU Tigers | moneyline |  | away | 52.2 | 36.0 | win | +1.78 | pass |  | 45.4 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Alabama Crimson Tide at Vanderbilt Commodores | spread | 14.0 | home | 51.8 | 52.4 | loss | -1.00 | opp_no_price |  | 37.0 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Boston College Eagles at Notre Dame Fighting Irish | moneyline |  | home | 92.4 | 98.0 | win | +0.02 | pass |  | 97.9 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Boston College Eagles at Notre Dame Fighting Irish | total | 51.5 | over | 55.4 | 53.5 | loss | -1.00 | opp_no_price |  | 45.9 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | California Golden Bears at Virginia Cavaliers | moneyline |  | home | 74.9 | 82.5 | win | +0.21 | pass |  | 75.6 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | California Golden Bears at Virginia Cavaliers | spread | 11.5 | away | 52.2 | 52.4 | loss | -1.00 | opp_no_price |  | 49.9 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Duke Blue Devils at Miami Hurricanes | moneyline |  | home | 59.1 | 85.7 | win | +0.17 | pass |  | 79.6 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Duke Blue Devils at Miami Hurricanes | spread | 14.0 | away | 73.3 | 52.8 | win | +0.89 | pass |  | 51.0 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Duke Blue Devils at Miami Hurricanes | total | 54.5 | under | 53.5 | 51.9 | loss | -1.00 | opp_no_price |  | 48.6 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Georgia Tech Yellow Jackets at Clemson Tigers | moneyline |  | home | 87.8 | 87.1 | loss | -1.00 | pass |  | 78.9 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Georgia Tech Yellow Jackets at Clemson Tigers | spread | -15.5 | home | 59.7 | 52.4 | loss | -1.00 | opp_no_price |  | 44.5 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Louisville Cardinals at North Carolina Tar Heels | total | 57.5 | over | 55.3 | 51.0 | loss | -1.00 | opp | under | 45.2 | win | +1.00 | OPPOSITE_PRICED |
| 2026-11-14 | Stanford Cardinal at Virginia Tech Hokies | moneyline |  | home | 78.3 | 88.0 | loss | -1.00 | pass |  | 84.9 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Syracuse Orange at NC State Wolfpack | total | 54.5 | under | 56.5 | 53.5 | loss | -1.00 | opp_no_price |  | 49.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Wake Forest Demon Deacons at SMU Mustangs | total | 60.5 | over | 52.0 | 52.4 | loss | -1.00 | opp_no_price |  | 48.0 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | USC Trojans at Indiana Hoosiers | moneyline |  | home | 78.3 | 77.3 | win | +0.29 | pass |  | 71.7 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | USC Trojans at Indiana Hoosiers | spread | 9.5 | away | 42.2 | 52.8 | loss | -1.00 | opp_no_price |  | 49.6 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | USC Trojans at Indiana Hoosiers | total | 51.5 | over | 52.6 | 52.8 | loss | -1.00 | opp_no_price |  | 49.9 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Purdue Boilermakers at Iowa Hawkeyes | moneyline |  | home | 92.9 | 90.0 | win | +0.11 | pass |  | 88.8 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Purdue Boilermakers at Iowa Hawkeyes | total | 47.5 | under | 53.1 | 49.0 | win | +1.04 | pass |  | 48.7 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Wisconsin Badgers at Maryland Terrapins | moneyline |  | away | 67.5 | 76.5 | loss | -1.00 | pass |  | 72.2 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Wisconsin Badgers at Maryland Terrapins | spread | 8.5 | home | 53.7 | 51.9 | win | +0.93 | opp_no_price |  | 46.6 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Washington Huskies at Michigan State Spartans | total | 43.5 | under | 57.6 | 49.0 | win | +1.04 | opp | over | 40.9 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-14 | Northwestern Wildcats at Ohio State Buckeyes | moneyline |  | home | 69.0 | 84.6 | win | +0.18 | pass |  | 80.1 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Northwestern Wildcats at Ohio State Buckeyes | spread | 14.0 | away | 64.1 | 52.4 | win | +0.91 | pass |  | 50.2 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Michigan Wolverines at Oregon Ducks | moneyline |  | home | 73.5 | 79.8 | win | +0.25 | pass |  | 75.9 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Michigan Wolverines at Oregon Ducks | spread | 10.0 | away | 49.3 | 52.8 | loss | -1.00 | opp_no_price |  | 45.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Minnesota Golden Gophers at Penn State Nittany Lions | moneyline |  | home | 80.5 | 81.0 | win | +0.23 | pass |  | 73.2 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Minnesota Golden Gophers at Penn State Nittany Lions | spread | -13.5 | home | 50.0 | 47.4 | win | +1.11 | opp | away | 42.2 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-14 | Nebraska Cornhuskers at Rutgers Scarlet Knights | moneyline |  | away | 78.5 | 87.1 | win | +0.15 | pass |  | 80.9 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Nebraska Cornhuskers at Rutgers Scarlet Knights | spread | 14.5 | home | 54.4 | 51.2 | loss | -1.00 | pass |  | 50.3 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Oregon State Beavers at Boise State Broncos | moneyline |  | home | 82.5 | 85.5 | win | +0.17 | pass |  | 76.2 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Oregon State Beavers at Boise State Broncos | spread | -16.5 | home | 48.6 | 51.5 | loss | -1.00 | opp | away | 38.6 | win | +1.04 | OPPOSITE_PRICED |
| 2026-11-14 | Utah State Aggies at San Diego State Aztecs | moneyline |  | home | 52.7 | 42.0 | win | +1.38 | pass |  | 46.5 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Fresno State Bulldogs at Texas State Bobcats | moneyline |  | home | 55.4 | 78.9 | win | +0.27 | pass |  | 73.0 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Fresno State Bulldogs at Texas State Bobcats | spread | 10.0 | away | 67.3 | 51.9 | win | +0.93 | opp_no_price |  | 49.4 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Colorado State Rams at Washington State Cougars | moneyline |  | home | 54.5 | 74.5 | win | +0.34 | pass |  | 64.6 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | James Madison Dukes at UConn Huskies | moneyline |  | away | 69.3 | 67.2 | loss | -1.00 | pass |  | 63.0 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | James Madison Dukes at UConn Huskies | spread | 4.5 | home | 40.6 | 51.2 | win | +0.95 | opp_no_price |  | 46.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | James Madison Dukes at UConn Huskies | total | 57.5 | over | 57.1 | 51.9 | win | +0.93 | pass |  | 50.0 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Florida Atlantic Owls at Tulsa Golden Hurricane | moneyline |  | home | 71.1 | 68.5 | win | +0.46 | pass |  | 68.2 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Florida Atlantic Owls at Tulsa Golden Hurricane | spread | 6.5 | away | 43.5 | 49.0 | loss | -1.00 | opp | home | 46.1 | win | +0.94 | OPPOSITE_PRICED |
| 2026-11-14 | UAB Blazers at Temple Owls | moneyline |  | away | 57.1 | 46.7 | win | +1.14 | opp_no_price |  | 47.5 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | UAB Blazers at Temple Owls | total | 47.5 | under | 50.3 | 51.9 | win | +0.93 | opp_no_price |  | 48.6 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Nevada Wolf Pack at Northern Illinois Huskies | spread | 6.0 | home | 49.4 | 51.9 | loss | -1.00 | opp_no_price |  | 41.6 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | North Dakota State Bison at Hawai'i Rainbow Warriors | moneyline |  | home | 51.6 | 29.0 | loss | -1.00 | pass |  | 32.9 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | North Dakota State Bison at Hawai'i Rainbow Warriors | spread | 7.5 | home | 67.7 | 53.5 | loss | -1.00 | opp | away | 49.9 | win | +1.13 | OPPOSITE_PRICED |
| 2026-11-14 | San José State Spartans at Air Force Falcons | moneyline |  | home | 71.2 | 83.5 | win | +0.20 | pass |  | 81.7 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | San José State Spartans at Air Force Falcons | spread | 13.5 | away | 61.9 | 47.4 | loss | -1.00 | opp | home | 46.7 | win | +0.89 | OPPOSITE_PRICED |
| 2026-11-14 | UNLV Rebels at New Mexico Lobos | moneyline |  | home | 87.8 | 88.5 | loss | -1.00 | pass |  | 84.8 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | UNLV Rebels at New Mexico Lobos | spread | -17.5 | home | 54.2 | 50.5 | loss | -1.00 | opp | away | 48.3 | win | +1.00 | OPPOSITE_PRICED |
| 2026-11-14 | App State Mountaineers at Marshall Thundering Herd | moneyline |  | home | 54.5 | 49.0 | loss | -1.00 | opp | away | 48.5 | win | +0.94 | OPPOSITE_PRICED |
| 2026-11-14 | App State Mountaineers at Marshall Thundering Herd | spread | 1.5 | home | 58.1 | 51.5 | loss | -1.00 | pass |  | 51.0 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Georgia Southern Eagles at Georgia State Panthers | moneyline |  | away | 56.9 | 69.2 | win | +0.44 | pass |  | 54.5 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Georgia Southern Eagles at Georgia State Panthers | total | 55.5 | under | 54.3 | 52.8 | win | +0.89 | opp_no_price |  | 49.1 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Jacksonville State Gamecocks at Western Kentucky Hilltoppers | moneyline |  | away | 88.0 | 74.9 | loss | -1.00 | pass |  | 73.9 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Kennesaw State Owls at Sam Houston Bearkats | moneyline |  | away | 67.2 | 74.4 | win | +0.34 | pass |  | 63.9 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Kennesaw State Owls at Sam Houston Bearkats | spread | 7.5 | home | 51.0 | 54.1 | loss | -1.00 | pass |  | 53.4 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Florida International Panthers at Delaware Blue Hens | moneyline |  | home | 73.8 | 64.9 | win | +0.54 | pass |  | 62.7 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Florida International Panthers at Delaware Blue Hens | total | 54.5 | over | 52.3 | 52.8 | loss | -1.00 | opp_no_price |  | 45.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Middle Tennessee Blue Raiders at Liberty Flames | moneyline |  | home | 90.8 | 94.3 | win | +0.06 | pass |  | 93.8 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Southern Miss Golden Eagles at Louisiana Tech Bulldogs | moneyline |  | home | 86.3 | 88.5 | win | +0.13 | pass |  | 87.1 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Troy Trojans at South Alabama Jaguars | total | 55.5 | under | 61.0 | 51.0 | win | +0.96 | opp | over | 46.2 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-17 | Ball State Cardinals at Ohio Bobcats | total | 50.5 | over | 50.1 | 50.0 | win | +1.00 | pass |  | 49.3 |  | +0.00 | FABLE_PASS |
| 2026-11-17 | Eastern Michigan Eagles at Western Michigan Broncos | moneyline |  | home | 82.9 | 86.5 | win | +0.16 | pass |  | 79.5 |  | +0.00 | FABLE_PASS |
| 2026-11-17 | Eastern Michigan Eagles at Western Michigan Broncos | spread | -14.5 | home | 51.6 | 51.5 | loss | -1.00 | opp | away | 47.7 | win | +1.04 | OPPOSITE_PRICED |
| 2026-11-17 | Eastern Michigan Eagles at Western Michigan Broncos | total | 46.5 | under | 56.6 | 50.0 | loss | -1.00 | pass |  | 49.2 |  | +0.00 | FABLE_PASS |
| 2026-11-17 | Miami (OH) RedHawks at Kent State Golden Flashes | moneyline |  | away | 73.3 | 76.5 | win | +0.31 | pass |  | 70.7 |  | +0.00 | FABLE_PASS |
| 2026-11-17 | Miami (OH) RedHawks at Kent State Golden Flashes | total | 45.5 | over | 55.0 | 51.0 | loss | -1.00 | pass |  | 50.1 |  | +0.00 | FABLE_PASS |
| 2026-11-18 | Akron Zips at Massachusetts Minutemen | total | 46.5 | under | 51.6 | 50.0 | loss | -1.00 | opp | over | 45.2 | win | +0.96 | OPPOSITE_PRICED |
| 2026-11-18 | Central Michigan Chippewas at Buffalo Bulls | moneyline |  | home | 62.2 | 57.1 | win | +0.75 | pass |  | 54.5 |  | +0.00 | FABLE_PASS |
| 2026-11-18 | Central Michigan Chippewas at Buffalo Bulls | spread | -2.5 | home | 55.8 | 51.9 | win | +0.93 | opp | away | 49.5 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-20 | Clemson Tigers at Duke Blue Devils | moneyline |  | home | 83.2 | 81.0 | loss | -1.00 | pass |  | 76.4 |  | +0.00 | FABLE_PASS |
| 2026-11-20 | Oregon Ducks at Michigan State Spartans | moneyline |  | away | 78.7 | 92.3 | win | +0.08 | pass |  | 81.4 |  | +0.00 | FABLE_PASS |
| 2026-11-20 | New Mexico Lobos at Wyoming Cowboys | spread | 9.5 | home | 51.0 | 48.5 | win | +1.06 | opp | away | 38.9 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-20 | UTEP Miners at Air Force Falcons | moneyline |  | home | 94.0 | 94.0 | win | +0.06 | pass |  | 92.5 |  | +0.00 | FABLE_PASS |
| 2026-11-20 | UTEP Miners at Air Force Falcons | total | 48.5 | under | 58.4 | 49.0 | loss | -1.00 | opp | over | 39.6 | win | +0.92 | OPPOSITE_PRICED |
| 2026-11-20 | Bowling Green Falcons at Toledo Rockets | moneyline |  | home | 90.6 | 87.0 | win | +0.15 | pass |  | 85.5 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Chattanooga Mocs at Alabama Crimson Tide | spread | 48.5 | away | 83.1 | 51.0 | win | +0.96 | opp | home | 34.2 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Samford Bulldogs at Auburn Tigers | spread | 48.5 | away | 85.1 | 51.5 | win | +0.94 | pass |  | 50.1 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Samford Bulldogs at Auburn Tigers | total | 59.5 | over | 50.0 | 48.1 | win | +1.08 | opp | under | 27.5 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Vanderbilt Commodores at Florida Gators | moneyline |  | away | 18.6 | 17.5 | loss | -1.00 | pass |  | 22.4 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Wofford Terriers at Ole Miss Rebels | spread | 49.5 | away | 82.6 | 51.5 | win | +0.94 | opp | home | 44.5 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Kentucky Wildcats at Missouri Tigers | moneyline |  | home | 63.7 | 65.0 | win | +0.54 | pass |  | 57.2 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Texas A&M Aggies at Oklahoma Sooners | moneyline |  | away | 29.4 | 29.0 | loss | -1.00 | pass |  | 35.2 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Texas A&M Aggies at Oklahoma Sooners | spread | -6.5 | home | 53.2 | 53.1 | win | +0.88 | pass |  | 50.1 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Georgia Bulldogs at South Carolina Gamecocks | moneyline |  | home | 16.4 | 13.5 | loss | -1.00 | pass |  | 16.9 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Georgia Bulldogs at South Carolina Gamecocks | spread | 14.5 | home | 54.0 | 49.0 | loss | -1.00 | opp | away | 47.0 | win | +0.94 | OPPOSITE_PRICED |
| 2026-11-21 | LSU Tigers at Tennessee Volunteers | moneyline |  | home | 68.3 | 49.0 | win | +1.04 | opp | away | 47.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | LSU Tigers at Tennessee Volunteers | spread | 1.5 | home | 71.5 | 51.5 | win | +0.94 | pass |  | 50.2 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Arkansas Razorbacks at Texas Longhorns | moneyline |  | home | 87.4 | 91.0 | win | +0.10 | pass |  | 89.4 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Arizona Wildcats at Kansas State Wildcats | moneyline |  | home | 27.0 | 23.0 | loss | -1.00 | pass |  | 34.5 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | BYU Cougars at Kansas Jayhawks | moneyline |  | away | 59.9 | 66.6 | win | +0.50 | pass |  | 59.6 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | BYU Cougars at Kansas Jayhawks | spread | -5.5 | away | 50.0 | 50.0 | loss | -1.00 | opp | home | 47.2 | win | +0.98 | OPPOSITE_PRICED |
| 2026-11-21 | BYU Cougars at Kansas Jayhawks | total | 47.5 | under | 52.5 | 51.9 | loss | -1.00 | opp | over | 49.8 | win | +1.04 | OPPOSITE_PRICED |
| 2026-11-21 | Houston Cougars at West Virginia Mountaineers | moneyline |  | home | 33.7 | 31.5 | loss | -1.00 | opp | away | 24.4 | win | +0.45 | OPPOSITE_PRICED |
| 2026-11-21 | Houston Cougars at West Virginia Mountaineers | spread | 6.5 | home | 49.4 | 51.0 | win | +0.96 | opp | away | 37.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Oklahoma State Cowboys at Arizona State Sun Devils | moneyline |  | home | 57.7 | 44.4 | loss | -1.00 | opp | away | 39.8 | win | +0.79 | OPPOSITE_PRICED |
| 2026-11-21 | Oklahoma State Cowboys at Arizona State Sun Devils | spread | 2.5 | home | 50.0 | 49.5 | loss | -1.00 | opp | away | 44.7 | win | +0.96 | OPPOSITE_PRICED |
| 2026-11-21 | Oklahoma State Cowboys at Arizona State Sun Devils | total | 60.5 | under | 52.5 | 51.0 | win | +0.96 | opp | over | 44.6 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Texas Tech Red Raiders at Baylor Bears | moneyline |  | away | 58.5 | 66.0 | win | +0.52 | pass |  | 54.3 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Utah Utes at TCU Horned Frogs | moneyline |  | home | 25.6 | 25.5 | loss | -1.00 | pass |  | 28.5 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Utah Utes at TCU Horned Frogs | spread | 8.5 | home | 43.3 | 50.5 | loss | -1.00 | opp | away | 47.4 | win | +1.00 | OPPOSITE_PRICED |
| 2026-11-21 | NC State Wolfpack at Florida State Seminoles | moneyline |  | home | 64.0 | 78.0 | loss | -1.00 | pass |  | 74.5 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | NC State Wolfpack at Florida State Seminoles | spread | 10.5 | away | 50.0 | 49.5 | win | +1.02 | opp | home | 48.8 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | NC State Wolfpack at Florida State Seminoles | total | 56.5 | under | 51.0 | 51.0 | win | +0.96 | opp | over | 49.6 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | North Carolina Tar Heels at Virginia Cavaliers | moneyline |  | home | 63.7 | 47.4 | win | +1.11 | pass |  | 47.3 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | North Carolina Tar Heels at Virginia Cavaliers | spread | 1.5 | home | 67.1 | 51.0 | win | +0.96 | opp | away | 49.8 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Pittsburgh Panthers at Louisville Cardinals | moneyline |  | away | 28.5 | 20.5 | loss | -1.00 | pass |  | 23.9 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Pittsburgh Panthers at Louisville Cardinals | spread | 10.5 | away | 50.0 | 49.0 | loss | -1.00 | opp | home | 46.9 | win | +0.94 | OPPOSITE_PRICED |
| 2026-11-21 | SMU Mustangs at Notre Dame Fighting Irish | moneyline |  | home | 90.6 | 90.5 | win | +0.10 | pass |  | 90.4 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Syracuse Orange at Boston College Eagles | moneyline |  | home | 42.6 | 41.0 | win | +1.44 | pass |  | 42.4 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Syracuse Orange at Boston College Eagles | spread | 2.5 | home | 56.7 | 46.5 | win | +1.15 | pass |  | 47.4 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Wake Forest Demon Deacons at Georgia Tech Yellow Jackets | moneyline |  | home | 9.1 | 8.0 | loss | -1.00 | pass |  | 10.4 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Wake Forest Demon Deacons at Georgia Tech Yellow Jackets | spread | -20.5 | away | 54.5 | 51.9 | win | +0.93 | opp | home | 50.0 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Iowa Hawkeyes at Illinois Fighting Illini | moneyline |  | away | 68.1 | 75.0 | win | +0.33 | pass |  | 61.4 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Northwestern Wildcats at Minnesota Golden Gophers | moneyline |  | home | 45.8 | 45.0 | win | +1.22 | opp | away | 28.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Northwestern Wildcats at Minnesota Golden Gophers | total | 42.5 | under | 52.6 | 51.0 | win | +0.96 | opp | over | 41.2 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Ohio State Buckeyes at Nebraska Cornhuskers | moneyline |  | home | 50.4 | 39.1 | win | +1.56 | opp | away | 31.8 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Ohio State Buckeyes at Nebraska Cornhuskers | spread | 3.5 | home | 59.2 | 50.0 | win | +1.00 | opp | away | 38.8 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Rutgers Scarlet Knights at Penn State Nittany Lions | moneyline |  | away | 4.7 | 4.5 | win | +21.22 | pass |  | 10.1 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Wisconsin Badgers at Purdue Boilermakers | moneyline |  | away | 65.9 | 67.5 | win | +0.48 | pass |  | 62.8 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Wisconsin Badgers at Purdue Boilermakers | spread | -5.5 | away | 51.2 | 51.0 | win | +0.96 | pass |  | 50.5 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Wisconsin Badgers at Purdue Boilermakers | total | 46.5 | over | 50.5 | 50.0 | win | +1.00 | opp | under | 48.3 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Maryland Terrapins at USC Trojans | moneyline |  | home | 82.2 | 89.0 | win | +0.12 | pass |  | 87.5 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Maryland Terrapins at USC Trojans | spread | 17.5 | away | 50.0 | 48.5 | win | +1.06 | opp | home | 46.9 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Indiana Hoosiers at Washington Huskies | moneyline |  | home | 24.6 | 24.5 | win | +3.08 | opp | away | 24.0 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Colorado State Rams at Fresno State Bulldogs | moneyline |  | away | 12.4 | 9.0 | loss | -1.00 | pass |  | 11.2 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Colorado State Rams at Fresno State Bulldogs | spread | -20.5 | home | 49.3 | 49.0 | loss | -1.00 | opp | away | 48.2 | win | +0.94 | OPPOSITE_PRICED |
| 2026-11-21 | Utah State Aggies at Oregon State Beavers | total | 51.5 | under | 51.7 | 51.0 | loss | -1.00 | opp | over | 49.6 | win | +1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Washington State Cougars at Texas State Bobcats | moneyline |  | away | 19.5 | 17.5 | loss | -1.00 | pass |  | 22.8 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | San Diego State Aztecs at Boise State Broncos | moneyline |  | home | 87.1 | 91.5 | loss | -1.00 | pass |  | 91.0 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | San Diego State Aztecs at Boise State Broncos | spread | 20.5 | away | 53.7 | 49.5 | win | +1.02 | opp | home | 46.9 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | San Diego State Aztecs at Boise State Broncos | total | 61.5 | over | 51.7 | 49.0 | loss | -1.00 | opp | under | 47.0 | win | +0.92 | OPPOSITE_PRICED |
| 2026-11-21 | Old Dominion Monarchs at UConn Huskies | moneyline |  | away | 17.5 | 17.0 | loss | -1.00 | pass |  | 20.4 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Old Dominion Monarchs at UConn Huskies | spread | -14.5 | home | 55.1 | 48.1 | loss | -1.00 | pass |  | 47.9 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Old Dominion Monarchs at UConn Huskies | total | 48.5 | over | 50.0 | 49.0 | win | +1.04 | opp | under | 44.2 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | East Carolina Pirates at Army Black Knights | moneyline |  | away | 33.8 | 32.5 | win | +2.08 | pass |  | 34.3 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | East Carolina Pirates at Army Black Knights | spread | 5.5 | away | 53.3 | 49.0 | win | +1.04 | opp | home | 46.4 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | South Florida Bulls at Florida Atlantic Owls | spread | 2.5 | home | 52.9 | 51.5 | win | +0.94 | opp | away | 48.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Memphis Tigers at Navy Midshipmen | moneyline |  | home | 46.0 | 43.5 | win | +1.30 | opp | away | 40.1 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Memphis Tigers at Navy Midshipmen | total | 67.5 | over | 50.0 | 50.0 | win | +1.00 | opp | under | 32.0 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | North Texas Mean Green at Tulane Green Wave | spread | 6.5 | home | 50.0 | 47.4 | win | +1.11 | opp | away | 34.3 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | UTSA Roadrunners at UAB Blazers | moneyline |  | home | 38.0 | 37.5 | loss | -1.00 | opp | away | 35.4 | win | +0.59 | OPPOSITE_PRICED |
| 2026-11-21 | UTSA Roadrunners at UAB Blazers | spread | 3.5 | home | 49.1 | 49.0 | win | +1.04 | opp | away | 42.6 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Hawai'i Rainbow Warriors at Nevada Wolf Pack | moneyline |  | home | 61.4 | 71.0 | win | +0.41 | pass |  | 63.9 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Hawai'i Rainbow Warriors at Nevada Wolf Pack | total | 40.5 | under | 51.2 | 49.0 | win | +1.04 | opp | over | 39.6 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | UNLV Rebels at San José State Spartans | moneyline |  | away | 56.0 | 67.5 | win | +0.48 | pass |  | 62.1 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | UNLV Rebels at San José State Spartans | spread | -6.5 | away | 50.8 | 49.0 | loss | -1.00 | opp | home | 47.3 | win | +0.94 | OPPOSITE_PRICED |
| 2026-11-21 | UL Monroe Warhawks at App State Mountaineers | moneyline |  | home | 85.1 | 85.0 | win | +0.18 | pass |  | 83.1 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | UL Monroe Warhawks at App State Mountaineers | spread | 13.5 | away | 48.1 | 48.1 | win | +1.08 | opp | home | 44.6 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | UL Monroe Warhawks at App State Mountaineers | total | 50.5 | over | 50.0 | 50.0 | loss | -1.00 | opp | under | 46.8 | win | +0.96 | OPPOSITE_PRICED |
| 2026-11-21 | Arkansas State Red Wolves at Louisiana Tech Bulldogs | moneyline |  | away | 18.3 | 16.0 | loss | -1.00 | pass |  | 19.5 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Arkansas State Red Wolves at Louisiana Tech Bulldogs | total | 55.5 | over | 48.0 | 48.1 | loss | -1.00 | opp | under | 45.0 | win | +0.89 | OPPOSITE_PRICED |
| 2026-11-21 | Georgia Southern Eagles at Troy Trojans | moneyline |  | away | 76.0 | 76.0 | win | +0.32 | pass |  | 72.0 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Georgia Southern Eagles at Troy Trojans | spread | 9.5 | home | 45.9 | 50.0 | loss | -1.00 | opp | away | 49.3 | win | +0.98 | OPPOSITE_PRICED |
| 2026-11-21 | Georgia State Panthers at Marshall Thundering Herd | total | 56.5 | under | 54.8 | 51.0 | win | +0.96 | opp | over | 46.8 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Delaware Blue Hens at New Mexico State Aggies | moneyline |  | home | 45.9 | 44.1 | loss | -1.00 | pass |  | 44.2 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Delaware Blue Hens at New Mexico State Aggies | spread | 2.5 | home | 50.0 | 49.0 | loss | -1.00 | pass |  | 49.2 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Delaware Blue Hens at New Mexico State Aggies | total | 53.5 | under | 60.2 | 51.0 | loss | -1.00 | opp | over | 49.1 | win | +1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Florida International Panthers at Kennesaw State Owls | total | 44.5 | under | 53.6 | 50.0 | loss | -1.00 | opp | over | 43.3 | win | +0.96 | OPPOSITE_PRICED |
| 2026-11-21 | Western Kentucky Hilltoppers at Liberty Flames | moneyline |  | away | 12.9 | 11.5 | loss | -1.00 | pass |  | 12.9 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Western Kentucky Hilltoppers at Liberty Flames | spread | 17.5 | away | 50.0 | 49.5 | loss | -1.00 | opp | home | 47.7 | win | +0.96 | OPPOSITE_PRICED |
| 2026-11-21 | Western Kentucky Hilltoppers at Liberty Flames | total | 53.5 | under | 51.7 | 51.0 | loss | -1.00 | opp | over | 49.6 | win | +1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Middle Tennessee Blue Raiders at Sam Houston Bearkats | moneyline |  | away | 64.5 | 68.1 | win | +0.47 | pass |  | 51.7 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | South Alabama Jaguars at Southern Miss Golden Eagles | moneyline |  | away | 68.2 | 65.0 | win | +0.54 | pass |  | 52.1 |  | +0.00 | FABLE_PASS |
| 2026-11-24 | Kent State Golden Flashes at Eastern Michigan Eagles | moneyline |  | away | 32.7 | 32.5 | loss | -1.00 | opp | home | 28.7 | win | +0.47 | OPPOSITE_PRICED |
| 2026-11-24 | Kent State Golden Flashes at Eastern Michigan Eagles | spread | 6.5 | away | 50.0 | 49.5 | win | +1.02 | opp | home | 42.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-24 | Miami (OH) RedHawks at Western Michigan Broncos | moneyline |  | away | 36.7 | 35.0 | win | +1.86 | opp | home | 33.9 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-26 | TCU Horned Frogs at Texas Tech Red Raiders | moneyline |  | away | 23.6 | 17.0 | loss | -1.00 | pass |  | 25.2 |  | +0.00 | FABLE_PASS |
| 2026-11-26 | TCU Horned Frogs at Texas Tech Red Raiders | spread | -13.5 | home | 53.0 | 51.9 | win | +0.93 | opp | away | 44.1 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-27 | Texas Longhorns at Texas A&M Aggies | moneyline |  | away | 77.2 | 81.0 | win | +0.23 | pass |  | 78.4 |  | +0.00 | FABLE_PASS |
| 2026-11-27 | Texas Longhorns at Texas A&M Aggies | spread | 10.5 | home | 48.9 | 48.1 | win | +1.08 | opp | away | 43.9 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-27 | Mississippi State Bulldogs at Ole Miss Rebels | moneyline |  | away | 13.3 | 12.0 | loss | -1.00 | pass |  | 17.5 |  | +0.00 | FABLE_PASS |
| 2026-11-27 | Mississippi State Bulldogs at Ole Miss Rebels | spread | -17.5 | home | 50.0 | 48.5 | win | +1.06 | opp | away | 44.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-27 | West Virginia Mountaineers at Utah Utes | moneyline |  | away | 5.5 | 5.5 | loss | -1.00 | no_prediction |  | n/a |  |  | NO_PREDICTION |
| 2026-11-27 | West Virginia Mountaineers at Utah Utes | spread | 23.5 | away | 50.6 | 45.5 | loss | -1.00 | no_prediction |  | n/a |  |  | NO_PREDICTION |
| 2026-11-27 | West Virginia Mountaineers at Utah Utes | total | 65.5 | over | 50.0 | 50.0 | win | +1.00 | no_prediction |  | n/a |  |  | NO_PREDICTION |
| 2026-11-27 | Nebraska Cornhuskers at Iowa Hawkeyes | moneyline |  | home | 72.5 | 64.0 | win | +0.56 | pass |  | 61.6 |  | +0.00 | FABLE_PASS |
| 2026-11-27 | Tulsa Golden Hurricane at UTSA Roadrunners | moneyline |  | away | 52.3 | 51.9 | loss | -1.00 | opp | home | 42.6 | win | +1.06 | OPPOSITE_PRICED |
| 2026-11-27 | Tulsa Golden Hurricane at UTSA Roadrunners | spread | -1.5 | away | 49.6 | 49.5 | loss | -1.00 | opp | home | 40.2 | win | +0.96 | OPPOSITE_PRICED |
| 2026-11-27 | Air Force Falcons at New Mexico Lobos | moneyline |  | away | 39.7 | 28.0 | loss | -1.00 | pass |  | 28.9 |  | +0.00 | FABLE_PASS |
| 2026-11-27 | Air Force Falcons at New Mexico Lobos | spread | 7.5 | away | 56.8 | 51.5 | loss | -1.00 | opp | home | 45.4 | win | +1.04 | OPPOSITE_PRICED |
| 2026-11-27 | Buffalo Bulls at Akron Zips | moneyline |  | home | 31.4 | 27.5 | loss | -1.00 | pass |  | 43.9 |  | +0.00 | FABLE_PASS |
| 2026-11-27 | Buffalo Bulls at Akron Zips | total | 50.5 | under | 51.5 | 51.0 | win | +0.96 | opp | over | 38.0 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-27 | Toledo Rockets at Ohio Bobcats | moneyline |  | away | 57.9 | 60.5 | win | +0.65 | pass |  | 59.8 |  | +0.00 | FABLE_PASS |
| 2026-11-27 | Toledo Rockets at Ohio Bobcats | spread | 3.5 | home | 53.4 | 51.9 | win | +0.93 | opp | away | 47.6 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-27 | App State Mountaineers at South Alabama Jaguars | moneyline |  | home | 66.6 | 58.5 | win | +0.71 | pass |  | 54.2 |  | +0.00 | FABLE_PASS |
| 2026-11-27 | App State Mountaineers at South Alabama Jaguars | spread | -2.5 | home | 62.0 | 54.5 | win | +0.83 | opp | away | 49.2 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-27 | App State Mountaineers at South Alabama Jaguars | total | 57.5 | under | 54.5 | 51.9 | win | +0.93 | opp | over | 49.3 | loss | -1.00 | OPPOSITE_PRICED |


## 6. Accuracy against production's logged projections and on all 2026 games

### Flat tier (the pinned leg): 365 games of 366; excluded {'not_final': 1}; by status {'FULL': 293, 'LAG_GAP_BASE': 22, 'NO_V5_MARGIN_BASE': 50}

| head | production MAE | Fable MAE | gain (production minus Fable) | 90% by game |
|---|---|---|---|---|
| margin | 12.3360 | 12.2495 | +0.0865 | [-0.3170, +0.4834] |
| total | 13.8252 | 13.0461 | +0.7791 | [+0.4595, +1.1057] |

### Flat plus main (descriptive only): 675 games of 676; excluded {'no_logged_projection': 1}; by status {'FULL': 603, 'LAG_GAP_BASE': 22, 'NO_V5_MARGIN_BASE': 50}

| head | production MAE | Fable MAE | gain (production minus Fable) | 90% by game |
|---|---|---|---|---|
| margin | 15.0953 | 12.3811 | +2.7143 | [+2.1484, +3.3082] |
| total | 13.3311 | 12.7490 | +0.5822 | [+0.3139, +0.8507] |

### All 837 final 2026 games (Fable = base on the 25 lag-gap games)

| arm | n | margin MAE | total MAE | winner % | Brier | log loss |
|---|---|---|---|---|---|---|
| base | 837 | 12.8241 | 12.9631 | 74.7% | 0.1643 | 0.4902 |
| fable | 837 | 12.7120 | 12.7666 | 75.1% | 0.1629 | 0.4863 |
| v52_reconstruction | 764 | 13.5831 | 12.9069 | 74.0% | 0.1709 | 0.5072 |

ESPN close, reference only: margin MAE 11.8675 on 747 lined games (base 12.9667, Fable 12.8438); total MAE 12.2510 on 747 (base 13.0695, Fable 12.8604).

## 7. 2026 confirmation of the 2025 verdicts

Gap games excluded and counted: 25 of 837; games with v5: 764.

| arm | n games | base MAE | idea MAE | paired MAE gain, 90% by game | label |
|---|---|---|---|---|---|
| I12M | 762 | 12.9908 | 12.8676 | +0.1232 [-0.0608, +0.3081] | NOT CONFIRMED |
| I1T | 812 | 12.9551 | 12.7525 | +0.2026 [+0.1015, +0.3029] | CONFIRMED |
| I1M | 812 | 12.8916 | 12.7776 | +0.1141 [-0.0167, +0.2395] | descriptive |
| I2M | 762 | 12.9908 | 12.9281 | +0.0627 [-0.0760, +0.2000] | descriptive |

I12M and I1T are CONFIRMED only when the lower bound is above 0. I1M and I2M are descriptive.

## 8. Input coverage and fallbacks

Cohort: 929 dedup rows of 1229 pinned flat rows; join audit {'joined': 1229}.

| status | rows | meaning |
|---|---|---|
| FULL | 712 | lag closes complete, v5 raw present: I12M margin and I1T total |
| NO_V5_MARGIN_BASE | 149 | NO_CALL_V5_RAW_MISSING: base margin, I1T total |
| LAG_GAP_BASE | 65 | NO_CALL_LAG_CLOSE_NOT_ON_DISK: base margin and total |
| NO_BASE_PREDICTION | 3 | no prediction: excluded from every pick cell |

Reason codes: {'NO_BASE_PREDICTION': 3, 'NO_CALL_LAG_CLOSE_NOT_ON_DISK': 65, 'NO_CALL_V5_RAW_MISSING': 149, 'full_inputs': 712}
Pre-claim ledger dry-select (status only): {'as_of_utc': '2026-11-30T03:36:16+00:00', 'found': 1229, 'found_settled': 1229, 'pinned_flat_keys': 1229, 'settled_since_pin_flat': 585}
2026 loads: {'base_rows_2026': 837, 'closes_2026': 747, 'closes_audit': {'espn_lines.jsonl': {'kept': 731, 'no_line': 0, 'not_final_at_fetch': 0, 'rows_2026': 731, 'sha256': '2b19a2545fb2e5f9df4c55a1b57ee9f88b11eab371828a4a7ed88e8bdfb7fa54'}, 'espn_lines_20261114.jsonl': {'kept': 16, 'no_line': 0, 'not_final_at_fetch': 4, 'rows_2026': 55, 'sha256': '5447ef0ecf8348bac3e1fc685998085dde9928e0a8492f819269b0db20c9b31a'}}, 'final_games_with_outcomes': 837, 'v5_rows_2026': 765, 'v5_skipped_non_finite': 0}
All-games leg: 837 final games, 25 lag gaps, 764 with v5, 747 with a spread close.

## 9. 2025 reconstruction comparison (assumed 50 cent price)

**RECONSTRUCTION, not as logged: v5.2 walk-forward linear maps fitted on replay seasons before 2025; assumed 50 cent price; no executable prices exist for 2025**

v5.2 reconstruction rows 934; common games 934 (924 with a spread close).
| arm | market | bets | W-L-P | win rate | ROI | PnL (u) |
|---|---|---|---|---|---|---|
| I12 | spread | 924 | 478-446-0 | 51.7% | 3.5% | +32.00 |
| I12 | total | 931 | 454-477-0 | 48.8% | -2.5% | -23.00 |
| base | spread | 924 | 470-454-0 | 50.9% | 1.7% | +16.00 |
| base | total | 931 | 463-468-0 | 49.7% | -0.5% | -5.00 |
| v52_reconstruction | spread | 924 | 472-452-0 | 51.1% | 2.2% | +20.00 |
| v52_reconstruction | total | 931 | 475-456-0 | 51.0% | 2.0% | +19.00 |

- paired_record_I12_minus_v52 spread: +0.0128 u per game over 934 games, 90% by game [-0.0428, +0.0664]
- paired_record_I12_minus_v52 total: -0.0450 u per game over 934 games, 90% by game [-0.1071, +0.0171]
- paired_record_I12_minus_base spread: +0.0171 u per game over 934 games, 90% by game [-0.0321, +0.0664]
- paired_record_I12_minus_base total: -0.0193 u per game over 934 games, 90% by game [-0.0643, +0.0257]
- Fable I12 plain record equals the committed l0u result: True (spread {'losses': [446, 446], 'pushes': [0, 0], 'wins': [478, 478]}, total {'losses': [477, 477], 'pushes': [0, 0], 'wins': [454, 454]})

## 10. Descriptive breakdowns

### Market and provenance cells at 0% (production flat 1u vs Fable)

| cell | production bets | production PnL u | Fable bets | Fable PnL u | Fable win rate |
|---|---|---|---|---|---|
| flat / ALL_dedup / ALL / ALL | 929 | -31.61 | 523 | -52.45 | 48.8% |
| flat / ALL_dedup / ALL / archived_two_sided_bbo | 439 | +11.04 | 331 | -25.37 | 49.4% |
| flat / ALL_dedup / ALL / espn_consensus | 3 | -0.02 | 2 | -0.11 | 50.0% |
| flat / ALL_dedup / ALL / executable_quote_not_checked | 3 | -1.00 | 0 | +0.00 | n/a |
| flat / ALL_dedup / ALL / executable_quote_snapshot_unrecovered | 6 | +0.24 | 2 | +2.02 | 100.0% |
| flat / ALL_dedup / ALL / indicative_slate | 478 | -41.87 | 188 | -29.00 | 47.3% |
| flat / ALL_dedup / moneyline / ALL | 343 | +6.99 | 105 | -9.35 | 61.0% |
| flat / ALL_dedup / spread / ALL | 292 | -4.12 | 192 | -20.56 | 45.5% |
| flat / ALL_dedup / total / ALL | 294 | -34.49 | 226 | -22.54 | 46.0% |

### I1 PIT-clean sensitivity (no v5 input; I1M was KILLED in 2025), pooled

| thr | bets | W-L-P | win rate | ROI | PnL (u) |
|---|---|---|---|---|---|
| 0% | 509 | 248-258-3 | 49.0% | -10.2% | -51.77 |
| 3.5% | 312 | 136-174-2 | 43.9% | -15.8% | -49.22 |
| 5% | 224 | 99-123-2 | 44.6% | -13.6% | -30.52 |

### Production restricted to logged edge at or above the threshold (flat 1u)

| logged edge >= | bets | W-L-P | win rate | ROI | PnL (u) |
|---|---|---|---|---|---|
| 0% | 634 | 308-322-4 | 48.9% | -1.9% | -12.15 |
| 3.5% | 401 | 188-209-4 | 47.4% | -7.1% | -28.28 |
| 5% | 351 | 164-183-4 | 47.3% | -6.3% | -22.01 |


## 11. Leak tests, PIT and line-source parity

- Point-in-time: a game's lagged term uses only ESPN closes of earlier final games of the same team admitted at the row's own decision time (strictly earlier ET date, kickoff + 5 h <= T_row), through forward_core.forward_closes (fetched at or after kickoff + 5 h). Tests with mutation proofs show a game's own close and every later close never move its term.
- The v5 replay admits games that kicked off strictly before the target, which is later than T_row, and was run on 2026-11-21 with the then-current code. It differs from what production logged live (aggregate below). It is kept because the coefficients were fitted on it.
- Line source: the coefficients were fitted on ESPN consensus closes; the 2026 closes are the same file family, fetched on 2026-11-15 after the fact; ledger prices are Polymarket or ESPN consensus quotes. Serving parity: RISK_OPEN_UNTESTED.
- replay vs live v5 (pinned aggregate): {'margin': {'max': 7.199999999999999, 'mean': 1.516901408450704, 'median': 1.2000000000000002, 'n': 71, 'share_within_0_05': 0.014084507042253521}, 'total': {'max': 8.300000000000004, 'mean': 1.442253521126761, 'median': 1.0, 'n': 71, 'share_within_0_05': 0.16901408450704225}}
- probability parity at pin: {'max_abs_diff': 0.0, 'n': 2360}; close parity <= 2024: {'events_forward': 5884, 'events_reference': 5884, 'extra': 0, 'mismatches': 0, 'missing_or_different': 0}; v5 parity <= 2024: {'events': 6029, 'events_mine': 6029, 'mismatches': 0}

## 12. Disclosures

1. 2026 outcomes were already read once by the sealed_2025_2026 read (2026-11-28T15:17:15Z: base model 2026 accuracy and the base-vs-production pick comparison). This read is the first sight of Fable's corrections on 2026, not a fresh holdout of the base model.
2. The cohort is the 261128 pin: 585 flat rows settled since then are out of scope, and the main tier is not compared.
3. The cohort runs from 2026-10-06 to 2026-11-27. In 2025 the I12M gain sat mostly in the first half (H2 +0.0368, interval spanning 0).
4. v5 replay PIT: the replay admits games that kicked off before the target, which is later than T_row. It was run on 2026-11-21 with the then-current code, and it differs from what production logged live (see the pinned replay-vs-live aggregate). It is kept because the coefficients were fitted on it.
5. Line source: the coefficients were fitted on ESPN consensus closes. The 2026 closes are the same ESPN file family, fetched on 2026-11-15 after the fact. Ledger prices are Polymarket or ESPN consensus quotes. Serving parity stays RISK_OPEN_UNTESTED.
6. Close coverage ends at ET 2026-11-14 and v5 ends at ET 2026-11-20, hence the fallback counts.
7. Conditioning caveat: on the rows with no executable opposite price an opposite preference is excluded, so the paired difference there equals minus production's PnL on Fable's passes; results are reported by provenance.
8. The new 2026 unlock is a tripwire against accidents, not a lock: nf_cmpread's loaders accept any valid UnlockToken.
9. The Fable design was exploratory (k = 2 chosen with sight of 2021-2024; the v5 constants were chosen with sight of 2016-2025).
10. There is no minimum-games floor. The decision family is the two production intervals plus the two confirmation intervals; everything else is descriptive.
11. Grading uses the ledger's own results, as 261128 did.
12. Production as logged mixes models (v2 to v7.1), and v6.2 and v7 log no projection.

## 13. Consistency checks

| check | equal | ours | committed |
|---|---|---|---|
| base_accuracy_2026_all_games | True | {'margin_mae': 12.824132698703917, 'n': 837, 'total_mae': 12.963148226256438} | {'margin_mae': 12.824132698703917, 'n': 837, 'total_mae': 12.963148226256438} |
| base_model_decisions_thr0 | True | {'no_prediction': 3, 'opp': 115, 'opp_no_price': 145, 'pass': 228, 'same': 438} | {'no_prediction': 3, 'opp': 115, 'opp_no_price': 145, 'pass': 228, 'same': 438} |
| base_model_thr0 | True | {'L': 286, 'P': 3, 'W': 264, 'bets': 553, 'pnl': -72.00888701410896} | {'L': 286, 'P': 3, 'W': 264, 'bets': 553, 'pnl': -72.00888701410896} |
| base_paired_thr0 | True | [781, -0.05430249533834167, -0.12999904037244467, 0.017171877571689892] | [781, -0.05430249533834167, -0.12999904037244467, 0.017171877571689892] |
| fable_2025_i12_50c_record | True | {'spread': {'losses': [446, 446], 'pushes': [0, 0], 'wins': [478, 478]}, 'total': {'losses': [477, 477], 'pushes': [0, 0], 'wins': [454, 454]}} | result_fable_261129.json secondary_record |
| production_flat_1u_at_logged_ask | True | {'L': 425, 'P': 5, 'W': 499, 'bets': 929, 'pnl': -31.613141597923953} | {'L': 425, 'P': 5, 'W': 499, 'bets': 929, 'pnl': -31.613141597923953} |

Mismatches: none

## 14. Game-by-game table

CSV: `outputs/ncaaf/model_261128/fable_2026_261129/game_by_game_2026.csv` with 929 rows (one per cohort game-market dedup row).

Columns: et_date, kickoff_utc, event_id, home, away, market, line, provenance, ask_opp_cents, prod_model, prod_selection, prod_prob_pct, prod_ask_cents, prod_result, prod_pnl_flat_u, prod_pnl_as_logged_u, base_side_t0, base_prob_pct, base_pnl_t0_u, fable_status, fable_margin, fable_total, x_m, x_t, v5_raw_margin, fable_prob_pct, fable_side_t0, fable_selection_t0, fable_ask_cents_t0, fable_result_t0, fable_pnl_u_t0, flag_t0, fable_side_t3_5, fable_selection_t3_5, fable_ask_cents_t3_5, fable_result_t3_5, fable_pnl_u_t3_5, flag_t3_5, fable_side_t5, fable_selection_t5, fable_ask_cents_t5, fable_result_t5, fable_pnl_u_t5, flag_t5

prices are probability cents (ask_cents), probabilities are percent (prob_pct), units are suffixed _u; prod_* = production as logged, flat 1 u at the logged ask (prod_pnl_as_logged_u is the ledger's own pnl_units); base_* = the base model at 0%; fable_* = the Fable combined model; suffix t0, t3_5, t5 = the 0%, 3.5% and 5% decision rule; flag_* is AGREE, OPPOSITE_PRICED, OPPOSITE_NO_PRICE, FABLE_PASS or NO_PREDICTION; for OPPOSITE_NO_PRICE the fable_result is the complement result with no PnL (no executable opposite price).
