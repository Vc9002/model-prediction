# Fable combined model vs production as logged, 2026 game by game: REHEARSAL (synthetic results, no 2026 or 2025 data)

## 1. Verdict and tripwires

**Verdict by the pinned rule: NOT SHOWN BETTER**

| component | interval (90%, by game) | label |
|---|---|---|
| paired PnL per pick, pooled flat dedup cell at 0% | [-0.0739, +0.0553] | not distinguishable |
| margin MAE gain vs production's logged projection (flat leg) | [+0.5841, +1.6039] | better |

BEATS PRODUCTION needs both lower bounds above 0; otherwise NOT SHOWN BETTER. All three thresholds and all three markets are reported below and none of them decides.

Tripwires: spread win rate on ALL: 0 decided bets, n/a, hit=False; spread win rate on ALL_dedup: 185 decided bets, 50.8%, hit=False

## 2. What was pinned

NOT EVALUATED (KeyError: 'pins')

## 3. Production as logged vs Fable on identical picks

### Threshold 0%

| market | arm | bets | W-L-P | win rate | ROI | PnL (u) |
|---|---|---|---|---|---|---|
| moneyline | production, flat 1u at logged ask | 343 | 167-169-7 | 49.7% | -2.9% | -10.04 |
| moneyline | production, as logged (ledger units) | 343 | 167-169-7 | 49.7% | -2.3% | -7.95 |
| moneyline | base model | 117 | 57-59-1 | 49.1% | -24.6% | -28.77 |
| moneyline | **Fable** | 151 | 72-77-2 | 48.3% | -28.2% | -42.56 |
| spread | production, flat 1u at logged ask | 292 | 117-169-6 | 40.9% | -19.5% | -56.98 |
| spread | production, as logged (ledger units) | 292 | 117-169-6 | 40.9% | -16.4% | -65.50 |
| spread | base model | 195 | 100-91-4 | 52.4% | 2.8% | +5.41 |
| spread | **Fable** | 189 | 94-91-4 | 50.8% | -0.0% | -0.08 |
| total | production, flat 1u at logged ask | 294 | 152-138-4 | 52.4% | 2.2% | +6.51 |
| total | production, as logged (ledger units) | 294 | 152-138-4 | 52.4% | 3.6% | +12.92 |
| total | base model | 241 | 125-113-3 | 52.5% | 2.6% | +6.28 |
| total | **Fable** | 240 | 124-112-4 | 52.5% | 2.7% | +6.36 |
| ALL | production, flat 1u at logged ask | 929 | 436-476-17 | 47.8% | -6.5% | -60.50 |
| ALL | production, as logged (ledger units) | 929 | 436-476-17 | 47.8% | -5.5% | -60.53 |
| ALL | base model | 553 | 282-263-8 | 51.7% | -3.1% | -17.07 |
| ALL | **Fable** | 580 | 290-280-10 | 50.9% | -6.3% | -36.28 |

### Threshold 3.5%

| market | arm | bets | W-L-P | win rate | ROI | PnL (u) |
|---|---|---|---|---|---|---|
| moneyline | production, flat 1u at logged ask | 343 | 167-169-7 | 49.7% | -2.9% | -10.04 |
| moneyline | base model | 55 | 27-28-0 | 49.1% | -15.4% | -8.48 |
| moneyline | **Fable** | 85 | 42-43-0 | 49.4% | -20.4% | -17.34 |
| spread | production, flat 1u at logged ask | 292 | 117-169-6 | 40.9% | -19.5% | -56.98 |
| spread | base model | 129 | 67-60-2 | 52.8% | 3.9% | +5.06 |
| spread | **Fable** | 144 | 69-71-4 | 49.3% | -2.6% | -3.78 |
| total | production, flat 1u at logged ask | 294 | 152-138-4 | 52.4% | 2.2% | +6.51 |
| total | base model | 178 | 94-81-3 | 53.7% | 5.0% | +8.86 |
| total | **Fable** | 176 | 92-81-3 | 53.2% | 4.0% | +6.98 |
| ALL | production, flat 1u at logged ask | 929 | 436-476-17 | 47.8% | -6.5% | -60.50 |
| ALL | base model | 362 | 188-169-5 | 52.7% | 1.5% | +5.45 |
| ALL | **Fable** | 405 | 203-195-7 | 51.0% | -3.5% | -14.14 |

### Threshold 5%

| market | arm | bets | W-L-P | win rate | ROI | PnL (u) |
|---|---|---|---|---|---|---|
| moneyline | production, flat 1u at logged ask | 343 | 167-169-7 | 49.7% | -2.9% | -10.04 |
| moneyline | base model | 43 | 21-22-0 | 48.8% | -12.2% | -5.25 |
| moneyline | **Fable** | 65 | 32-33-0 | 49.2% | -17.0% | -11.04 |
| spread | production, flat 1u at logged ask | 292 | 117-169-6 | 40.9% | -19.5% | -56.98 |
| spread | base model | 102 | 54-46-2 | 54.0% | 6.0% | +6.13 |
| spread | **Fable** | 119 | 57-58-4 | 49.6% | -2.4% | -2.88 |
| total | production, flat 1u at logged ask | 294 | 152-138-4 | 52.4% | 2.2% | +6.51 |
| total | base model | 147 | 75-69-3 | 52.1% | 1.7% | +2.51 |
| total | **Fable** | 142 | 75-64-3 | 54.0% | 5.3% | +7.54 |
| ALL | production, flat 1u at logged ask | 929 | 436-476-17 | 47.8% | -6.5% | -60.50 |
| ALL | base model | 292 | 150-137-5 | 52.3% | 1.2% | +3.39 |
| ALL | **Fable** | 326 | 164-155-7 | 51.4% | -2.0% | -6.38 |

Production as logged is the same rows at every threshold (shown once). ROI = PnL / bets; win rate = W / (W + L).

## 4. Paired differences

| market | thr | pairs | Fable minus production, PnL per pick (u) | 90% by game | games | win-rate difference | 90% by game | descriptive: Fable minus base, PnL per pick |
|---|---|---|---|---|---|---|---|---|
| moneyline | 0% | 307 | -0.0887 | [-0.2238, +0.0461] | 307 | -0.0168 | [-0.0731, +0.0412] |  |
| moneyline | 3.5% | 307 | -0.0066 | [-0.1430, +0.1285] | 307 | -0.0059 | [-0.0863, +0.0739] |  |
| moneyline | 5% | 307 | +0.0140 | [-0.1224, +0.1491] | 307 | -0.0077 | [-0.1023, +0.0893] |  |
| spread | 0% | 210 | +0.1330 | [+0.0061, +0.2570] | 210 | +0.0691 | [+0.0012, +0.1374] |  |
| spread | 3.5% | 210 | +0.1154 | [-0.0007, +0.2293] | 210 | +0.0538 | [-0.0197, +0.1241] |  |
| spread | 5% | 210 | +0.1196 | [+0.0070, +0.2315] | 210 | +0.0566 | [-0.0212, +0.1343] |  |
| total | 0% | 254 | -0.0299 | [-0.1154, +0.0536] | 254 | -0.0146 | [-0.0590, +0.0291] |  |
| total | 3.5% | 254 | -0.0274 | [-0.1070, +0.0494] | 254 | -0.0082 | [-0.0586, +0.0388] |  |
| total | 5% | 254 | -0.0253 | [-0.1082, +0.0601] | 254 | -0.0004 | [-0.0597, +0.0574] |  |
| ALL | 0% | 771 | -0.0089 | [-0.0739, +0.0553] | 347 | +0.0121 | [-0.0209, +0.0440] | -0.0196 [-0.0382, -0.0011] |
| ALL | 3.5% | 771 | +0.0198 | [-0.0444, +0.0861] | 347 | +0.0134 | [-0.0232, +0.0502] | -0.0226 [-0.0400, -0.0047] |
| ALL | 5% | 771 | +0.0298 | [-0.0340, +0.0970] | 347 | +0.0174 | [-0.0241, +0.0601] | -0.0098 [-0.0280, +0.0078] |

Rows are the picks both can be scored on (a prediction exists and the opposite price exists where Fable prefers the other side). 2000 resamples of whole games, a fresh default_rng(0).
On the rows with no executable opposite price an opposite preference is excluded, so the paired difference there equals minus production's PnL on Fable's passes; see the provenance cells in section 10.

## 5. Disagreement games

### Disagreement subsets at 0% (production = flat 1u at the logged ask)

| scope | flag | rows | production W-L-P | win rate | PnL (u) | ROI | Fable W-L-P | Fable PnL (u) |
|---|---|---|---|---|---|---|---|---|
| ALL | AGREE | 458 | 226-224-8 | 50.2% | -41.38 | -9.0% | 226-224-8 | -41.38 |
| ALL | OPPOSITE_PRICED | 122 | 56-64-2 | 46.7% | -3.76 | -3.1% | 64-56-2 | +5.10 |
| ALL | OPPOSITE_NO_PRICE | 155 | 61-93-1 | 39.6% | -28.12 | -18.1% | 93-61-1 |  |
| ALL | FABLE_PASS | 191 | 93-92-6 | 50.3% | +15.76 | 8.3% | Fable passes: no bet |  |
| ALL | NO_PREDICTION | 3 | 0-3-0 | 0.0% | -3.00 | -100.0% |  |  |
| moneyline | AGREE | 132 | 64-66-2 | 49.2% | -37.63 | -28.5% | 64-66-2 | -37.63 |
| moneyline | OPPOSITE_PRICED | 19 | 11-8-0 | 57.9% | +7.86 | 41.4% | 8-11-0 | -4.94 |
| moneyline | OPPOSITE_NO_PRICE | 35 | 17-18-0 | 48.6% | +6.29 | 18.0% | 18-17-0 |  |
| moneyline | FABLE_PASS | 156 | 75-76-5 | 49.7% | +14.44 | 9.3% | Fable passes: no bet |  |
| moneyline | NO_PREDICTION | 1 | 0-1-0 | 0.0% | -1.00 | -100.0% |  |  |
| spread | AGREE | 129 | 57-69-3 | 45.2% | -14.53 | -11.3% | 57-69-3 | -14.53 |
| spread | OPPOSITE_PRICED | 60 | 22-37-1 | 37.3% | -15.26 | -25.4% | 37-22-1 | +14.45 |
| spread | OPPOSITE_NO_PRICE | 81 | 27-53-1 | 33.8% | -27.97 | -34.5% | 53-27-1 |  |
| spread | FABLE_PASS | 21 | 11-9-1 | 55.0% | +1.78 | 8.5% | Fable passes: no bet |  |
| spread | NO_PREDICTION | 1 | 0-1-0 | 0.0% | -1.00 | -100.0% |  |  |
| total | AGREE | 197 | 105-89-3 | 54.1% | +10.78 | 5.5% | 105-89-3 | +10.78 |
| total | OPPOSITE_PRICED | 43 | 23-19-1 | 54.8% | +3.63 | 8.4% | 19-23-1 | -4.41 |
| total | OPPOSITE_NO_PRICE | 39 | 17-22-0 | 43.6% | -6.44 | -16.5% | 22-17-0 |  |
| total | FABLE_PASS | 14 | 7-7-0 | 50.0% | -0.46 | -3.3% | Fable passes: no bet |  |
| total | NO_PREDICTION | 1 | 0-1-0 | 0.0% | -1.00 | -100.0% |  |  |

### Disagreement subsets at 3.5% (production = flat 1u at the logged ask)

| scope | flag | rows | production W-L-P | win rate | PnL (u) | ROI | Fable W-L-P | Fable PnL (u) |
|---|---|---|---|---|---|---|---|---|
| ALL | AGREE | 331 | 165-161-5 | 50.6% | -18.46 | -5.6% | 165-161-5 | -18.46 |
| ALL | OPPOSITE_PRICED | 74 | 34-38-2 | 47.2% | -0.41 | -0.6% | 38-34-2 | +4.32 |
| ALL | OPPOSITE_NO_PRICE | 155 | 61-93-1 | 39.6% | -28.12 | -18.1% | 93-61-1 |  |
| ALL | FABLE_PASS | 366 | 176-181-9 | 49.3% | -10.51 | -2.9% | Fable passes: no bet |  |
| ALL | NO_PREDICTION | 3 | 0-3-0 | 0.0% | -3.00 | -100.0% |  |  |
| moneyline | AGREE | 73 | 38-35-0 | 52.1% | -13.51 | -18.5% | 38-35-0 | -13.51 |
| moneyline | OPPOSITE_PRICED | 12 | 8-4-0 | 66.7% | +7.96 | 66.3% | 4-8-0 | -3.84 |
| moneyline | OPPOSITE_NO_PRICE | 35 | 17-18-0 | 48.6% | +6.29 | 18.0% | 18-17-0 |  |
| moneyline | FABLE_PASS | 222 | 104-111-7 | 48.4% | -9.78 | -4.4% | Fable passes: no bet |  |
| moneyline | NO_PREDICTION | 1 | 0-1-0 | 0.0% | -1.00 | -100.0% |  |  |
| spread | AGREE | 105 | 47-55-3 | 46.1% | -10.00 | -9.5% | 47-55-3 | -10.00 |
| spread | OPPOSITE_PRICED | 39 | 16-22-1 | 42.1% | -6.34 | -16.2% | 22-16-1 | +6.22 |
| spread | OPPOSITE_NO_PRICE | 81 | 27-53-1 | 33.8% | -27.97 | -34.5% | 53-27-1 |  |
| spread | FABLE_PASS | 66 | 27-38-1 | 41.5% | -11.67 | -17.7% | Fable passes: no bet |  |
| spread | NO_PREDICTION | 1 | 0-1-0 | 0.0% | -1.00 | -100.0% |  |  |
| total | AGREE | 153 | 80-71-2 | 53.0% | +5.05 | 3.3% | 80-71-2 | +5.05 |
| total | OPPOSITE_PRICED | 23 | 10-12-1 | 45.5% | -2.03 | -8.8% | 12-10-1 | +1.93 |
| total | OPPOSITE_NO_PRICE | 39 | 17-22-0 | 43.6% | -6.44 | -16.5% | 22-17-0 |  |
| total | FABLE_PASS | 78 | 45-32-1 | 58.4% | +10.93 | 14.0% | Fable passes: no bet |  |
| total | NO_PREDICTION | 1 | 0-1-0 | 0.0% | -1.00 | -100.0% |  |  |

### Disagreement subsets at 5% (production = flat 1u at the logged ask)

| scope | flag | rows | production W-L-P | win rate | PnL (u) | ROI | Fable W-L-P | Fable PnL (u) |
|---|---|---|---|---|---|---|---|---|
| ALL | AGREE | 266 | 134-127-5 | 51.3% | -8.67 | -3.3% | 134-127-5 | -8.67 |
| ALL | OPPOSITE_PRICED | 60 | 28-30-2 | 48.3% | +1.61 | 2.7% | 30-28-2 | +2.28 |
| ALL | OPPOSITE_NO_PRICE | 155 | 61-93-1 | 39.6% | -28.12 | -18.1% | 93-61-1 |  |
| ALL | FABLE_PASS | 445 | 213-223-9 | 48.9% | -22.33 | -5.0% | Fable passes: no bet |  |
| ALL | NO_PREDICTION | 3 | 0-3-0 | 0.0% | -3.00 | -100.0% |  |  |
| moneyline | AGREE | 55 | 28-27-0 | 50.9% | -9.20 | -16.7% | 28-27-0 | -9.20 |
| moneyline | OPPOSITE_PRICED | 10 | 6-4-0 | 60.0% | +5.67 | 56.7% | 4-6-0 | -1.84 |
| moneyline | OPPOSITE_NO_PRICE | 35 | 17-18-0 | 48.6% | +6.29 | 18.0% | 18-17-0 |  |
| moneyline | FABLE_PASS | 242 | 116-119-7 | 49.4% | -11.79 | -4.9% | Fable passes: no bet |  |
| moneyline | NO_PREDICTION | 1 | 0-1-0 | 0.0% | -1.00 | -100.0% |  |  |
| spread | AGREE | 88 | 40-45-3 | 47.1% | -7.07 | -8.0% | 40-45-3 | -7.07 |
| spread | OPPOSITE_PRICED | 31 | 13-17-1 | 43.3% | -4.02 | -13.0% | 17-13-1 | +4.19 |
| spread | OPPOSITE_NO_PRICE | 81 | 27-53-1 | 33.8% | -27.97 | -34.5% | 53-27-1 |  |
| spread | FABLE_PASS | 91 | 37-53-1 | 41.1% | -16.92 | -18.6% | Fable passes: no bet |  |
| spread | NO_PREDICTION | 1 | 0-1-0 | 0.0% | -1.00 | -100.0% |  |  |
| total | AGREE | 123 | 66-55-2 | 54.5% | +7.60 | 6.2% | 66-55-2 | +7.60 |
| total | OPPOSITE_PRICED | 19 | 9-9-1 | 50.0% | -0.03 | -0.2% | 9-9-1 | -0.07 |
| total | OPPOSITE_NO_PRICE | 39 | 17-22-0 | 43.6% | -6.44 | -16.5% | 22-17-0 |  |
| total | FABLE_PASS | 112 | 60-51-1 | 54.1% | +6.38 | 5.7% | Fable passes: no bet |  |
| total | NO_PREDICTION | 1 | 0-1-0 | 0.0% | -1.00 | -100.0% |  |  |

### Every disagreement row at 0% (471 rows, by date)

| date | game | market | line | prod pick | prod prob % | prod ask c | prod result | prod PnL u | Fable side | Fable pick | Fable prob % | Fable result | Fable PnL u | flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-10-06 | Southern Miss Golden Eagles at Troy Trojans | moneyline |  | home | 60.1 | 80.4 | loss | -1.00 | pass |  | 62.4 |  | +0.00 | FABLE_PASS |
| 2026-10-07 | Jacksonville State Gamecocks at Kennesaw State Owls | spread | -3.0 | away | 58.1 | 51.2 | loss | -1.00 | opp_no_price |  | 34.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-07 | Jacksonville State Gamecocks at Kennesaw State Owls | total | 48.5 | over | 53.4 | 53.5 | loss | -1.00 | opp_no_price |  | 47.6 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-07 | New Mexico State Aggies at Florida International Panthers | moneyline |  | home | 57.1 | 71.0 | win | +0.41 | pass |  | 59.7 |  | +0.00 | FABLE_PASS |
| 2026-10-10 | Hawai'i Rainbow Warriors at Arizona State Sun Devils | moneyline |  | home | 52.0 | 94.3 | push | +0.00 | pass |  | 93.7 |  | +0.00 | FABLE_PASS |
| 2026-10-15 | Colorado State Rams at Texas State Bobcats | moneyline |  | home | 77.1 | 86.7 | win | +0.15 | pass |  | 83.7 |  | +0.00 | FABLE_PASS |
| 2026-10-15 | Colorado State Rams at Texas State Bobcats | spread | 14.5 | away | 52.4 | 52.8 | loss | -1.00 | opp_no_price |  | 46.1 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-15 | East Carolina Pirates at UAB Blazers | spread | 4.5 | home | 51.9 | 51.9 | loss | -1.00 | opp_no_price |  | 34.3 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-15 | East Carolina Pirates at UAB Blazers | total | 49.5 | over | 52.2 | 51.9 | win | +0.93 | pass |  | 51.6 |  | +0.00 | FABLE_PASS |
| 2026-10-16 | Memphis Tigers at Tulane Green Wave | moneyline |  | away | 53.4 | 72.1 | win | +0.39 | pass |  | 63.2 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Auburn Tigers at Georgia Bulldogs | moneyline |  | home | 86.4 | 93.1 | win | +0.07 | pass |  | 90.7 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Auburn Tigers at Georgia Bulldogs | spread | 19.5 | away | 50.9 | 52.4 | loss | -1.00 | opp_no_price |  | 45.1 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Mississippi State Bulldogs at LSU Tigers | moneyline |  | home | 70.2 | 89.5 | loss | -1.00 | pass |  | 79.7 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Mississippi State Bulldogs at LSU Tigers | total | 55.5 | under | 52.3 | 51.9 | win | +0.93 | opp_no_price |  | 35.6 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Missouri Tigers at Ole Miss Rebels | moneyline |  | home | 61.5 | 64.9 | win | +0.54 | pass |  | 63.7 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Kentucky Wildcats at Oklahoma Sooners | moneyline |  | home | 62.2 | 72.1 | loss | -1.00 | pass |  | 65.2 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Kentucky Wildcats at Oklahoma Sooners | spread | 6.5 | away | 53.7 | 50.5 | win | +0.98 | opp_no_price |  | 49.4 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Notre Dame Fighting Irish at BYU Cougars | moneyline |  | away | 59.3 | 79.8 | loss | -1.00 | pass |  | 77.7 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Notre Dame Fighting Irish at BYU Cougars | spread | 10.5 | home | 64.7 | 52.4 | win | +0.91 | opp_no_price |  | 44.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Arizona State Sun Devils at Texas Tech Red Raiders | moneyline |  | home | 86.3 | 88.2 | win | +0.13 | pass |  | 82.9 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Cincinnati Bearcats at West Virginia Mountaineers | moneyline |  | home | 51.5 | 55.0 | loss | -1.00 | opp_no_price |  | 40.6 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Kansas Jayhawks at Kansas State Wildcats | total | 55.5 | under | 55.7 | 53.5 | win | +0.87 | opp_no_price |  | 45.4 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | TCU Horned Frogs at Baylor Bears | moneyline |  | home | 67.2 | 66.4 | loss | -1.00 | pass |  | 56.2 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Florida State Seminoles at Miami Hurricanes | moneyline |  | home | 83.8 | 94.1 | loss | -1.00 | pass |  | 93.1 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Georgia Tech Yellow Jackets at Virginia Tech Hokies | moneyline |  | home | 66.9 | 77.3 | win | +0.29 | pass |  | 66.5 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Louisville Cardinals at Syracuse Orange | moneyline |  | away | 78.3 | 86.2 | win | +0.16 | pass |  | 74.6 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Louisville Cardinals at Syracuse Orange | total | 55.5 | under | 55.4 | 51.9 | loss | -1.00 | opp_no_price |  | 40.5 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Virginia Cavaliers at SMU Mustangs | moneyline |  | home | 67.8 | 77.3 | win | +0.29 | pass |  | 64.1 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Virginia Cavaliers at SMU Mustangs | total | 51.5 | over | 51.6 | 53.5 | loss | -1.00 | pass |  | 50.7 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Rutgers Scarlet Knights at Maryland Terrapins | moneyline |  | home | 57.5 | 68.6 | loss | -1.00 | pass |  | 67.4 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Rutgers Scarlet Knights at Maryland Terrapins | spread | 5.5 | away | 55.6 | 52.4 | win | +0.91 | opp_no_price |  | 44.6 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Penn State Nittany Lions at Michigan Wolverines | moneyline |  | home | 53.9 | 69.7 | loss | -1.00 | pass |  | 56.0 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Northwestern Wildcats at Michigan State Spartans | moneyline |  | away | 73.0 | 74.9 | win | +0.34 | pass |  | 67.3 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Nebraska Cornhuskers at Oregon Ducks | moneyline |  | home | 55.0 | 72.1 | win | +0.39 | pass |  | 69.8 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Florida Atlantic Owls at Army Black Knights | total | 55.5 | under | 57.0 | 54.1 | loss | -1.00 | opp_no_price |  | 45.5 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Charlotte 49ers at Temple Owls | moneyline |  | home | 76.6 | 93.1 | loss | -1.00 | pass |  | 92.5 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Navy Midshipmen at UTSA Roadrunners | spread | 6.5 | away | 51.2 | 51.2 | loss | -1.00 | opp_no_price |  | 38.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Tulsa Golden Hurricane at Rice Owls | moneyline |  | away | 60.9 | 66.4 | win | +0.51 | pass |  | 58.0 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Tulsa Golden Hurricane at Rice Owls | spread | -4.5 | away | 50.4 | 52.4 | loss | -1.00 | opp_no_price |  | 48.0 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Northern Illinois Huskies at Wyoming Cowboys | moneyline |  | home | 64.4 | 75.3 | win | +0.33 | pass |  | 58.6 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | San José State Spartans at UTEP Miners | moneyline |  | away | 74.9 | 73.5 | loss | -1.00 | pass |  | 71.0 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | UNLV Rebels at Air Force Falcons | moneyline |  | away | 52.2 | 51.2 | win | +0.95 | opp_no_price |  | 38.5 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | UNLV Rebels at Air Force Falcons | spread | 1.5 | away | 55.8 | 52.4 | loss | -1.00 | opp_no_price |  | 40.9 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Ball State Cardinals at Bowling Green Falcons | moneyline |  | home | 68.9 | 71.4 | win | +0.40 | pass |  | 71.2 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Massachusetts Minutemen at Buffalo Bulls | moneyline |  | home | 69.5 | 71.4 | win | +0.40 | pass |  | 52.9 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Massachusetts Minutemen at Buffalo Bulls | spread | -6.5 | home | 55.8 | 52.8 | win | +0.89 | opp_no_price |  | 38.2 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Western Michigan Broncos at Central Michigan Chippewas | moneyline |  | away | 57.4 | 74.4 | loss | -1.00 | pass |  | 70.3 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Toledo Rockets at Eastern Michigan Eagles | total | 52.5 | under | 51.7 | 52.4 | loss | -1.00 | opp_no_price |  | 49.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Ohio Bobcats at Sacramento State Hornets | moneyline |  | away | 67.1 | 87.5 | push | +0.00 | pass |  | 60.5 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Akron Zips at Miami (OH) RedHawks | moneyline |  | home | 67.4 | 78.3 | win | +0.28 | pass |  | 72.6 |  | +0.00 | FABLE_PASS |
| 2026-10-17 | Akron Zips at Miami (OH) RedHawks | spread | 9.5 | away | 54.5 | 51.9 | win | +0.93 | opp_no_price |  | 48.6 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-17 | Arkansas State Red Wolves at Southern Miss Golden Eagles | moneyline |  | away | 51.1 | 68.6 | win | +0.46 | pass |  | 59.8 |  | +0.00 | FABLE_PASS |
| 2026-10-20 | Middle Tennessee Blue Raiders at Florida International Panthers | spread | 10.0 | away | 61.7 | 51.2 | loss | -1.00 | opp_no_price |  | 37.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-20 | Missouri State Bears at Delaware Blue Hens | spread | 3.0 | away | 52.1 | 52.4 | win | +0.91 | opp_no_price |  | 36.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-20 | South Alabama Jaguars at Marshall Thundering Herd | spread | 2.5 | home | 51.0 | 52.4 | loss | -1.00 | opp_no_price |  | 45.5 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-20 | South Alabama Jaguars at Marshall Thundering Herd | total | 65.5 | under | 74.6 | 51.2 | loss | -1.00 | opp_no_price |  | 46.6 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-22 | East Carolina Pirates at Memphis Tigers | spread | 10.5 | away | 67.5 | 50.5 | win | +0.98 | opp | home | 40.2 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-10-22 | East Carolina Pirates at Memphis Tigers | total | 53.5 | under | 52.2 | 50.0 | loss | -1.00 | pass |  | 49.1 |  | +0.00 | FABLE_PASS |
| 2026-10-22 | James Madison Dukes at App State Mountaineers | total | 56.5 | under | 54.4 | 51.0 | win | +0.96 | opp | over | 47.0 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-10-22 | Liberty Flames at Kennesaw State Owls | moneyline |  | away | 72.7 | 78.0 | win | +0.28 | pass |  | 73.1 |  | +0.00 | FABLE_PASS |
| 2026-10-22 | Liberty Flames at Kennesaw State Owls | total | 50.5 | over | 50.7 | 51.0 | loss | -1.00 | opp | under | 41.4 | win | +1.00 | OPPOSITE_PRICED |
| 2026-10-23 | Duke Blue Devils at Virginia Cavaliers | moneyline |  | away | 60.6 | 46.7 | loss | -1.00 | opp_no_price |  | 36.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-23 | Duke Blue Devils at Virginia Cavaliers | spread | 2.5 | away | 66.1 | 50.0 | loss | -1.00 | opp | home | 41.5 | win | +0.98 | OPPOSITE_PRICED |
| 2026-10-23 | Massachusetts Minutemen at UConn Huskies | moneyline |  | home | 85.2 | 85.0 | loss | -1.00 | pass |  | 82.2 |  | +0.00 | FABLE_PASS |
| 2026-10-23 | Massachusetts Minutemen at UConn Huskies | total | 53.5 | under | 55.2 | 52.8 | loss | -1.00 | opp_no_price |  | 48.9 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-23 | Army Black Knights at Tulsa Golden Hurricane | total | 54.5 | under | 55.0 | 51.9 | loss | -1.00 | pass |  | 50.9 |  | +0.00 | FABLE_PASS |
| 2026-10-23 | Air Force Falcons at Wyoming Cowboys | spread | 5.5 | home | 54.1 | 51.0 | loss | -1.00 | opp | away | 32.0 | win | +1.02 | OPPOSITE_PRICED |
| 2026-10-24 | Texas A&M Aggies at Alabama Crimson Tide | spread | 13.5 | away | 70.6 | 50.0 | win | +1.00 | opp | home | 35.1 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-10-24 | Vanderbilt Commodores at Kentucky Wildcats | spread | 10.5 | away | 61.3 | 49.5 | win | +1.02 | opp | home | 34.9 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-10-24 | Baylor Bears at Kansas Jayhawks | total | 53.5 | under | 50.2 | 51.9 | win | +0.93 | opp | over | 48.3 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-10-24 | Houston Cougars at Utah Utes | total | 57.5 | under | 53.5 | 50.0 | win | +1.00 | opp | over | 47.5 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-10-24 | Iowa State Cyclones at Arizona Wildcats | moneyline |  | home | 68.0 | 76.5 | loss | -1.00 | pass |  | 74.0 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Texas Tech Red Raiders at Cincinnati Bearcats | moneyline |  | away | 77.4 | 80.0 | win | +0.25 | pass |  | 78.2 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Boston College Eagles at Georgia Tech Yellow Jackets | spread | 5.5 | away | 60.4 | 47.4 | loss | -1.00 | opp | home | 35.8 | win | +0.89 | OPPOSITE_PRICED |
| 2026-10-24 | Boston College Eagles at Georgia Tech Yellow Jackets | total | 50.5 | over | 50.5 | 51.9 | win | +0.93 | pass |  | 50.1 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Pittsburgh Panthers at Miami Hurricanes | spread | 20.5 | away | 68.3 | 51.0 | loss | -1.00 | opp | home | 44.3 | win | +1.02 | OPPOSITE_PRICED |
| 2026-10-24 | Oregon Ducks at Illinois Fighting Illini | moneyline |  | away | 66.0 | 77.5 | win | +0.29 | pass |  | 77.3 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Iowa Hawkeyes at Minnesota Golden Gophers | moneyline |  | home | 50.8 | 28.0 | win | +2.57 | opp | away | 21.2 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-10-24 | Iowa Hawkeyes at Minnesota Golden Gophers | spread | 7.5 | home | 68.2 | 51.5 | loss | -1.00 | opp | away | 36.1 | win | +1.04 | OPPOSITE_PRICED |
| 2026-10-24 | Utah State Aggies at Texas State Bobcats | moneyline |  | home | 69.3 | 83.0 | win | +0.20 | pass |  | 80.6 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Boise State Broncos at Washington State Cougars | moneyline |  | away | 77.3 | 84.0 | loss | -1.00 | pass |  | 83.8 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Rice Owls at Florida Atlantic Owls | moneyline |  | home | 74.0 | 74.0 | win | +0.35 | pass |  | 65.2 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Rice Owls at Florida Atlantic Owls | total | 54.5 | under | 53.9 | 51.9 | loss | -1.00 | opp | over | 44.7 | win | +1.04 | OPPOSITE_PRICED |
| 2026-10-24 | North Texas Mean Green at Navy Midshipmen | spread | 3.5 | home | 53.2 | 52.6 | win | +0.90 | opp | away | 38.9 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-10-24 | North Texas Mean Green at Navy Midshipmen | total | 61.5 | under | 68.0 | 50.0 | loss | -1.00 | opp | over | 44.0 | win | +0.96 | OPPOSITE_PRICED |
| 2026-10-24 | UTSA Roadrunners at Tulane Green Wave | moneyline |  | home | 54.4 | 42.6 | win | +1.35 | pass |  | 42.8 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Hawai'i Rainbow Warriors at Northern Illinois Huskies | moneyline |  | away | 60.6 | 62.0 | loss | -1.00 | pass |  | 59.8 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | North Dakota State Bison at New Mexico Lobos | moneyline |  | home | 58.8 | 63.5 | loss | -1.00 | opp | away | 48.2 | win | +1.70 | OPPOSITE_PRICED |
| 2026-10-24 | San José State Spartans at Nevada Wolf Pack | moneyline |  | away | 64.6 | 30.0 | loss | -1.00 | pass |  | 34.5 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | San José State Spartans at Nevada Wolf Pack | spread | 6.5 | away | 76.8 | 48.5 | win | +1.06 | pass |  | 49.2 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Sacramento State Hornets at Ball State Cardinals | moneyline |  | away | 52.3 | 16.5 | loss | -1.00 | pass |  | 42.2 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Miami (OH) RedHawks at Central Michigan Chippewas | moneyline |  | home | 51.9 | 38.5 | loss | -1.00 | pass |  | 39.9 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Miami (OH) RedHawks at Central Michigan Chippewas | spread | 3.5 | home | 60.2 | 49.5 | loss | -1.00 | opp | away | 47.3 | win | +0.96 | OPPOSITE_PRICED |
| 2026-10-24 | Louisiana Ragin' Cajuns at Southern Miss Golden Eagles | moneyline |  | away | 77.2 | 78.0 | loss | -1.00 | pass |  | 76.1 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Louisiana Ragin' Cajuns at Southern Miss Golden Eagles | total | 52.5 | under | 53.0 | 51.9 | loss | -1.00 | pass |  | 51.5 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | Old Dominion Monarchs at Louisiana Tech Bulldogs | moneyline |  | home | 69.2 | 83.0 | win | +0.20 | pass |  | 74.8 |  | +0.00 | FABLE_PASS |
| 2026-10-24 | UL Monroe Warhawks at Troy Trojans | total | 50.5 | under | 51.3 | 51.0 | push | +0.00 | opp | over | 38.8 | push | +0.00 | OPPOSITE_PRICED |
| 2026-10-27 | Delaware Blue Hens at Western Kentucky Hilltoppers | moneyline |  | away | 59.2 | 50.5 | loss | -1.00 | opp | home | 43.0 | win | +1.00 | OPPOSITE_PRICED |
| 2026-10-27 | Sam Houston Bearkats at Missouri State Bears | moneyline |  | home | 60.0 | 69.2 | win | +0.44 | pass |  | 61.8 |  | +0.00 | FABLE_PASS |
| 2026-10-27 | Sam Houston Bearkats at Missouri State Bears | spread | 6.0 | away | 52.3 | 52.4 | loss | -1.00 | pass |  | 51.8 |  | +0.00 | FABLE_PASS |
| 2026-10-28 | Jacksonville State Gamecocks at New Mexico State Aggies | moneyline |  | away | 59.2 | 60.8 | loss | -1.00 | pass |  | 59.3 |  | +0.00 | FABLE_PASS |
| 2026-10-28 | Jacksonville State Gamecocks at New Mexico State Aggies | spread | -3.0 | away | 51.1 | 53.5 | win | +0.87 | pass |  | 53.2 |  | +0.00 | FABLE_PASS |
| 2026-10-28 | Kennesaw State Owls at Middle Tennessee Blue Raiders | moneyline |  | home | 64.0 | 51.9 | win | +0.93 | opp_no_price |  | 41.9 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-28 | Kennesaw State Owls at Middle Tennessee Blue Raiders | spread | 1.5 | home | 67.2 | 54.5 | loss | -1.00 | opp_no_price |  | 44.3 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-30 | Kent State Golden Flashes at Sacramento State Hornets | moneyline |  | away | 55.3 | 73.5 | loss | -1.00 | opp_no_price |  | 41.1 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Missouri Tigers at Arkansas Razorbacks | moneyline |  | home | 42.4 | 25.3 | loss | -1.00 | opp_no_price |  | 26.2 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Missouri Tigers at Arkansas Razorbacks | spread | 10.0 | home | 64.6 | 51.2 | win | +0.95 | opp_no_price |  | 48.4 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Florida Gators at Georgia Bulldogs | moneyline |  | home | 68.5 | 81.5 | loss | -1.00 | pass |  | 75.9 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Florida Gators at Georgia Bulldogs | total | 56.5 | under | 50.7 | 51.9 | loss | -1.00 | opp_no_price |  | 38.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Auburn Tigers at Ole Miss Rebels | moneyline |  | home | 76.8 | 82.5 | loss | -1.00 | pass |  | 77.2 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Auburn Tigers at Ole Miss Rebels | spread | -11.5 | home | 51.5 | 52.4 | loss | -1.00 | pass |  | 52.1 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Mississippi State Bulldogs at Texas Longhorns | moneyline |  | home | 77.9 | 93.5 | win | +0.07 | pass |  | 83.7 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Arizona Wildcats at Texas Tech Red Raiders | moneyline |  | home | 53.9 | 64.3 | win | +0.56 | pass |  | 62.0 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Arizona Wildcats at Texas Tech Red Raiders | total | 54.5 | over | 50.2 | 51.2 | win | +0.95 | opp_no_price |  | 43.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Arizona State Sun Devils at BYU Cougars | moneyline |  | home | 75.1 | 88.9 | loss | -1.00 | pass |  | 85.8 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Arizona State Sun Devils at BYU Cougars | spread | 16.5 | away | 60.4 | 51.2 | loss | -1.00 | opp_no_price |  | 47.5 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Kansas Jayhawks at TCU Horned Frogs | moneyline |  | away | 37.1 | 34.1 | win | +1.93 | opp_no_price |  | 37.6 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Kansas Jayhawks at TCU Horned Frogs | spread | 6.0 | away | 50.0 | 52.4 | loss | -1.00 | pass |  | 51.2 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Kansas Jayhawks at TCU Horned Frogs | total | 45.5 | over | 69.5 | 52.4 | loss | -1.00 | pass |  | 52.2 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Kansas State Wildcats at Colorado Buffaloes | moneyline |  | home | 25.7 | 60.8 | loss | -1.00 | opp_no_price |  | 39.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Oklahoma State Cowboys at Iowa State Cyclones | moneyline |  | home | 50.4 | 25.6 | loss | -1.00 | opp_no_price |  | 40.1 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Utah Utes at Cincinnati Bearcats | spread | 7.0 | home | 37.2 | 52.4 | loss | -1.00 | opp_no_price |  | 30.3 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Utah Utes at Cincinnati Bearcats | total | 56.5 | under | 49.5 | 52.4 | win | +0.91 | opp_no_price |  | 48.0 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | California Golden Bears at NC State Wolfpack | total | 56.5 | under | 60.0 | 51.9 | win | +0.93 | opp_no_price |  | 44.1 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | SMU Mustangs at Syracuse Orange | spread | -9.5 | away | 66.4 | 53.5 | win | +0.87 | opp_no_price |  | 48.4 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Clemson Tigers at Florida State Seminoles | moneyline |  | away | 45.9 | 36.0 | win | +1.78 | opp_no_price |  | 28.7 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Clemson Tigers at Florida State Seminoles | total | 50.5 | over | 52.7 | 52.4 | loss | -1.00 | pass |  | 51.6 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Georgia Tech Yellow Jackets at Pittsburgh Panthers | moneyline |  | away | 26.8 | 29.2 | win | +2.43 | opp_no_price |  | 21.0 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Georgia Tech Yellow Jackets at Pittsburgh Panthers | spread | 7.5 | away | 42.5 | 52.4 | loss | -1.00 | opp_no_price |  | 35.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Miami Hurricanes at North Carolina Tar Heels | total | 53.5 | under | 53.5 | 52.4 | loss | -1.00 | opp_no_price |  | 48.0 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Stanford Cardinal at Louisville Cardinals | spread | 22.5 | away | 75.7 | 51.9 | win | +0.93 | opp_no_price |  | 30.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Virginia Cavaliers at Wake Forest Demon Deacons | moneyline |  | home | 80.3 | 83.9 | win | +0.19 | pass |  | 80.9 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Virginia Cavaliers at Wake Forest Demon Deacons | total | 47.5 | over | 64.9 | 53.5 | win | +0.87 | opp_no_price |  | 48.0 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Minnesota Golden Gophers at Indiana Hoosiers | spread | 20.5 | away | 70.8 | 51.9 | loss | -1.00 | opp_no_price |  | 34.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Washington Huskies at Nebraska Cornhuskers | moneyline |  | away | 39.4 | 29.6 | loss | -1.00 | opp_no_price |  | 19.5 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Northwestern Wildcats at Oregon Ducks | spread | 3.5 | away | 61.8 | 50.5 | loss | -1.00 | opp_no_price |  | 35.5 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Purdue Boilermakers at Penn State Nittany Lions | moneyline |  | away | 21.7 | 25.6 | loss | -1.00 | opp_no_price |  | 22.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Michigan Wolverines at Rutgers Scarlet Knights | moneyline |  | away | 69.8 | 87.5 | loss | -1.00 | pass |  | 78.8 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Ohio State Buckeyes at USC Trojans | moneyline |  | home | 34.2 | 33.4 | win | +1.99 | opp_no_price |  | 19.6 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Ohio State Buckeyes at USC Trojans | spread | 6.5 | home | 49.0 | 51.9 | loss | -1.00 | opp_no_price |  | 31.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Notre Dame Fighting Irish at Navy Midshipmen | spread | 30.5 | home | 73.7 | 49.5 | win | +1.02 | opp_no_price |  | 36.7 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Notre Dame Fighting Irish at Navy Midshipmen | total | 55.5 | under | 59.6 | 50.0 | loss | -1.00 | opp_no_price |  | 49.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Texas State Bobcats at Boise State Broncos | moneyline |  | home | 73.0 | 81.5 | loss | -1.00 | pass |  | 70.9 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Colorado State Rams at Utah State Aggies | moneyline |  | away | 45.2 | 28.9 | loss | -1.00 | opp_no_price |  | 30.0 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Oregon State Beavers at Fresno State Bulldogs | moneyline |  | home | 55.9 | 34.8 | win | +1.87 | opp_no_price |  | 30.2 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Army Black Knights at Memphis Tigers | moneyline |  | away | 50.0 | 36.0 | loss | -1.00 | opp_no_price |  | 30.9 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Army Black Knights at Memphis Tigers | spread | 6.0 | away | 63.0 | 52.4 | loss | -1.00 | opp_no_price |  | 43.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Army Black Knights at Memphis Tigers | total | 58.5 | under | 64.9 | 50.5 | loss | -1.00 | opp_no_price |  | 49.5 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Temple Owls at East Carolina Pirates | spread | 4.0 | away | 41.0 | 53.5 | win | +0.87 | opp_no_price |  | 35.9 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | New Mexico Lobos at San José State Spartans | spread | 14.5 | home | 63.5 | 51.2 | loss | -1.00 | opp_no_price |  | 35.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Northern Illinois Huskies at UNLV Rebels | moneyline |  | home | 83.1 | 95.5 | loss | -1.00 | pass |  | 94.2 |  | +0.00 | FABLE_PASS |
| 2026-10-31 | Northern Illinois Huskies at UNLV Rebels | spread | 22.5 | away | 63.4 | 52.8 | win | +0.89 | opp_no_price |  | 42.6 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | App State Mountaineers at Georgia Southern Eagles | moneyline |  | away | 53.8 | 35.2 | win | +1.84 | opp_no_price |  | 31.9 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | App State Mountaineers at Georgia Southern Eagles | spread | 6.0 | away | 65.1 | 52.4 | loss | -1.00 | opp_no_price |  | 44.9 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Florida International Panthers at Liberty Flames | total | 45.5 | over | 64.8 | 51.2 | win | +0.95 | opp_no_price |  | 48.6 | loss |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Southern Miss Golden Eagles at UL Monroe Warhawks | spread | 3.5 | home | 52.7 | 52.8 | loss | -1.00 | opp_no_price |  | 39.9 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Marshall Thundering Herd at Old Dominion Monarchs | moneyline |  | away | 51.3 | 58.7 | loss | -1.00 | opp_no_price |  | 35.1 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Louisiana Tech Bulldogs at South Alabama Jaguars | moneyline |  | home | 44.7 | 34.8 | loss | -1.00 | opp_no_price |  | 25.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-10-31 | Louisiana Tech Bulldogs at South Alabama Jaguars | total | 57.5 | under | 59.8 | 51.2 | win | +0.95 | opp_no_price |  | 40.3 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-03 | Ohio Bobcats at Akron Zips | moneyline |  | away | 79.4 | 84.6 | loss | -1.00 | pass |  | 76.4 |  | +0.00 | FABLE_PASS |
| 2026-11-03 | Ohio Bobcats at Akron Zips | spread | -13.5 | away | 51.1 | 52.8 | loss | -1.00 | opp_no_price |  | 46.2 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-03 | Ohio Bobcats at Akron Zips | total | 51.5 | under | 52.2 | 51.2 | loss | -1.00 | opp_no_price |  | 43.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-03 | Buffalo Bulls at Miami (OH) RedHawks | spread | 7.0 | away | 54.8 | 54.1 | loss | -1.00 | opp_no_price |  | 38.2 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-04 | Ball State Cardinals at Massachusetts Minutemen | total | 48.5 | under | 52.4 | 51.2 | win | +0.95 | opp_no_price |  | 41.6 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-04 | Central Michigan Chippewas at Eastern Michigan Eagles | moneyline |  | away | 59.8 | 59.7 | win | +0.68 | opp_no_price |  | 47.6 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-04 | Central Michigan Chippewas at Eastern Michigan Eagles | spread | -3.0 | away | 51.5 | 51.2 | win | +0.95 | opp_no_price |  | 41.2 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-04 | Central Michigan Chippewas at Eastern Michigan Eagles | total | 44.5 | under | 47.6 | 51.9 | win | +0.93 | opp_no_price |  | 42.6 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-04 | Toledo Rockets at Sacramento State Hornets | moneyline |  | away | 71.6 | 97.0 | loss | -1.00 | pass |  | 88.6 |  | +0.00 | FABLE_PASS |
| 2026-11-05 | UTSA Roadrunners at Florida Atlantic Owls | spread | 7.5 | home | 51.2 | 53.5 | win | +0.87 | opp | away | 37.4 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-05 | James Madison Dukes at Southern Miss Golden Eagles | spread | 14.5 | home | 66.2 | 50.5 | loss | -1.00 | opp | away | 44.0 | win | +1.00 | OPPOSITE_PRICED |
| 2026-11-05 | James Madison Dukes at Southern Miss Golden Eagles | total | 57.5 | under | 60.4 | 50.0 | loss | -1.00 | opp | over | 45.9 | win | +0.96 | OPPOSITE_PRICED |
| 2026-11-06 | TCU Horned Frogs at Arizona Wildcats | moneyline |  | home | 67.4 | 73.0 | win | +0.37 | pass |  | 69.9 |  | +0.00 | FABLE_PASS |
| 2026-11-06 | TCU Horned Frogs at Arizona Wildcats | spread | 6.5 | away | 48.5 | 50.5 | loss | -1.00 | opp_no_price |  | 44.3 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-06 | Virginia Tech Hokies at SMU Mustangs | spread | 5.5 | away | 52.4 | 49.0 | push | +0.00 | opp | home | 36.0 | push | +0.00 | OPPOSITE_PRICED |
| 2026-11-06 | Virginia Tech Hokies at SMU Mustangs | total | 56.5 | under | 63.2 | 50.0 | win | +1.00 | opp | over | 45.9 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-06 | Nebraska Cornhuskers at Illinois Fighting Illini | moneyline |  | home | 50.9 | 38.5 | win | +1.60 | opp_no_price |  | 35.6 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-06 | Nebraska Cornhuskers at Illinois Fighting Illini | spread | 4.5 | home | 61.6 | 53.5 | loss | -1.00 | opp_no_price |  | 45.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-06 | Nebraska Cornhuskers at Illinois Fighting Illini | total | 51.5 | under | 56.9 | 51.9 | win | +0.93 | opp_no_price |  | 47.3 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-06 | South Florida Bulls at East Carolina Pirates | moneyline |  | away | 58.6 | 51.2 | loss | -1.00 | opp_no_price |  | 50.0 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-06 | South Florida Bulls at East Carolina Pirates | spread | 1.5 | away | 61.9 | 52.8 | win | +0.89 | pass |  | 52.4 |  | +0.00 | FABLE_PASS |
| 2026-11-06 | New Mexico Lobos at Nevada Wolf Pack | moneyline |  | away | 77.7 | 80.4 | win | +0.24 | pass |  | 79.8 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Arkansas Razorbacks at Auburn Tigers | moneyline |  | home | 62.9 | 79.8 | win | +0.25 | pass |  | 77.4 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Arkansas Razorbacks at Auburn Tigers | spread | 10.5 | away | 62.3 | 52.4 | win | +0.91 | opp_no_price |  | 45.2 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Oklahoma Sooners at Florida Gators | moneyline |  | home | 62.5 | 65.8 | win | +0.52 | pass |  | 61.6 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Oklahoma Sooners at Florida Gators | spread | 4.0 | away | 45.8 | 52.4 | loss | -1.00 | opp_no_price |  | 46.9 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Alabama Crimson Tide at LSU Tigers | moneyline |  | home | 59.9 | 69.2 | win | +0.44 | pass |  | 55.4 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Georgia Bulldogs at Ole Miss Rebels | moneyline |  | away | 57.3 | 63.6 | loss | -1.00 | pass |  | 53.4 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Vanderbilt Commodores at Mississippi State Bulldogs | spread | 3.0 | away | 51.0 | 53.5 | loss | -1.00 | opp_no_price |  | 28.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Texas Longhorns at Missouri Tigers | spread | 2.5 | home | 50.0 | 50.5 | win | +0.98 | opp_no_price |  | 36.7 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Texas A&M Aggies at South Carolina Gamecocks | moneyline |  | home | 54.7 | 71.4 | loss | -1.00 | pass |  | 58.1 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Kentucky Wildcats at Tennessee Volunteers | moneyline |  | home | 66.6 | 67.2 | loss | -1.00 | pass |  | 62.1 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Kentucky Wildcats at Tennessee Volunteers | spread | 6.0 | away | 45.8 | 51.9 | win | +0.93 | pass |  | 51.5 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | UCF Knights at Kansas Jayhawks | moneyline |  | home | 58.5 | 68.6 | win | +0.46 | pass |  | 65.5 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | UCF Knights at Kansas Jayhawks | spread | 5.5 | away | 54.7 | 52.4 | win | +0.91 | opp_no_price |  | 46.6 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Cincinnati Bearcats at Houston Cougars | moneyline |  | home | 73.2 | 80.4 | win | +0.24 | pass |  | 79.0 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Iowa State Cyclones at Baylor Bears | spread | 10.0 | away | 50.2 | 52.4 | loss | -1.00 | opp_no_price |  | 42.9 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | West Virginia Mountaineers at Texas Tech Red Raiders | spread | 16.5 | away | 64.4 | 52.8 | win | +0.89 | opp_no_price |  | 38.6 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Clemson Tigers at Syracuse Orange | moneyline |  | away | 62.4 | 56.5 | loss | -1.00 | opp_no_price |  | 46.1 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Clemson Tigers at Syracuse Orange | spread | -2.5 | away | 56.2 | 51.2 | loss | -1.00 | opp_no_price |  | 41.2 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Clemson Tigers at Syracuse Orange | total | 49.5 | under | 51.7 | 52.4 | loss | -1.00 | opp_no_price |  | 49.6 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Duke Blue Devils at NC State Wolfpack | moneyline |  | away | 63.0 | 65.8 | loss | -1.00 | pass |  | 52.8 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Duke Blue Devils at NC State Wolfpack | total | 53.5 | under | 56.2 | 52.4 | win | +0.91 | opp_no_price |  | 45.4 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Louisville Cardinals at Georgia Tech Yellow Jackets | moneyline |  | away | 76.4 | 86.7 | win | +0.15 | pass |  | 85.3 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Louisville Cardinals at Georgia Tech Yellow Jackets | spread | 14.5 | home | 55.2 | 52.4 | win | +0.91 | opp_no_price |  | 43.5 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Florida State Seminoles at Boston College Eagles | moneyline |  | home | 53.5 | 33.3 | loss | -1.00 | opp_no_price |  | 27.5 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Florida State Seminoles at Boston College Eagles | spread | 6.5 | home | 68.7 | 52.4 | loss | -1.00 | opp_no_price |  | 41.3 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Merrimack Warriors at Wake Forest Demon Deacons | spread | 46.5 | away | 83.8 | 52.4 | loss | -1.00 | opp_no_price |  | 16.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Miami Hurricanes at Notre Dame Fighting Irish | moneyline |  | home | 62.9 | 74.4 | loss | -1.00 | pass |  | 65.8 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Miami Hurricanes at Notre Dame Fighting Irish | spread | 7.5 | away | 54.7 | 54.1 | win | +0.85 | pass |  | 51.3 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | North Carolina Tar Heels at UConn Huskies | moneyline |  | home | 67.5 | 29.9 | loss | -1.00 | opp_no_price |  | 31.0 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | North Carolina Tar Heels at UConn Huskies | spread | 7.5 | home | 80.7 | 51.9 | loss | -1.00 | opp_no_price |  | 47.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | North Carolina Tar Heels at UConn Huskies | total | 54.5 | over | 53.2 | 53.5 | loss | -1.00 | opp_no_price |  | 49.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Michigan State Spartans at Michigan Wolverines | moneyline |  | home | 77.1 | 85.7 | win | +0.17 | pass |  | 78.1 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Michigan State Spartans at Michigan Wolverines | total | 39.5 | under | 49.5 | 50.5 | loss | -1.00 | opp_no_price |  | 37.3 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | UCLA Bruins at Minnesota Golden Gophers | spread | 4.0 | home | 42.2 | 52.4 | loss | -1.00 | opp_no_price |  | 29.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Iowa Hawkeyes at Northwestern Wildcats | moneyline |  | home | 56.6 | 42.4 | win | +1.36 | opp_no_price |  | 45.2 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Oregon Ducks at Ohio State Buckeyes | spread | 7.5 | away | 47.4 | 51.2 | win | +0.95 | opp_no_price |  | 37.9 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Maryland Terrapins at Purdue Boilermakers | spread | 5.5 | away | 59.7 | 53.5 | loss | -1.00 | opp_no_price |  | 37.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Penn State Nittany Lions at Washington Huskies | moneyline |  | home | 57.1 | 57.4 | loss | -1.00 | opp_no_price |  | 48.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Penn State Nittany Lions at Washington Huskies | spread | -2.5 | home | 50.7 | 51.2 | win | +0.95 | opp_no_price |  | 43.7 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Rutgers Scarlet Knights at Wisconsin Badgers | moneyline |  | home | 73.5 | 91.7 | win | +0.09 | pass |  | 86.5 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Charlotte 49ers at UAB Blazers | spread | 8.5 | away | 47.8 | 52.4 | loss | -1.00 | opp_no_price |  | 31.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Temple Owls at Navy Midshipmen | spread | 7.0 | away | 57.3 | 51.9 | loss | -1.00 | opp_no_price |  | 37.9 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Rice Owls at North Texas Mean Green | total | 64.5 | over | 51.7 | 52.8 | win | +0.89 | opp_no_price |  | 49.2 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Tulsa Golden Hurricane at Tulane Green Wave | moneyline |  | home | 52.5 | 45.5 | win | +1.20 | opp_no_price |  | 47.9 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Tulsa Golden Hurricane at Tulane Green Wave | total | 50.5 | over | 52.2 | 51.9 | loss | -1.00 | opp_no_price |  | 47.0 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Air Force Falcons at Army Black Knights | moneyline |  | home | 57.2 | 64.9 | win | +0.54 | pass |  | 59.2 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Air Force Falcons at Army Black Knights | spread | 4.0 | away | 51.7 | 52.4 | loss | -1.00 | opp_no_price |  | 49.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Hawai'i Rainbow Warriors at UTEP Miners | moneyline |  | away | 82.5 | 74.4 | loss | -1.00 | pass |  | 72.6 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Northern Illinois Huskies at San José State Spartans | moneyline |  | home | 75.9 | 81.5 | win | +0.23 | pass |  | 80.5 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Georgia State Panthers at App State Mountaineers | moneyline |  | home | 63.4 | 69.7 | win | +0.43 | pass |  | 56.8 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Georgia State Panthers at App State Mountaineers | total | 53.5 | under | 50.2 | 51.2 | loss | -1.00 | opp_no_price |  | 39.5 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | UL Monroe Warhawks at Arkansas State Red Wolves | moneyline |  | home | 80.2 | 87.5 | loss | -1.00 | pass |  | 87.3 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | UL Monroe Warhawks at Arkansas State Red Wolves | spread | 14.5 | away | 50.1 | 52.4 | win | +0.91 | opp_no_price |  | 39.9 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | UL Monroe Warhawks at Arkansas State Red Wolves | total | 52.5 | under | 52.2 | 51.9 | loss | -1.00 | opp_no_price |  | 47.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Old Dominion Monarchs at Coastal Carolina Chanticleers | moneyline |  | home | 65.6 | 71.4 | loss | -1.00 | pass |  | 57.1 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Marshall Thundering Herd at Georgia Southern Eagles | spread | 7.0 | away | 53.8 | 50.0 | loss | -1.00 | opp_no_price |  | 28.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | South Alabama Jaguars at Louisiana Ragin' Cajuns | spread | 7.0 | away | 39.7 | 51.2 | push | +0.00 | opp_no_price |  | 40.3 | push |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Liberty Flames at New Mexico State Aggies | spread | 14.5 | home | 55.6 | 51.9 | loss | -1.00 | opp_no_price |  | 35.3 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Delaware Blue Hens at Kennesaw State Owls | moneyline |  | away | 55.8 | 52.8 | win | +0.89 | opp_no_price |  | 42.3 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Delaware Blue Hens at Kennesaw State Owls | spread | -1.5 | away | 52.3 | 50.0 | win | +1.00 | opp_no_price |  | 39.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Missouri State Bears at Florida International Panthers | moneyline |  | away | 58.7 | 37.0 | win | +1.70 | opp_no_price |  | 36.7 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Missouri State Bears at Florida International Panthers | spread | 4.5 | away | 67.7 | 51.9 | loss | -1.00 | opp_no_price |  | 46.5 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Missouri State Bears at Florida International Panthers | total | 49.5 | over | 68.7 | 53.5 | win | +0.87 | pass |  | 50.3 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Sam Houston Bearkats at Jacksonville State Gamecocks | moneyline |  | home | 81.3 | 88.9 | win | +0.12 | pass |  | 88.8 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Sam Houston Bearkats at Jacksonville State Gamecocks | total | 45.5 | under | 51.2 | 51.9 | loss | -1.00 | opp_no_price |  | 42.0 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Western Kentucky Hilltoppers at Middle Tennessee Blue Raiders | moneyline |  | home | 68.3 | 45.5 | win | +1.20 | opp_no_price |  | 40.7 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Western Kentucky Hilltoppers at Middle Tennessee Blue Raiders | spread | 2.5 | home | 73.1 | 51.9 | loss | -1.00 | opp_no_price |  | 45.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Louisiana Tech Bulldogs at Troy Trojans | moneyline |  | away | 69.7 | 71.0 | loss | -1.00 | pass |  | 68.9 |  | +0.00 | FABLE_PASS |
| 2026-11-07 | Louisiana Tech Bulldogs at Troy Trojans | spread | 6.5 | home | 44.8 | 51.9 | loss | -1.00 | opp_no_price |  | 45.4 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-07 | Louisiana Tech Bulldogs at Troy Trojans | total | 47.5 | under | 60.1 | 51.9 | loss | -1.00 | opp_no_price |  | 39.9 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-10 | Western Michigan Broncos at Akron Zips | moneyline |  | away | 74.0 | 85.5 | loss | -1.00 | pass |  | 81.2 |  | +0.00 | FABLE_PASS |
| 2026-11-10 | Western Michigan Broncos at Akron Zips | spread | 14.5 | home | 59.7 | 50.0 | win | +1.00 | pass |  | 49.9 |  | +0.00 | FABLE_PASS |
| 2026-11-10 | Western Michigan Broncos at Akron Zips | total | 48.5 | under | 52.2 | 51.0 | loss | -1.00 | opp | over | 45.1 | win | +1.00 | OPPOSITE_PRICED |
| 2026-11-10 | Kent State Golden Flashes at Bowling Green Falcons | spread | 5.5 | away | 61.5 | 51.0 | loss | -1.00 | opp | home | 38.7 | win | +1.02 | OPPOSITE_PRICED |
| 2026-11-11 | Buffalo Bulls at Ball State Cardinals | moneyline |  | away | 60.9 | 54.1 | loss | -1.00 | opp_no_price |  | 44.5 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-11 | Buffalo Bulls at Ball State Cardinals | spread | -1.5 | away | 57.5 | 51.2 | loss | -1.00 | opp_no_price |  | 42.1 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-11 | Sacramento State Hornets at Central Michigan Chippewas | moneyline |  | home | 69.9 | 91.7 | win | +0.09 | pass |  | 72.8 |  | +0.00 | FABLE_PASS |
| 2026-11-11 | Massachusetts Minutemen at Toledo Rockets | total | 52.5 | over | 57.4 | 51.2 | win | +0.95 | pass |  | 50.5 |  | +0.00 | FABLE_PASS |
| 2026-11-12 | Memphis Tigers at South Florida Bulls | moneyline |  | home | 57.9 | 39.1 | win | +1.56 | opp | away | 37.8 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-12 | Memphis Tigers at South Florida Bulls | spread | 3.5 | home | 67.4 | 50.0 | loss | -1.00 | opp | away | 45.1 | win | +0.98 | OPPOSITE_PRICED |
| 2026-11-12 | Memphis Tigers at South Florida Bulls | total | 50.5 | under | 54.1 | 51.0 | win | +0.96 | opp | over | 41.3 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-13 | Florida State Seminoles at Pittsburgh Panthers | moneyline |  | home | 74.0 | 60.9 | loss | -1.00 | pass |  | 59.6 |  | +0.00 | FABLE_PASS |
| 2026-11-13 | Illinois Fighting Illini at UCLA Bruins | moneyline |  | home | 83.0 | 79.5 | win | +0.26 | pass |  | 76.5 |  | +0.00 | FABLE_PASS |
| 2026-11-13 | Illinois Fighting Illini at UCLA Bruins | total | 48.5 | under | 55.2 | 53.1 | loss | -1.00 | opp | over | 40.2 | win | +1.08 | OPPOSITE_PRICED |
| 2026-11-14 | Arizona State Sun Devils at UCF Knights | moneyline |  | home | 60.4 | 61.5 | win | +0.62 | pass |  | 57.0 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Arizona State Sun Devils at UCF Knights | spread | -3.5 | home | 51.6 | 49.5 | loss | -1.00 | pass |  | 49.5 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Baylor Bears at BYU Cougars | moneyline |  | home | 50.8 | 74.5 | win | +0.34 | pass |  | 67.1 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Baylor Bears at BYU Cougars | total | 49.5 | under | 51.4 | 51.0 | loss | -1.00 | opp | over | 45.3 | win | +1.00 | OPPOSITE_PRICED |
| 2026-11-14 | Cincinnati Bearcats at Iowa State Cyclones | moneyline |  | home | 60.2 | 59.7 | loss | -1.00 | pass |  | 55.0 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Cincinnati Bearcats at Iowa State Cyclones | spread | -3.0 | home | 51.6 | 51.9 | loss | -1.00 | opp_no_price |  | 48.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Cincinnati Bearcats at Iowa State Cyclones | total | 58.5 | over | 56.8 | 50.5 | loss | -1.00 | opp_no_price |  | 49.5 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Kansas Jayhawks at West Virginia Mountaineers | moneyline |  | home | 65.0 | 55.6 | win | +0.80 | opp_no_price |  | 41.5 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Kansas Jayhawks at West Virginia Mountaineers | spread | -1.5 | home | 61.5 | 52.4 | loss | -1.00 | opp_no_price |  | 39.1 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Kansas State Wildcats at TCU Horned Frogs | moneyline |  | home | 66.6 | 83.9 | push | +0.00 | pass |  | 72.6 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Texas Tech Red Raiders at Oklahoma State Cowboys | moneyline |  | away | 60.1 | 38.0 | win | +1.63 | pass |  | 41.7 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Texas Tech Red Raiders at Oklahoma State Cowboys | spread | 3.5 | away | 68.1 | 49.0 | win | +1.04 | pass |  | 49.1 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | South Carolina Gamecocks at Arkansas Razorbacks | moneyline |  | away | 73.0 | 73.5 | loss | -1.00 | pass |  | 68.3 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Missouri Tigers at Georgia Bulldogs | moneyline |  | home | 88.9 | 88.9 | loss | -1.00 | pass |  | 86.5 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Florida Gators at Kentucky Wildcats | spread | 2.5 | away | 46.5 | 45.5 | loss | -1.00 | opp | home | 43.8 | win | +0.82 | OPPOSITE_PRICED |
| 2026-11-14 | Texas Longhorns at LSU Tigers | moneyline |  | away | 52.2 | 36.0 | loss | -1.00 | pass |  | 45.6 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Alabama Crimson Tide at Vanderbilt Commodores | spread | 14.0 | home | 51.8 | 52.4 | loss | -1.00 | opp_no_price |  | 22.9 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | California Golden Bears at Virginia Cavaliers | spread | 11.5 | away | 52.2 | 52.4 | loss | -1.00 | opp_no_price |  | 37.2 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Duke Blue Devils at Miami Hurricanes | spread | 14.0 | away | 73.3 | 52.8 | win | +0.89 | opp_no_price |  | 34.3 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Duke Blue Devils at Miami Hurricanes | total | 54.5 | under | 53.5 | 51.9 | loss | -1.00 | opp_no_price |  | 46.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Georgia Tech Yellow Jackets at Clemson Tigers | moneyline |  | home | 87.8 | 87.1 | loss | -1.00 | pass |  | 76.9 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Georgia Tech Yellow Jackets at Clemson Tigers | spread | -15.5 | home | 59.7 | 52.4 | win | +0.91 | opp_no_price |  | 41.9 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Louisville Cardinals at North Carolina Tar Heels | total | 57.5 | over | 55.3 | 51.0 | win | +0.96 | opp | under | 47.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-14 | Stanford Cardinal at Virginia Tech Hokies | moneyline |  | home | 78.3 | 88.0 | loss | -1.00 | pass |  | 85.2 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Stanford Cardinal at Virginia Tech Hokies | spread | 17.5 | away | 62.0 | 51.0 | loss | -1.00 | pass |  | 50.9 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Stanford Cardinal at Virginia Tech Hokies | total | 57.5 | under | 59.8 | 49.0 | loss | -1.00 | opp | over | 47.8 | win | +0.92 | OPPOSITE_PRICED |
| 2026-11-14 | Syracuse Orange at NC State Wolfpack | total | 54.5 | under | 56.5 | 53.5 | win | +0.87 | opp_no_price |  | 45.7 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Wake Forest Demon Deacons at SMU Mustangs | total | 60.5 | over | 52.0 | 52.4 | win | +0.91 | opp_no_price |  | 42.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | USC Trojans at Indiana Hoosiers | moneyline |  | home | 78.3 | 77.3 | loss | -1.00 | pass |  | 76.5 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | USC Trojans at Indiana Hoosiers | spread | 9.5 | away | 42.2 | 52.8 | loss | -1.00 | opp_no_price |  | 43.8 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | USC Trojans at Indiana Hoosiers | total | 51.5 | over | 52.6 | 52.8 | win | +0.89 | pass |  | 52.3 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Purdue Boilermakers at Iowa Hawkeyes | total | 47.5 | under | 53.1 | 49.0 | win | +1.04 | opp | over | 41.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-14 | Wisconsin Badgers at Maryland Terrapins | moneyline |  | away | 67.5 | 76.5 | win | +0.31 | pass |  | 72.0 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Wisconsin Badgers at Maryland Terrapins | spread | 8.5 | home | 53.7 | 51.9 | win | +0.93 | opp_no_price |  | 46.8 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Washington Huskies at Michigan State Spartans | moneyline |  | away | 67.6 | 56.5 | win | +0.77 | opp | home | 47.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-14 | Washington Huskies at Michigan State Spartans | spread | -2.5 | away | 61.5 | 51.5 | win | +0.94 | opp | home | 42.8 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-14 | Washington Huskies at Michigan State Spartans | total | 43.5 | under | 57.6 | 49.0 | loss | -1.00 | opp | over | 36.1 | win | +0.92 | OPPOSITE_PRICED |
| 2026-11-14 | Northwestern Wildcats at Ohio State Buckeyes | spread | 14.0 | away | 64.1 | 52.4 | loss | -1.00 | opp_no_price |  | 41.7 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Michigan Wolverines at Oregon Ducks | spread | 10.0 | away | 49.3 | 52.8 | loss | -1.00 | opp_no_price |  | 32.5 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Minnesota Golden Gophers at Penn State Nittany Lions | moneyline |  | home | 80.5 | 81.0 | loss | -1.00 | pass |  | 75.0 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Minnesota Golden Gophers at Penn State Nittany Lions | spread | -13.5 | home | 50.0 | 47.4 | loss | -1.00 | opp | away | 44.4 | win | +0.89 | OPPOSITE_PRICED |
| 2026-11-14 | Nebraska Cornhuskers at Rutgers Scarlet Knights | spread | 14.5 | home | 54.4 | 51.2 | loss | -1.00 | opp_no_price |  | 40.0 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Oregon State Beavers at Boise State Broncos | moneyline |  | home | 82.5 | 85.5 | loss | -1.00 | pass |  | 71.5 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Oregon State Beavers at Boise State Broncos | spread | -16.5 | home | 48.6 | 51.5 | loss | -1.00 | opp | away | 33.3 | win | +1.04 | OPPOSITE_PRICED |
| 2026-11-14 | Utah State Aggies at San Diego State Aztecs | moneyline |  | home | 52.7 | 42.0 | win | +1.38 | opp | away | 34.9 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-14 | Utah State Aggies at San Diego State Aztecs | spread | 2.5 | home | 59.1 | 46.9 | win | +1.13 | opp | away | 39.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-14 | Fresno State Bulldogs at Texas State Bobcats | moneyline |  | home | 55.4 | 78.9 | push | +0.00 | pass |  | 75.6 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Fresno State Bulldogs at Texas State Bobcats | spread | 10.0 | away | 67.3 | 51.9 | win | +0.93 | opp_no_price |  | 46.1 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Colorado State Rams at Washington State Cougars | moneyline |  | home | 54.5 | 74.5 | loss | -1.00 | pass |  | 70.3 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Colorado State Rams at Washington State Cougars | spread | 7.5 | away | 63.1 | 49.5 | loss | -1.00 | opp | home | 46.3 | win | +0.96 | OPPOSITE_PRICED |
| 2026-11-14 | James Madison Dukes at UConn Huskies | spread | 4.5 | home | 40.6 | 51.2 | win | +0.95 | opp_no_price |  | 37.9 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Florida Atlantic Owls at Tulsa Golden Hurricane | spread | 6.5 | away | 43.5 | 49.0 | loss | -1.00 | opp | home | 41.1 | win | +0.94 | OPPOSITE_PRICED |
| 2026-11-14 | Tulane Green Wave at Rice Owls | moneyline |  | away | 69.5 | 39.1 | loss | -1.00 | pass |  | 44.1 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Tulane Green Wave at Rice Owls | total | 49.5 | over | 61.2 | 51.0 | loss | -1.00 | opp | under | 50.0 | win | +1.00 | OPPOSITE_PRICED |
| 2026-11-14 | UAB Blazers at Temple Owls | moneyline |  | away | 57.1 | 46.7 | win | +1.14 | opp_no_price |  | 47.0 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | UAB Blazers at Temple Owls | spread | 2.5 | away | 63.2 | 52.4 | loss | -1.00 | pass |  | 52.0 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | UAB Blazers at Temple Owls | total | 47.5 | under | 50.3 | 51.9 | win | +0.93 | opp_no_price |  | 41.9 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Nevada Wolf Pack at Northern Illinois Huskies | spread | 6.0 | home | 49.4 | 51.9 | loss | -1.00 | opp_no_price |  | 41.6 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | North Dakota State Bison at Hawai'i Rainbow Warriors | moneyline |  | home | 51.6 | 29.0 | loss | -1.00 | opp | away | 11.0 | win | +0.40 | OPPOSITE_PRICED |
| 2026-11-14 | North Dakota State Bison at Hawai'i Rainbow Warriors | spread | 7.5 | home | 67.7 | 53.5 | loss | -1.00 | opp | away | 21.9 | win | +1.13 | OPPOSITE_PRICED |
| 2026-11-14 | San José State Spartans at Air Force Falcons | moneyline |  | home | 71.2 | 83.5 | win | +0.20 | pass |  | 81.4 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | San José State Spartans at Air Force Falcons | spread | 13.5 | away | 61.9 | 47.4 | win | +1.11 | pass |  | 47.1 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | App State Mountaineers at Marshall Thundering Herd | moneyline |  | home | 54.5 | 49.0 | win | +1.04 | opp | away | 44.5 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-14 | App State Mountaineers at Marshall Thundering Herd | spread | 1.5 | home | 58.1 | 51.5 | loss | -1.00 | opp | away | 47.0 | win | +1.04 | OPPOSITE_PRICED |
| 2026-11-14 | App State Mountaineers at Marshall Thundering Herd | total | 54.5 | under | 55.3 | 50.0 | loss | -1.00 | pass |  | 49.8 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Georgia Southern Eagles at Georgia State Panthers | moneyline |  | away | 56.9 | 69.2 | win | +0.44 | pass |  | 53.0 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Georgia Southern Eagles at Georgia State Panthers | total | 55.5 | under | 54.3 | 52.8 | loss | -1.00 | opp_no_price |  | 46.9 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Jacksonville State Gamecocks at Western Kentucky Hilltoppers | moneyline |  | away | 88.0 | 74.9 | loss | -1.00 | pass |  | 73.4 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Jacksonville State Gamecocks at Western Kentucky Hilltoppers | total | 54.5 | under | 51.0 | 52.8 | win | +0.89 | pass |  | 50.9 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Kennesaw State Owls at Sam Houston Bearkats | moneyline |  | away | 67.2 | 74.4 | push | +0.00 | pass |  | 67.1 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Kennesaw State Owls at Sam Houston Bearkats | spread | 7.5 | home | 51.0 | 54.1 | loss | -1.00 | opp_no_price |  | 49.9 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | New Mexico State Aggies at Missouri State Bears | moneyline |  | home | 71.4 | 54.5 | loss | -1.00 | pass |  | 50.5 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | New Mexico State Aggies at Missouri State Bears | spread | -1.5 | home | 68.2 | 51.9 | loss | -1.00 | opp_no_price |  | 48.0 | win |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Florida International Panthers at Delaware Blue Hens | moneyline |  | home | 73.8 | 64.9 | loss | -1.00 | pass |  | 63.2 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Florida International Panthers at Delaware Blue Hens | total | 54.5 | over | 52.3 | 52.8 | win | +0.89 | opp_no_price |  | 41.9 | loss |  | OPPOSITE_NO_PRICE |
| 2026-11-14 | Southern Miss Golden Eagles at Louisiana Tech Bulldogs | moneyline |  | home | 86.3 | 88.5 | loss | -1.00 | pass |  | 85.9 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Southern Miss Golden Eagles at Louisiana Tech Bulldogs | total | 55.5 | under | 55.3 | 49.0 | loss | -1.00 | opp | over | 47.1 | win | +0.92 | OPPOSITE_PRICED |
| 2026-11-14 | Troy Trojans at South Alabama Jaguars | moneyline |  | home | 74.8 | 58.0 | win | +0.72 | pass |  | 54.7 |  | +0.00 | FABLE_PASS |
| 2026-11-14 | Troy Trojans at South Alabama Jaguars | spread | -2.5 | home | 69.7 | 53.9 | loss | -1.00 | opp | away | 49.7 | win | +1.15 | OPPOSITE_PRICED |
| 2026-11-14 | Troy Trojans at South Alabama Jaguars | total | 55.5 | under | 61.0 | 51.0 | loss | -1.00 | opp | over | 41.0 | win | +1.00 | OPPOSITE_PRICED |
| 2026-11-17 | Eastern Michigan Eagles at Western Michigan Broncos | total | 46.5 | under | 56.6 | 50.0 | win | +1.00 | opp | over | 45.4 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-17 | Miami (OH) RedHawks at Kent State Golden Flashes | spread | 9.5 | home | 49.3 | 50.0 | win | +1.00 | opp | away | 43.0 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-18 | Akron Zips at Massachusetts Minutemen | total | 46.5 | under | 51.6 | 50.0 | win | +1.00 | opp | over | 39.6 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-18 | Central Michigan Chippewas at Buffalo Bulls | moneyline |  | home | 62.2 | 57.1 | loss | -1.00 | pass |  | 50.9 |  | +0.00 | FABLE_PASS |
| 2026-11-18 | Central Michigan Chippewas at Buffalo Bulls | spread | -2.5 | home | 55.8 | 51.9 | loss | -1.00 | opp | away | 45.9 | win | +1.06 | OPPOSITE_PRICED |
| 2026-11-18 | Central Michigan Chippewas at Buffalo Bulls | total | 45.5 | under | 58.4 | 49.0 | win | +1.04 | opp | over | 44.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-19 | Rice Owls at Temple Owls | moneyline |  | home | 74.8 | 56.5 | win | +0.77 | pass |  | 52.9 |  | +0.00 | FABLE_PASS |
| 2026-11-19 | Rice Owls at Temple Owls | spread | -2.5 | home | 69.7 | 51.9 | win | +0.93 | opp | away | 47.9 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-19 | Rice Owls at Temple Owls | total | 52.5 | under | 60.0 | 51.9 | win | +0.93 | opp | over | 50.0 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-20 | Clemson Tigers at Duke Blue Devils | moneyline |  | home | 83.2 | 81.0 | loss | -1.00 | pass |  | 78.4 |  | +0.00 | FABLE_PASS |
| 2026-11-20 | Oregon Ducks at Michigan State Spartans | moneyline |  | away | 78.7 | 92.3 | win | +0.08 | pass |  | 84.5 |  | +0.00 | FABLE_PASS |
| 2026-11-20 | New Mexico Lobos at Wyoming Cowboys | spread | 9.5 | home | 51.0 | 48.5 | loss | -1.00 | opp | away | 38.9 | win | +0.92 | OPPOSITE_PRICED |
| 2026-11-20 | UTEP Miners at Air Force Falcons | moneyline |  | home | 94.0 | 94.0 | loss | -1.00 | pass |  | 92.5 |  | +0.00 | FABLE_PASS |
| 2026-11-20 | UTEP Miners at Air Force Falcons | total | 48.5 | under | 58.4 | 49.0 | loss | -1.00 | opp | over | 39.6 | win | +0.92 | OPPOSITE_PRICED |
| 2026-11-21 | Chattanooga Mocs at Alabama Crimson Tide | spread | 48.5 | away | 83.1 | 51.0 | loss | -1.00 | opp | home | 34.2 | win | +1.02 | OPPOSITE_PRICED |
| 2026-11-21 | Samford Bulldogs at Auburn Tigers | spread | 48.5 | away | 85.1 | 51.5 | win | +0.94 | pass |  | 50.1 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Samford Bulldogs at Auburn Tigers | total | 59.5 | over | 50.0 | 48.1 | win | +1.08 | opp | under | 21.8 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Vanderbilt Commodores at Florida Gators | moneyline |  | away | 18.6 | 17.5 | win | +4.71 | pass |  | 22.4 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Wofford Terriers at Ole Miss Rebels | spread | 49.5 | away | 82.6 | 51.5 | win | +0.94 | opp | home | 44.5 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Kentucky Wildcats at Missouri Tigers | moneyline |  | home | 63.7 | 65.0 | win | +0.54 | pass |  | 57.2 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Texas A&M Aggies at Oklahoma Sooners | moneyline |  | away | 29.4 | 29.0 | loss | -1.00 | pass |  | 35.2 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Texas A&M Aggies at Oklahoma Sooners | spread | -6.5 | home | 53.2 | 53.1 | loss | -1.00 | pass |  | 50.1 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Georgia Bulldogs at South Carolina Gamecocks | moneyline |  | home | 16.4 | 13.5 | win | +6.41 | pass |  | 16.9 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Georgia Bulldogs at South Carolina Gamecocks | spread | 14.5 | home | 54.0 | 49.0 | loss | -1.00 | opp | away | 47.0 | win | +0.94 | OPPOSITE_PRICED |
| 2026-11-21 | LSU Tigers at Tennessee Volunteers | moneyline |  | home | 68.3 | 49.0 | win | +1.04 | opp | away | 47.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | LSU Tigers at Tennessee Volunteers | spread | 1.5 | home | 71.5 | 51.5 | win | +0.94 | pass |  | 50.2 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Arkansas Razorbacks at Texas Longhorns | moneyline |  | home | 87.4 | 91.0 | win | +0.10 | pass |  | 89.4 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Arizona Wildcats at Kansas State Wildcats | moneyline |  | home | 27.0 | 23.0 | loss | -1.00 | pass |  | 34.5 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | BYU Cougars at Kansas Jayhawks | moneyline |  | away | 59.9 | 66.6 | win | +0.50 | pass |  | 59.6 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | BYU Cougars at Kansas Jayhawks | spread | -5.5 | away | 50.0 | 50.0 | loss | -1.00 | opp | home | 47.2 | win | +0.98 | OPPOSITE_PRICED |
| 2026-11-21 | BYU Cougars at Kansas Jayhawks | total | 47.5 | under | 52.5 | 51.9 | loss | -1.00 | opp | over | 41.6 | win | +1.04 | OPPOSITE_PRICED |
| 2026-11-21 | Houston Cougars at West Virginia Mountaineers | moneyline |  | home | 33.7 | 31.5 | win | +2.17 | opp | away | 24.4 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Houston Cougars at West Virginia Mountaineers | spread | 6.5 | home | 49.4 | 51.0 | loss | -1.00 | opp | away | 37.7 | win | +1.02 | OPPOSITE_PRICED |
| 2026-11-21 | Oklahoma State Cowboys at Arizona State Sun Devils | moneyline |  | home | 57.7 | 44.4 | win | +1.25 | opp | away | 39.8 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Oklahoma State Cowboys at Arizona State Sun Devils | spread | 2.5 | home | 50.0 | 49.5 | loss | -1.00 | opp | away | 44.7 | win | +0.96 | OPPOSITE_PRICED |
| 2026-11-21 | Oklahoma State Cowboys at Arizona State Sun Devils | total | 60.5 | under | 52.5 | 51.0 | loss | -1.00 | opp | over | 45.3 | win | +1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Texas Tech Red Raiders at Baylor Bears | moneyline |  | away | 58.5 | 66.0 | win | +0.52 | pass |  | 54.3 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Utah Utes at TCU Horned Frogs | moneyline |  | home | 25.6 | 25.5 | win | +2.92 | pass |  | 28.5 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Utah Utes at TCU Horned Frogs | spread | 8.5 | home | 43.3 | 50.5 | loss | -1.00 | opp | away | 47.4 | win | +1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Virginia Tech Hokies at Miami Hurricanes | total | 61.5 | under | 50.0 | 49.0 | win | +1.04 | opp | over | 47.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | NC State Wolfpack at Florida State Seminoles | moneyline |  | home | 64.0 | 78.0 | loss | -1.00 | pass |  | 74.5 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | NC State Wolfpack at Florida State Seminoles | spread | 10.5 | away | 50.0 | 49.5 | win | +1.02 | opp | home | 48.8 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | NC State Wolfpack at Florida State Seminoles | total | 56.5 | under | 51.0 | 51.0 | win | +0.96 | opp | over | 44.1 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | North Carolina Tar Heels at Virginia Cavaliers | moneyline |  | home | 63.7 | 47.4 | win | +1.11 | pass |  | 47.3 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | North Carolina Tar Heels at Virginia Cavaliers | spread | 1.5 | home | 67.1 | 51.0 | win | +0.96 | opp | away | 49.8 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Pittsburgh Panthers at Louisville Cardinals | moneyline |  | away | 28.5 | 20.5 | win | +3.88 | pass |  | 23.9 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Pittsburgh Panthers at Louisville Cardinals | spread | 10.5 | away | 50.0 | 49.0 | loss | -1.00 | opp | home | 46.9 | win | +0.94 | OPPOSITE_PRICED |
| 2026-11-21 | SMU Mustangs at Notre Dame Fighting Irish | moneyline |  | home | 90.6 | 90.5 | loss | -1.00 | pass |  | 90.4 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Syracuse Orange at Boston College Eagles | moneyline |  | home | 42.6 | 41.0 | win | +1.44 | pass |  | 42.4 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Syracuse Orange at Boston College Eagles | spread | 2.5 | home | 56.7 | 46.5 | win | +1.15 | pass |  | 47.4 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Syracuse Orange at Boston College Eagles | total | 52.5 | under | 58.0 | 51.0 | win | +0.96 | opp | over | 46.6 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Wake Forest Demon Deacons at Georgia Tech Yellow Jackets | moneyline |  | home | 9.1 | 8.0 | win | +11.50 | pass |  | 10.4 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Wake Forest Demon Deacons at Georgia Tech Yellow Jackets | spread | -20.5 | away | 54.5 | 51.9 | loss | -1.00 | opp | home | 50.0 | win | +1.06 | OPPOSITE_PRICED |
| 2026-11-21 | Wake Forest Demon Deacons at Georgia Tech Yellow Jackets | total | 56.5 | over | 51.0 | 49.0 | loss | -1.00 | opp | under | 46.0 | win | +0.92 | OPPOSITE_PRICED |
| 2026-11-21 | Iowa Hawkeyes at Illinois Fighting Illini | moneyline |  | away | 68.1 | 75.0 | loss | -1.00 | pass |  | 61.4 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Northwestern Wildcats at Minnesota Golden Gophers | moneyline |  | home | 45.8 | 45.0 | win | +1.22 | opp | away | 28.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Northwestern Wildcats at Minnesota Golden Gophers | total | 42.5 | under | 52.6 | 51.0 | win | +0.96 | opp | over | 31.9 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Ohio State Buckeyes at Nebraska Cornhuskers | moneyline |  | home | 50.4 | 39.1 | win | +1.56 | opp | away | 31.8 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Ohio State Buckeyes at Nebraska Cornhuskers | spread | 3.5 | home | 59.2 | 50.0 | loss | -1.00 | opp | away | 38.8 | win | +0.98 | OPPOSITE_PRICED |
| 2026-11-21 | Rutgers Scarlet Knights at Penn State Nittany Lions | moneyline |  | away | 4.7 | 4.5 | loss | -1.00 | pass |  | 10.1 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Wisconsin Badgers at Purdue Boilermakers | moneyline |  | away | 65.9 | 67.5 | win | +0.48 | pass |  | 62.8 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Wisconsin Badgers at Purdue Boilermakers | spread | -5.5 | away | 51.2 | 51.0 | loss | -1.00 | pass |  | 50.5 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Maryland Terrapins at USC Trojans | moneyline |  | home | 82.2 | 89.0 | loss | -1.00 | pass |  | 87.5 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Maryland Terrapins at USC Trojans | spread | 17.5 | away | 50.0 | 48.5 | win | +1.06 | opp | home | 46.9 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Maryland Terrapins at USC Trojans | total | 57.5 | under | 54.3 | 51.0 | win | +0.96 | opp | over | 49.1 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Indiana Hoosiers at Washington Huskies | moneyline |  | home | 24.6 | 24.5 | loss | -1.00 | opp | away | 24.0 | win | +0.32 | OPPOSITE_PRICED |
| 2026-11-21 | Colorado State Rams at Fresno State Bulldogs | moneyline |  | away | 12.4 | 9.0 | win | +10.11 | pass |  | 11.2 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Colorado State Rams at Fresno State Bulldogs | spread | -20.5 | home | 49.3 | 49.0 | loss | -1.00 | opp | away | 48.2 | win | +0.94 | OPPOSITE_PRICED |
| 2026-11-21 | Washington State Cougars at Texas State Bobcats | moneyline |  | away | 19.5 | 17.5 | win | +4.71 | pass |  | 22.8 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | San Diego State Aztecs at Boise State Broncos | moneyline |  | home | 87.1 | 91.5 | win | +0.09 | pass |  | 91.0 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | San Diego State Aztecs at Boise State Broncos | spread | 20.5 | away | 53.7 | 49.5 | win | +1.02 | opp | home | 46.9 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | San Diego State Aztecs at Boise State Broncos | total | 61.5 | over | 51.7 | 49.0 | loss | -1.00 | opp | under | 45.3 | win | +0.92 | OPPOSITE_PRICED |
| 2026-11-21 | Old Dominion Monarchs at UConn Huskies | moneyline |  | away | 17.5 | 17.0 | loss | -1.00 | pass |  | 20.4 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Old Dominion Monarchs at UConn Huskies | spread | -14.5 | home | 55.1 | 48.1 | loss | -1.00 | pass |  | 47.9 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | East Carolina Pirates at Army Black Knights | moneyline |  | away | 33.8 | 32.5 | loss | -1.00 | pass |  | 34.3 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | East Carolina Pirates at Army Black Knights | spread | 5.5 | away | 53.3 | 49.0 | loss | -1.00 | opp | home | 46.4 | win | +0.92 | OPPOSITE_PRICED |
| 2026-11-21 | South Florida Bulls at Florida Atlantic Owls | spread | 2.5 | home | 52.9 | 51.5 | loss | -1.00 | opp | away | 48.7 | win | +1.04 | OPPOSITE_PRICED |
| 2026-11-21 | Memphis Tigers at Navy Midshipmen | moneyline |  | home | 46.0 | 43.5 | win | +1.30 | opp | away | 40.1 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Memphis Tigers at Navy Midshipmen | total | 67.5 | over | 50.0 | 50.0 | loss | -1.00 | opp | under | 36.1 | win | +0.96 | OPPOSITE_PRICED |
| 2026-11-21 | North Texas Mean Green at Tulane Green Wave | spread | 6.5 | home | 50.0 | 47.4 | win | +1.11 | opp | away | 34.3 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | UTSA Roadrunners at UAB Blazers | moneyline |  | home | 38.0 | 37.5 | loss | -1.00 | opp | away | 35.4 | win | +0.59 | OPPOSITE_PRICED |
| 2026-11-21 | UTSA Roadrunners at UAB Blazers | spread | 3.5 | home | 49.1 | 49.0 | win | +1.04 | opp | away | 42.6 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Hawai'i Rainbow Warriors at Nevada Wolf Pack | moneyline |  | home | 61.4 | 71.0 | loss | -1.00 | pass |  | 63.9 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Hawai'i Rainbow Warriors at Nevada Wolf Pack | total | 40.5 | under | 51.2 | 49.0 | win | +1.04 | opp | over | 39.6 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | UNLV Rebels at San José State Spartans | moneyline |  | away | 56.0 | 67.5 | win | +0.48 | pass |  | 62.1 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | UNLV Rebels at San José State Spartans | spread | -6.5 | away | 50.8 | 49.0 | loss | -1.00 | opp | home | 47.3 | win | +0.94 | OPPOSITE_PRICED |
| 2026-11-21 | UL Monroe Warhawks at App State Mountaineers | moneyline |  | home | 85.1 | 85.0 | loss | -1.00 | pass |  | 83.1 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | UL Monroe Warhawks at App State Mountaineers | spread | 13.5 | away | 48.1 | 48.1 | loss | -1.00 | opp | home | 44.6 | win | +0.90 | OPPOSITE_PRICED |
| 2026-11-21 | Arkansas State Red Wolves at Louisiana Tech Bulldogs | moneyline |  | away | 18.3 | 16.0 | win | +5.25 | pass |  | 19.5 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Arkansas State Red Wolves at Louisiana Tech Bulldogs | total | 55.5 | over | 48.0 | 48.1 | win | +1.08 | pass |  | 47.5 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Georgia Southern Eagles at Troy Trojans | moneyline |  | away | 76.0 | 76.0 | loss | -1.00 | pass |  | 72.0 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Georgia Southern Eagles at Troy Trojans | spread | 9.5 | home | 45.9 | 50.0 | win | +1.00 | opp | away | 49.3 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Georgia State Panthers at Marshall Thundering Herd | total | 56.5 | under | 54.8 | 51.0 | win | +0.96 | opp | over | 42.8 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Delaware Blue Hens at New Mexico State Aggies | moneyline |  | home | 45.9 | 44.1 | loss | -1.00 | pass |  | 44.2 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Delaware Blue Hens at New Mexico State Aggies | spread | 2.5 | home | 50.0 | 49.0 | push | +0.00 | pass |  | 49.2 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Delaware Blue Hens at New Mexico State Aggies | total | 53.5 | under | 60.2 | 51.0 | win | +0.96 | opp | over | 48.2 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Florida International Panthers at Kennesaw State Owls | total | 44.5 | under | 53.6 | 50.0 | win | +1.00 | opp | over | 48.9 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Western Kentucky Hilltoppers at Liberty Flames | moneyline |  | away | 12.9 | 11.5 | loss | -1.00 | pass |  | 12.9 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | Western Kentucky Hilltoppers at Liberty Flames | spread | 17.5 | away | 50.0 | 49.5 | win | +1.02 | opp | home | 47.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Western Kentucky Hilltoppers at Liberty Flames | total | 53.5 | under | 51.7 | 51.0 | loss | -1.00 | opp | over | 47.6 | win | +1.00 | OPPOSITE_PRICED |
| 2026-11-21 | Middle Tennessee Blue Raiders at Sam Houston Bearkats | moneyline |  | away | 64.5 | 68.1 | loss | -1.00 | pass |  | 51.7 |  | +0.00 | FABLE_PASS |
| 2026-11-21 | South Alabama Jaguars at Southern Miss Golden Eagles | moneyline |  | away | 68.2 | 65.0 | loss | -1.00 | pass |  | 52.1 |  | +0.00 | FABLE_PASS |
| 2026-11-24 | Kent State Golden Flashes at Eastern Michigan Eagles | moneyline |  | away | 32.7 | 32.5 | loss | -1.00 | opp | home | 28.7 | win | +0.47 | OPPOSITE_PRICED |
| 2026-11-24 | Kent State Golden Flashes at Eastern Michigan Eagles | spread | 6.5 | away | 50.0 | 49.5 | win | +1.02 | opp | home | 42.7 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-24 | Miami (OH) RedHawks at Western Michigan Broncos | moneyline |  | away | 36.7 | 35.0 | loss | -1.00 | opp | home | 33.9 | win | +0.53 | OPPOSITE_PRICED |
| 2026-11-26 | TCU Horned Frogs at Texas Tech Red Raiders | moneyline |  | away | 23.6 | 17.0 | win | +4.88 | pass |  | 25.2 |  | +0.00 | FABLE_PASS |
| 2026-11-26 | TCU Horned Frogs at Texas Tech Red Raiders | spread | -13.5 | home | 53.0 | 51.9 | loss | -1.00 | opp | away | 44.1 | win | +1.06 | OPPOSITE_PRICED |
| 2026-11-27 | Texas Longhorns at Texas A&M Aggies | moneyline |  | away | 77.2 | 81.0 | loss | -1.00 | pass |  | 78.4 |  | +0.00 | FABLE_PASS |
| 2026-11-27 | Texas Longhorns at Texas A&M Aggies | spread | 10.5 | home | 48.9 | 48.1 | loss | -1.00 | opp | away | 43.9 | win | +0.90 | OPPOSITE_PRICED |
| 2026-11-27 | Mississippi State Bulldogs at Ole Miss Rebels | moneyline |  | away | 13.3 | 12.0 | win | +7.33 | pass |  | 17.5 |  | +0.00 | FABLE_PASS |
| 2026-11-27 | Mississippi State Bulldogs at Ole Miss Rebels | spread | -17.5 | home | 50.0 | 48.5 | loss | -1.00 | opp | away | 44.7 | win | +0.92 | OPPOSITE_PRICED |
| 2026-11-27 | West Virginia Mountaineers at Utah Utes | moneyline |  | away | 5.5 | 5.5 | loss | -1.00 | no_prediction |  | n/a |  |  | NO_PREDICTION |
| 2026-11-27 | West Virginia Mountaineers at Utah Utes | spread | 23.5 | away | 50.6 | 45.5 | loss | -1.00 | no_prediction |  | n/a |  |  | NO_PREDICTION |
| 2026-11-27 | West Virginia Mountaineers at Utah Utes | total | 65.5 | over | 50.0 | 50.0 | loss | -1.00 | no_prediction |  | n/a |  |  | NO_PREDICTION |
| 2026-11-27 | Nebraska Cornhuskers at Iowa Hawkeyes | moneyline |  | home | 72.5 | 64.0 | loss | -1.00 | pass |  | 61.6 |  | +0.00 | FABLE_PASS |
| 2026-11-27 | Tulsa Golden Hurricane at UTSA Roadrunners | moneyline |  | away | 52.3 | 51.9 | loss | -1.00 | opp | home | 42.6 | win | +1.06 | OPPOSITE_PRICED |
| 2026-11-27 | Tulsa Golden Hurricane at UTSA Roadrunners | spread | -1.5 | away | 49.6 | 49.5 | win | +1.02 | opp | home | 40.2 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-27 | Air Force Falcons at New Mexico Lobos | moneyline |  | away | 39.7 | 28.0 | loss | -1.00 | pass |  | 28.9 |  | +0.00 | FABLE_PASS |
| 2026-11-27 | Air Force Falcons at New Mexico Lobos | spread | 7.5 | away | 56.8 | 51.5 | loss | -1.00 | opp | home | 45.4 | win | +1.04 | OPPOSITE_PRICED |
| 2026-11-27 | Buffalo Bulls at Akron Zips | moneyline |  | home | 31.4 | 27.5 | win | +2.64 | pass |  | 43.9 |  | +0.00 | FABLE_PASS |
| 2026-11-27 | Buffalo Bulls at Akron Zips | total | 50.5 | under | 51.5 | 51.0 | win | +0.96 | opp | over | 38.0 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-27 | Toledo Rockets at Ohio Bobcats | moneyline |  | away | 57.9 | 60.5 | win | +0.65 | pass |  | 59.8 |  | +0.00 | FABLE_PASS |
| 2026-11-27 | Toledo Rockets at Ohio Bobcats | spread | 3.5 | home | 53.4 | 51.9 | win | +0.93 | opp | away | 47.6 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-27 | App State Mountaineers at South Alabama Jaguars | moneyline |  | home | 66.6 | 58.5 | win | +0.71 | pass |  | 54.2 |  | +0.00 | FABLE_PASS |
| 2026-11-27 | App State Mountaineers at South Alabama Jaguars | spread | -2.5 | home | 62.0 | 54.5 | win | +0.83 | opp | away | 49.2 | loss | -1.00 | OPPOSITE_PRICED |
| 2026-11-27 | App State Mountaineers at South Alabama Jaguars | total | 57.5 | under | 54.5 | 51.9 | win | +0.93 | opp | over | 49.3 | loss | -1.00 | OPPOSITE_PRICED |


## 6. Accuracy against production's logged projections and on all 2026 games

NOT EVALUATED (KeyError: 'all_games')

## 7. 2026 confirmation of the 2025 verdicts

NOT EVALUATED (KeyError: 'all_games')

## 8. Input coverage and fallbacks

Cohort: 929 dedup rows of 1229 pinned flat rows; join audit {'joined': 1229}.

| status | rows | meaning |
|---|---|---|
| FULL | 712 | lag closes complete, v5 raw present: I12M margin and I1T total |
| NO_V5_MARGIN_BASE | 149 | NO_CALL_V5_RAW_MISSING: base margin, I1T total |
| LAG_GAP_BASE | 65 | NO_CALL_LAG_CLOSE_NOT_ON_DISK: base margin and total |
| NO_BASE_PREDICTION | 3 | no prediction: excluded from every pick cell |

Reason codes: {'NO_BASE_PREDICTION': 3, 'NO_CALL_LAG_CLOSE_NOT_ON_DISK': 65, 'NO_CALL_V5_RAW_MISSING': 149, 'full_inputs': 712}
2026 loads: {'base_rows_2026': 837, 'closes_2026': 747, 'closes_audit': {'synthetic': True}, 'final_games_with_outcomes': 837, 'v5_rows_2026': 764, 'v5_skipped_non_finite': 0}

## 9. 2025 reconstruction comparison (assumed 50 cent price)

NOT EVALUATED (KeyError: 'descriptive_2025')

## 10. Descriptive breakdowns

### Market and provenance cells at 0% (production flat 1u vs Fable)

| cell | production bets | production PnL u | Fable bets | Fable PnL u | Fable win rate |
|---|---|---|---|---|---|
| flat / ALL_dedup / ALL / ALL | 929 | -60.50 | 580 | -36.28 | 50.9% |
| flat / ALL_dedup / ALL / archived_two_sided_bbo | 439 | +29.88 | 344 | +0.05 | 52.7% |
| flat / ALL_dedup / ALL / espn_consensus | 3 | +1.04 | 2 | +0.95 | 100.0% |
| flat / ALL_dedup / ALL / executable_quote_not_checked | 3 | -3.00 | 0 | +0.00 | n/a |
| flat / ALL_dedup / ALL / executable_quote_snapshot_unrecovered | 6 | -0.91 | 4 | -0.93 | 50.0% |
| flat / ALL_dedup / ALL / indicative_slate | 478 | -87.51 | 230 | -36.35 | 48.0% |
| flat / ALL_dedup / moneyline / ALL | 343 | -10.04 | 151 | -42.56 | 48.3% |
| flat / ALL_dedup / spread / ALL | 292 | -56.98 | 189 | -0.08 | 50.8% |
| flat / ALL_dedup / total / ALL | 294 | +6.51 | 240 | +6.36 | 52.5% |

### I1 PIT-clean sensitivity (no v5 input; I1M was KILLED in 2025), pooled

| thr | bets | W-L-P | win rate | ROI | PnL (u) |
|---|---|---|---|---|---|
| 0% | 545 | 281-256-8 | 52.3% | -1.8% | -9.97 |
| 3.5% | 364 | 189-169-6 | 52.8% | 1.8% | +6.45 |
| 5% | 290 | 154-131-5 | 54.0% | 4.8% | +13.96 |

### Production restricted to logged edge at or above the threshold (flat 1u)

| logged edge >= | bets | W-L-P | win rate | ROI | PnL (u) |
|---|---|---|---|---|---|
| 0% | 634 | 312-313-9 | 49.9% | 6.7% | +42.57 |
| 3.5% | 401 | 203-195-3 | 51.0% | 3.2% | +12.64 |
| 5% | 351 | 176-172-3 | 50.6% | 2.6% | +9.17 |


## 11. Leak tests, PIT and line-source parity

- Point-in-time: a game's lagged term uses only ESPN closes of earlier final games of the same team admitted at the row's own decision time (strictly earlier ET date, kickoff + 5 h <= T_row), through forward_core.forward_closes (fetched at or after kickoff + 5 h). Tests with mutation proofs show a game's own close and every later close never move its term.
- The v5 replay admits games that kicked off strictly before the target, which is later than T_row, and was run on 2026-11-21 with the then-current code. It differs from what production logged live (aggregate below). It is kept because the coefficients were fitted on it.
- Line source: the coefficients were fitted on ESPN consensus closes; the 2026 closes are the same file family, fetched on 2026-11-15 after the fact; ledger prices are Polymarket or ESPN consensus quotes. Serving parity: RISK_OPEN_UNTESTED.
- pinned outcome-free facts (replay vs live v5, parity checks): NOT EVALUATED (no pinned facts in this result)

## 12. Disclosures

NOT EVALUATED (KeyError: 'disclosures')

## 13. Consistency checks

NOT EVALUATED (KeyError: 'consistency')

## 14. Game-by-game table

CSV: `outputs/ncaaf/model_261128/fable_2026_261129/rehearsal_game_by_game.csv` with 929 rows (one per cohort game-market dedup row).

Columns: et_date, kickoff_utc, event_id, home, away, market, line, provenance, ask_opp_cents, prod_model, prod_selection, prod_prob_pct, prod_ask_cents, prod_result, prod_pnl_flat_u, prod_pnl_as_logged_u, base_side_t0, base_prob_pct, base_pnl_t0_u, fable_status, fable_margin, fable_total, x_m, x_t, v5_raw_margin, fable_prob_pct, fable_side_t0, fable_selection_t0, fable_ask_cents_t0, fable_result_t0, fable_pnl_u_t0, flag_t0, fable_side_t3_5, fable_selection_t3_5, fable_ask_cents_t3_5, fable_result_t3_5, fable_pnl_u_t3_5, flag_t3_5, fable_side_t5, fable_selection_t5, fable_ask_cents_t5, fable_result_t5, fable_pnl_u_t5, flag_t5

prices are probability cents (ask_cents), probabilities are percent (prob_pct), units are suffixed _u; prod_* = production as logged, flat 1 u at the logged ask (prod_pnl_as_logged_u is the ledger's own pnl_units); base_* = the base model at 0%; fable_* = the Fable combined model; suffix t0, t3_5, t5 = the 0%, 3.5% and 5% decision rule; flag_* is AGREE, OPPOSITE_PRICED, OPPOSITE_NO_PRICE, FABLE_PASS or NO_PREDICTION; for OPPOSITE_NO_PRICE the fable_result is the complement result with no PnL (no executable opposite price).
