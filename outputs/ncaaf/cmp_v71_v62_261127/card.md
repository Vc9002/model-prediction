# card: v7.1 vs v6.2 (generated)

| Model (A) | margin_abs | margin_rmse | margin_bias | total_abs | total_rmse | total_bias | ml_accuracy_pct | ml_brier | ml_logloss | cover_brier | over_brier | n margin / ml / cover / over |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v71 | 10.901 | 13.497 | 0.679 | 11.573 | 14.286 | -0.397 | 73.770 | 0.185 | 0.543 | 0.268 | 0.264 | 61 / 61 / 56 / 52 |
| v71_V6 |  |  |  |  |  |  | 73.770 | 0.184 | 0.542 | 0.251 | 0.252 |  / 61 / 56 / 52 |
| v62 | 10.000 | 12.724 | -0.721 | 10.893 | 13.409 | 0.762 | 77.049 | 0.163 | 0.502 | 0.244 | 0.247 | 61 / 61 / 56 / 52 |
| v62_aligned | 10.088 | 12.634 | -0.368 | 11.009 | 13.584 | 1.009 | 77.193 | 0.155 | 0.471 | 0.242 | 0.246 | 57 / 57 / 53 / 48 |

## paired v62_minus_v71

| metric | n | estimate | CI game | CI date | CI week | MDE | label |
|---|---|---|---|---|---|---|---|
| margin_abs | 61 | -0.9012 | [-1.7947, 0.0439] k=61 | [-4.2161, -0.7066] k=3 (not usable) | [-1.8764, -0.8508] k=2 (not usable) | 1.7682 | INSUFFICIENT-N |
| margin_sq | 61 | -20.2733 | [-44.7638, 4.7594] k=61 | [-64.1523, 1.6751] k=3 (not usable) | [-20.2736, -20.2674] k=2 (not usable) | 1.7682 | INSUFFICIENT-N |
| total_abs | 61 | -0.6792 | [-1.6133, 0.1940] k=61 | [-0.7361, 0.7819] k=3 (not usable) | [-0.7361, 0.4195] k=2 (not usable) | 1.3669 | INSUFFICIENT-N |
| total_sq | 61 | -24.2867 | [-54.8361, 1.1744] k=61 | [-26.3973, -17.5075] k=3 (not usable) | [-24.3308, -23.4340] k=2 (not usable) | 1.3669 | INSUFFICIENT-N |
| ml_brier | 61 | -0.0222 | [-0.0397, -0.0058] k=61 | [-0.0326, 0.0259] k=3 (not usable) | [-0.0236, 0.0064] k=2 (not usable) | 0.0298 | INSUFFICIENT-N |
| ml_logloss | 61 | -0.0409 | [-0.0873, 0.0089] k=61 | [-0.1040, 0.0578] k=3 (not usable) | [-0.0433, 0.0039] k=2 (not usable) | 0.0298 | INSUFFICIENT-N |
| ml_wrong | 61 | -0.0328 | [-0.0984, 0.0328] k=61 | [-0.0345, 0.0000] k=3 (not usable) | [-0.0345, 0.0000] k=2 (not usable) | 0.0298 | INSUFFICIENT-N |
| cover_brier | 56 | -0.0240 | [-0.0531, 0.0034] k=56 | [-0.1261, -0.0066] k=3 (not usable) | [-0.0465, -0.0228] k=2 (not usable) | 0.0391 | INSUFFICIENT-N |
| over_brier | 52 | -0.0179 | [-0.0450, 0.0078] k=52 | [-0.0194, 0.0125] k=3 (not usable) | [-0.0194, 0.0061] k=2 (not usable) | 0.0380 | INSUFFICIENT-N |

## paired v62_minus_v71_V6

| metric | n | estimate | CI game | CI date | CI week | MDE | label |
|---|---|---|---|---|---|---|---|
| ml_brier | 61 | -0.0212 | [-0.0379, -0.0055] k=61 | [-0.0233, 0.0212] k=3 (not usable) | [-0.0226, 0.0063] k=2 (not usable) | 0.0298 | INSUFFICIENT-N |
| ml_logloss | 61 | -0.0396 | [-0.0821, 0.0036] k=61 | [-0.0776, 0.0479] k=3 (not usable) | [-0.0420, 0.0061] k=2 (not usable) | 0.0298 | INSUFFICIENT-N |
| ml_wrong | 61 | -0.0328 | [-0.0984, 0.0328] k=61 | [-0.0345, 0.0000] k=3 (not usable) | [-0.0345, 0.0000] k=2 (not usable) | 0.0298 | INSUFFICIENT-N |
| cover_brier | 56 | -0.0066 | [-0.0171, 0.0014] k=56 | [-0.0074, 0.0075] k=3 (not usable) | [-0.0074, 0.0064] k=2 (not usable) | 0.0391 | INSUFFICIENT-N |
| over_brier | 52 | -0.0054 | [-0.0116, 0.0009] k=52 | [-0.0060, 0.0148] k=3 (not usable) | [-0.0060, 0.0048] k=2 (not usable) | 0.0380 | INSUFFICIENT-N |

## paired v71_minus_v71_V6

| metric | n | estimate | CI game | CI date | CI week | MDE | label |
|---|---|---|---|---|---|---|---|
| ml_brier | 61 | 0.0010 | [-0.0016, 0.0031] k=61 | [-0.0047, 0.0092] k=3 (not usable) | [-0.0001, 0.0010] k=2 (not usable) | 0.0298 | INSUFFICIENT-N |
| ml_logloss | 61 | 0.0013 | [-0.0083, 0.0090] k=61 | [-0.0099, 0.0264] k=3 (not usable) | [0.0013, 0.0022] k=2 (not usable) | 0.0298 | INSUFFICIENT-N |
| ml_wrong | 61 | 0.0000 | [0.0000, 0.0000] k=61 | [0.0000, 0.0000] k=3 (not usable) | [0.0000, 0.0000] k=2 (not usable) | 0.0298 | INSUFFICIENT-N |
| cover_brier | 56 | 0.0174 | [-0.0102, 0.0460] k=56 | [0.0141, 0.1305] k=3 (not usable) | [0.0154, 0.0529] k=2 (not usable) | 0.0391 | INSUFFICIENT-N |
| over_brier | 52 | 0.0125 | [-0.0115, 0.0382] k=52 | [-0.0126, 0.0214] k=3 (not usable) | [-0.0013, 0.0134] k=2 (not usable) | 0.0380 | INSUFFICIENT-N |

## paired v62_aligned_minus_v71

| metric | n | estimate | CI game | CI date | CI week | MDE | label |
|---|---|---|---|---|---|---|---|
| margin_abs | 57 | -0.9647 | [-1.8691, -0.0846] k=57 | [-4.2161, -0.7066] k=3 (not usable) | [-1.8764, -0.9140] k=2 (not usable) | 1.8292 | INSUFFICIENT-N |
| margin_sq | 57 | -25.6945 | [-50.1024, -2.9666] k=57 | [-64.1523, 1.6751] k=3 (not usable) | [-25.9960, -20.2674] k=2 (not usable) | 1.8292 | INSUFFICIENT-N |
| total_abs | 57 | -0.6978 | [-1.6212, 0.2176] k=57 | [-0.7599, 0.7819] k=3 (not usable) | [-0.7599, 0.4195] k=2 (not usable) | 1.4140 | INSUFFICIENT-N |
| total_sq | 57 | -26.2437 | [-57.6589, 0.3552] k=57 | [-26.3998, -17.5075] k=3 (not usable) | [-26.3998, -23.4340] k=2 (not usable) | 1.4140 | INSUFFICIENT-N |
| ml_brier | 57 | -0.0254 | [-0.0436, -0.0091] k=57 | [-0.0326, 0.0259] k=3 (not usable) | [-0.0272, 0.0064] k=2 (not usable) | 0.0308 | INSUFFICIENT-N |
| ml_logloss | 57 | -0.0583 | [-0.0991, -0.0204] k=57 | [-0.1040, 0.0578] k=3 (not usable) | [-0.0617, 0.0039] k=2 (not usable) | 0.0308 | INSUFFICIENT-N |
| ml_wrong | 57 | -0.0351 | [-0.1053, 0.0351] k=57 | [-0.0370, 0.0000] k=3 (not usable) | [-0.0370, 0.0000] k=2 (not usable) | 0.0308 | INSUFFICIENT-N |
| cover_brier | 53 | -0.0244 | [-0.0515, 0.0012] k=53 | [-0.1261, -0.0066] k=3 (not usable) | [-0.0465, -0.0231] k=2 (not usable) | 0.0402 | INSUFFICIENT-N |
| over_brier | 48 | -0.0269 | [-0.0559, -0.0008] k=48 | [-0.0291, 0.0125] k=3 (not usable) | [-0.0291, 0.0061] k=2 (not usable) | 0.0396 | INSUFFICIENT-N |

## early / late (A)

### early (n 58)
- v71: margin_abs 11.084, margin_rmse 13.715, margin_bias 0.760, total_abs 11.288, total_rmse 13.907, total_bias -0.616, ml_accuracy_pct 74.138, ml_brier 0.184, ml_logloss 0.542, cover_brier 0.266, over_brier 0.265
- v71_V6: ml_accuracy_pct 74.138, ml_brier 0.183, ml_logloss 0.540, cover_brier 0.251, over_brier 0.252
- v62: margin_abs 10.233, margin_rmse 12.955, margin_bias -0.664, total_abs 10.552, total_rmse 13.003, total_bias 0.500, ml_accuracy_pct 77.586, ml_brier 0.161, ml_logloss 0.498, cover_brier 0.243, over_brier 0.246
- v62 minus v71 margin_abs: -0.8508 n 58 [-1.8167, 0.0950] k=58
- v62 minus v71 total_abs: -0.7361 n 58 [-1.6602, 0.1748] k=58
- v62 minus v71 ml_brier: -0.0236 n 58 [-0.0424, -0.0062] k=58
- v62 minus v71 cover_brier: -0.0228 n 53 [-0.0528, 0.0062] k=53
- v62 minus v71 over_brier: -0.0194 n 49 [-0.0486, 0.0081] k=49
### late (n 3)
- v71: margin_abs 7.376, margin_rmse 8.197, margin_bias -0.899, total_abs 17.081, total_rmse 20.257, total_bias 3.836, ml_accuracy_pct 66.667, ml_brier 0.193, ml_logloss 0.568, cover_brier 0.302, over_brier 0.252
- v71_V6: ml_accuracy_pct 66.667, ml_brier 0.194, ml_logloss 0.566, cover_brier 0.249, over_brier 0.254
- v62: margin_abs 5.500, margin_rmse 6.850, margin_bias -1.833, total_abs 17.500, total_rmse 19.670, total_bias 5.833, ml_accuracy_pct 66.667, ml_brier 0.200, ml_logloss 0.572, cover_brier 0.255, over_brier 0.259
- v62 minus v71 margin_abs: -1.8764 n 3 [-4.2161, 0.4136] k=3 (not usable)
- v62 minus v71 total_abs: 0.4195 n 3 [-2.3669, 3.9308] k=3 (not usable)
- v62 minus v71 ml_brier: 0.0064 n 3 [-0.0326, 0.0337] k=3 (not usable)
- v62 minus v71 cover_brier: -0.0465 n 3 [-0.1261, 0.0212] k=3 (not usable)
- v62 minus v71 over_brier: 0.0061 n 3 [-0.0618, 0.0867] k=3 (not usable)

## calibration (A)

- ml v71: 0.0-0.1 n1 pred 5.5% real 0.0%; 0.1-0.2 n1 pred 13.1% real 0.0%; 0.2-0.3 n7 pred 25.8% real 57.1%; 0.3-0.4 n11 pred 36.7% real 18.2%; 0.4-0.5 n8 pred 44.5% real 62.5%; 0.5-0.6 n3 pred 53.5% real 100.0%; 0.6-0.7 n7 pred 63.4% real 71.4%; 0.7-0.8 n9 pred 74.2% real 88.9%; 0.8-0.9 n7 pred 86.2% real 71.4%; 0.9-1.0 n7 pred 96.9% real 100.0%
- ml v71_V6: 0.0-0.1 n1 pred 5.7% real 0.0%; 0.1-0.2 n1 pred 13.2% real 0.0%; 0.2-0.3 n7 pred 25.8% real 57.1%; 0.3-0.4 n9 pred 36.1% real 22.2%; 0.4-0.5 n10 pred 44.0% real 50.0%; 0.5-0.6 n3 pred 54.4% real 100.0%; 0.6-0.7 n7 pred 64.8% real 71.4%; 0.7-0.8 n7 pred 74.7% real 85.7%; 0.8-0.9 n7 pred 85.6% real 85.7%; 0.9-1.0 n9 pred 96.1% real 88.9%
- ml v62: 0.0-0.1 n1 pred 9.1% real 0.0%; 0.1-0.2 n1 pred 16.4% real 0.0%; 0.2-0.3 n5 pred 26.0% real 20.0%; 0.3-0.4 n10 pred 34.8% real 20.0%; 0.4-0.5 n9 pred 45.2% real 66.7%; 0.5-0.6 n4 pred 54.5% real 100.0%; 0.6-0.7 n5 pred 65.7% real 60.0%; 0.7-0.8 n5 pred 75.6% real 80.0%; 0.8-0.9 n13 pred 85.0% real 92.3%; 0.9-1.0 n8 pred 96.5% real 87.5%
- cover v71: 0.0-0.1 n1 pred 8.2% real 0.0%; 0.2-0.3 n1 pred 28.6% real 100.0%; 0.3-0.4 n13 pred 35.1% real 61.5%; 0.4-0.5 n19 pred 45.3% real 36.8%; 0.5-0.6 n18 pred 54.1% real 72.2%; 0.6-0.7 n3 pred 65.0% real 0.0%; 0.7-0.8 n1 pred 75.2% real 0.0%
- cover v71_V6: 0.4-0.5 n55 pred 49.1% real 52.7%; 0.5-0.6 n1 pred 50.2% real 0.0%
- cover v62: 0.0-0.1 n1 pred 6.6% real 0.0%; 0.4-0.5 n20 pred 49.4% real 55.0%; 0.5-0.6 n35 pred 51.0% real 51.4%
- over v71: 0.1-0.2 n2 pred 16.2% real 50.0%; 0.3-0.4 n2 pred 35.5% real 100.0%; 0.4-0.5 n15 pred 47.5% real 46.7%; 0.5-0.6 n27 pred 55.5% real 51.9%; 0.6-0.7 n6 pred 64.1% real 50.0%
- over v71_V6: 0.4-0.5 n52 pred 48.6% real 51.9%
- over v62: 0.4-0.5 n13 pred 47.5% real 38.5%; 0.5-0.6 n39 pred 50.4% real 56.4%

shuffle: OK (0.00)

## v7.1 own set

plumbing: {'status': 'OK', 'values_mine_vs_ref': {'margin_abs': (12.928198892136116, 12.928198892136116), 'margin_rmse': (16.159198554658065, 16.159198554658065), 'total_abs': (12.897840470122691, 12.897840470122691), 'ml_brier': (0.161807463395994, 0.161807463395994), 'cover_brier': (0.266403757655604, 0.266403757655604), 'over_brier': (0.261390396502582, 0.261390396502582)}}

- all (n 826) v71: margin_abs 12.765, margin_rmse 15.968, margin_bias -1.362, total_abs 12.787, total_rmse 15.782, total_bias -0.290, ml_accuracy_pct 74.455, ml_brier 0.163, ml_logloss 0.488, cover_brier 0.267, over_brier 0.261
- all (n 826) v71_V6: ml_accuracy_pct 74.455, ml_brier 0.164, ml_logloss 0.491, cover_brier 0.250, over_brier 0.250
- walk (n 764) v71: margin_abs 12.928, margin_rmse 16.159, margin_bias -1.530, total_abs 12.898, total_rmse 15.905, total_bias -0.278, ml_accuracy_pct 74.476, ml_brier 0.162, ml_logloss 0.484, cover_brier 0.266, over_brier 0.261
- walk (n 764) v71_V6: ml_accuracy_pct 74.476, ml_brier 0.162, ml_logloss 0.488, cover_brier 0.250, over_brier 0.250
- w3 (n 62) v71: margin_abs 10.759, margin_rmse 13.390, margin_bias 0.702, total_abs 11.422, total_rmse 14.173, total_bias -0.427, ml_accuracy_pct 74.194, ml_brier 0.183, ml_logloss 0.539, cover_brier 0.270, over_brier 0.262
- w3 (n 62) v71_V6: ml_accuracy_pct 74.194, ml_brier 0.182, ml_logloss 0.538, cover_brier 0.251, over_brier 0.252
- early (n 449) v71: margin_abs 13.088, margin_rmse 16.356, margin_bias -2.371, total_abs 12.405, total_rmse 15.425, total_bias 0.567, ml_accuracy_pct 80.846, ml_brier 0.130, ml_logloss 0.404, cover_brier 0.272, over_brier 0.259
- early (n 449) v71_V6: ml_accuracy_pct 81.292, ml_brier 0.131, ml_logloss 0.409, cover_brier 0.250, over_brier 0.251
- late (n 377) v71: margin_abs 12.381, margin_rmse 15.493, margin_bias -0.161, total_abs 13.242, total_rmse 16.196, total_bias -1.310, ml_accuracy_pct 66.844, ml_brier 0.203, ml_logloss 0.588, cover_brier 0.260, over_brier 0.264
- late (n 377) v71_V6: ml_accuracy_pct 66.313, ml_brier 0.203, ml_logloss 0.590, cover_brier 0.250, over_brier 0.249

## PnL

| set | rule | market | part | n | W-L-P | units net | ROI net % | CI game | ROI MDE |
|---|---|---|---|---|---|---|---|---|---|
| A_aligned | v71 | moneyline | all | 38 | 11-27-0 | +10.84 | +28.5 | [-60.4, 163.9] | 166.2 |
| A_aligned | v71 | moneyline | early | 36 | 10-26-0 | +9.77 | +27.1 | [-64.7, 164.6] | 174.7 |
| A_aligned | v71 | moneyline | late | 2 | 1-1-0 | +1.08 | +53.9 | [-100.0, 207.7] | 431.0 |
| A_aligned | v71 | spread | all | 40 | 22-18-0 | +2.45 | +6.1 | [-23.5, 35.3] | 43.1 |
| A_aligned | v71 | spread | early | 37 | 21-16-0 | +3.52 | +9.5 | [-21.8, 40.0] | 44.7 |
| A_aligned | v71 | spread | late | 3 | 1-2-0 | -1.07 | -35.6 | [-100.0, 93.2] | 180.5 |
| A_aligned | v71 | total | all | 39 | 19-20-0 | -2.57 | -6.6 | [-36.2, 22.8] | 43.6 |
| A_aligned | v71 | total | early | 37 | 18-19-0 | -2.51 | -6.8 | [-37.7, 24.3] | 44.7 |
| A_aligned | v71 | total | late | 2 | 1-1-0 | -0.07 | -3.4 | [-100.0, 93.2] | 270.7 |
| A_aligned | v71 | all | all | 117 | 52-65-0 | +10.72 | +9.2 | [-27.0, 57.9] | 57.4 |
| A_aligned | v71 | all | early | 110 | 49-61-0 | +10.78 | +9.8 | [-27.6, 60.7] | 60.5 |
| A_aligned | v71 | all | late | 7 | 3-4-0 | -0.06 | -0.8 | [-100.0, 131.4] | 137.1 |
| A_aligned | v71_V6 | moneyline | all | 39 | 15-24-0 | +16.40 | +42.0 | [-46.5, 170.1] | 161.2 |
| A_aligned | v71_V6 | moneyline | early | 36 | 13-23-0 | +14.86 | +41.3 | [-51.8, 181.1] | 173.9 |
| A_aligned | v71_V6 | moneyline | late | 3 | 2-1-0 | +1.54 | +51.2 | [-100.0, 207.7] | 249.0 |
| A_aligned | v71_V6 | spread | all | 15 | 7-8-0 | -0.82 | -5.5 | [-59.4, 47.7] | 75.7 |
| A_aligned | v71_V6 | spread | early | 15 | 7-8-0 | -0.82 | -5.5 | [-59.4, 47.7] | 75.7 |
| A_aligned | v71_V6 | spread | late | 0 | | | | | |
| A_aligned | v71_V6 | total | all | 5 | 2-3-0 | -1.13 | -22.7 | [-100.0, 56.1] | 132.7 |
| A_aligned | v71_V6 | total | early | 5 | 2-3-0 | -1.13 | -22.7 | [-100.0, 56.1] | 132.7 |
| A_aligned | v71_V6 | total | late | 0 | | | | | |
| A_aligned | v71_V6 | all | all | 59 | 24-35-0 | +14.44 | +24.5 | [-33.1, 104.7] | 108.6 |
| A_aligned | v71_V6 | all | early | 56 | 22-34-0 | +12.91 | +23.1 | [-38.2, 108.2] | 113.9 |
| A_aligned | v71_V6 | all | late | 3 | 2-1-0 | +1.54 | +51.2 | [-100.0, 207.7] | 249.0 |
| A_aligned | v62 | moneyline | all | 25 | 8-17-0 | -0.83 | -3.3 | [-67.1, 79.4] | 105.6 |
| A_aligned | v62 | moneyline | early | 23 | 7-16-0 | -1.91 | -8.3 | [-72.8, 83.8] | 111.3 |
| A_aligned | v62 | moneyline | late | 2 | 1-1-0 | +1.08 | +53.9 | [-100.0, 207.7] | 431.0 |
| A_aligned | v62 | spread | all | 4 | 3-1-0 | +1.87 | +46.9 | [-51.7, 99.1] | 137.3 |
| A_aligned | v62 | spread | early | 4 | 3-1-0 | +1.87 | +46.9 | [-51.7, 99.1] | 137.3 |
| A_aligned | v62 | spread | late | 0 | | | | | |
| A_aligned | v62 | total | all | 4 | 1-3-0 | -1.99 | -49.7 | [-100.0, 50.8] | 140.8 |
| A_aligned | v62 | total | early | 4 | 1-3-0 | -1.99 | -49.7 | [-100.0, 50.8] | 140.8 |
| A_aligned | v62 | total | late | 0 | | | | | |
| A_aligned | v62 | all | all | 33 | 12-21-0 | -0.95 | -2.9 | [-60.0, 63.4] | 83.1 |
| A_aligned | v62 | all | early | 31 | 11-20-0 | -2.03 | -6.5 | [-66.5, 63.2] | 86.0 |
| A_aligned | v62 | all | late | 2 | 1-1-0 | +1.08 | +53.9 | [-100.0, 207.7] | 431.0 |
| A_lookahead | v71 | moneyline | all | 45 | 15-30-0 | +9.22 | +20.5 | [-54.4, 131.9] | 140.8 |
| A_lookahead | v71 | moneyline | early | 43 | 14-29-0 | +8.15 | +18.9 | [-58.3, 132.7] | 146.6 |
| A_lookahead | v71 | moneyline | late | 2 | 1-1-0 | +1.08 | +53.9 | [-100.0, 207.7] | 431.0 |
| A_lookahead | v71 | spread | all | 45 | 25-20-0 | +3.32 | +7.4 | [-20.0, 36.7] | 40.6 |
| A_lookahead | v71 | spread | early | 42 | 24-18-0 | +4.39 | +10.4 | [-18.2, 38.7] | 41.9 |
| A_lookahead | v71 | spread | late | 3 | 1-2-0 | -1.07 | -35.6 | [-100.0, 93.2] | 180.5 |
| A_lookahead | v71 | total | all | 44 | 20-24-0 | -5.64 | -12.8 | [-39.2, 13.7] | 40.8 |
| A_lookahead | v71 | total | early | 42 | 19-23-0 | -5.57 | -13.3 | [-40.7, 14.3] | 41.8 |
| A_lookahead | v71 | total | late | 2 | 1-1-0 | -0.07 | -3.4 | [-100.0, 93.2] | 270.7 |
| A_lookahead | v71 | all | all | 134 | 60-74-0 | +6.90 | +5.1 | [-28.5, 48.1] | 50.7 |
| A_lookahead | v71 | all | early | 127 | 57-70-0 | +6.96 | +5.5 | [-29.0, 49.2] | 53.1 |
| A_lookahead | v71 | all | late | 7 | 3-4-0 | -0.06 | -0.8 | [-100.0, 131.4] | 137.1 |
| A_lookahead | v71_V6 | moneyline | all | 47 | 20-27-0 | +14.88 | +31.7 | [-42.1, 141.4] | 134.3 |
| A_lookahead | v71_V6 | moneyline | early | 44 | 18-26-0 | +13.34 | +30.3 | [-47.2, 142.0] | 142.8 |
| A_lookahead | v71_V6 | moneyline | late | 3 | 2-1-0 | +1.54 | +51.2 | [-100.0, 207.7] | 249.0 |
| A_lookahead | v71_V6 | spread | all | 17 | 8-9-0 | -0.79 | -4.6 | [-52.3, 43.0] | 70.9 |
| A_lookahead | v71_V6 | spread | early | 17 | 8-9-0 | -0.79 | -4.6 | [-52.3, 43.0] | 70.9 |
| A_lookahead | v71_V6 | spread | late | 0 | | | | | |
| A_lookahead | v71_V6 | total | all | 6 | 2-4-0 | -2.13 | -35.6 | [-100.0, 30.1] | 114.2 |
| A_lookahead | v71_V6 | total | early | 6 | 2-4-0 | -2.13 | -35.6 | [-100.0, 30.1] | 114.2 |
| A_lookahead | v71_V6 | total | late | 0 | | | | | |
| A_lookahead | v71_V6 | all | all | 70 | 30-40-0 | +11.95 | +17.1 | [-34.3, 88.1] | 92.1 |
| A_lookahead | v71_V6 | all | early | 67 | 28-39-0 | +10.42 | +15.5 | [-37.1, 87.8] | 95.8 |
| A_lookahead | v71_V6 | all | late | 3 | 2-1-0 | +1.54 | +51.2 | [-100.0, 207.7] | 249.0 |
| A_lookahead | v62 | moneyline | all | 26 | 8-18-0 | -1.81 | -7.0 | [-66.6, 72.9] | 102.0 |
| A_lookahead | v62 | moneyline | early | 24 | 7-17-0 | -2.89 | -12.0 | [-74.2, 67.8] | 107.1 |
| A_lookahead | v62 | moneyline | late | 2 | 1-1-0 | +1.08 | +53.9 | [-100.0, 207.7] | 431.0 |
| A_lookahead | v62 | spread | all | 10 | 8-2-0 | +5.39 | +53.9 | [-2.9, 94.1] | 72.1 |
| A_lookahead | v62 | spread | early | 10 | 8-2-0 | +5.39 | +53.9 | [-2.9, 94.1] | 72.1 |
| A_lookahead | v62 | spread | late | 0 | | | | | |
| A_lookahead | v62 | total | all | 9 | 6-3-0 | +2.64 | +29.3 | [-35.5, 92.0] | 90.6 |
| A_lookahead | v62 | total | early | 9 | 6-3-0 | +2.64 | +29.3 | [-35.5, 92.0] | 90.6 |
| A_lookahead | v62 | total | late | 0 | | | | | |
| A_lookahead | v62 | all | all | 45 | 22-23-0 | +6.21 | +13.8 | [-29.0, 62.5] | 63.8 |
| A_lookahead | v62 | all | early | 43 | 21-22-0 | +5.13 | +11.9 | [-31.1, 60.1] | 65.1 |
| A_lookahead | v62 | all | late | 2 | 1-1-0 | +1.08 | +53.9 | [-100.0, 207.7] | 431.0 |
| B_v71 | v71 | moneyline | all | 66 | 23-43-0 | +6.32 | +9.6 | [-45.6, 86.6] | 98.0 |
| B_v71 | v71 | moneyline | early | 0 | | | | | |
| B_v71 | v71 | moneyline | late | 66 | 23-43-0 | +6.32 | +9.6 | [-45.6, 86.6] | 98.0 |
| B_v71 | v71 | spread | all | 78 | 35-43-0 | -10.38 | -13.3 | [-33.9, 9.0] | 30.7 |
| B_v71 | v71 | spread | early | 0 | | | | | |
| B_v71 | v71 | spread | late | 78 | 35-43-0 | -10.38 | -13.3 | [-33.9, 9.0] | 30.7 |
| B_v71 | v71 | total | all | 74 | 30-44-0 | -16.46 | -22.2 | [-43.0, -1.2] | 30.9 |
| B_v71 | v71 | total | early | 0 | | | | | |
| B_v71 | v71 | total | late | 74 | 30-44-0 | -16.46 | -22.2 | [-43.0, -1.2] | 30.9 |
| B_v71 | v71 | all | all | 218 | 88-130-0 | -20.52 | -9.4 | [-32.5, 19.3] | 33.3 |
| B_v71 | v71 | all | early | 0 | | | | | |
| B_v71 | v71 | all | late | 218 | 88-130-0 | -20.52 | -9.4 | [-32.5, 19.3] | 33.3 |
| B_v71 | v71_V6 | moneyline | all | 76 | 34-42-0 | +11.84 | +15.6 | [-33.2, 81.2] | 85.1 |
| B_v71 | v71_V6 | moneyline | early | 0 | | | | | |
| B_v71 | v71_V6 | moneyline | late | 76 | 34-42-0 | +11.84 | +15.6 | [-33.2, 81.2] | 85.1 |
| B_v71 | v71_V6 | spread | all | 29 | 13-16-0 | -2.57 | -8.9 | [-44.2, 27.0] | 53.6 |
| B_v71 | v71_V6 | spread | early | 0 | | | | | |
| B_v71 | v71_V6 | spread | late | 29 | 13-16-0 | -2.57 | -8.9 | [-44.2, 27.0] | 53.6 |
| B_v71 | v71_V6 | total | all | 12 | 3-9-0 | -6.16 | -51.4 | [-100.0, -2.1] | 71.2 |
| B_v71 | v71_V6 | total | early | 0 | | | | | |
| B_v71 | v71_V6 | total | late | 12 | 3-9-0 | -6.16 | -51.4 | [-100.0, -2.1] | 71.2 |
| B_v71 | v71_V6 | all | all | 117 | 50-67-0 | +3.11 | +2.7 | [-30.9, 44.9] | 57.4 |
| B_v71 | v71_V6 | all | early | 0 | | | | | |
| B_v71 | v71_V6 | all | late | 117 | 50-67-0 | +3.11 | +2.7 | [-30.9, 44.9] | 57.4 |
| served_cfb-structural-v6.2 | as served | moneyline | all | 62 | 19-43-0 | +5.28 | +8.5 | [-49.3, 92.7] | 104.7 |
| served_cfb-structural-v6.2 | as served | moneyline | early | 59 | 18-41-0 | +5.20 | +8.8 | [-52.3, 98.5] | 109.4 |
| served_cfb-structural-v6.2 | as served | moneyline | late | 3 | 1-2-0 | +0.08 | +2.6 | [-100.0, 207.7] | 287.4 |
| served_cfb-structural-v6.2 | as served | spread | all | 68 | 33-35-0 | -3.71 | -5.5 | [-23.9, 12.7] | 33.4 |
| served_cfb-structural-v6.2 | as served | spread | early | 63 | 30-33-0 | -4.68 | -7.4 | [-26.8, 12.4] | 34.6 |
| served_cfb-structural-v6.2 | as served | spread | late | 5 | 3-2-0 | +0.97 | +19.4 | [-1.5, 97.0] | 136.6 |
| served_cfb-structural-v6.2 | as served | total | all | 63 | 36-27-0 | +6.22 | +9.9 | [-9.8, 28.5] | 33.9 |
| served_cfb-structural-v6.2 | as served | total | early | 60 | 35-25-0 | +7.29 | +12.1 | [-7.1, 32.3] | 34.6 |
| served_cfb-structural-v6.2 | as served | total | late | 3 | 1-2-0 | -1.07 | -35.6 | [-100.0, 93.2] | 180.5 |
| served_cfb-structural-v6.2 | as served | all | all | 193 | 88-105-0 | +7.78 | +4.0 | [-17.6, 32.3] | 37.1 |
| served_cfb-structural-v6.2 | as served | all | early | 182 | 83-99-0 | +7.80 | +4.3 | [-18.5, 34.3] | 38.9 |
| served_cfb-structural-v6.2 | as served | all | late | 11 | 5-6-0 | -0.02 | -0.2 | [-49.2, 74.5] | 100.4 |
| served_cfb-structural-v7.1 | as served | moneyline | all | 3 | 2-1-0 | +1.54 | +51.2 | [-100.0, 207.7] | 249.0 |
| served_cfb-structural-v7.1 | as served | moneyline | early | 0 | | | | | |
| served_cfb-structural-v7.1 | as served | moneyline | late | 3 | 2-1-0 | +1.54 | +51.2 | [-100.0, 207.7] | 249.0 |
| served_cfb-structural-v7.1 | as served | spread | all | 4 | 1-3-0 | -2.07 | -51.7 | [-100.0, -3.4] | 135.3 |
| served_cfb-structural-v7.1 | as served | spread | early | 0 | | | | | |
| served_cfb-structural-v7.1 | as served | spread | late | 4 | 1-3-0 | -2.07 | -51.7 | [-100.0, -3.4] | 135.3 |
| served_cfb-structural-v7.1 | as served | total | all | 3 | 1-2-0 | -1.07 | -35.6 | [-100.0, 93.2] | 180.5 |
| served_cfb-structural-v7.1 | as served | total | early | 0 | | | | | |
| served_cfb-structural-v7.1 | as served | total | late | 3 | 1-2-0 | -1.07 | -35.6 | [-100.0, 93.2] | 180.5 |
| served_cfb-structural-v7.1 | as served | all | all | 10 | 4-6-0 | -1.60 | -16.0 | [-100.0, 73.5] | 102.3 |
| served_cfb-structural-v7.1 | as served | all | early | 0 | | | | | |
| served_cfb-structural-v7.1 | as served | all | late | 10 | 4-6-0 | -1.60 | -16.0 | [-100.0, 73.5] | 102.3 |

## paired PnL v7.1 minus v6.2

- A_aligned paired_v71_minus_v62|moneyline: {"both": {"n": 15, "units_A": 1.3179173535081092, "units_B": 1.3179173535081092, "units_B_minus_A": 0.0}, "only_A": {"n": 10, "units": -2.1518813799028766}, "only_B": {"n": 23, "units": 9.525146149697125}, "per_key_B_minus_A": {"units_total": 11.677027529600004, "mean": 0.1644651764732395, "ci95_week": [0.0, 0.17964657737846157], "n_keys": 71}}
- A_aligned paired_v71_minus_v62|spread: {"both": {"n": 2, "units_A": -0.06763285024154575, "units_B": -0.06763285024154575, "units_B_minus_A": 0.0}, "only_A": {"n": 2, "units": 1.942530535838475}, "only_B": {"n": 38, "units": 2.5224837686821893}, "per_key_B_minus_A": {"units_total": 0.5799532328437145, "mean": 0.006236056267136715, "ci95_week": [-0.17793880837359097, 0.0189377710699455], "n_keys": 93}}
- A_aligned paired_v71_minus_v62|total: {"both": {"n": 1, "units_A": -1.0, "units_B": -1.0, "units_B_minus_A": 0.0}, "only_A": {"n": 3, "units": -0.9898366139199792}, "only_B": {"n": 38, "units": -1.5748913527969939}, "per_key_B_minus_A": {"units_total": -0.5850547388770146, "mean": -0.006429172954692469, "ci95_week": [-0.01352657004830915, -0.0060165335887845195], "n_keys": 91}}
- A_aligned paired_v71_minus_v62|all: {"both": {"n": 18, "units_A": 0.2502845032665635, "units_B": 0.2502845032665635, "units_B_minus_A": 0.0}, "only_A": {"n": 15, "units": -1.1991874579843809}, "only_B": {"n": 99, "units": 10.472738565582322}, "per_key_B_minus_A": {"units_total": 11.671926023566698, "mean": 0.045772258915947835, "ci95_week": [-0.0667803353225348, 0.053811729932982326], "n_keys": 255}}
- A_lookahead paired_v71_minus_v62|moneyline: {"both": {"n": 15, "units_A": 1.307385514824049, "units_B": 1.307385514824049, "units_B_minus_A": 0.0}, "only_A": {"n": 11, "units": -3.120780906639198}, "only_B": {"n": 30, "units": 7.916374389631276}, "per_key_B_minus_A": {"units_total": 11.03715529627047, "mean": 0.10125830547037128, "ci95_week": [0.0, 0.10715684753660658], "n_keys": 109}}
- A_lookahead paired_v71_minus_v62|spread: {"both": {"n": 6, "units_A": 1.7419997423926878, "units_B": 1.7419997423926878, "units_B_minus_A": 0.0}, "only_A": {"n": 4, "units": 3.6465592134337568}, "only_B": {"n": 39, "units": 1.5761865638487156}, "per_key_B_minus_A": {"units_total": -2.0703726495850416, "mean": -0.020297771074363154, "ci95_week": [-0.17793880837359097, -0.01044520624316144], "n_keys": 102}}
- A_lookahead paired_v71_minus_v62|total: {"both": {"n": 2, "units_A": -0.06763285024154575, "units_B": -0.06763285024154575, "units_B_minus_A": 0.0}, "only_A": {"n": 7, "units": 2.704520572811763}, "only_B": {"n": 42, "units": -5.573395369498489}, "per_key_B_minus_A": {"units_total": -8.277915942310255, "mean": -0.08195956378525004, "ci95_week": [-0.08552378220904903, -0.01352657004830915], "n_keys": 101}}
- A_lookahead paired_v71_minus_v62|all: {"both": {"n": 23, "units_A": 2.981752406975191, "units_B": 2.981752406975191, "units_B_minus_A": 0.0}, "only_A": {"n": 22, "units": 3.230298879606322}, "only_B": {"n": 111, "units": 3.919165583981502}, "per_key_B_minus_A": {"units_total": 0.6888667043751795, "mean": 0.002207906103766601, "ci95_week": [-0.0667803353225348, 0.006183499677485669], "n_keys": 312}}
