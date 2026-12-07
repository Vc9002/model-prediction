# NFL anchored-form check (script 07)

Served form: anchored = line + k * (model - line). k is the least-squares slope of (actual - line) on (model - line) over earlier seasons' walk-forward predictions (2018 to s-1 for season s); sigma is the residual RMS of the anchored mean on the same earlier seasons. Models are the fixed 06 ones (total: Joint Ridge, no weather, live-style dome flag; spread: Joint Ridge Full). Seasons 2024 and earlier only; 2025-2026 never loaded. Paired bootstrap: 5000 draws, seed 20261206. Negative MAE or Brier difference means the anchored form is better. Cover/over probability is Normal(anchored mean, sigma) for the event actual > line, pushes excluded; the baseline is a flat 50%.

Reading guide: the line is the closing line from the nflverse schedule. This check exists to apply the served-form decision rule, not to frame model quality against the market.

## Evaluation seasons 2021-2024

### Point-error: anchored vs line alone

| Market | N | Anchored MAE | Line MAE | Model-alone MAE | Diff anchored - line [95% CI] | CI excl. 0 | Seasons anchored better | Bias anchored | Bias line | Bias model |
|---|---|---|---|---|---|---|---|---|---|---|
| spread (cover) | 1139 | 9.7896 | 9.7853 | 10.1614 | +0.0043 [-0.0007, +0.0093] | no | 0/4 | -0.555 | -0.554 | -0.565 |
| total (over) | 1139 | 10.2847 | 10.2853 | 10.5106 | -0.0006 [-0.0144, +0.0132] | no | 3/4 | -0.427 | -0.386 | +0.445 |

Per-season MAE and fitted k / sigma:

| Market | Season | N | Anchored MAE | Line MAE | Diff | k | sigma |
|---|---|---|---|---|---|---|---|
| spread (cover) | 2021 | 285 | 10.6669 | 10.6667 | +0.0002 | -0.004 | 12.92 |
| spread (cover) | 2022 | 284 | 8.7929 | 8.7835 | +0.0095 | -0.040 | 13.09 |
| spread (cover) | 2023 | 285 | 9.9864 | 9.9842 | +0.0022 | 0.009 | 12.77 |
| spread (cover) | 2024 | 285 | 9.7087 | 9.7035 | +0.0052 | -0.040 | 12.84 |
| total (over) | 2021 | 285 | 10.8056 | 10.8070 | -0.0015 | -0.126 | 13.37 |
| total (over) | 2022 | 284 | 10.3928 | 10.3979 | -0.0051 | -0.092 | 13.35 |
| total (over) | 2023 | 285 | 10.1737 | 10.1684 | +0.0053 | -0.052 | 13.32 |
| total (over) | 2024 | 285 | 9.7673 | 9.7684 | -0.0012 | 0.013 | 13.28 |

### Cover / over probability: anchored Normal vs flat 50%

| Market | N (non-push) | Anchored Brier | 50% Brier | Brier diff [95% CI] | Anchored log loss | 50% log loss | Log loss diff [95% CI] | CI excl. 0 (Brier / LL) | Calibration slope [95% CI] | Mean abs distance from 50% | Side correct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| spread (cover) | 1107 | 0.25010 | 0.25000 | +0.00010 [-0.00006, +0.00025] | 0.69334 | 0.69315 | +0.00020 [-0.00011, +0.00050] | no / no | -6.548 [-17.996, 4.603] | 0.0016 | 0.4770 |
| total (over) | 1126 | 0.24998 | 0.25000 | -0.00002 [-0.00042, +0.00039] | 0.69311 | 0.69315 | -0.00004 [-0.00084, +0.00078] | no / no | 0.106 [-4.112, 4.131] | 0.0048 | 0.4938 |

Per-season Brier (anchored; the flat 50% baseline is 0.25000 every season):

| Market | Season | N | Brier | Log loss |
|---|---|---|---|---|
| spread (cover) | 2021 | 281 | 0.25000 | 0.69315 |
| spread (cover) | 2022 | 274 | 0.25021 | 0.69356 |
| spread (cover) | 2023 | 271 | 0.25005 | 0.69324 |
| spread (cover) | 2024 | 281 | 0.25013 | 0.69341 |
| total (over) | 2021 | 282 | 0.25000 | 0.69315 |
| total (over) | 2022 | 281 | 0.24986 | 0.69287 |
| total (over) | 2023 | 281 | 0.25010 | 0.69335 |
| total (over) | 2024 | 282 | 0.24996 | 0.69307 |

## Evaluation seasons 2019-2024

Seasons 2019 and 2020 fit k on only one and two prior seasons (267 and 534 games), so their k is noisy; this window is shown because the question asked for it.

### Point-error: anchored vs line alone

| Market | N | Anchored MAE | Line MAE | Model-alone MAE | Diff anchored - line [95% CI] | CI excl. 0 | Seasons anchored better | Bias anchored | Bias line | Bias model |
|---|---|---|---|---|---|---|---|---|---|---|
| spread (cover) | 1675 | 9.8591 | 9.8484 | 10.2303 | +0.0108 [+0.0001, +0.0219] | YES | 0/6 | +0.071 | +0.075 | +0.314 |
| total (over) | 1675 | 10.3734 | 10.3678 | 10.5821 | +0.0056 [-0.0085, +0.0202] | no | 4/6 | -0.569 | -0.551 | -0.186 |

Per-season MAE and fitted k / sigma:

| Market | Season | N | Anchored MAE | Line MAE | Diff | k | sigma |
|---|---|---|---|---|---|---|---|
| spread (cover) | 2019 | 267 | 10.2038 | 10.1760 | +0.0278 | 0.103 | 12.99 |
| spread (cover) | 2020 | 269 | 9.8114 | 9.7900 | +0.0214 | -0.126 | 13.02 |
| spread (cover) | 2021 | 285 | 10.6669 | 10.6667 | +0.0002 | -0.004 | 12.92 |
| spread (cover) | 2022 | 284 | 8.7929 | 8.7835 | +0.0095 | -0.040 | 13.09 |
| spread (cover) | 2023 | 285 | 9.9864 | 9.9842 | +0.0022 | 0.009 | 12.77 |
| spread (cover) | 2024 | 285 | 9.7087 | 9.7035 | +0.0052 | -0.040 | 12.84 |
| total (over) | 2019 | 267 | 10.8245 | 10.7846 | +0.0398 | -0.206 | 13.61 |
| total (over) | 2020 | 269 | 10.3009 | 10.3030 | -0.0020 | -0.039 | 13.52 |
| total (over) | 2021 | 285 | 10.8056 | 10.8070 | -0.0015 | -0.126 | 13.37 |
| total (over) | 2022 | 284 | 10.3928 | 10.3979 | -0.0051 | -0.092 | 13.35 |
| total (over) | 2023 | 285 | 10.1737 | 10.1684 | +0.0053 | -0.052 | 13.32 |
| total (over) | 2024 | 285 | 9.7673 | 9.7684 | -0.0012 | 0.013 | 13.28 |

### Cover / over probability: anchored Normal vs flat 50%

| Market | N (non-push) | Anchored Brier | 50% Brier | Brier diff [95% CI] | Anchored log loss | 50% log loss | Log loss diff [95% CI] | CI excl. 0 (Brier / LL) | Calibration slope [95% CI] | Mean abs distance from 50% | Side correct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| spread (cover) | 1633 | 0.25030 | 0.25000 | +0.00030 [-0.00003, +0.00063] | 0.69375 | 0.69315 | +0.00060 [-0.00007, +0.00126] | no / no | -2.650 [-6.393, 0.786] | 0.0038 | 0.4795 |
| total (over) | 1656 | 0.25018 | 0.25000 | +0.00018 [-0.00025, +0.00061] | 0.69351 | 0.69315 | +0.00037 [-0.00050, +0.00122] | no / no | -0.773 [-3.508, 1.990] | 0.0058 | 0.4988 |

Per-season Brier (anchored; the flat 50% baseline is 0.25000 every season):

| Market | Season | N | Brier | Log loss |
|---|---|---|---|---|
| spread (cover) | 2019 | 257 | 0.25065 | 0.69444 |
| spread (cover) | 2020 | 269 | 0.25081 | 0.69476 |
| spread (cover) | 2021 | 281 | 0.25000 | 0.69315 |
| spread (cover) | 2022 | 274 | 0.25021 | 0.69356 |
| spread (cover) | 2023 | 271 | 0.25005 | 0.69324 |
| spread (cover) | 2024 | 281 | 0.25013 | 0.69341 |
| total (over) | 2019 | 266 | 0.25129 | 0.69573 |
| total (over) | 2020 | 264 | 0.24992 | 0.69300 |
| total (over) | 2021 | 282 | 0.25000 | 0.69315 |
| total (over) | 2022 | 281 | 0.24986 | 0.69287 |
| total (over) | 2023 | 281 | 0.25010 | 0.69335 |
| total (over) | 2024 | 282 | 0.24996 | 0.69307 |

## Incumbents v7.1 (total) and v7.2 (spread): aggregates only, design-informed

Paired comparison on game id was not possible. outputs/nfl/nfl_v7_replay.json holds per-season aggregates and 110 Flat-ledger rows from the 2026 locked period; nfl_v71_shrink.json and nfl_v72_spread_shrink.json hold window aggregates only. No per-game 2021-2024 predictions are stored, and regenerating them would need the replay harness, which also reads 2025-2026 games and writes calibrators/config. Not done.

v7.x was fitted and calibrated on 2021-2024 data, so these figures are in-sample for the incumbent while the anchored form above is strictly walk-forward.

Raw v7 engine per-season aggregates (spread = v7 = v7.1 unshrunk; total = variant B using the game's observed weather, raw, before the v7.1 shrink):

| Market | Season | N | Brier | Log loss | Calibration slope | Favoured-side hit |
|---|---|---|---|---|---|---|
| spread v7 | 2021 | 281 | 0.25063 | 0.69444 | n/a | 0.5160 |
| spread v7 | 2022 | 274 | 0.24626 | 0.68565 | n/a | 0.5474 |
| spread v7 | 2023 | 271 | 0.25122 | 0.69559 | n/a | 0.4982 |
| spread v7 | 2024 | 281 | 0.24926 | 0.69168 | n/a | 0.5409 |
| total v7 (observed weather) | 2021 | 282 | 0.25364 | 0.70055 | n/a | 0.4929 |
| total v7 (observed weather) | 2022 | 281 | 0.24923 | 0.69156 | n/a | 0.5267 |
| total v7 (observed weather) | 2023 | 281 | 0.24884 | 0.69080 | n/a | 0.5160 |
| total v7 (observed weather) | 2024 | 282 | 0.25010 | 0.69334 | n/a | 0.4929 |

Served-form aggregates over 2021-09-09 to 2024-09-26 (the 11-23 shrink-fit train window, entirely inside 2021-2024):

| Model | N | Brier | Log loss | Calibration slope |
|---|---|---|---|---|
| spread v7.1 / v7.2 (no shrink in this window) | 874 | 0.24921 | 0.69157 | 1.072 |
| total v7 raw | 893 | 0.24990 | 0.69296 | 0.675 |
| total v7.1 served (shrink s = 0.522) | 893 | 0.24943 | 0.69199 | 1.293 |

These cover slightly different game sets (the incumbent train window ends 2024-09-26, so it excludes late-2024 games; the per-season rows use decided games like mine), so they sit beside the anchored table above rather than being differenced against it.

Runtime: 5.1 s. Raw numbers: 07_anchored_check.json.
