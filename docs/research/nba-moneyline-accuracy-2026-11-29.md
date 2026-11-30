# NBA moneyline: where `nba-elo-trend-lr-v5` stands and what improves it (2026-11-29)

Research only. Nothing here changes serving, the registry, `config/`, any ledger or any auto-buyer state, and nothing was promoted. The question is how accurately the model predicts the winner, judged on winner-correct rate, Brier, log loss and calibration over every settled game in each window. No market price enters any number below.

## Verdict

- **Two readings of the bar, and the operator should pick.** The rule set for this study was: the holdout interval excludes zero in the good direction and validation agrees. Read literally (plain 95% interval, same sign on validation), two candidates pass: `C1_TUNED` and its simpler parent `C0_ELO`. Read strictly (interval still excludes zero after correcting for ten tests, and validation's own interval excludes zero), none passes. This write-up does not call either one established, for four reasons given below: the validation intervals include zero, only one of the two metrics survives the ten-test correction, the fault they fix was already visible in v5's published holdout numbers before the candidates were written, and a ten-season sample shows that fault to be much milder. Every other candidate is rejected, inconclusive or untestable.
- **Lead, INCONCLUSIVE: Elo on the log-odds scale with retuned settings (`C1_TUNED`).** On the locked holdout (752 games) it lowers Brier by 0.0024 (95% interval 0.0006 to 0.0043) and log loss by 0.0081 (0.0028 to 0.0131) against v5. The log-loss gain survives the correction for ten tests (Holm p 0.018); the Brier gain does not (Holm p 0.086). On validation the difference has the same sign (Brier -0.0019) but its interval includes zero (-0.0038 to +0.0003), and that is the window its settings were chosen on. Winner-correct moves from 70.5% to 70.9%, which is not distinguishable from no change. The gain is about 1.3% of v5's Brier.
- **Where the lead comes from.** v5 feeds the Elo probability into the regression as a raw number, which caps its output: it cannot say more than about 84% for a home team, and in practice never says less than about 18%. Favourites it rates 80% or higher won 91% of the time (166 games over the whole sample). Putting Elo on the log-odds scale removes the cap. `C0_ELO` (log-odds Elo, default settings, trend terms dropped) gives -0.0014 Brier on the holdout (-0.0026 to -0.0001) and -0.0009 on validation (interval includes zero). C0 changes two things at once, the scale and the trend terms. The scale change on its own is `A2_LOGIT`, which is -0.0008 on the holdout with an interval that includes zero (-0.0019 to +0.0004) and flat on validation, so the scale change alone is not shown to help.
- **A reason for caution about the lead.** Over a ten-season descriptive sample (10,521 games) the v5 formula is well calibrated (slope 0.99) and its top band is only mildly timid (84.7% won against 81.4% predicted). The strong timidity is a feature of 2024-26, and of the late 2025-26 season most of all. The lead may be fitting that stretch.
- **REJECTED: Platt recalibration of v5 (`A1_PLATT`).** It made the holdout worse (Brier +0.0011, log loss +0.0031, both intervals exclude zero). The calibration slope is not stable across windows (0.92 on validation, 1.35 on the holdout), so a correction fitted on one window does not carry to the next.
- **REJECTED on the holdout: rest, back-to-back, density and travel (`B1_SCHED`, `B2_TRAVEL`), the opponent-adjusted margin rating (`D1_MARGIN`) and the combined model (`COMBO`).** The margin rating and the combination looked best on validation (Brier -0.0040 and -0.0045, intervals excluding zero) and showed nothing on the holdout (+0.0002 and -0.0007). This is the multiple-comparison trap the design was built to catch.
- **NOT VERIFIED: player availability (`E1_AVAIL`).** The prepared availability features end on 2026-02-22, so the holdout has no covered game. On validation it was -0.0036 Brier against v5 with an interval that includes zero (-0.0077 to +0.0004); against its own control `C0_ELO`, which is the fair measure of the add-on, it was about -0.0027 (no interval computed).
- **The pick-ledger hint does not hold up on all games.** The weak 50-60% band in the pick ledger is 8 of 21 picks. Over every game the model has scored, favourites it rated 50-60% won 54.1% against a 55.0% average prediction (1,217 games).

## 1. Baseline: where v5 stands

`nba-elo-trend-lr-v5` is a logistic regression on three team-level inputs (`elo_probability`, `trend_gap`, `defensive_trend_gap`) from `config/models/nba-elo-trend-lr-v5.json`. Rows were rebuilt point-in-time with `validation.build_walk_forward_rows` over the repo game store (3,712 games, 2024-01-08 to 2026-11-28; preseason and All-Star games are excluded by the store loader). The rebuild reproduces v5's recorded holdout exactly: 636 games to 2026-11-11, Brier 0.1889, log loss 0.5619, 71.9% winner-correct.

What serves is the raw regression output. All 109 settled v5 rows in the Flat ledger match the replayed probability to within 0.0000005. The refitted live calibrator file (`data/calibration/models/nba-elo-trend-lr-v5.moneyline_calibrator.json`) is not applied to these rows.

Windows are v5's own: coefficients fit on games to 2025-06-22 (train), threshold chosen on games to 2026-02-22 (validation), locked holdout after.

| Window | Games | v5 winner-correct | v5 Brier | v5 log loss | Raw Elo winner / Brier / log loss | Home-court only winner / Brier / log loss |
|---|---|---|---|---|---|---|
| All games | 3,712 | 65.4% | 0.2139 | 0.6163 | 65.8% / 0.2155 / 0.6208 | 54.2% / 0.2482 / 0.6896 |
| Train (v5 was fit here) | 2,104 | 64.3% | 0.2173 | 0.6235 | 64.4% / 0.2199 / 0.6301 | 53.8% / 0.2486 / 0.6903 |
| Validation | 856 | 63.8% | 0.2232 | 0.6369 | 63.6% / 0.2258 / 0.6454 | 54.3% / 0.2482 / 0.6895 |
| Locked holdout | 752 | 70.5% | 0.1939 | 0.5729 | 72.1% / 0.1917 / 0.5666 | 55.3% / 0.2474 / 0.6879 |
| Validation + holdout (out of sample for v5) | 1,608 | 66.9% | 0.2095 | 0.6070 | not computed | not computed |

"Raw Elo" is `elo_probability` used as the forecast with no regression. "Home-court only" predicts the train home-win rate (53.8%) for every game. v5 beats home-court-only by a wide margin and is close to raw Elo: slightly better on train and validation, slightly worse on the holdout (difference -0.0022 Brier in raw Elo's favour, interval -0.0056 to +0.0013). The trend terms add nothing measurable, as the v5 refit note already said.

The holdout is easier than the other windows (March and April 2026 hit 77% and 73%), so levels are not comparable across windows; only same-window differences are.

### Reliability, all 3,712 games (home-win probability, 10 buckets)

| v5 home probability | Games | Mean prediction | Home team won | Gap |
|---|---|---|---|---|
| 0-10% | 0 | | | |
| 10-20% | 77 | 18.1% | 5.2% | -12.9 |
| 20-30% | 380 | 25.2% | 25.5% | +0.4 |
| 30-40% | 470 | 35.2% | 35.7% | +0.5 |
| 40-50% | 576 | 45.3% | 47.7% | +2.5 |
| 50-60% | 641 | 55.3% | 55.9% | +0.6 |
| 60-70% | 763 | 65.1% | 62.5% | -2.6 |
| 70-80% | 716 | 74.9% | 77.7% | +2.8 |
| 80-90% | 89 | 81.1% | 87.6% | +6.6 |
| 90-100% | 0 | | | |

The middle is close. Both ends are too timid: the model cannot go above about 84% and in practice never goes below about 18%, and games at those ends were more one-sided than it said. Expected calibration error is 2.1 points over all games (2.5 train, 3.3 validation, 5.2 holdout). The calibration slope (1.0 is ideal, above 1 is too timid) is 1.06 on train, 0.92 on validation, 1.35 on the holdout and 1.09 overall.

Same table on the model's favoured side:

| Favourite's probability | Games | Mean prediction | Favourite won | Gap |
|---|---|---|---|---|
| 50-60% | 1,217 | 55.0% | 54.1% | -0.9 |
| 60-70% | 1,233 | 65.0% | 63.2% | -1.8 |
| 70-80% | 1,096 | 74.8% | 76.6% | +1.7 |
| 80-90% | 166 | 81.4% | 91.0% | +9.5 |

Favoured-side reliability by season (games, mean prediction, favourite won). The full 10-bucket home-probability tables per season and per window are in `baseline_reliability_by_season.json`.

| Season | 50-60% | 60-70% | 70-80% | 80-90% |
|---|---|---|---|---|
| 2023-24 (from January) | 317, 54.8%, 52.4% | 255, 64.7%, 63.1% | 193, 74.5%, 76.7% | 18, 81.3%, 94.4% |
| 2024-25 | 395, 55.0%, 53.2% | 480, 65.2%, 63.5% | 375, 75.0%, 74.9% | 71, 81.6%, 90.1% |
| 2025-26 | 428, 55.1%, 55.8% | 410, 64.8%, 63.9% | 427, 74.8%, 78.0% | 57, 81.4%, 91.2% |
| 2026-27 (to 11-28) | 77, 55.7%, 57.1% | 88, 65.2%, 58.0% | 101, 74.9%, 76.2% | 20, 81.3%, 90.0% |

The timid top band shows in every season of this sample (90% to 94% won against about 81% predicted), on small counts each. The lower bands are within a few points every season; the one visible miss is 2026-27's 60-70% band at 58.0% on 88 games.

### By season, by favourite side, by game type (all games)

| Slice | Games | Winner-correct | Brier | Log loss |
|---|---|---|---|---|
| 2023-24 (from January) | 783 | 62.8% | 0.2218 | 0.6338 |
| 2024-25 | 1,321 | 65.1% | 0.2146 | 0.6174 |
| 2025-26 | 1,322 | 67.0% | 0.2091 | 0.6062 |
| 2026-27 (to 11-28) | 286 | 66.4% | 0.2114 | 0.6106 |
| Model favours home | 2,209 | 66.5% | 0.2120 | not tabulated |
| Model favours away | 1,503 | 63.8% | 0.2167 | not tabulated |
| Regular season | 3,443 | 65.9% | 0.2125 | not tabulated |
| Playoffs | 251 | 59.4% | 0.2305 | not tabulated |
| Play-in | 18 | 61.1% | 0.2487 | not tabulated |

When the model favours the home team it predicts 66.1% on average and the home team won 66.5%. When it favours the away team it gives the home team 35.7% and the home team won 36.2%. There is no home or away lean. Playoff games are the weak slice. The first weeks of 2023-24 are a cold start: served Elo ratings begin at 1500 on 2024-01-01.

By month (games, winner-correct, Brier): 2024-01 176, 59.1%, 0.2283. 2024-02 174, 59.2%, 0.2216. 2024-03 230, 63.9%, 0.2171. 2024-04 157, 70.7%, 0.2192. 2024-05 41, 56.1%, 0.2335. 2024-06 5, 80.0%, 0.2072. 2024-10 71, 60.6%, 0.2314. 2024-11 222, 67.1%, 0.2107. 2024-12 192, 63.0%, 0.2145. 2025-01 227, 64.3%, 0.2258. 2025-02 176, 65.3%, 0.2131. 2025-03 238, 67.2%, 0.2048. 2025-04 149, 69.8%, 0.1970. 2025-05 39, 46.2%, 0.2676. 2025-06 7, 57.1%, 0.2486. 2025-10 80, 63.7%, 0.2239. 2025-11 219, 69.9%, 0.1934. 2025-12 198, 57.1%, 0.2495. 2026-01 233, 62.7%, 0.2353. 2026-02 166, 66.3%, 0.2085. 2026-03 239, 76.6%, 0.1727. 2026-04 144, 72.9%, 0.1838. 2026-05 38, 60.5%, 0.2153. 2026-06 5, 40.0%, 0.2770. 2026-10 88, 61.4%, 0.2254. 2026-11 198, 68.7%, 0.2051. Late regular season (March, April) is the most predictable stretch every year; October and the playoffs are the least.

### The pick-ledger hint

The Flat ledger holds 109 settled v5 picks since 2026-11-13, out of 112 games played in that period, so the picks are close to every game rather than a selected subset. By the model's own probability on the picked side: 50-60% 8 of 21 (38.1%, mean prediction 55.4%); 60-70% 20 of 35 (57.1%, 66.0%); 70-80% 29 of 41 (70.7%, 75.1%); 80-90% 10 of 12 (83.3%, 81.3%). Over all 112 games in the period the 50-60% band is 10 of 23. Over all 3,712 games it is 54.1% against 55.0% predicted. The weak band in the ledger is a 21-pick sample, not a calibration fault. The hint as given used the market's implied probability to form bands; this check uses the model's own probability, because market prices do not exist for the full history.

### Long sample, 2018-19 onward (descriptive)

The same tooling was run over a temporary store holding every game since 2016-17 (12,748 rows; the first two seasons only warm the ratings up, leaving 10,521 games from 2018-10 to 2026-11-28). This is the v5 formula applied to a longer history, not a replay of anything that served: v5's coefficients were fit on 2024-25 data, so most of these games predate the fit, and the Elo here is warmed up where the served Elo starts cold in 2024-01.

| Model | Games | Winner-correct | Brier | Log loss | Calibration slope | Calibration error |
|---|---|---|---|---|---|---|
| v5 formula | 10,521 | 64.3% | 0.2199 | 0.6298 | 0.99 | 2.1 points |
| Raw Elo | 10,521 | 64.6% | 0.2217 | 0.6354 | 0.74 | 4.2 points |
| Home-court only (sample home rate 55.7%) | 10,521 | 55.7% | 0.2468 | 0.6867 | | |

By season, v5 formula (games, winner-correct, Brier, log loss): 2018-19 1,313, 64.4%, 0.2198, 0.6300. 2019-20 972, 65.4%, 0.2159, 0.6208. 2020-21 1,329, 61.3%, 0.2306, 0.6533. 2021-22 1,331, 64.7%, 0.2226, 0.6368. 2022-23 1,320, 61.9%, 0.2321, 0.6565. 2023-24 1,320, 64.1%, 0.2153, 0.6187. 2024-25 1,324, 65.0%, 0.2147, 0.6177. 2025-26 1,326, 67.0%, 0.2093, 0.6066. 2026-27 286, 66.8%, 0.2110, 0.6098. Regular season 9,818 games 64.7%, Brier 0.2188; playoffs 672 games 58.8%, 0.2350.

Reliability of the v5 formula over the long sample (home probability bucket: games, mean prediction, home team won): 10-20%: 193, 18.2%, 16.1%. 20-30%: 976, 25.4%, 27.9%. 30-40%: 1,323, 35.1%, 38.2%. 40-50%: 1,670, 45.3%, 49.2%. 50-60%: 2,087, 55.3%, 56.2%. 60-70%: 2,143, 65.1%, 64.8%. 70-80%: 1,943, 74.8%, 77.6%. 80-90%: 186, 81.0%, 85.5%. On the favoured side: 50-60% 3,757 games, 55.0% predicted, 53.8% won; 60-70% 3,466, 65.0%, 63.7%; 70-80% 2,919, 74.7%, 75.8%; 80-90% 379, 81.4%, 84.7%.

Two things follow. First, over ten seasons v5's squeezing of Elo is about right on average (slope 0.99), while raw Elo is clearly over-confident (slope 0.74; favourites it rates 80-90% won 77.8%). Second, the timid top end is much milder here (84.7% won against 81.4% predicted) than in the 2024-26 sample (91.0% against 81.4%). So the cap that the lead candidate removes mattered a lot in the recent window and little over the long run. When the model favoured the away team, home teams won 39.1% against 36.1% predicted, a small home lean that the 2024-26 sample does not show.

## 2. Method for the candidates

- **Splits.** `validation.chronological_split` with v5's recorded boundaries: train 2,104 games (2024-01-08 to 2025-06-22), validation 856 (2025-10-21 to 2026-02-22), locked holdout 752 (2026-02-23 to 2026-11-28). Every model is fit on train only. Settings are chosen on validation Brier only.
- **Holdout once.** `study.py validate` wrote the chosen settings to `frozen.json`. `study.py holdout` refit on train with those settings, scored the holdout in one run and refuses to run again. The candidate list is in the script's docstring and was fixed before that run.
- **Prior exposure, disclosed.** v5's own holdout numbers through 2026-11-11 were known before this study (the refit note, the artifact's qualification block). No candidate had been scored on the holdout. The candidate list was written into the script from the form of the v5 regression before any reliability table in this study was printed. But the artifact's qualification block had already been read, and it shows the holdout's top band directly (46 calls at 80-90%, 93.5% won against 81.4% predicted). That is the timid top end the log-odds candidates address, so the holdout was not blind for the C family and A2. This is a real reason to discount the lead.
- **Comparison.** Candidate minus v5 on the same games, with a paired bootstrap that resamples whole game dates (4,000 draws). Tables give 95% intervals. Ten candidates were tested, so the results file also holds 99.5% intervals and Holm-adjusted p-values (normal approximation on the bootstrap standard error).
- **Power.** The smallest holdout Brier difference this design could reliably detect (80% power) is about 0.0012 for the recalibration candidates, 0.0017 to 0.0029 for the Elo candidates, and 0.0032 to 0.0051 for the schedule, margin and combined models. A real gain smaller than that would look like nothing here.
- **Point-in-time.** Every feature for a game on Eastern date D uses only games on dates before D, the same day-level cut the walk-forward tooling uses. The study's incremental Elo equals `build_walk_forward_rows`' `elo_probability` on all 3,712 rows (maximum difference below 0.000000001) before any setting is changed; a test also checks it against `build_elo` and checks that no feature moves when a same-date result changes.
- **Control.** `V5_REFIT` refits v5's three inputs on train with the repo's fit settings. It reproduces v5 to eleven decimal places, so every difference below is a model difference, not a refit artefact.

Candidates:

| Id | Group | What it is | Chosen on validation |
|---|---|---|---|
| A1_PLATT | (a) calibration | v5 probability rescaled by a slope and intercept on the log-odds scale, fitted on validation | slope 0.92, intercept +0.05 |
| A2_LOGIT | (a) calibration | v5's inputs with Elo on the log-odds scale | none |
| B1_SCHED | (b) schedule | v5 + rest difference, back-to-back difference, games-in-7-days difference (repo variant `elo_trend_defense_schedule`) | none |
| B2_TRAVEL | (b) schedule | B1 + each side's back-to-back, 4-games-in-6-days, travel miles since last game, away time-zone shift | none |
| C0_ELO | (c) Elo | log-odds Elo alone, serving settings (K 20, home advantage 70, offseason regression 0.35) | none |
| C1_TUNED | (c) Elo | log-odds Elo alone, settings from a 60-point grid (K 12 to 28, home advantage 50 to 110, regression 0.2 to 0.5) | K 12, home advantage 90, regression 0.5 |
| C2_SPLIT | (c) Elo | C1 + each team's home-versus-road split against Elo expectation, shrunk | shrinkage 20 games |
| C3_WARM | (c) Elo | log-odds Elo, serving settings, ratings warmed up from 2016-17 instead of a 2024-01 cold start | none |
| D1_MARGIN | (d) form | C0 + opponent-adjusted, exponentially decayed point-margin rating | decay 0.05 per game |
| E1_AVAIL | (e) availability | C0 + expected missing rotation minutes and points from the injury report at tip minus 60 minutes (features from the shooting-swings study) | none; validation only |
| COMBO | combination | parts that lowered validation Brier against their control: tuned log-odds Elo + the three B1 schedule fields + the margin rating | by rule |

The Elo already serving has margin-of-victory scaling and season-start regression, so (c) tests retuning them, not adding them. Shooting, shot-profile and pace features were not retested (`docs/research/nba-shooting-swings-2026-11-29.md` found no gain).

## 3. Results

Differences are candidate minus v5; negative is better. Intervals are 95%.

### Validation (856 games; settings were chosen here, so this window flatters tuned candidates)

| Candidate | Winner-correct | Brier | Log loss | Brier difference vs v5 | Log-loss difference vs v5 |
|---|---|---|---|---|---|
| v5 | 63.8% | 0.2232 | 0.6369 | | |
| Home-court only | 54.3% | 0.2482 | 0.6895 | +0.0250 [+0.0146, +0.0353] | +0.0526 [+0.0302, +0.0751] |
| Raw Elo | 63.6% | 0.2258 | 0.6454 | +0.0026 [-0.0009, +0.0062] | +0.0086 [-0.0022, +0.0200] |
| A1_PLATT | 63.1% | 0.2230 | 0.6364 | -0.0002 [-0.0011, +0.0006] | -0.0005 [-0.0025, +0.0015] |
| A2_LOGIT | 63.9% | 0.2231 | 0.6366 | -0.0001 [-0.0012, +0.0009] | -0.0002 [-0.0034, +0.0031] |
| B1_SCHED | 63.6% | 0.2223 | 0.6347 | -0.0009 [-0.0033, +0.0015] | -0.0022 [-0.0075, +0.0033] |
| B2_TRAVEL | 63.2% | 0.2238 | 0.6378 | +0.0006 [-0.0026, +0.0037] | +0.0009 [-0.0062, +0.0079] |
| C0_ELO | 63.7% | 0.2223 | 0.6348 | -0.0009 [-0.0023, +0.0005] | -0.0020 [-0.0058, +0.0020] |
| C1_TUNED | 65.4% | 0.2213 | 0.6339 | -0.0019 [-0.0038, +0.0003] | -0.0030 [-0.0083, +0.0028] |
| C2_SPLIT | 64.0% | 0.2222 | 0.6356 | -0.0011 [-0.0035, +0.0014] | -0.0013 [-0.0072, +0.0050] |
| C3_WARM | 63.9% | 0.2220 | 0.6342 | -0.0012 [-0.0024, +0.0001] | -0.0027 [-0.0061, +0.0010] |
| D1_MARGIN | 64.0% | 0.2192 | 0.6293 | -0.0040 [-0.0066, -0.0011] | -0.0076 [-0.0142, -0.0005] |
| E1_AVAIL | 65.3% | 0.2196 | 0.6291 | -0.0036 [-0.0077, +0.0004] | -0.0078 [-0.0170, +0.0011] |
| COMBO | 65.8% | 0.2187 | 0.6282 | -0.0045 [-0.0078, -0.0011] | -0.0087 [-0.0168, -0.0002] |

A1's validation row is in-sample (its map was fitted on these games). Its honest validation check, fitted on the first half of validation dates and scored on the second half (454 games), was worse than v5: Brier +0.0019 [-0.0004, +0.0043].

### Locked holdout (752 games, read once)

| Candidate | Winner-correct | Brier | Log loss | Brier difference vs v5 | Log-loss difference vs v5 | Holm p (Brier / log loss) | Verdict |
|---|---|---|---|---|---|---|---|
| v5 | 70.5% | 0.1939 | 0.5729 | | | | serving |
| Home-court only | 55.3% | 0.2474 | 0.6879 | +0.0535 [+0.0430, +0.0639] | +0.1150 [+0.0923, +0.1375] | baseline | baseline |
| Raw Elo | 72.1% | 0.1917 | 0.5666 | -0.0022 [-0.0056, +0.0013] | -0.0063 [-0.0166, +0.0050] | baseline | baseline |
| A1_PLATT | 70.6% | 0.1950 | 0.5760 | +0.0011 [+0.0002, +0.0018] | +0.0031 [+0.0011, +0.0049] | 0.100 / 0.018 | REJECTED (worse) |
| A2_LOGIT | 70.3% | 0.1931 | 0.5691 | -0.0008 [-0.0019, +0.0004] | -0.0038 [-0.0075, +0.0003] | 1.0 / 0.27 | INCONCLUSIVE |
| B1_SCHED | 69.4% | 0.1945 | 0.5740 | +0.0006 [-0.0016, +0.0028] | +0.0011 [-0.0039, +0.0061] | 1.0 / 1.0 | REJECTED (no gain) |
| B2_TRAVEL | 69.9% | 0.1932 | 0.5709 | -0.0007 [-0.0034, +0.0021] | -0.0020 [-0.0083, +0.0047] | 1.0 / 1.0 | REJECTED (no gain) |
| C0_ELO | 70.7% | 0.1925 | 0.5678 | -0.0014 [-0.0026, -0.0001] | -0.0052 [-0.0088, -0.0012] | 0.22 / 0.061 | INCONCLUSIVE |
| C1_TUNED | 70.9% | 0.1915 | 0.5648 | -0.0024 [-0.0043, -0.0006] | -0.0081 [-0.0131, -0.0028] | 0.086 / 0.018 | INCONCLUSIVE (lead) |
| C2_SPLIT | 70.6% | 0.1921 | 0.5662 | -0.0018 [-0.0038, +0.0002] | -0.0067 [-0.0119, -0.0014] | 0.58 / 0.086 | INCONCLUSIVE (worse than C1) |
| C3_WARM | 70.7% | 0.1931 | 0.5693 | -0.0008 [-0.0020, +0.0004] | -0.0036 [-0.0069, +0.0001] | 1.0 / 0.27 | INCONCLUSIVE |
| D1_MARGIN | 70.9% | 0.1941 | 0.5708 | +0.0002 [-0.0030, +0.0036] | -0.0021 [-0.0099, +0.0061] | 1.0 / 1.0 | REJECTED (validation gain did not hold) |
| COMBO | 69.5% | 0.1932 | 0.5685 | -0.0007 [-0.0043, +0.0028] | -0.0044 [-0.0134, +0.0046] | 1.0 / 1.0 | REJECTED (validation gain did not hold) |
| E1_AVAIL | not testable | | | | | | NOT VERIFIED (0 of 752 games covered) |

Winner-correct differences against v5 all have intervals that include zero (C1_TUNED +0.4 points, -0.7 to +1.4).

With the 99.5% intervals for ten tests: C1_TUNED Brier -0.0050 to +0.0001 (touches zero), log loss -0.0152 to -0.0007 (excludes zero). C0_ELO's 99.5% intervals include zero on both.

Regular-season games only (661 of the 752): C1_TUNED Brier -0.0027 [-0.0046, -0.0008]; C0_ELO -0.0017 [-0.0030, -0.0004]; A1_PLATT +0.0012 [+0.0003, +0.0021]. Same picture.

Calibration on the holdout: v5 slope 1.35, C0_ELO 1.24, C1_TUNED 1.24, raw Elo 0.98. Every regression-based model was too timid in this window, and the log-odds form only partly fixes it. Raw Elo was the best calibrated on the holdout and the worst on validation (slope 0.70), which is the same instability that sank A1.

## 4. Reading the result

1. **Why this write-up stops at "lead".** C1_TUNED clears the holdout half of the rule on the plain 95% interval for both metrics, and C0_ELO does too. After correcting for ten tests C1 clears on log loss only and C0 on neither. On validation both agree in sign, but the intervals include zero, and validation chose C1's settings. On the literal reading both pass; on the strict reading neither does. Which reading governs is the operator's call.
2. **The chosen Elo settings sit on the edge of the grid** (K 12 is the smallest tried, regression 0.5 the largest). The best setting may lie outside it. The grid was fixed in advance and was not extended after seeing this.
3. **The validation-to-holdout reversal for D1_MARGIN and COMBO** shows how much a 856-game window can flatter a tuned model. The same caution applies to the availability add-on's validation number.
4. **The long sample cuts against the lead.** The candidates were not scored on the long sample (it has a different Elo state and is not a clean test), but v5's formula is close to perfectly calibrated there. A change that makes the model bolder at the extremes helps in a window where favourites over-performed and would hurt in one where they did not, which is what happened to A1 in the other direction.
5. **Size.** The best case is about 1.3% of Brier and no measurable change in how often the model picks the winner. This is a calibration gain at the extremes, not a better ranking of teams.

## 5. If the lead is pursued (nothing done here)

No artifact exists for C1_TUNED, so there is nothing to promote and no command to run. Serving it would need, in order:

1. A new feature name (for example `elo_logit_probability`) added to `validation.py` and `learned_forward.py` in literal sync behind its own constant, inert until an artifact lists it. This study added nothing under `src/`.
2. A decision on the Elo settings. `ELO_CONFIG["nba"]` is shared by every NBA model that calls `build_elo`, so changing it there would move the spread and total models too. C0_ELO needs no settings change and is the lower-risk form.
3. A confirmation on games played after 2026-11-28 under a rule pinned in advance, since the holdout here has now been read for these candidates.
4. Then, and only then, a governed promotion of the form `python -m model_prediction.model_promotion promote --new <new-model-id> --sport NBA --market moneyline --approved-by operator --evidence <evidence-id>`. No model id exists to put in that command today.

## 6. Not verified

- Availability on the holdout (no feature coverage after 2026-02-22). Injury-report rows exist under `data/research/nba_v10/injury_reports/rows/` through 2026-11 and could be used to extend the features; that was not done.
- Per-possession efficiency. `D1_MARGIN` uses point margin, because 181 games (mostly 2025 and 2026 playoffs) have no stored box score.
- Travel uses the home team's city as the venue; neutral-site games are not corrected. Team-specific home advantage was tested only as a home-versus-road residual split, not as a fitted per-team constant.
- Whether the live calibrator is applied on any path other than the 109 settled Flat ledger rows checked here (Main rows were not checked).
- Elo settings outside the pre-stated grid, and any interaction between the settings and the trend terms.
- The long sample is descriptive only (see section 1).
- The market-implied-probability bands of the original hint were not reproduced; the check uses the model's own probability.
- This work was done as direct research files, not through a GSD command.

## 7. Reproduction

```
cd scripts/research/nba_moneyline_accuracy
python build_rows.py serving     # point-in-time rows + v5 reproduction gate (about 40 s)
python build_rows.py long        # 2016-17 onward through the same tooling (slow)
python study.py validate         # fits on train, chooses on validation, writes frozen.json
python study.py holdout          # once; refuses a second run
python study.py long             # long-sample baseline tables
python study.py baseline         # v5 reliability per season and window (no candidate scored)
pytest tests/research/test_nba_moneyline_accuracy.py -o addopts='' -q
```

Run without `MODEL_PREDICTION_*` environment variables. Results are in `E:\model-prediction-runtime\research\nba_moneyline_accuracy\` (`rows_serving.jsonl`, `rows_long.jsonl`, `frozen.json`, `validation_results.json`, `holdout_results.json`, `holdout.log`, `long_sample.json`). `ruff check` and `ruff format` are clean on the new files; the five research tests pass.

## 8. Addendum 2026-11-29: two shadow challengers

Quick task 261129-mfu turns the lead in section 4 into two shadow challengers. Nothing is promoted: `nba-elo-trend-lr-v5` still serves NBA moneyline and the `champions:` map is unchanged. Both challengers are judged here on accuracy only (winner-correct, Brier, log loss, calibration). No market price enters a fit or a metric.

### 8.1 What was pinned before any fit

The grid, functional forms, selection rules and holdout-read rule are fixed in `scripts/research/nba_moneyline_accuracy/challengers_spec_261129.json` (sha256 `6a9bbdfb5a36858d44776943fc81fcc5e94725a80e30e3c5f4fc24546355baa9`), committed in `2a80ec5d` before either challenger was fitted. `challengers.py` refuses to run if the file no longer matches its pin. The windows are v5's own (train to 2025-06-22, validation to 2026-02-22, holdout after).

- **A, `nba-elo-logit-v11`.** A logistic regression on the log-odds of Elo, with K, home advantage and offseason regression re-chosen on validation over a widened 324-point grid (K 4 to 28, home advantage 30 to 130, regression 0.2 to 1.0; a strict superset of the 60-point study grid).
- **B, `nba-elo-topband-v5.1`.** v5's own probability, with the log-odds of a favourite beyond a threshold t stretched by a factor s. s is fit on train rows in the band, t is chosen on validation, and the map is the identity below t.

### 8.2 Validation (856 games; settings were chosen here)

The widened grid reproduced the study's 60 recorded validation scores to six decimals before it was used. Latest outcome date read: 2026-02-22 (the command works on a copy of the rows with every later outcome removed).

| Candidate | Settings | Brier | Brier vs v5 [95%] | Log loss vs v5 [95%] |
|---|---|---|---|---|
| A | K 10, home advantage 90, regression 0.65 | 0.22089 | -0.0023 [-0.0047, +0.0001] | -0.0036 [-0.0096, +0.0027] |
| B | t 78%, s 4.00 | 0.22304 | -0.0002 [-0.0007, +0.0005] | -0.0007 [-0.0027, +0.0018] |
| C0_ELO (previous) | K 20, home advantage 70, regression 0.35 | 0.22229 | -0.0009 [-0.0023, +0.0005] | -0.0020 [-0.0059, +0.0020] |
| C1_TUNED (previous) | K 12, home advantage 90, regression 0.5 | 0.22133 | -0.0019 [-0.0038, +0.0003] | -0.0030 [-0.0084, +0.0028] |

All four are in-sample for selection. v5's validation Brier is 0.22320.

**A's grid result.** The optimum is not on an edge, so the worry in section 4 (the chosen setting sitting on the grid boundary) is resolved: K 12 was the old grid's smallest value and the widened optimum is K 10. The surface is flat there. The best interior axis neighbour, (K 10, home advantage 110, regression 0.65), is worse by only 0.00000004 Brier, and the next best points are within 0.0001. So A's exact settings are not well identified, which is why A and C1_TUNED are practically the same model. The full 324-point table, losers included, is in `challengers_validation.json` under `a.grid_table`.

**B's threshold table** (every t, none hidden; v5's own validation Brier is 0.22320):

| t | Train band rows | s (fit on train) | Validation Brier | Gain vs v5 |
|---|---|---|---|---|
| 70% | 657 | 1.78 | 0.22337 | -0.00017 |
| 72% | 550 | 2.15 | 0.22326 | -0.00006 |
| 74% | 434 | 2.76 | 0.22328 | -0.00007 |
| 76% | 296 | 3.53 | 0.22329 | -0.00008 |
| **78%** | **184** | **4.00 (at the upper bound)** | **0.22304** | **+0.00017** |
| 80% | 89 | 4.00 (at the upper bound) | 0.22311 | +0.00009 |

B is frozen at t 78% by the pinned rule, with s at the bound of 4.0. The bound was fixed before the fit and was not widened. The validation gain is 0.00017 Brier with an interval that spans zero, so it is a very small gain on a thin band (184 rows); this is flagged in the frozen file as `stretch_at_upper_bound`.

### 8.3 Locked holdout (752 games)

A's settings are new (not C1_TUNED's), so its read is labelled **second read of this holdout for the C family, non-blind**. B's is the first read for B. The holdout is not blind for either: v5's qualification block showed its under-confident top band before B was designed, and the C family had already been read once. Holm adjustment is over the two newly read challengers.

| | Winner-correct | Brier | Log loss | Brier vs v5 [95%] (Holm p) | Log loss vs v5 [95%] (Holm p) | Calibration slope | ECE |
|---|---|---|---|---|---|---|---|
| v5 | 70.5% | 0.19390 | 0.57292 | | | 1.35 | 5.2% |
| A | 70.6% | 0.19151 | 0.56497 | -0.0024 [-0.0049, +0.0002] (0.065) | -0.0079 [-0.0144, -0.0012] (0.037) | 1.27 | 4.4% |
| B | 70.5% | 0.19292 | 0.56912 | -0.0010 [-0.0018, -0.00003] (0.065) | -0.0038 [-0.0072, +0.0002] (0.044) | 1.25 | 4.6% |
| C0_ELO (previously read) | 70.7% | 0.19255 | 0.56776 | -0.0014 | -0.0052 | | |
| C1_TUNED (previously read) | 70.9% | 0.19147 | 0.56482 | -0.0024 | -0.0081 | | |
| A1_PLATT (previously read) | 70.6% | 0.19496 | 0.57598 | +0.0011 | +0.0031 | | |

On the 661 regular-season holdout games: A is -0.0027 Brier [-0.0054, -0.00003] and -0.0091 log loss [-0.0161, -0.0017]; B is -0.0011 Brier [-0.0021, -0.00002] and -0.0043 log loss [-0.0081, +0.0002].

**Favourite-band reliability** (the model's favoured side, bands of 10 points; mean predicted versus actual hit rate):

| Band | v5 | A | B |
|---|---|---|---|
| 60-70% | 229 games, 65.1% vs 65.5% | 226 games, 65.1% vs 67.3% | 229 games, 65.1% vs 65.5% |
| 70-80% | 254 games, 74.8% vs 81.9% | 169 games, 74.4% vs 81.7% | 217 games, 74.0% vs 81.1% |
| 80%+ | 58 games, 81.4% vs 91.4% | 124 games, 85.7% vs 89.5% | 95 games, 86.4% vs 89.5% |

Before the change v5's 80%+ band was 10 points under-confident; after it, A is about 4 points and B about 3 points under-confident there. B leaves every game below 78% untouched, so its gain comes entirely from the top.

### 8.4 Verdicts (the section 1 taxonomy)

- **A, `nba-elo-logit-v11`: INCONCLUSIVE.** Log loss is lower than v5's with an interval that excludes zero (Holm p 0.037) and Brier is lower with an interval that just includes zero on all 752 games (Holm p 0.065; it excludes zero on the 661 regular-season games). Winner-correct is unchanged (70.6% vs 70.5%). Validation agrees in sign but its intervals include zero and the settings were chosen there. The read was a second, non-blind read, and the settings sit on a flat ridge. It is practically C1_TUNED.
- **B, `nba-elo-topband-v5.1`: INCONCLUSIVE.** Brier is lower with an interval whose upper end is -0.00003 (Holm p 0.065) and log loss is lower with an interval that includes zero. Winner-correct is identical to v5's, as designed. The stretch sits at its bound and the validation gain was 0.00017 Brier, so B is a choice the data barely supports. Its gain is the same fix as A's (the 80%+ band) applied to v5 alone.
- Neither is "established". Both are cheap to follow forward, which is the purpose of shadow logging.

### 8.5 Forward rule (descriptive only, pinned in the spec)

Score every settled NBA game after 2026-11-28 by point-in-time replay, cross-checked against the Flat rows' served probabilities. Read it when 400 or more such games have settled. A challenger shows forward support if the 95% interval of its Brier difference against v5 excludes zero in the good direction and the log-loss difference has the same sign. This informs a future operator decision and never triggers a promotion.

### 8.6 Reproduction

```
cd scripts/research/nba_moneyline_accuracy
python challengers.py validate    # checks the spec pin, the 60-point gate, tunes A and B on validation only
python challengers.py holdout     # once; refuses a second run
pytest tests/research/test_nba_moneyline_accuracy.py -o addopts='' -q
```

Results are in `E:\model-prediction-runtime\research\nba_moneyline_accuracy\` (`challengers_frozen.json`, `challengers_validation.json`, `challengers_validation_preds.jsonl`, `challengers_holdout.json`, `challengers_holdout_rows.jsonl`). Run without `MODEL_PREDICTION_*` environment variables.

### 8.7 Shadow wiring

Both challengers are registered, available and routed in `config/production.yaml` under `challengers.NBA.moneyline` (in that order). Nothing was promoted and the `champions:` map is byte-identical to before: `nba-elo-trend-lr-v5` still serves NBA moneyline.

| | Artifact | Artifact hash |
|---|---|---|
| A | `config/models/nba-elo-logit-v11.json` | `2d571d12d83d40e6e568922cd507dec0b7dac8b5232a795d2e2d5f17ade32dd1` |
| B | `config/models/nba-elo-topband-v5.1.json` | `3cc2d56a1b00318e4c16fd5aeb024df25755c7a67c4c5a07efe9fec19847a3bb` |
| v5 (parent of B) | `config/models/nba-elo-trend-lr-v5.json` | `4f4ad2d7dce2b4413a6956432457139a0c9ee122e361d45badb0549ab2723340` |

- **Route.** The route alone writes no rows (only NCAAF code reads it), so `src/model_prediction/cli/forecast_nba_moneyline_challengers.py` reads `challengers_for("NBA", "moneyline")` and a best-effort hook at the end of `_forecast_learned_sport` calls it after the champion's own Flat pass. Removing an id from `challengers.NBA.moneyline` stops that challenger's rows at the next run.
- **Flat only.** Rows go to the Flat ledger under the challenger's own model id and artifact hash, are downgraded to paper, and never reach Main. The ledger's duplicate key includes the model id, so a challenger row never collides with v5's row for the same game, and a same-day re-run is counted as a skip, not a logged row.
- **The auto-buyer cannot select them.** It matches candidates by exact model id (whitelist or cohort id), and the live state file lists neither new id (checked read-only: 0 occurrences). The other session's untracked NBA moneyline paper trial takes one open NBA moneyline row per game as a template, whichever model wrote it, and overwrites the model fields; a challenger row could be picked as the template but no challenger probability reaches the trial. Neither file was edited.
- **B is bound to v5.** B's artifact carries v5's artifact hash as `parent_artifact_hash`. If v5's artifact ever changes, B logs nothing (`NO_CALL_PARENT_ARTIFACT_HASH_MISMATCH`) rather than log recalibrated numbers under a model it no longer extends.
- **Decision time.** Both challengers use the decision time the champion's Flat pass captured; no second clock read. Each quote is bounded to its candidate's own decision time. A game without a valid executable quote is skipped (`NO_CALL_MONEYLINE_QUOTE_UNAVAILABLE`), unlike v5, which logs without one; on 2026-11-29 the first Polymarket snapshot of the day was captured at 00:44 ET, after the 00:30 ET run, so expect challenger rows from the later runs.
- **A deliberate omission.** A's artifact does not carry `offseason_gap_days`. `build_elo` already defaults to 90 days, and the key would also switch the trend engine to current-season game counting, changing which early-season games clear the team-history gate compared with v5.
- **Train/serve parity.** `validation.build_walk_forward_rows` takes the same Elo settings and emits `elo_logit_probability` through the same helper serving uses. At A's settings the training rows and A's artifact reproduce all 3,712 recorded research predictions to 2e-16, and B reproduces the recorded holdout predictions to 4e-16 (gates G1 to G5 pass).

**Evidence that both run in shadow (what was observed).**

1. *Live read-only preview* of the real 2026-11-30 NBA slate (7 games), home-win probability, v5 / A / B: Washington at Charlotte 59.8% / 59.3% / 59.8%; Denver at Detroit 62.6% / 62.3% / 62.6%; Oklahoma City at Brooklyn 30.6% / 29.2% / 30.6%; Los Angeles at Houston 60.9% / 56.3% / 60.9%; Boston at Dallas 46.6% / 41.8% / 46.6%; San Antonio at Milwaukee 17.4% / 14.9% / 8.0% (the only game in B's band, where it stretches v5's 82.6% away favourite to 92.0%); New Orleans at Sacramento 46.3% / 45.4% / 46.3%.
2. *Scratch-ledger write* with the real quotes, entity registry and bans, and a Flat ledger whose SQLite file was asserted to sit under a scratch directory: 20 Flat rows (10 games x 2 challengers) were written and read back, each under its own model id and artifact hash. The live ledger still holds 0 rows for either id.
3. *End-to-end hook run on real data with a scratch ledger.* The real `_forecast_learned_sport` Flat pass for NBA on the 2026-11-29 slate (decision time pinned to 2026-11-29 16:00 UTC, so every game was still in the future) logged 10 v5 rows and the hook added 10 rows each for A and B, all in the scratch ledger. v5's result kept every pre-existing key (also pinned by a test). In the four B rows printed, B's probability equalled v5's, as designed for games below its band.
4. *Scheduled run.* The next `ModelPrediction-Daily` run is 2026-11-30 00:30 ET, about 2 hours after the hook commit, so no scheduled run could be observed inside the 2-hour window. NOT VERIFIED: a challenger row written by a scheduled run into the live Flat ledger. To check after the next runs: `select model_id, ledger_tier, count(*) from ledger_records where model_id in ('nba-elo-logit-v11','nba-elo-topband-v5.1') group by 1, 2` against `E:/model-prediction-runtime/ledgers/ledgers.db` (open it with `mode=ro`), and grep the daily log for `moneyline_challengers`.

**Commits.** `50883026` research base, `2a80ec5d` spec PIN and trace, `5083868a` validation-only tuning and the one holdout read, `126efc7f` plumbing, artifacts and registration, `9c2bee57` Flat logger and hook.

**Revert proofs (each in a detached worktree, never the live tree).** Stretch no-op: `test_stretch_of_one_is_the_identity_and_above_one_moves_the_favourite_out` fails, passes when restored. `build_elo` ignores `k`: the k test and three Elo-twin parametrisations fail, pass when restored. Serving drops the `elo_k` passthrough: the passthrough and parity tests fail. Served feature is the raw Elo probability instead of its log-odds: the inertness and parity tests fail. Slate ignores the route: six logger tests fail. Parent-hash check removed: the mismatch test fails. Every one passes again once restored.

**Not verified.**
- A live Flat row from a scheduled run (see item 4 above).
- Whether a quote gap in one run drops a challenger's row for that run: the daily job clears and re-logs the day's open Flat rows, and a game the run re-priced is not restored from the previous run. The next run with a quote writes it again.
- Forward accuracy: nothing here is evidence beyond the retrospective holdout. The forward rule in 8.5 applies.
- Six tests fail at the commit before this work started, for reasons unrelated to it: `tests/test_model_naming.py::test_catalog_covers_production_registry` (no catalog entry for `cfb-structural-v6.2`), `tests/test_model_lifecycle.py` (two tests, an NCAAB `candidate` status), `tests/test_nba_v9.py::test_nba_v9_production_registry` and two in `tests/test_qualification_integrity.py`.
