# Why the models are not more accurate, and how to improve them (NCAAF first)

Read-only, 2026-11-29. No repo file, config, ledger or serving state touched; no network call. Percent / cents only.

## 0. What I ran, and how far to trust it

- New analysis uses **only the 2018-2024 out-of-sample table of the research model** (`scratchpad/ncaaf_v2/oos/*.json`, 5,952 games; each season predicted by a fit on earlier seasons), joined to team ids (`data/research/ncaaf_lab_261127/inputs/history_snapshot.jsonl`) and the v5 point-in-time replay (`v5_replay_rows.jsonl`). **No 2025 or 2026 outcome was read**; those sets are cited only from tables already printed in `outputs/ncaaf/model_261128/report_261128.md`.
- Scripts and raw output: `scratchpad/fable/an.py`, `an2.py`, `an.out`, `an2.out`.
- **Exploratory.** Five analyses: 14 distinct walk-forward tests plus 3 slope tables (all shown in `an.out`, `an2.out`, `an3.out`). Every lined window 2016-2025 had already been read by earlier studies, so these are design-informed looks, not confirmations. Walk-forward rule used throughout: coefficients fitted on seasons 2018..s-1, scored on s = 2021..2024, paired absolute-error gain, 90% bootstrap-by-game interval, and "positive in at least 3 of 4 seasons" (the same keep rule as `persistence_2019_2024.md`). The headline gains were re-bootstrapped by ET date and by team-season cluster (`an3.py`); the intervals barely move and are quoted where used.
- The ESPN close appears below only as a reference for where information is missing. Success is stated in the model's own MAE.
- Not examined: the NCAAB unders figure (58.7%) in the brief, and anything in the ledger.
- ESPN closes are untimestamped benchmark values. Where a close is used as an *input* below it is always the close of an **earlier** game of the same team, which is necessarily observed before that earlier kickoff.

### Two items in the brief that the files contradict
- "Home spreads cover 57.1%, overs 53.8%" are **priced-subset artifacts**. On the full 765-game 2026 cohort the rates are 52.8% [49.2, 56.5] and 50.2% [46.6, 53.8] (`ncaaf_wave1/loss_investigation.md` section 2, P7/P8), both consistent with 50%. Direction base rates are not a cause and should not shape a model.
- "Same-side picks account for ~75% of production losses" is really: 75% of the **new model's** loss (-54.0 of -72.0 u) comes from production picks that the new model *keeps* (`ncaaf_v2/why_bets_lose.md` section 1). It is not a same-direction effect.

## 1. WHY: root causes of the accuracy ceiling

**W1. The deficit is an information deficit about team strength at low sample, not a modelling-form deficit.** (verified)
Margin, lined games 2019-2024, research model vs ESPN close:

| bucket | n | model MAE | close MAE | diff [90% CI] | sd(model - close) | share of excess squared error |
|---|---|---|---|---|---|---|
| FBS-FCS | 596 | 13.63 | 11.88 | +1.75 [+1.30, +2.19] | 7.39 | 30.8% |
| FBS-FBS, min games played 0 | 306 | 14.03 | 12.24 | +1.79 [+1.06, +2.54] | 9.07 | 16.4% |
| FBS-FBS, 1-2 | 662 | 13.53 | 12.51 | +1.02 [+0.66, +1.36] | 6.24 | 21.0% |
| FBS-FBS, 3-5 | 1,144 | 12.55 | 12.07 | +0.48 [+0.27, +0.68] | 4.31 | 13.9% |
| FBS-FBS, 6+ | 2,304 | 12.58 | 12.26 | +0.32 [+0.21, +0.43] | 3.40 | 17.9% |
| all | 5,012 | 12.91 | 12.20 | +0.71 [+0.60, +0.81] | 5.16 | 100% |

31% of games (FBS-FCS plus FBS games where a team has played 0-2) carry **68%** of the excess squared error. Once both teams have six games the gap is 0.32 points. This agrees with the 2025 holdout table (late FBS-FBS 12.005 vs 11.946; early 13.27 vs 12.18) and with `ncaaf_inv_weekly_261127.md` (79% of the gap in weeks 1-4). The model is close to what scores alone can say; what it lacks is what is known before scores exist (roster, quarterback, coaching, transfers) and anything about FCS teams beyond a class intercept.

**W2. The model's error is almost pure rating error on top of an irreducible game-noise floor.** (verified)
Close RMSE 15.40, model RMSE 16.25: excess variance 26.9, i.e. 5.2 points per game, equal to the observed sd of (model - close) of 5.16. Correlation between the model's residual and the close's residual is 0.948 (0.977 late season). So about 90% of every forecast error is game noise nobody predicts, and the part that is the model's own is a rating disagreement of about 3.4 points per game late in the season (about 2.4 per team). No change of distribution or loss function touches that; only better team-strength estimates do.

**W3. The ridge family is at a noise plateau.** (verified from `ablations.md`)
Kept steps have z = 0.9 to 1.35 (M1 +0.140 se 0.104, M2 +0.107 se 0.088, M5 +0.059 se 0.064, M9 +0.028 se 0.022); the dropped M7 has z = 0.98. Kept and dropped are the same size relative to their error. The earlier K=71 feature screen (`ncaaf_wave1/inventory.md` section 1) passed none of V1, V3, V4, N1-N3, N5-N7, N9-N12. More features from the same box scores will not move it.

**W4. The market knows persistent team-level things the model does not, and that knowledge is recoverable from earlier games.** (verified, new)
For each team, take the mean of (close-implied margin minus model margin) over its **earlier games this season** (shrunk n/(n+2)). The home-minus-away difference of that term predicts the model's residual in the *next* game with slope **+0.645 (se 0.070)** pooled 2019-2024, positive in every season 2018-2024 (0.41 to 0.97). Totals: **+0.687 (se 0.077)**. This game's line is not used. So the disagreement is not only weekly noise: part of it is durable team information (plausibly an injured quarterback or a roster the box scores have not yet revealed) that carries to the next game. The slope is a regression coefficient, not a share: used as a correction the term is worth about 0.09 margin MAE and 0.15 total MAE (idea 1), against a model MAE near 12.9.

**W5. The ratings do not under-react to their own results; it is not a filtering problem.** (verified, new)
The model's own lagged residual (team's mean residual in earlier games this season, shrunk) has slope **-0.037 (se 0.045)** on the next margin residual and **+0.001 (se 0.044)** on totals; walk-forward gain +0.003 [-0.009, +0.016] margin, 2 of 4 seasons. Together with M3 (half-life, dropped) and the v6.1 level tracker (no error gain), this says faster or time-varying updating of the same inputs has nothing left to find.

**W6. Outcome shape is not the problem.** (verified)
Standardised margin residuals 2019-2024: sd 0.988, excess kurtosis +0.07, skew -0.09, P(|z| > 2) = 4.0% (normal 4.6%). Tiered sd (iv-a/iv-b), Student-t (D1) and key numbers (D2) all failed their rules. Moneyline probabilities are calibrated (slope 0.97-1.03).

**W7. Cover and over probabilities are differences of two nearly identical forecasts.** (established; restated because it explains the picks)
A cover probability is driven by (model - line), sd 3.4 to 5.2 points, which is mostly the model's own rating error (W2). That is why its slope against results is about 0 (pooled 2017-25 +0.02 margin, +0.08 total) and why better margin MAE did not produce better picks: the new model moved 0.5 MAE points toward the line and is still 0.5 to 1.1 behind it. Picks are selected on the model's error term. Higher claimed edge selects larger error.

**W8. Totals: the gap is flat across the season (0.15 to 0.41, largest at 6+ games), so it is not a prior problem.** (verified size; cause not verified)
Total gap to the close: gp0 +0.29, 1-2 +0.27, 3-5 +0.15, 6+ +0.41, FBS-FCS +0.74. Own-residual persistence is zero, but the lagged market gap carries (W4). The cause is in-season information the box scores lack (personnel, scheme, possibly forecast weather).

### Not verified
- Whether W4 holds on 2025 and 2026 (deliberately not read).
- Whether the missing information is specifically quarterback or injuries; there is no timestamped feed to test it. W4 shows it exists and persists, not what it is.
- Weather on totals: observed weather already failed its rule (`cfb_weather_bound.md`); forecast weather was never testable.
- Garbage time: the filter was *worse* (M6 -0.122 margin MAE), so score effects are not obviously hurting, but only one filter definition was tried.
- Replay mis-specification: judged from outputs only. The tripwire did not fire and the model is behind the close in every bucket, which is what a leak-free model looks like; the admission rule is stated in `nf_frame.py:6-7` and `:44` (history admitted only when kickoff + 5 h <= T and on an earlier ET date). I did not audit `nf_ratings.py`, `nf_model.py` or `nf_eval.py` line by line, so "no leak" is not a finding. The only defect found is a display bug (section 4).
- The v5 engine's hand-set constants were chosen with sight of 2016-2025, so the stack gain in idea 2 is optimistic by an unknown amount.
- NBA and NCAAB: nothing new run. Ideas 5 and 6 below are untested transfers.

## 2. HOW TO IMPROVE (ranked: accuracy gain, then effort, then point-in-time risk)

Every experiment below: rolling origin on 2018-2024 with the keep rule in section 0, then **one pre-registered read** on 2025 and on 2026 games, then shadow-forward. For anything that goes into the production engine, use `validation.py::build_walk_forward_rows(store, sport, minimum_history_games=..., end_date=...)` and `chronological_split(rows, train_fraction=0.60, validation_fraction=0.20, train_end_date=..., validation_end_date=...)`, fit on train only. Be honest that no clean lined holdout before 2026-12 remains; the forward season is the real test.

### 1. Lagged market-gap rating correction (data on disk, unused; not this game's line)
- **Change:** add to margin and total a term b x [team's shrunk mean of (earlier-game close minus model) this season], home minus away for margin, home plus away for total. Equivalent to letting earlier lines correct the team rating.
- **Evidence:** walk-forward 2021-2024, margin MAE gain **+0.089 [+0.032, +0.144], 4 of 4 seasons** (b = 0.60 to 0.66, stable); total MAE gain **+0.146 [+0.076, +0.217], 4 of 4**. Insensitive to the shrink constant (k = 1, 2, 4: +0.092, +0.089, +0.083). Holds late season (min games >= 3: +0.131, +0.112, +0.019, +0.140). Clustered intervals: by ET date [+0.036, +0.140] margin, [+0.075, +0.216] total; by team-season [+0.037, +0.143] and [+0.078, +0.212]. For scale only (not like for like: the ablation steps are 2024-only and selection-biased), the kept ablation steps were +0.140, +0.107, +0.059, +0.028 on margin and +0.037, +0.031 on totals.
- **Is it new?** I searched `outputs/ncaaf/ncaaf_inv_linecorr_261127.md`, `ncaaf_inv_features_261127.md` and `ncaaf_improvement_phase1_261127.md` for lagged / previous-game lines and market-implied ratings and found no such test. The earlier line studies (S_LINE, S_ENS, v6 residual, v6.2) all used **this game's** line and asked whether a correction beats it; none used earlier games' lines as a rating input.
- **Data:** ESPN closes 2016-2025 on disk for training. Serving: lines of already-played games from the existing pre-kickoff capture (from 2026-11-15), the ledger's logged decision-time lines for games before that, or CFBD `/lines` (one call per week; shared quota).
- **Implementation risks:** the coefficient (0.60 to 0.66) is relative to the unregistered research model and must be re-fitted per engine (v5.2, v7.1). Training on ESPN consensus closes while serving another line source is a train/serve parity risk: pin one definition (last pre-kickoff consensus line) and test parity on the weeks where both exist.
- **Point-in-time:** an earlier game's close is fixed at its kickoff, before T. Fail closed: no earlier lined game means the term is 0 by the shrink; a stale line archive is `NO_CALL`. Shadow-first behind its own feature-name constant.
- **Moves:** margin and total MAE about 0.1; Brier slightly. Picks: model-minus-line gaps shrink, so fewer and smaller claimed edges; expect the record to drift toward a coin flip at the price rather than improve.
- **Kill test:** the pre-registered 2025 read with b frozen at the 2018-2024 value; kill if the paired gain interval includes 0.

### 2. Out-of-fold stack of structurally different engines (not a feature addition)
- **Change:** final margin = a + w1 x ridge + w2 x v5 engine (Elo-type, cross-season carry), weights fitted on earlier seasons only.
- **Evidence:** walk-forward 2021-2024 margin MAE gain **+0.115 [+0.055, +0.172], 4 of 4** (weights about 0.65 on the ridge, 0.50 on v5 raw). Stack plus idea 1: **+0.195 [+0.117, +0.269], 4 of 4**; on early and FBS-FCS games +0.340 [+0.192, +0.496]; on min games >= 3, +0.143 [+0.054, +0.230], 3 of 4. By ET date: stack [+0.057, +0.175], stack plus idea 1 [+0.123, +0.270]. On lined games 2021-2024 the model's MAE goes 12.918 to 12.735 (reference close 12.184). Totals: no gain (+0.021 [-0.019, +0.059]).
- **Refinement to test with it:** let the weights depend on games played (the gain is +0.340 early and FBS-FCS vs +0.143 late), two or three pinned buckets, no search.
- **Caveat:** v5's hand-set constants were chosen with sight of these seasons, so this is optimistic. Next step is to regenerate walk-forward predictions for v6 ridge and v7.1 (`v71_walk.jsonl` holds features, not predictions) and fit non-negative weights.
- **Point-in-time:** all inputs are existing as-of replays. **Moves:** margin MAE, mostly early season; winner-correct slightly.

### 3. A separate "most accurate forecast" head that takes the current line as an input
- **Change:** serve a second, clearly labelled forecast = line + small fitted correction. The persistence study's fitted weights are [0.00 to 0.06 model, 0.94 to 1.01 close], gain +0.729 margin and +0.415 total MAE (4 of 4), i.e. the close's own accuracy.
- **Why list it:** it is the single largest accuracy gain available and it is legitimate under the research objective (the line is an allowed input). The earlier "market anchor failed" verdicts (v6 residual, v6.2) were judged on edge, not on MAE.
- **Limits:** timestamped lines exist only from 2026-11-15, so it can be validated forward only. It produces no picks by construction (cover and over sit at 50%). Keep it beside the line-free engine, not instead of it. This is an operator decision.

### 4. Preseason and FCS strength: capture now what cannot be backfilled
- **Change:** forward snapshot jobs next summer for anything that prices team strength before week 1: season win totals, conference-title prices, week-1 lines posted months ahead, plus the existing CFBD as-published priors job. Convert to a preseason rating prior; for FCS teams, a published FCS rating if terms allow.
- **Evidence:** W1 (games with 0-2 played and FBS-FCS = 68% of the excess error). A weak on-disk proxy, last season's market gap carried over, has slopes +0.37 (se 0.41) at 0 games, +0.52 (se 0.28) at 1-2, +0.23 (se 0.12) at 3+: right sign, **not confirmed**.
- **Risk:** cannot be validated before 2027; revised CFBD priors and SP+/polls (N9) already failed the screen, so do not expect the gain from CFBD alone.
- **Point-in-time / test / metric:** each snapshot carries its own `observed_at_utc` and is admitted only if earlier than the decision time. Forward capture only; the one historical test available is the carry-over proxy above under the section 0 rule. Metric: margin MAE on games where a team has played 0-2, and on FBS-FCS.

### 5. Port idea 1 to NCAAB (untested; data on disk)
`data/research/ncaab_market/espn_lines.jsonl` (2017-18 to 2025-26) and `v6_projections.jsonl` (as-of, no line input) are exactly the two inputs. The NCAAB early-season gap (< 8 games) is its known weak spot, so the expected sign is the same. Note the served NCAAB total already shrinks to the market line.
- **Point-in-time / test / metric:** same argument as idea 1 (earlier games' closes only). Test: leave-one-season-out or rolling origin on 2022-23 to 2025-26, section 0 rule, bootstrap by date. Metric: spread MAE and total MAE, split at 8 games played. Picks: none expected.

### 6. Port idea 1 to NBA as the injury proxy (untested)
NBA models are team-level with no injuries. A team's recent (line minus model) gap is a point-in-time proxy for who has been out.
- **Point-in-time / test / metric:** earlier games' closes only, short window (last 3 to 5 games, pinned before the run). Walk-forward on the as-of projections already held under `data/research/nba_lab_261127` (I did not open that tree, so availability of as-of projections is unverified). Metric: margin and total MAE, Brier. Picks: the NBA edge finding (not predictive) says not to expect gains.

### 7. Re-estimate the ridge shrinkage jointly with the lagged-gap term (not a feature addition)
With both terms in, the model's own lagged residual takes a coefficient of **-0.21 to -0.26** (it was about 0 alone), and the pair gains +0.114 [+0.053, +0.175] vs +0.089 for the gap alone. That hints the ridge reacts too strongly to recent results once the earlier-line information is present.
- **Point-in-time / test / metric:** no new data. Three pinned arms of kappa / lambda refitted with the gap term in the model, 2018-2024 rolling origin, margin MAE. Thin evidence; do it only after idea 1 survives its 2025 read.

### 8. Sample-dependent probability scale (not a feature addition)
Cover and over probabilities shrunk to 50% were the only keeps of the persistence study (Brier +0.016 and +0.008, 4 of 4 seasons), and NCAAF v5.2 already serves the total shrink. The same logic applied to the *margin mean* is idea 2's games-played-dependent weights. What is left to test is whether, after ideas 1 and 2, the cover and over slopes move off zero at all.
- **Point-in-time / test / metric:** fitted on earlier seasons only. Report the cover and over calibration slope (now 0.00 to 0.03) before and after ideas 1-2. If it stays at zero, keep serving shrunk probabilities; nothing is removed from production either way. Picks: sizing stays near the floor, side selection unchanged.

### 9. Totals: lagged-gap term first, forecast-weather capture second, no structural rebuild yet
The totals gap is flat in season (W8) and the lagged gap is worth +0.15. A drive or play simulator would re-express pace x efficiency, which gained +0.037 (T1) on validation and was a weak positive forward (V7); I rate it low prior, but it is untested.
- **Point-in-time / test / metric:** a forecast archive must store the forecast issue time and be admitted only when issued before T. Forward capture only, no historical test (observed weather failed, see kill list). Metric: total MAE and bias.

### 10. Timestamped starter and availability capture (forward only)
The ESPN injury feed has 3 stale entries and depth charts return nothing (`ncaaf_c/local_audit.md`). A different source is needed, and it pays off only after a season of capture. Idea 1 is the available substitute today.
- **Point-in-time / test / metric:** report timestamp from the source, never fetch time; live-only snapshots can never serve a past decision. Forward capture only. Metric: margin and total MAE on games with a flagged change.

**Not feature additions to the ridge:** 2 (stack), 3 (line-input head), 7 (joint shrinkage), 8 (probability scale); 1 is a rating correction from a different information source. **Data on disk but unused:** 1 (earlier-game closes), 2 (v5 / v6 / v7 as-of replays), 5 (NCAAB lines and as-of projections).

## 3. Kill list

| Idea | Evidence it will not work |
|---|---|
| Kalman / state-space / time-varying ratings on the same inputs | Own lagged residual slope -0.037 (se 0.045), walk-forward +0.003, 2 of 4 seasons (new); M3 half-life dropped; v6.1 level tracker no gain |
| Heteroskedastic, Student-t, mixture or key-number margin distributions | Residuals are normal (kurtosis +0.07, 4.0% beyond 2 sd); iv-a/iv-b, D1, D2 all failed |
| More box-score or play-by-play features in the ridge | K=71 screen passed none; kept and dropped ablation steps are the same size relative to error |
| Garbage-time filter, margin caps | M6 -0.122, M4 -0.108 to -0.213; V2 failed the locked holdout |
| Luck, EPA, havoc, red zone, special teams, rest/travel, coach tenure, rivalry, form | N1-N7, N10-N12 no pass; N4 +0.0013 on holdout |
| League total-level tracking | ii-a +0.001; ii-b -0.021, 0 of 4 seasons |
| FBS-FCS rolling margin term | i-m -0.047 to -0.010, 0 to 1 of 4 seasons |
| Quarterback flags from post-hoc box scores | `outputs/ncaaf/cfb_qb_bound.md`: leaky upper bound (the actual starter is known) still NOT_WORTH_BUILDING on total (validation dMSE 0.70 [-0.45, 1.90], holdout -0.79) and spread (1.99 [-0.23, 4.08]); coverage 2022+ only |
| Observed weather | `outputs/ncaaf/cfb_weather_bound.md`: upper bound NOT_WORTH_BUILDING, total dMSE 0.14 [-0.35, 0.59], spread 0.02 [-0.05, 0.10] |
| Edge caps, probability filters, "skip market X" rules as a fix | R1-R14: none changes the sign; filters select on the model's error term (W7) |
| Shaping the model on 2026 home-cover or over rates | Priced-subset artifacts; full cohort 52.8% and 50.2% |
| Stacking for totals | +0.021 [-0.019, +0.059] (new) |

**Low prior, but untested for NCAAF (inferred, not killed):**
- A drive / play simulator: it would use the same information as the pace x efficiency head (+0.037), and W2 says the limit is information, not form.
- A GBM or other model class on the same features: the only evidence is NCAAB (J2 GBM failed) and the NCAAF line-correction GBMs (S_GBM, T_GBM), which asked a different question.

## 4. Bug found (display only, not fixed)

`scripts/ncaaf_research/model_261128/nf_report.py:247`. Section 4 of the report prints `s["candidates"][0]["value"]` in the "candidate" column next to the name in `s["best_candidate"]`. When the best arm is not the first arm the number belongs to a different arm:

| step | name shown | value shown (first arm) | best arm's real value |
|---|---|---|---|
| M2 | M2_kappa0.8_lambda2 | 12.8154 (kappa0.6_lambda2) | 12.6627 |
| M3 | M3_halflife90 | 12.6623 (halflife45) | 12.6460 |
| M4 | M4_cap_soft35 | 12.8752 (cap_hard28) | 12.7704 |
| M8 | M8_fcs_block_k2 | 12.6481 (k1) | 12.6275 |
| T2 | T2_level_2season | 12.6872 (1season) | 12.6845 |

Reproduce: load `outputs/ncaaf/model_261128/ablations.json`, and for each step compare `candidates[0]` with the candidate whose `arm` equals `best_candidate`. The M2 row reads as "kept although the candidate (12.8154) is worse than the incumbent (12.7701)". Same line: the D1/D2 threshold 0.0005 goes through `num(..., 3)` (`nf_report.py:48-49`, `f"{x:.3f}"`) and prints as 0.001. Keep/drop decisions are unaffected (`ablations.md` has the right numbers).
