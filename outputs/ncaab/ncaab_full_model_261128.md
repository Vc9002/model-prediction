# ncaab-atlas: a standalone NCAAB result-prediction model (build only), 2026-11-28

Written for Vincent. This is research only. Nothing served, promoted, registered, configured, calibrated, ledgered
or bought was changed, and no real-money action was taken.

**Objective** (CLAUDE.md "Research objective", 2026-11-28). The model is built to predict results accurately. It is
judged on its own accuracy: margin and total error (MAE, bias), winner-correct, log-loss / Brier and calibration
(probability and SD). It is not built, framed or judged as beating the market. The market line is one of its inputs;
it is not a success criterion. There are no bet rules, thresholds, ask or fee logic in the model, its spec, or its
logger.

**Build only.**

- **No 2026-27 outcome was read, joined or scored.** Every accuracy number below is a prior-season (<= 2025-26)
  build diagnostic.
- **No comparison.** There is none against served or against the earlier research model (`ncaab-research-model-261127`,
  spec `a6335dc1bc74`, unchanged and not renamed).
- **2026-27 box results are an input, not an outcome.** They enter only as the engine's history before each
  decision's point-in-time cut, as they must for any in-season prediction. No target game's result is ever an input.
- **One logged exception.** Before the build-only instruction, a scratch script re-tallied the already-published
  full-cohort total CSV (`side_by_side.csv`, read in c405208e) by side. Nothing from it entered any fit or choice.

**Name.**

- **The id is `ncaab-atlas`.** The working names `ncaab-full-research-model-261128` and `ncaab-research-v2` are
  recorded in the spec.
- **File names were not renamed.** The directory `scripts/ncaab_research/total_261128/` and the file
  `spec_full_261128.json` keep their working names, because renaming them would have added risk for no gain.

## Bottom line

| Market | What the frozen model is | Validation accuracy (prior seasons) | Probability range |
|---|---|---|---|
| **Total** | Line-anchored: location = L + 0.11 - 0.065 x (engine total - L); heteroscedastic SD ~16.8 | MAE 12.760, bias +0.62, log-loss 0.69298, SD z-sd 0.97 (71.5% within 1 SD, 95.7% within 2) | Validation 49.7-50.7%. On the 2026-27 inputs it is 48.0-52.5% (outcome-free profile below), 56% of games above 50% |
| **Spread** (home margin) | Line-anchored: location = the line (no correction term passed); SD ~11.0 | MAE 8.858, bias -0.14, log-loss 0.69319, **winner-correct 73.0%**, SD z-sd 1.02 (68.5% / 94.6%) | 49.9% on every game: no term earned a correction |
| **Moneyline** | P(home win) = Phi((0.058 + L) / (0.94 s)); engine-only fallback without a spread line | Log-loss 0.5245, Brier 0.1777, calibration slope 1.00, **winner-correct 73.0%** | 10-99%; on the 2026-27 inputs 18-100%, 67% above 50% |

What the build found, in accuracy terms:

1. **The line is the most accurate single input, so the model anchors on it.** The team-strength engine on its own
   is less accurate on every prior window:

   | Measure (validation) | Engine alone | Line input |
   |---|---|---|
   | Margin MAE | 9.07 | 8.86 |
   | Total MAE | 13.33 | 12.76 |
   | Winner-correct | 71.5% | 73.0% |

2. **Corrections.** Of 16 pre-declared terms, one improved validation log-loss: the total engine's deviation from
   the line. Its gain is small (+0.00014 [+0.00005, +0.00023]) and its sign is negative: when the engine runs above
   the line, the game finishes slightly under it.
3. **No spread term helped.** Engine, early-season engine, rest, line size and line x early were all tested.
4. **The served mean added no accuracy** when tested as an optional input, walk-forward by season, in either market.
   It is not used.
5. **The probabilities are well calibrated, and the SDs are calibrated** (z-sd 0.97-1.02, 1-SD coverage 68.5-71.5%).
6. **research-v1's always-over defect is gone.** P(over) is fitted on the outcome itself.

## The model (spec `15b0985d14eb`)

- **Spec:** `scripts/ncaab_research/total_261128/spec_full_261128.json`.
- **sha256** (canonical JSON content, LF-written, CRLF-proof): `15b0985d14ebf513576cf625acb760bdbdfbcf5c4fd4f92ebca2f1f81fb1e36d`.
- **Build diagnostics:** `outputs/ncaab/total_261128/build_diagnostics.json`, sha `50b3e9ed12fa...`, recorded inside
  the spec.
- **Spec sections:** `engines`, `components.total`, `components.spread`, `components.moneyline` (with `location_fit`
  and `engine_only`), `constants`, `K`, `served_model_input` (false / false) and `objective`.

### 1. Team-strength engine (own ratings, no served-model input)

The engine is `inv_ratings_261127/engine.py`, imported unchanged.

- **Total:** `points_chain`, lam0 2, rho 0.8, no recency decay.
  - Each game gives two side observations: points scored = league level + offense(team) - defense(opponent) +/- half
    the home edge.
  - Neutral floors carry no home edge.
  - The home edge and the league level are shrunk toward last season's values.
  - Predicted total = 2 x level + O_h - D_a + O_a - D_h.
- **Margin** (spread, moneyline fallback): `points_chain`, lam0 5, rho 0.8, no decay; predicted home margin = home side
  - away side.
- **Opponent adjustment and schedule strength.** A ridge solve over every game so far, so each rating is net of the
  opponents faced.
- **Early-season priors.** Each season is seeded from last season's final ratings. A team's prior mean is 0.8 x its own
  last rating + 0.2 x its conference mean, with prior strength lam0 games-equivalent, so this season's evidence weighs
  n / (n + lam0).
- **Returning production** is not in the engine (see "Not adopted").
- **History.** D1-vs-D1 games on Eastern days strictly before the history cut.
- **The cut** is `forward.pit_cut`: the decision's Eastern day, stepped back while any visible game had not ended (tip
  + 3 h) by the decision time.
- **Engine choice:** K = 3 per market, by the lowest validation log-loss of the `dev` component.

  | Market | Candidates |
  |---|---|
  | Total | `t_pt_l2_r0.8_h0` (chosen), `t_pt_l5_r0.8_h0`, `t_pt_l5_r0.8_h30` |
  | Margin | `m_pt_l5_r0.8_h0` (chosen), `m_rg_l5_r0.8_h0_c0`, `m_kf_p16_q0.02` |

  The three margin engines tie to 4 decimals.

### 2. Total and spread: the same machinery, separate fits

For a line L (the total line, or for spread the expected home margin):

    P(above L) = Phi((a + X b) / s),      s = exp(Z g),      point = L + q0 + X beta

- **X** holds the accepted correction terms.
- **Why a and b are fitted on the binary outcome** (probit with a fixed heteroscedastic s):
  - The total residual (actual - ESPN close) is right-skewed. Over the prior seasons its mean was +0.58 to +1.20
    points, while the over rate was 49.2-51.7% and the median about 0.
  - A Normal centred on the mean therefore leans over on every game: research-v1's defect.
  - The binary fit puts the probability location where the outcome rate actually is.
- **Point estimate** for MAE / bias: a median (LAD) regression on the same terms. It is reported apart from the
  probability location.
- **SD.** Z = [1, line size, early (< 8 games), neutral, log days since opener], fitted by Gaussian NLL on the
  6-MAD-trimmed residual.

  | Component | Frozen g |
  |---|---|
  | Total | 2.805 + 0.032 x (L - 143)/10 + 0.006 early - 0.008 neutral - 0.007 ldso |
  | Spread | 2.380 + 0.027 x \|L\|/10 + 0.015 early + 0.030 neutral - 0.018 ldso |

**Why spread has the same design, and where it differs.** Spread got the full process: its own margin engine and
engine selection, five pre-declared terms, its own SD and calibration, the served-input test, the walk-forward and
its own spec section.

- **Different terms.** Spread uses rest difference, line size and line x early, not line buckets, months and rest
  minimum. Those are the plausible margin effects; the total ones are scoring-level effects.
- **Home court** sits inside the engine, as a separate shrunk home-edge term that is zero on neutral floors.
- **The line is the anchor** because the line-anchored location is more accurate than the engine-only margin on every
  prior window. Engine-only is kept as the moneyline fallback for rows with no spread line.

### 3. Moneyline

    P(home wins) = Phi((a_ml + m) / (k_ml s))

- **m** is the spread location at the point-in-time spread line, which here is the line itself.
- **Fit:** a_ml = 0.058, k_ml = 0.94, fitted on the binary win outcome.
- **The tested alternative.** The spread-location variant was tested; it is identical, because no spread term passed.
- **Fallback with no spread line:** engine-only. Mean = 0.163 + 0.929 x engine margin, its own SD, offset 0.226. It is
  flagged `basis = engine_only`.

### 4. Fail closed and point-in-time (`fm_model.predict(game_row, decision_time)`)

| NO_CALL | When |
|---|---|
| `NO_CALL_ROW_AFTER_DECISION` | the keyed row was created after the decision |
| `NO_CALL_GAME_STARTED` | tip <= decision |
| `NO_CALL_NO_START_TIME` / `NO_CALL_NO_HISTORY_CUT` | missing |
| `NO_CALL_HISTORY_AFTER_DECISION` | history cut later than the decision's Eastern day |
| `NO_CALL_QUOTE_AFTER_DECISION` | an input observed after the decision |
| `NO_CALL_UNRATED_TEAM` | no engine rating for a team |
| `NO_CALL_NO_LINE` | spread / total probability without that market's line |
| `NO_CALL_IDENTITY`, `NO_CALL_NEUTRAL_UNKNOWN` | slate / logger: team id not unique, neutral flag unknown |

- **Rest** counts only completed games before the cut.
- **Parity gate.** `fm_features.build_points` re-runs the pinned engines on 200 fixed 2025-26 games and refuses unless
  they match the cache the model was fitted on to 1e-6. The last run matched to 3.4e-13.

## Features

| Feature | Definition | In the frozen model |
|---|---|---|
| L | total line / expected home margin (prior: ESPN close; 2026-27: the served row's line at decision) | anchor, all markets |
| E_total | points-engine total (lam0 2, rho 0.8) | total: dev = (E_total - L)/10 |
| E_margin | points-engine home margin (lam0 5, rho 0.8) | moneyline fallback |
| n_min | fewer games played of the two teams, before the cut | SD (early = n_min < 8) |
| neutral | neutral floor | SD; engine venue |
| dso | days since season opener | SD (log) |
| month, rest_h / rest_a | game month; days since last game (cap 7) | tested, not accepted |
| served_mu | served mean (optional input) | tested walk-forward, not accepted |

## Prior-season build diagnostics (accuracy only)

- **Split:** the phase-1 chronological 60/20/20 (train < 2023-12-18, validation to 2025-02-08, holdout to
  2026-04-06).
- **Holdout is PROVISIONAL.** Phase 1 already read it.
- **CIs** are date-clustered bootstraps.
- **The selection gate** is a validation log-loss improvement whose 95% lower bound is above 0.

### Total

| Term (tested in this order) | Log-loss gain [95% CI] | MAE gain | Accepted |
|---|---|---|---|
| dev (engine total - line) | +0.00014 [+0.00005, +0.00023] | 0.000 | **yes** |
| dev x early | +0.00002 [-0.00007, +0.00011] | +0.004 | no |
| line < 130 | +0.00004 [-0.00020, +0.00030] | +0.004 | no |
| line 130-140 | -0.00005 [-0.00012, +0.00003] | -0.001 | no |
| line 150-160 | +0.00003 [-0.00005, +0.00012] | +0.000 | no |
| line 160+ | -0.00043 [-0.00086, +0.00004] | -0.009 | no |
| December / February / March-April | -0.00003 / -0.00011 / +0.00001 (all CIs span 0) | +0.003 / -0.000 / +0.006 | no |
| neutral | +0.00011 [-0.00008, +0.00030] | +0.008 | no |
| rest minimum | -0.00013 [-0.00033, +0.00004] | +0.002 | no |

**Why the line buckets fail.** The earlier segment biases were the served projection's errors relative to the line.
Once the model anchors on the line, those terms have nothing left to correct.

| Window | n | MAE / RMSE / bias | Log-loss | Brier | P(over) 1-99% | SD calibration: z-sd, within 1 / 2 SD |
|---|---|---|---|---|---|---|
| Validation | 8,090 | 12.760 / 16.331 / +0.62 | 0.69298 | 0.24992 | 49.7-50.7% | 0.97, 71.5% / 95.7% |
| Holdout (PROV.) | 7,412 | 13.198 / 16.736 / +0.65 | 0.69314 | 0.25000 | 49.7-50.7% | 0.99, 69.8% / 95.7% |

- **Calibration bins** (validation): 40-50%, 901 games, 49.9% predicted vs 45.6% observed; 50-60%, 7,165 games, 50.3%
  vs 50.9%.
- **Early season** (< 8 games): MAE 12.68 on 1,572 games; 12.78 on the rest.
- **Walk-forward by season** (fit on earlier seasons): log-loss gain from the dev term by season:

  | Season | 2021-22 | 2022-23 | 2023-24 | 2024-25 | 2025-26 |
  |---|---|---|---|---|---|
  | Log-loss gain | -0.00009 | +0.00006 | +0.00009 | +0.00025 | +0.00013 |

- **Served mean as an optional input** (walk-forward by season): +0.00017, -0.00004, +0.00025. Pooled +0.00013
  [-0.00006, +0.00032]. **Not adopted** (rule: pooled lower bound > 0 and every season gains).
- **The frozen fit** (every <= 2025-26 row) has a larger dev coefficient than the train fit:

  | Fit | Probability location | Point (median) |
  |---|---|---|
  | Train | -0.021 per point | about 0 |
  | Frozen | -0.065 per point | -0.070 per point |

### Spread (home margin)

| Term | Log-loss gain [95% CI] | Accepted |
|---|---|---|
| dev (engine margin - line) | -0.00005 [-0.00011, +0.00002] | no |
| dev x early | -0.00015 [-0.00041, +0.00011] | no |
| rest difference | -0.00007 [-0.00034, +0.00021] | no |
| line size | -0.00019 [-0.00051, +0.00015] | no |
| line x early | -0.00004 [-0.00018, +0.00011] | no |

| Window | n | MAE / RMSE / bias | Winner-correct | Log-loss | SD calibration: z-sd, within 1 / 2 SD |
|---|---|---|---|---|---|
| Validation | 8,091 | 8.858 / 11.222 / -0.14 | 73.0% (engine alone 71.5%) | 0.69319 | 1.02, 68.5% / 94.6% |
| Holdout (PROV.) | 7,407 | 8.845 / 11.161 / -0.00 | 72.6% (engine alone 71.8%) | 0.69318 | 1.01, 69.1% / 95.2% |

- **Cover outcome rate** was 49.5% on both windows. The frozen location offset (-0.03 points) gives 49.9% on every
  game.
- **Served margin as an optional input** (walk-forward, 2019-20 .. 2025-26): -0.00036, -0.00010, -0.00032, +0.00002,
  -0.00012, -0.00001. Pooled -0.00015 [-0.00035, +0.00008]. **Not adopted**.

### Moneyline

| Variant | Validation log-loss | Brier | Calibration slope / intercept | Winner-correct | Holdout log-loss (PROV.) |
|---|---|---|---|---|---|
| Line-anchored (chosen) | 0.5245 | 0.1777 | 1.00 / -0.04 | 73.0% | 0.5190 (72.6%) |
| Engine-only fallback | 0.5368 | 0.1823 | 1.09 / -0.08 | 71.4% | 0.5322 (72.1%) |

Calibration bins (validation):

| Predicted bin | Predicted | Observed |
|---|---|---|
| 0-10% | 6.5% | 4.7% |
| 20-30% | 24.9% | 24.5% |
| 40-50% | 43.3% | 41.9% |
| 60-70% | 64.4% | 61.8% |
| 90-100% | 95.3% | 95.7% |

### K (everything tried)

| Item | K |
|---|---|
| Engines | 3 per market |
| Terms | 11 total + 5 spread |
| Served-input tests | 2 |
| Moneyline location | 1 |

The walk-forward is a diagnostic only.

### Outcome-free 2026-27 prediction profile (no result read; not a comparison)

`fm_profile_2027.py` ran the pinned model on the 1,034 already-built 2026-27 served decision points
(`focus_261127/full/full_frame.parquet`, which carries no outcome column, and the script refuses if one appears). It
checks that the probabilities behave on live inputs. All points are early season (< 8 games).

| Market | Points called | Engine - line, mean (sd) | Probability 1 / 5 / 50 / 95 / 99% | Share above 50% |
|---|---|---|---|---|
| Total | 610 / 610 | +1.08 (5.79) | 48.0 / 48.6 / 50.1 / 51.4 / 52.5% | 56% |
| Spread | 301 / 301 | -0.18 (2.75) | 49.9% on every game | 0% |
| Moneyline | 123 / 123 | +0.22 (3.26) | 17.9 / 27.8 / 59.3 / 87.5 / 99.6% | 67% |

## Defects fixed

1. **Always-over (research-v1)**, where P(over) was 50.3-53.8% on every game. Atlas's probability location is fitted
   on the over/under outcome. A test proves the machinery crosses 50% both ways when a term supports it.
2. **Served dependence.** No served-model output is an input. The served mean was tested and not adopted.
3. **Point-in-time.**
   - The history cut is the decision-time `pit_cut`.
   - Rest is counted only before the cut.
   - The engine parity gate is enforced at feature build.
   - Mutation proof: disabling the history-after-decision check, or counting rest past the cut, fails 2 tests (run
     2026-11-28 and restored).
4. **Not adopted.**
   - **Returning production:** no validated term existed for it in this engine.
   - **A separate tempo rating:** the points engine already prices scoring level through O/D points.
   - **Recency half-life:** lost the engine selection (log-loss 0.6934 vs 0.6930).
   - **Line buckets:** failed.

## Commands

- **Rebuild** (prior seasons only, a few minutes) and verify:

  ```
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_fit.py discover
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_fit.py pin
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_fit.py verify-pin
  ```

- **Read-only slate.** It prints and writes nothing, and the ledger is opened read-only. `--parity` re-checks the engine;
  `--game` needs no ledger at all.

  ```
  .venv\Scripts\python scripts\ncaab_research\total_261128\predict_slate.py --allow-2027-history [--date YYYY-MM-DD] [--parity] [--json]
  .venv\Scripts\python scripts\ncaab_research\total_261128\predict_slate.py --allow-2027-history --game "150,2,0,2026-11-30T00:00:00Z,145.5,3.5"
  ```

- **Shadow logger.** It records predictions only, with no scoring and no ask / bet / edge columns. Run it after each
  daily forecast run on a game day.

  ```
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_shadow_logger.py --allow-2027-history
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_shadow_logger.py --allow-2027-history --replay-at <UTC> --log <scratch path>
  ```

- **Outcome-free profile:**

  ```
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_profile_2027.py --allow-2027-history
  ```

- **Tests** (27):

  ```
  .venv\Scripts\python -m pytest tests\research\test_ncaab_atlas_261128.py -o addopts='' -q
  ```

## Files

| File | Role |
|---|---|
| `scripts/ncaab_research/total_261128/fm_common.py` | paths, id, numerics (earlier modules imported unchanged) |
| `scripts/ncaab_research/total_261128/fm_prior.py` | prior-season frames (guarded phase-1 join, engine cache, rest) |
| `scripts/ncaab_research/total_261128/fm_fit.py` | selection, diagnostics, freeze, pin |
| `scripts/ncaab_research/total_261128/fm_model.py` | the model: `predict_frame`, `predict`, `pit_check`, `load_spec` |
| `scripts/ncaab_research/total_261128/fm_features.py` | 2026-27 PIT engine inputs and parity gate |
| `scripts/ncaab_research/total_261128/predict_slate.py` | read-only slate CLI |
| `scripts/ncaab_research/total_261128/fm_shadow_logger.py` | read-only shadow logger (predictions only) |
| `scripts/ncaab_research/total_261128/fm_profile_2027.py` | outcome-free prediction profile |
| `scripts/ncaab_research/total_261128/spec_full_261128.json` / `.sha256` | pinned spec |
| `outputs/ncaab/total_261128/build_diagnostics.json` | every prior-season number above |
| `outputs/ncaab/total_261128/profile_2027_outcome_free.json` | the outcome-free profile |
| `tests/research/test_ncaab_atlas_261128.py` | tests |
