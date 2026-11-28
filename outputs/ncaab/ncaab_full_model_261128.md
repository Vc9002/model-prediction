# ncaab-atlas: a standalone NCAAB result-prediction model (build only), 2026-11-28

Written for Vincent. This is research only. Nothing served, promoted, registered, configured, calibrated, ledgered or
bought was changed, and no real-money action was taken.

**Objective** (CLAUDE.md "Research objective", 2026-11-28). The model is built to predict results accurately, and it
is judged on its own accuracy:

- margin and total error (MAE, RMSE, bias);
- winner-correct;
- log-loss and Brier;
- calibration of both the probabilities and the SDs.

Every selection gate is a result-accuracy gate: VALIDATION MAE of the margin or total, and win log-loss for the
moneyline. The market line is an input. It is never a success criterion. There are no bet rules, thresholds, or ask
or fee logic in the model, its spec, its CLI, or its logger.

**Build only.**

- **No 2026-27 outcome was read, joined or scored.** Every accuracy number below is a prior-season (<= 2025-26)
  build diagnostic.
- **No comparison.** There is none against served or against the earlier focus research model
  (`ncaab-research-model-261127`, spec `a6335dc1bc74`, unchanged and not renamed).
- **2026-27 box results enter only as engine history** before each decision's point-in-time cut, as any in-season
  prediction needs. No target game's result is ever an input.
- **One logged exception.** Before the build-only instruction, a scratch script re-tallied the already-published
  full-cohort total CSV (`side_by_side.csv`, read in c405208e) by side. Nothing from it entered any fit or choice.

**Name.**

- **The id is `ncaab-atlas`** in the spec, code, CLI output and logger rows. The working names
  `ncaab-full-research-model-261128` and `ncaab-research-v2` are recorded in the spec.
- **File names were not renamed.** The directory `scripts/ncaab_research/total_261128/` and the file
  `spec_full_261128.json` keep their working names, because renaming them would have added risk for no gain.

## Bottom line

On 2017-18 .. 2025-26, the most accurate prediction this build could make is the line, with a calibrated SD around
it. The team-strength engine is used only when a game has no line.

| Market | Frozen model | Validation (prior seasons) | Holdout (PROVISIONAL) | Engine-only (used without a line) |
|---|---|---|---|---|
| **Total** | point = location = total line; SD ~16.8 (heteroscedastic) | MAE 12.760, RMSE 16.331, bias +0.62; SD z-sd 0.97, 71.4% within 1 SD, 95.7% within 2 | MAE 13.198, bias +0.65; z-sd 0.99, 69.8% / 95.7% | MAE 13.070, bias +0.67; z-sd 0.98, 70.6% / 95.6% |
| **Spread** (home margin) | point = location = spread line; SD ~11.0 | MAE 8.858, RMSE 11.222, bias -0.14, **winner-correct 73.0%**; z-sd 1.02, 68.6% / 94.6% | MAE 8.845, 72.6%; z-sd 1.01, 69.1% / 95.2% | MAE 9.073, winner-correct 71.8%; z-sd 1.03, 67.8% / 94.8% |
| **Moneyline** | P(home win) = Phi(L / (0.936 s)) at the point-in-time spread line | log-loss 0.5244, Brier 0.1776, calibration slope 0.99, **winner-correct 73.0%** | log-loss 0.5190, slope 1.00, 72.6% | log-loss 0.5372, slope 1.09, 71.6% |

What the gates decided:

1. **No correction term passed for total or spread.**
   - **Total.** 12 candidates, counting the intercept. The engine deviation lost MAE (-0.004 [-0.011, +0.003]), and
     line 160+ was significantly worse (-0.013 [-0.025, -0.001]).
   - **Spread.** 6 candidates, counting the intercept. Every MAE gain sits in [-0.007, +0.004].
2. **The served mean added no accuracy** when tested as an optional input, walk-forward by season, in either market.
   It is not used, so the model has no served-model input.
3. **The moneyline offset was rejected** (win log-loss gain -0.00009 [-0.00027, +0.00010]). The probability is the
   line-implied margin distribution with a fitted scale.
4. **The SDs are calibrated.** z-sd is 0.97-1.02, with 68.6-71.4% of results within 1 SD and 94.6-95.7% within 2.
5. **What this means for P(over) and P(home covers).** Both are exactly 50% at the line, on every game. That is not a
   defect: research-v1 put P(over) at 50.3-53.8% on every game because a skewed residual shifted its mean.
   - Atlas fits the probability location on the over/under or cover outcome itself, and nothing earned a shift.
   - A capability test proves the machinery crosses 50% in both directions as soon as an accepted term supports it.

**Change since the first pin (15b0985d14eb, d531cd46).** That pin gated terms on over/under log-loss, the outcome
measured against the line, and left the intercept ungated.

- **Its effect.** It kept the total engine term: +0.00014 log-loss, but 0.000 MAE. Its ungated -0.03-point spread
  intercept put every P(home covers) at 49.9%.
- **The accuracy-only rule changed four things:**
  - the gates went to result MAE;
  - the intercept became a gated term;
  - engines are chosen by engine-only MAE;
  - total and spread got an engine-only mean + SD for rows without a line.
- **The result** is pin `f8e672e28ce1`.

## The model (spec `f8e672e28ce1`)

- **Spec:** `scripts/ncaab_research/total_261128/spec_full_261128.json`.
- **sha256** (canonical JSON content, LF-written, CRLF-proof): `f8e672e28ce18f513a2d92f860eb5c5f685f1bd1c827ae86d4287f4080a12bb4`.
- **Spec sections:**
  - `engines`;
  - `components.total`, `components.spread` and `components.moneyline` (each with `terms`, `intercept`, point,
    probability-location and SD coefficients, plus an `engine_only` fit);
  - `served_model_input` (false / false), `constants`, `K` and `objective`.
- **Build diagnostics:** `outputs/ncaab/total_261128/build_diagnostics.json`, its sha recorded in the spec.

### Team-strength engine (own ratings; no served-model input)

The engine is `inv_ratings_261127/engine.py`, imported unchanged.

- **Opponent adjustment.** A ridge solve over every D1-vs-D1 game played so far, so ratings are net of schedule
  strength.
- **Home court.** A shrunk home-edge term, zero on neutral floors.
- **Carry-over priors.** Each season is seeded from last season's final ratings. A team's prior mean is rho x its own
  last rating + (1 - rho) x its conference mean, with prior strength lam0 games-equivalent.
- **History.** Games on Eastern days strictly before the history cut.
- **The cut** is `forward.pit_cut`: the decision's Eastern day, stepped back while any visible game had not ended
  (tip + 3 h).
- **Team set.** Last season's D1 teams are in the 2026-27 team set before their first game, so a live run and a later
  replay rate them identically from priors. Team membership only; no result enters.
- **Parity gate.** Every feature build re-runs the pinned engines on 200 fixed 2025-26 games and refuses unless they
  match the fit cache to 1e-6. The last run matched to 3.4e-13.

### Total component

- **Engine** (K = 3, chosen by validation engine-only MAE): `points_chain` total, lam0 5, rho 0.8, 30-day recency
  half-life (`t_pt_l5_r0.8_h30`), MAE 13.070. The alternatives are lam0 5 with no decay (13.098) and lam0 2 with no
  decay (13.154).
- **Frozen.**
  - **Point and location:** L, with no intercept and no terms.
  - **SD:** exp(2.805 + 0.0315 x (L - 143)/10 + 0.0051 early - 0.0075 neutral - 0.0069 ldso).
  - **Engine-only:** mean 5.37 + 0.956 x engine total; SD exp(2.823 + 0.0313 x size - 0.0030 early - 0.0035 neutral -
    0.0208 ldso).
- **Stepwise.** Each term was fitted on TRAIN; the gate is a validation MAE gain with a date-clustered 95% lower bound
  above 0.

  | Term | MAE gain [95% CI] | Log-loss (recorded) | Accepted |
  |---|---|---|---|
  | intercept | 0.000 [0.000, 0.000] | +0.00002 | no |
  | engine total - line | -0.0042 [-0.0109, +0.0025] | -0.00029 | no |
  | (engine - line) x early | +0.0001 [-0.0000, +0.0002] | +0.00007 | no |
  | line < 130 | +0.0036 [-0.0006, +0.0076] | +0.00018 | no |
  | line 130-140 | -0.0013 [-0.0064, +0.0042] | -0.00003 | no |
  | line 150-160 | 0.000 [0.000, 0.000] | +0.00001 | no |
  | line 160+ | **-0.0129 [-0.0245, -0.0012]** | -0.00039 | no |
  | December | 0.000 [0.000, 0.000] | -0.00001 | no |
  | February | -0.0003 [-0.0040, +0.0034] | -0.00006 | no |
  | March-April | +0.0002 [-0.0032, +0.0041] | +0.00001 | no |
  | neutral | +0.0025 [-0.0007, +0.0058] | +0.00010 | no |
  | rest minimum | 0.000 [0.000, 0.000] | -0.00010 | no |

- **Served total as an optional input** (walk-forward by season, fit on earlier seasons): MAE gains +0.0041, -0.0058,
  -0.0003. Pooled -0.0007 [-0.0087, +0.0074]. **Not adopted.**
- **Early season** (< 8 games played):

  | Window | Early-season MAE (n) | Rest of season MAE |
  |---|---|---|
  | Validation | 12.675 (1,572) | 12.780 |
  | Holdout | 13.549 (1,568) | 13.104 |

- **Walk-forward by season** (2021-22 .. 2025-26): with no terms the model equals the line in every season (MAE gain
  0.000).

### Spread component (home margin)

- **Same machinery, own fits.** Spread has its own margin engine and selection, its own candidate terms, its own SD
  and its own served-input test.
- **Candidate terms.** Spread tests rest difference, line size and line x early-season rather than line buckets,
  months and rest minimum. These are margin effects; the total terms are scoring-level effects.
- **Engine** (K = 3, validation engine-only MAE):

  | Engine | MAE |
  |---|---|
  | `kalman_margin_chain`, p0 16, q 0.02 per day (`m_kf_p16_q0.02`, chosen) | 9.073 |
  | points, lam0 5 | 9.074 |
  | ridge, lam0 5 | 9.074 |

  The three are a tie.
- **Frozen.**
  - **Point and location:** L, the expected home margin.
  - **SD:** exp(2.380 + 0.0266 x |L|/10 + 0.0151 early + 0.0302 neutral - 0.0177 ldso).
  - **Engine-only:** mean 0.062 + 0.976 x engine margin, its own SD, and a win offset of 0.245.
- **Stepwise:**

  | Term | MAE gain [95% CI] | Log-loss (recorded) | Accepted |
  |---|---|---|---|
  | intercept | 0.000 [0.000, 0.000] | -0.00004 | no |
  | engine margin - line | 0.000 [0.000, 0.000] | -0.00010 | no |
  | (engine - line) x early | -0.0021 [-0.0072, +0.0029] | -0.00015 | no |
  | rest difference | 0.000 [-0.0039, +0.0039] | -0.00006 | no |
  | line size | 0.000 [-0.0001, +0.0000] | -0.00005 | no |
  | line x early | +0.0001 [-0.0009, +0.0012] | -0.00000 | no |

- **Served margin as an optional input** (walk-forward, 2019-20 .. 2025-26): -0.0063, -0.0034, -0.0064, -0.0002,
  -0.0012, -0.0000. Pooled -0.0029 [-0.0060, +0.0006]. **Not adopted.**

  | Window | MAE / RMSE / bias | Winner-correct | SD calibration (z-sd, 1 / 2 SD) |
  |---|---|---|---|
  | Validation | 8.858 / 11.222 / -0.14 | 73.0% (8,069) | 1.02, 68.6% / 94.6% |
  | Holdout (PROV.) | 8.845 / 11.161 / -0.00 | 72.6% (7,406) | 1.01, 69.1% / 95.2% |
  | Engine-only, validation | 9.073 / 11.525 / +0.12 | 71.8% | 1.03, 67.8% / 94.8% |
  | Engine-only, holdout | 9.052 / 11.487 / +0.12 | 71.9% | 1.02, 68.6% / 94.8% |

### Moneyline component

    P(home wins) = Phi((a + m) / (kappa s))

- **Inputs.** m is the spread location at the point-in-time spread line, and s is the spread SD.
- **Frozen fit:** kappa = 0.936.
- **Spread location vs the line:** identical, since no spread term passed.
- **The offset a:** rejected by its win log-loss gate (-0.00009 [-0.00027, +0.00010]), so a = 0.
- **No spread line:** the engine-only margin with its win offset, flagged `basis = engine_only`.

| Variant | Log-loss | Brier | Calibration slope / intercept | Winner-correct |
|---|---|---|---|---|
| Line-anchored, validation | 0.5244 | 0.1776 | 0.99 / -0.02 | 73.0% |
| Line-anchored, holdout (PROV.) | 0.5190 | 0.1758 | 1.00 / 0.00 | 72.6% |
| Engine-only, validation | 0.5372 | 0.1823 | 1.09 / -0.04 | 71.6% |
| Engine-only, holdout (PROV.) | 0.5327 | 0.1809 | 1.09 / -0.06 | 71.9% |

Calibration bins (validation, predicted vs observed):

| Bin | Predicted | Observed |
|---|---|---|
| 0-10% | 6.8% | 4.7% |
| 10-20% | 15.4% | 17.2% |
| 20-30% | 25.5% | 25.0% |
| 30-40% | 34.9% | 39.1% |
| 40-50% | 42.7% | 41.9% |
| 50-60% | 57.0% | 56.3% |
| 60-70% | 65.4% | 62.1% |
| 70-80% | 74.9% | 74.4% |
| 80-90% | 84.9% | 85.2% |
| 90-100% | 95.3% | 95.7% |

### Fail closed and point-in-time (`fm_model.predict(game_row, decision_time)`)

It returns, for all three markets, the mean, the point, the SD, the probability (P(over), P(home covers), P(home wins)),
the `basis` and any NO_CALL.

| NO_CALL | When | Output |
|---|---|---|
| `NO_CALL_ROW_AFTER_DECISION`, `NO_CALL_GAME_STARTED`, `NO_CALL_NO_START_TIME`, `NO_CALL_NO_HISTORY_CUT`, `NO_CALL_HISTORY_AFTER_DECISION`, `NO_CALL_QUOTE_AFTER_DECISION` | PIT violation or missing time / cut | nothing, all markets |
| `NO_CALL_UNRATED_TEAM` | a team with no engine rating | nothing |
| `NO_CALL_NO_LINE` | total / spread without that market's line | engine-only mean + SD (`basis = engine_only`), no probability |
| `NO_CALL_IDENTITY`, `NO_CALL_NEUTRAL_UNKNOWN` | slate / logger: ambiguous team id or neutral flag | nothing |

Rest days count only completed games before the cut.

## Features

| Feature | Total | Spread | Moneyline |
|---|---|---|---|
| Line (L) | total line: location and point anchor | expected home margin: location and point anchor | point-in-time spread line |
| Engine value | points-engine total (h30): engine-only fallback; `dev` tested, rejected | Kalman margin: engine-only fallback; `dev` tested, rejected | engine margin: fallback when no spread line |
| n_min (< 8 games = early) | SD; dev x early tested | SD; dev x early, line x early tested | via spread SD |
| neutral | SD; neutral term tested | SD; engine venue | via spread SD |
| days since opener (log) | SD | SD | via spread SD |
| line size | SD; line buckets tested | SD; line-size term tested | via spread SD |
| month | Dec / Feb / Mar-Apr tested | - | - |
| rest | rest minimum tested | rest difference tested | - |
| served mean (optional) | tested walk-forward, rejected | tested walk-forward, rejected | - |

## Outcome-free 2026-27 prediction profile (no result read; not a comparison)

`fm_profile_2027.py` ran the pinned model on the 1,034 already-built 2026-27 served decision points. The input frame
carries no outcome column, and the script refuses if one appears. All of the points are early season.

| Market | Called | Engine - line, mean (sd) | Probability 1 / 50 / 99% | Share above 50% |
|---|---|---|---|---|
| Total | 610 / 610 | +0.70 (4.62) | 50.0 / 50.0 / 50.0% | 0% (exactly 50%) |
| Spread | 301 / 301 | -0.30 (2.81) | 50.0 / 50.0 / 50.0% | 0% (exactly 50%) |
| Moneyline | 123 / 123 | +0.24 (3.03) | 17.7 / 59.1 / 99.6% | 67% |

**Shadow-logger replay** (dry run at 2026-11-28 15:00Z, to a scratch log):

- **Rows logged:** 174.
  - spread: 58, line-anchored;
  - moneyline: 58, line-anchored;
  - total: 16 line-anchored, plus 42 with no line yet, which logged the engine-only mean and SD with
    `NO_CALL_NO_LINE`.
- **A second run added 0 rows** (first row wins).
- **Row content** is predictions only: no ask, bet, edge or PnL field.

## Commands

- **Rebuild** (prior seasons only; a few minutes) and verify:

  ```
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_fit.py discover
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_fit.py pin
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_fit.py verify-pin
  ```

- **Read-only slate.** It prints and writes nothing, and the ledger is opened read-only. `--game` needs no ledger;
  `--parity` re-checks the engine.

  ```
  .venv\Scripts\python scripts\ncaab_research\total_261128\predict_slate.py --allow-2027-history [--date YYYY-MM-DD] [--parity] [--json]
  .venv\Scripts\python scripts\ncaab_research\total_261128\predict_slate.py --allow-2027-history --game "150,2,0,2026-11-30T00:00:00Z,145.5,3.5"
  ```

- **Shadow logger** (predictions only; no scoring; first row per game and market wins; never after tip). Run it
  after each daily forecast run on a game day:

  ```
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_shadow_logger.py --allow-2027-history
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_shadow_logger.py --allow-2027-history --replay-at <UTC> --log <scratch path>
  ```

- **Outcome-free profile:**

  ```
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_profile_2027.py --allow-2027-history
  ```

- **Tests** (26):

  ```
  .venv\Scripts\python -m pytest tests\research\test_ncaab_atlas_261128.py -o addopts='' -q
  ```

  They cover:

  - the pin and the LF/CRLF proof;
  - tamper refusal;
  - the no-served-input flag;
  - every PIT NO_CALL;
  - the unrated team;
  - no line, which keeps the engine-only mean and SD;
  - the box-history cut (a game on the cut day is invisible);
  - the `pit_cut` step-back;
  - rest before the cut;
  - determinism;
  - the probability range;
  - the moneyline on both sides of 50% and monotone in the line;
  - the pinned line probabilities following the accepted terms;
  - the location machinery crossing 50% both ways;
  - the manual slate never opening the ledger;
  - the logger's first-row-wins, no-post-tip rule and predictions-only rows.

  Mutation proof: disabling the history-after-decision check, or counting rest past the cut, fails 2 tests. Both were
  restored.

## Files

| File | Role |
|---|---|
| `scripts/ncaab_research/total_261128/fm_common.py` | paths, id, numerics (earlier modules imported unchanged) |
| `scripts/ncaab_research/total_261128/fm_prior.py` | prior-season frames (guarded phase-1 join, engine cache, rest) |
| `scripts/ncaab_research/total_261128/fm_fit.py` | selection (accuracy gates), diagnostics, freeze, pin |
| `scripts/ncaab_research/total_261128/fm_model.py` | the model: `predict_frame`, `predict`, `pit_check`, `load_spec` |
| `scripts/ncaab_research/total_261128/fm_features.py` | 2026-27 PIT engine inputs and parity gate |
| `scripts/ncaab_research/total_261128/predict_slate.py` | read-only slate CLI |
| `scripts/ncaab_research/total_261128/fm_shadow_logger.py` | read-only shadow logger (predictions only) |
| `scripts/ncaab_research/total_261128/fm_profile_2027.py` | outcome-free prediction profile |
| `scripts/ncaab_research/total_261128/spec_full_261128.json` / `.sha256` | pinned spec |
| `outputs/ncaab/total_261128/build_diagnostics.json` | every prior-season number above |
| `outputs/ncaab/total_261128/profile_2027_outcome_free.json` | the outcome-free profile |
| `tests/research/test_ncaab_atlas_261128.py` | tests |
