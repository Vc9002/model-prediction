# NCAAB v10 Spread/Moneyline & Total Overhaul

**Date:** 2026-12-13  
**Scope:** Historical training on seasons `2022-2026` (`< 2026-07-01`); zero 2026-27 games read during training or calibration. Deployed as **Flat-only shadow challengers** alongside serving champions `ncaab-spread-v8` and `ncaab-total-v6` so active `A4` W3 and `A5` v6.1 sealed tests remain uncontaminated.

---

## 1. Root-Cause Motivation

Live review on `2026-12-12` showed stark divergence between `ncaab-spread-v8` moneyline and spread performance:
- **Moneyline (`ncaab-spread-v8`):** `4-1-0` (`80.0%` hit, `+$36.65`, `+70.60%` ROI in paper auto-buyer) because moneyline operates directly on market-free margin probabilities.
- **Spread (`ncaab-spread-v8`):** `35-59-0` (`-$164.98`, `-31.00%` ROI) with raw Brier `0.2614` (`n=151`) and calibration slope `0.0775` (`ECE=0.1086`). Serving unshrunk market-free margins (`w = 1.0`) against tight closing lines manufactures overconfident spread cover probabilities (pooled 2023-2026 OOF `cover_brier=0.25377`, slope `0.204`).
- **Total (`ncaab-total-v6`):** Static linear baseline (`17.1490` raw OOF RMSE, `16.7483` line-aware OOF RMSE, `ou_brier=0.25412`) lacks `v7`'s 86 boxscore/pace features, early-prior shrinkage, causal same-season `league_level` tracker, non-linear tree/MLP residual blend, and OOF line shrinkage.

---

## 2. Architecture Overview

### `ncaab-spread-v10` (`src/model_prediction/models/ncaab_spread_v10.py`)
- **Artifact:** `config/models/research/ncaab-spread-v10.json`
- **SHA-256 `artifact_hash`:** `79f6f4187efe6a8a40d3c52be29f2c05763d037fabc1568e1f20b66f4f6ee2da`
- **Core features:** Canonical 63 `V8_FEATURE_NAMES` + `v7_mean` anchor + exact `n_min` exposed by `NCAABSpreadModelV8._last_n_min_by_id` (non-D1 teams fall back to `ncaab-spread-v6`).
- **Frozen `search_v10` Greedy-10 ensemble:**
  - `ridge a100 decay1.0`, `interact late` (4x), `weight skip_openers` (2x), `weight early2` -> collapsed analytically into exact `linear_coef` + `late_coef` (`late_w = min(n_min, 20) / 20`).
  - `enet a0.01 l11.0` (weight `0.1`) -> exact standardized linear coefficients + median imputation, evaluated antisymmetrically: `0.5 * (f(x, v7, n_min) - f(-x, -v7, n_min))`.
  - `forest leaf300` (weight `0.1`, 100 trees, `min_samples_leaf=300`) -> pure-Python/NumPy JSON node traversal, evaluated antisymmetrically (`0.5 * (f(z_pos) - f(z_neg))`) for exact neutral-site `H <-> A` swap antisymmetry.
- **Market separation & Student-t(18) scales:**
  - **Moneyline:** strictly market-free (`raw_mean`, `free_scale = 1.052004 * v7_scale`, tie-free Student-t win probability). Completely invariant to `spread_away_line`.
  - **Spread:** closing-line shrinkage `mean = L + 0.215399 * (raw_mean - L)` paired with `line_scale = 1.039654 * v7_scale` (df=18).

### `ncaab-total-v10` (`src/model_prediction/models/ncaab_total_v10.py`)
- **Artifact:** `config/models/research/ncaab-total-v10.json`
- **SHA-256 `artifact_hash`:** `79cf0b90e7b4d6887684e5e131dd83358c651c33c8b104ecdfb7d5feaceb2155`
- **Core features:** 86 `V7_TOTAL_FEATURE_NAMES` (`early_prior_anchor=True`) extracted via `NCAABTotalModelV7` (`self._core`), reusing existing `forecast_ncaab_total_challengers.py` single-pass boxscore feed sharing (non-D1 teams fall back to `ncaab-total-v6`).
- **Frozen `search_v10` Greedy-10 ensemble:**
  - `interact early` (4x), `clip20 a100` (1x), `ridge-direct a25 decay0.85` (2x) -> collapsed into exact `base_weight`, `intercept`, `linear_coef`, `early_coef`, with matching feature and early-interaction median imputation vectors (`impute_medians`, `early_impute_medians`).
  - `extratrees leaf300` (weight `0.1`, 100 pure-JSON trees).
  - `mlp (16, 8) wd10.0` (weight `0.1`, pure-NumPy ReLU matrix weights + biases).
- **Causal league-level tracker & OOF line layer:**
  - Causal `league_level` tracker (`tracker_k = 400.0`) computed exclusively from completed same-season games on strictly prior ET days (`day < target_day`).
  - Line-aware spread: `mean = L + 0.189711 * (raw_mean - L)`, Student-t(18) `scale = 15.5286` (lined) and `free_scale = 15.8164` (unlined).

---

## 3. Walk-Forward OOF Validation (2023-2026)

### Spread/Moneyline (`n = 22,952`, `n_lined = 22,947`)
| Metric | Served Baseline / Prior | `ncaab-spread-v10` OOF | Notes |
| --- | --- | --- | --- |
| Market-free RMSE | `11.3288` (`v8_raw`) / `11.4577` (`v7`) | **`11.3207`** | Lower market-free margin error |
| Market-free MAE | — | **`8.9418`** | Pooled 2023-2026 OOF |
| Confirmation Split RMSE (2025-2026, `n=11,512`) | `11.3996` (`v9`/`v8R`) | **`11.3915`** | Gain `+0.0081` (`95% CI: [+0.0028, +0.0132]`) |
| Line-aware RMSE | `11.3669` (`v8` raw vs target) | **`11.1775`** | With `w = 0.215399` |
| Cover Brier / Log Loss | `0.25377` / slope `0.204` (`v8`) | **`0.24968`** / **`0.69252`** / slope **`0.991`** | Fixes `v8` overconfidence drift |

### Total (`n = 22,964`, `n_lined = 22,951`)
| Metric | Served Baseline / Prior | `ncaab-total-v10` OOF | Notes |
| --- | --- | --- | --- |
| Market-free RMSE | `17.1490` (`v6`) / `16.9796` (`v7`) / `16.8940` (`v9`) | **`16.8637`** | Beats every predecessor |
| Market-free MAE | — | **`13.2313`** | Pooled 2023-2026 OOF |
| Confirmation Split RMSE (2025-2026, `n=11,516`) | `16.8209` (`v9`) | **`16.8040`** | Gain `+0.0169` (`95% CI: [+0.0010, +0.0318]`) |
| Line-aware RMSE | `16.7483` (`v6`) | **`16.5051`** | With `w = 0.189711`, `tracker_k = 400.0` |
| O/U Brier / Log Loss | `0.25412` / `0.70166` (`v6`) | **`0.24993`** / **`0.69301`** | Well-calibrated totals pricing |

---

## 4. Production Shadow Challenger Wiring & Rollback Plan

Both models run **Flat-only shadow paper logging** beside serving champions (`ncaab-spread-v8`, `ncaab-total-v6`) after champion slates finish, sharing boxscore feeds from `spread_model` (`NCAABSpreadModelV8`) so marginal runtime overhead is negligible:
- **Spread challenger runner:** `src/model_prediction/cli/forecast_ncaab_spread_challengers.py` hooked in `src/model_prediction/college_basketball_forward.py` (`result["spread_challengers"]`), logging both `moneyline` and `spread` Flat rows under `ncaab-spread-v10`.
- **Total challenger runner:** `src/model_prediction/cli/forecast_ncaab_total_challengers.py` picks up `ncaab-total-v10` automatically via `challengers.NCAAB.total` in `config/production.yaml`.
- **Registry & routing:** Registered in `config/production.yaml` (`serving_status: shadow`, `allowed_models`, `challengers.NCAAB`), `src/model_prediction/production_registry.py`, `src/model_prediction/sports/naming.py`, and `src/model_prediction/model_ledger.py` (`OWN_LEDGER_MODEL_VERSIONS`).

### Governance & Promotion Path
1. Keep `ncaab-spread-v8` and `ncaab-total-v6` as champions until prospective Flat shadow rows accumulate and scheduled `A4`/`A5` windows close (`docs/research/sealed_tests.md`).
2. Promote via governed CLI once operator approves:
   - `.\.venv\Scripts\python.exe -m model_prediction.cli.model_promotion promote --model ncaab-spread-v10 --market spread ...`
   - `.\.venv\Scripts\python.exe -m model_prediction.cli.model_promotion promote --model ncaab-total-v10 --market total ...`
3. Instant rollback by removing entries from `challengers.NCAAB` in `config/production.yaml` or reverting champion promotion to `ncaab-spread-v8` / `ncaab-total-v6`.
