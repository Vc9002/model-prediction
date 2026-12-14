# NCAAB v11 Spread/Moneyline & Total Overhaul

**Date:** 2026-12-13  
**Training Scope:** Seasons `2022–2026` (`< 2026-07-01`); zero 2026–27 data read. Wired as **Flat-only shadow challengers** (`ncaab-spread-v11`, `ncaab-total-v11`) beside champions `ncaab-spread-v8` & `ncaab-total-v6` so active `A3`/`A4`/`A5`/`A6` sealed tests remain uncontaminated.

---

## 1. Why v10 Hit a Ceiling & How v11 Breaks Through

- **Root flaw of `v8`/`v9`/`v10`:** Trained linear residuals ONLY against `y - v7` (market-blind), then applied a single constant linear shrinkage `L + w * (raw - L)`. That scalar `w` **never changes side selection** vs the unshrunk line and cannot model nonlinear interactions between closing line regimes (`|L|`, `raw - L`), early/late game count (`n_min`), scale, and boxscore/player features. Consequently, `v10` gained only `0.0009` spread RMSE (`11.2175 -> 11.2166`) and `0.0012` total RMSE (`16.5344 -> 16.5332`) over `v9`.
- **V11 Two-Stage GBDT + Ridge Direct-Residual Architecture:**
  - **Stage 1 (Market-Free):** `0.60 * Ridge + 0.40 * XGBRegressor(depth=3)` over canonical 63 `V8` features (Spread, exact antisymmetrized `H <-> A`) / 86 `V7` features (`early_prior_anchor=True`) + strictly prior-day causal `league_level` tracker (`tracker_k=400.0`, Total). Powers `moneyline` (`ncaab-spread-v11`) and unlined totals (`ncaab-total-v11`).
  - **Stage 2 (Direct `y - L` Residual Modeling):** `0.45 * Ridge(alpha=2000) + 0.35 * XGBRegressor(depth=2) + 0.20 * HistGradientBoostingRegressor(depth=3)` trained on Stage 1 OOF `[L, |L|, mf - L, anchor - L, |mf - L|, n_min, neutral, v7_scale, core_features]` predicting clipped `(y - L)`, paired with OOF-calibrated Student-t(18) scales. Exact neutral-site `H <-> A` antisymmetry is enforced at runtime across BOTH stages of Spread v11.
  - **Pure-JSON Zero-Dependency Runtime:** All linear coefficients, XGBoost trees (`<` threshold rule), and HistGBR trees (`<=` threshold rule) serialize cleanly into SHA-256 `artifact_hash`-verified JSON files with verified `< 1e-4` (XGB) / `< 1e-6` (HistGBR) prediction parity.

---

## 2. Artifact Hashes

- [ncaab-spread-v11.json](file:///E:/MP/config/models/research/ncaab-spread-v11.json): `a897561fa79af0f5d0ed07eced3b17abe386ea0b8cf497308223c17e193b1b30`
- [ncaab-total-v11.json](file:///E:/MP/config/models/research/ncaab-total-v11.json): `db81e772ebe203a17fca78aeee8dcdf5973111834c17930d8955a88df0cd9fa2`

---

## 3. Paired Walk-Forward OOF Results (2023–2026 Same-Game Comparison across 587 Days)

Full tables & CSVs: [GAME_BY_DAY_SUMMARY.md](file:///E:/MP/outputs/ncaab/v11_overhaul/GAME_BY_DAY_SUMMARY.md)

### Spread Cover (`n = 22,787` paired non-push games, `587` days)
| Model | RMSE | MAE | Cover LogLoss | Cover Brier | Hit % | Hit@3.5%+ (N) | Units@52.4% (ROI) | `v11L` Day RMSE Win % | `v11L` Day Brier Win % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v7` | `11.4963` | `9.0956` | `0.71065` | `0.25814` | `50.00%` | `49.91%` (`15,290`) | `-836.2` (`-4.75%`) | `71.7%` | `69.8%` |
| `v8` *(champion)* | `11.3669` | `8.9991` | `0.70158` | `0.25384` | `51.67%` | `52.45%` (`14,622`) | `-136.2` (`-0.80%`) | `65.2%` | `63.5%` |
| `v9L` | `11.2175` | `8.8924` | `0.69253` | `0.24969` | `51.67%` | `53.94%` (`1,333`) | `+111.4` (`+3.02%`) | `54.5%` | `53.7%` |
| `v10L` | `11.2166` | `8.8919` | `0.69251` | `0.24968` | `51.60%` | `53.18%` (`1,243`) | `+64.8` (`+1.82%`) | `54.2%` | `52.8%` |
| **`v11L` *(new)*** | **`11.2049`** | **`8.8829`** | **`0.69190`** | **`0.24938`** | **`51.89%`** | **`55.40%`** (`3,197`) | **`+138.3`** (`+1.99%`) | — | — |

- Disagreements vs `v8`: `5,942` games (`v11L` hits **`50.44%`** vs `v8` `49.56%`).
- Disagreements vs `v10L`: `6,052` games (`v11L` hits **`50.56%`** vs `v10L` `49.44%`).

### Totals (`n = 22,873` paired non-push games, `587` days)
| Model | RMSE | MAE | O/U LogLoss | O/U Brier | Hit % | Hit@3.5%+ (N) | Units@52.4% (ROI) | `v11` Day RMSE Win % | `v11` Day Brier Win % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v6` *(champion)* | `16.7483` | `13.2273` | `0.70176` | `0.25417` | `50.43%` | `50.47%` (`13,933`) | `-629.0` (`-3.85%`) | `62.9%` | `61.3%` |
| `v7` | `16.5469` | `13.0222` | `0.69306` | `0.24995` | `50.89%` | `50.00%` (`634`) | `-73.0` (`-3.35%`) | `51.1%` | `50.4%` |
| `v9` | `16.5344` | `13.0196` | `0.69299` | `0.24992` | `50.63%` | `49.38%` (`806`) | `-16.6` (`-0.56%`) | `46.7%` | `49.4%` |
| `v10` | `16.5332` | `13.0188` | `0.69295` | `0.24990` | `50.89%` | `51.36%` (`954`) | `+32.9` (`+0.99%`) | `47.5%` | `49.4%` |
| **`v11` *(new)*** | **`16.5306`** | **`13.0132`** | **`0.69272`** | **`0.24979`** | **`51.05%`** | **`54.12%`** (`2,345`) | **`+57.4`** (`+0.97%`) | — | — |

- Disagreements vs `v6`: `10,299` games (`v11` hits **`50.69%`** vs `v6` `49.31%`).
- Disagreements vs `v10`: `7,967` games (`v11` hits **`50.23%`** vs `v10` `49.77%`).
