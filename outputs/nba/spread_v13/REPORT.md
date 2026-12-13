# NBA Spread `nba-spread-v13` — Research Evaluation & Zero-Cherry-Pick Report

Train strictly `< 2025-11-03` (`n=9003`). Percentages and probability cents ONLY.

## 1. Pure Margin Accuracy (MAE / RMSE, ZERO market inputs)

| Model | Val MAE / RMSE (`n=762`) | Holdout26 MAE / RMSE (`n=466`) | S27 MAE / RMSE (`n=308`) |
|---|---|---|---|
| v10_exavail | 11.172 / 14.387 | 11.631 / 14.780 | 11.005 / 14.414 |
| nba-player-v10 (`v10_avail`) | 11.066 / 14.242 | 11.436 / 14.561 | 10.890 / 14.154 |
| **`P_ridge_6` (core spread v13 margin)** | 11.039 / 14.194 | 11.422 / 14.581 | 10.859 / 14.087 |
| P_ridge_full | 11.022 / 14.167 | 11.308 / 14.388 | 10.962 / 14.214 |
| P_blend (linear + tree) | 11.019 / 14.164 | 11.356 / 14.489 | 10.864 / 14.107 |
| Market Anchor (`close` / `ESPN+PM`) | 10.894 / 14.000 | 11.092 / 14.091 | 10.755 / 13.964 |

## 2. Out-of-Sample ATS Accuracy & Probability Calibration (`Val` / `Holdout26` / `S27`)

| Model | Val ATS% / Brier (`n=749`) | Holdout26 ATS% / Brier (`n=459`) | S27 ATS% / Brier (`n=308`) |
|---|---|---|---|
| `nba-anchor-v12-spread` | 48.43% / 0.2500 | 56.01% / 0.2500 | **48.05% / 0.2489** |
| `v10_avail` | 49.21% / 0.2560 | 49.14% / 0.2591 | **53.90% / 0.2495** |
| `P_ridge_6_dyn` | 49.74% / 0.2546 | 48.50% / 0.2598 | **53.90% / 0.2482** |
| `ATS_Res_Ridge` | 51.57% / 0.2501 | 49.36% / 0.2504 | **55.19% / 0.2471** |
| `ATS_L2_C02` | 51.44% / 0.2502 | 48.28% / 0.2499 | **55.52% / 0.2483** |
| `nba-spread-v13` | 49.74% / 0.2502 | 50.00% / 0.2510 | **56.49% / 0.2468** |

## 3. Unconditional & Edge-Gated Polymarket Execution (`n=308` S27 Games, 6% Taker Fee Netted)

| Model | MajAll (100%) W-L | MajAll Net / ROI | Raw>=0% (`n` / Net / ROI) | Raw>=2% (`n` / Net / ROI) | EVAll (100%) Net / ROI |
|---|---|---|---|---|---|
| `nba-anchor-v12-spread` | 157-151 (51.0%) | -12.78U (-4.2%) | 44 / -4.70U (-10.7%) | 10 / -3.94U (-39.4%) | -41.87U (-13.6%) |
| `pm_mid` | 161-147 (52.3%) | -7.13U (-2.3%) | 0 / +0.00U (+0.0%) | 0 / +0.00U (+0.0%) | -7.13U (-2.3%) |
| `v10_avail` | 166-142 (53.9%) | +8.16U (+2.7%) | 268 / +10.04U (+3.7%) | 215 / +21.18U (+9.9%) | +5.00U (+1.6%) |
| `P_ridge_6_dyn` | 166-142 (53.9%) | +8.27U (+2.7%) | 284 / +10.74U (+3.8%) | 222 / +12.24U (+5.5%) | +10.70U (+3.5%) |
| `ATS_Res_Ridge` | 170-138 (55.2%) | +16.38U (+5.3%) | 217 / +18.89U (+8.7%) | 91 / +8.83U (+9.7%) | +20.76U (+6.7%) |
| `ATS_L2_C02` | 171-137 (55.5%) | +19.06U (+6.2%) | 220 / +17.04U (+7.7%) | 117 / +10.38U (+8.9%) | +15.26U (+5.0%) |
| `nba-spread-v13` | 174-134 (56.5%) | +24.08U (+7.8%) | 236 / +26.30U (+11.1%) | 122 / +4.21U (+3.5%) | +21.49U (+7.0%) |

## 4. 95% Paired Date-Block Bootstrap (`nba-spread-v13` deltas, 2,000 draws)

- **vs `nba-anchor-v12-spread` (`n=308` on `47` dates):** ATS Δ `+5.52%` `[-2.62%, +13.70%]`; ROI Δ `+11.97%` `[-3.60%, +27.73%]`; Brier Δ `-0.0022` `[-0.0050, +0.0007]`
- **vs `v10_avail` (`n=308` on `47` dates):** ATS Δ `+2.60%` `[-3.24%, +8.09%]`; ROI Δ `+5.17%` `[-6.02%, +15.62%]`
