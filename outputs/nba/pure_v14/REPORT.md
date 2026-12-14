# Pure Basketball NBA Spread (`nba-spread-v14-pure`) & Total (`nba-total-v15-pure`) Study

Zero ESPN consensus anchors, zero Polymarket price/mid anchors, zero PM drift, and zero contract line `L` features inside any candidate model.
Fit strictly `< 2025-11-03` (`Train`), calibrated solely on `Val` (`2025-11-03..2026-02-22`), evaluated OOS on `Holdout26` (`2026-02-23..2026-06-30`) and `S27` (`2026-10-20..2026-12-12`). Percentages and cents ONLY.

## 1. New PIT Lineup Archetype Features Impact (`availability`-weighted vs old)

Added 16 strictly-PIT per-48 player box features weighted by `avail` vs `exavail`: rim-protection (`blk + 0.3*dreb`) loss vs opponent FTA rate, 3PT floor spacing, offensive-vs-defensive rebound battle, star-creator loss shock (`max_p ((lost_min/48)*(pts+1.5*ast))`), lost ball-handler vs steals, foul/FTA collision, and star concentration.

### Top Lineup Feature Importances in Pure XGBoost
- Spread: `rim_loss_vs_opp_fta_diff` (0.0253), `lost_bh_vs_stl_diff` (0.0250), `star_creator_lost_diff` (0.0230), `star_conc_diff` (0.0188), `av_rim_prot_diff` (0.0174), `av_spacing_3pt_diff` (0.0139), `av_reb_battle_diff` (0.0000)
- Total: `rim_loss_vs_opp_fta_sum` (0.0386), `av_box_pts_sum` (0.0351), `star_conc_sum` (0.0334), `inj_lost_pts_sum` (0.0295), `inj_lost_fg3_sum` (0.0284), `av_star_top2_pts_sum` (0.0268), `av_tov_stl_pressure_sum` (0.0262), `av_foul_fta_collision_sum` (0.0257), `av_reb_chaos_sum` (0.0257)

## 2. NBA Spread (`nba-spread-v14-pure` vs Baselines, paired S27 `n=308`)

Val-selected pure spread model: `P_mix50_plus_resLU`, Val-calibrated `(g=0.9, sig_mult=1.12, df=None)`.

| Model | Val RMSE | H26 RMSE | S27 RMSE | S27 ATS% | S27 LL | MajAll Net | Edge `>=0%` (b) | 30d `>=0%` | 15d `>=0%` | Fresh 7d `>=0%` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nba-anchor-v12-spread (Anchor)` | - | - | - | 48.05% | 0.6906 | -29.19U | -13.56U (59) | -13.56U | -13.27U | -3.20U |
| `nba-spread-v13 (Champ, uses L)` | - | - | - | 56.49% | 0.6866 | +24.08U | +26.30U (236) | +26.14U | +11.20U | -0.65U |
| `P_ridge_6_dyn (Pure, no L)` | 14.194 | 14.581 | 14.087 | 53.90% | 0.6892 | +8.27U | +10.74U (284) | +10.38U | +6.35U | -3.82U |
| `P_blend_old_dyn (Pure, no L)` | 14.164 | 14.489 | 14.107 | 54.22% | 0.6907 | +10.61U | +11.53U (278) | +14.62U | +6.54U | -4.82U |
| `P_pure_mix50_dyn (Pure, no L)` | 14.175 | 14.531 | 14.093 | 54.87% | 0.6897 | +14.10U | +13.39U (276) | +15.58U | +7.46U | -3.82U |
| `P_pure_mix50_lineup (Pure+LU, no L)` | 14.169 | 14.523 | 14.096 | 54.22% | 0.6884 | +10.14U | +12.69U (258) | +11.30U | +3.95U | -4.69U |
| `P_pure_mix50_resLU (Pure+ResLU, no L)` | 14.164 | 14.499 | 14.104 | 54.87% | 0.6898 | +14.32U | +13.55U (267) | +12.26U | +1.82U | -4.82U |
| `nba-spread-v14-pure (Val-opt Pure)` | 14.164 | 14.499 | 14.104 | 54.55% | 0.6877 | +11.90U | +8.97U (273) | +16.41U | +9.42U | -2.86U |

## 3. NBA Total (`nba-total-v15-pure` vs `nba-total-v14` Anchor & Old Pure, paired S27 PM `n=280`)

Val-selected pure total model: `v15_pure_treesLU`, Val-calibrated `(sig_mult=1.15, df=None)`.

| Model | Val RMSE | H26 RMSE | S27 RMSE | Val O/U LL | H26 O/U LL | S27 O/U% | S27 LL | MajAll Net | Edge `>=0%` (b) | 30d `>=0%` | 15d `>=0%` | 7d `>=0%` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nba-total-v14 (Anchor 18.27)` | - | - | - | - | - | 47.86% | 0.7029 | -23.89U | -18.41U (224) | -12.98U | -1.92U | -0.61U |
| `v9_1 (Pure old)` | 19.010 | 18.860 | 18.826 | 0.7247 | 0.7174 | 48.21% | 0.7276 | -20.40U | -29.73U (260) | -11.40U | -8.95U | +3.20U |
| `v10_avail (Pure old)` | 18.898 | 18.533 | 18.663 | 0.7226 | 0.7064 | 49.64% | 0.7221 | -13.85U | -12.82U (253) | -2.55U | +0.41U | -1.65U |
| `base_4layer (Pure, 17.615)` | 18.933 | 18.663 | 18.520 | 0.7251 | 0.7104 | 48.57% | 0.7149 | -18.94U | -17.49U (254) | -2.74U | +1.20U | -0.61U |
| `v14_pure_blend (Pure, sig14)` | 18.866 | 18.657 | 18.589 | 0.7213 | 0.7120 | 47.86% | 0.7142 | -22.78U | -17.64U (262) | -2.66U | +2.12U | -0.69U |
| `v15_pure_treesLU (Pure+LU, sig15)` | 18.824 | 18.649 | 18.496 | 0.7209 | 0.7106 | 49.64% | 0.7154 | -13.14U | -11.71U (256) | +0.35U | +2.20U | -0.52U |
| `nba-total-v15-pure (Val-opt Pure)` | 18.824 | 18.649 | 18.496 | 0.7153 | 0.7064 | 49.64% | 0.7112 | -13.14U | -11.58U (254) | +1.35U | +3.20U | +0.48U |

## 4. Pure Moneyline Ablation (`nba-ml-v13` vs `+ Lineup7`)

| Model | Val WC / LL | H26 WC / LL | S27 WC / LL | S27 MajAll |
| --- | --- | --- | --- | ---: |
| `nba-ml-v13 (6f Pure)` | 67.06% / 0.6230 | 76.18% / 0.5351 | 67.46% / 0.6033 | -2.64U |
| `nba-ml-v13 + Lineup7 (C=0.01 Pure)` | 66.54% / 0.6213 | 77.25% / 0.5314 | 67.12% / 0.6069 | -4.54U |
