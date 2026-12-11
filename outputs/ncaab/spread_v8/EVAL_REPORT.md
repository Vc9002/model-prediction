# NCAAB Spread v8 Holdout Replay Report (2025-26, Locked Holdout)

- **Artifact:** `config/models/research/ncaab-spread-v8.json` (`hash=6f91ebb1c3dd5fd2125cb892b6db5b5f17c1ee9e84c423d0aeee0922638b32e8`)
- **Reproduction Gate:** `NCAABV7Serving` vs `library.parquet` `served_mu_margin` on `2025-26` (n=5749): MAE diff `0.0000` pts
- **Live Code Parity:** `predict_spreads` vs `extract_features` linear head across 295 sample games: max diff `0.00050` pts
- **Replay Scope:** `5749` identical D1-vs-D1 2025-26 games (`5744` with closing spreads; closing line RMSE `11.2703`, MAE `8.9425`)

## Head-to-Head Replay Summary (`v7` vs `v8`)

| Metric | ncaab-spread-v7 | ncaab-spread-v8 | Delta (v8 - v7) | 95% Date-Cluster CI |
| --- | ---: | ---: | ---: | --- |
| Margin RMSE | 11.6016 | **11.4477** | **-0.1539** | loss gain `[+0.1067, +0.1999]` (p=0.0004998) |
| Margin MAE | 9.1461 | **9.0385** | **-0.1076** | loss gain `[+0.0630, +0.1497]` (p=0.0004998) |
| Margin Student-t NLL | 3.86945 | **3.85312** | **-0.01633** | — |
| Moneyline Log-Loss | 0.52730 | **0.52071** | **-0.00659** | gain `[+0.00309, +0.00992]` |
| Moneyline Brier | 0.17930 | **0.17668** | **-0.00262** | — |
| Spread Cover Log-Loss | 0.71029 | **0.70114** | **-0.00915** | gain `[+0.00581, +0.01260]` |
| Spread Cover Brier | 0.25784 | **0.25351** | **-0.00433** | gain `[+0.00273, +0.00598]` |
| ATS Hit Rate (`|edge| >= 3.5%`) | 50.66% (n=3863) | **52.58%** (n=3543) | **+1.92%** | — |
| ATS Hit Rate (`|edge| >= 5.0%`) | 50.54% (n=3130) | **52.35%** (n=2793) | **+1.80%** | — |

## Regime Breakdown (Same 2025-26 Games)

| Regime | Games | v7 RMSE | v8 RMSE | dRMSE | v7 Spread Brier | v8 Spread Brier | v7 ATS >=3.5% | v8 ATS >=3.5% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All D1-vs-D1 | 5749 | 11.6016 | 11.4477 | -0.1539 | 0.25784 | 0.25351 | 50.66% | 52.58% |
| Lined Games | 5744 | 11.6023 | 11.4488 | -0.1535 | 0.25784 | 0.25351 | 50.66% | 52.58% |
| Early (n_min < 8) | 1560 | 12.5162 | 12.2795 | -0.2367 | 0.26971 | 0.26083 | 48.62% | 50.97% |
| Mature (n_min >= 8) | 4189 | 11.2420 | 11.1220 | -0.1200 | 0.25344 | 0.25079 | 51.58% | 53.35% |
| Neutral Site | 699 | 11.6839 | 11.6258 | -0.0581 | 0.25468 | 0.25319 | 51.80% | 52.38% |
| Home/Away | 5050 | 11.5902 | 11.4228 | -0.1674 | 0.25828 | 0.25355 | 50.50% | 52.61% |
| Month 2025-11 | 1245 | 12.6346 | 12.4280 | -0.2066 | 0.26996 | 0.26193 | 49.58% | 51.72% |
| Month 2025-12 | 961 | 11.8307 | 11.6031 | -0.2276 | 0.26111 | 0.25353 | 49.15% | 51.71% |
| Month 2026-01 | 1548 | 11.2265 | 11.0728 | -0.1538 | 0.25194 | 0.24940 | 52.92% | 53.94% |
| Month 2026-02 | 1369 | 11.0155 | 10.9572 | -0.0583 | 0.25250 | 0.25141 | 51.23% | 51.78% |
| Month 2026-03 | 613 | 11.2702 | 11.1476 | -0.1227 | 0.25564 | 0.25232 | 48.86% | 53.91% |
| Month 2026-04 | 13 | 10.6387 | 10.3464 | -0.2923 | 0.23039 | 0.21439 | 63.64% | 87.50% |
