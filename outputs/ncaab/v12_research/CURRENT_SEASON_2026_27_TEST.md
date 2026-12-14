# NCAAB v12 vs v11/v10/v8/v6 — Strict Out-of-Sample Current Season (2026-27) Test

- **Test Scope:** Strictly current 2026-27 season (`2026-11-02` .. `2026-12-12` ET, `22` spread slates, `35` total slates). `v12` models were trained exclusively on `<= 2026` (`< 2026-07-01`) with zero access to 2026-27 games.
- **Ledger Parity Verification (`ncaab-spread-v8`, n=235):** median abs diff = `0.053360`
- **All prices & probabilities expressed in percentages only (never American odds).** Real Polymarket ask P&L uses 1u risk per trade.

## 1. Spread — Current 2026-27 Season (`907` Non-Push Games)

| Model | Margin RMSE | MAE | Cover LogLoss | Cover Brier | **All Games Hit%** | `>=3.5%` Ask Trades | Paper `[3.5%, 12%)` Ask | `>=3.5%` @ `52.4%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ncaab-spread-v8` | 11.8774 | 9.4320 | 0.71188 | 0.25889 | 49.83% (452/907) | 293-287 (50.5%, +2.98u) | 213-206 (50.8%, +4.90u) | 231-225 (50.7%, -15.16u) |
| `ncaab-spread-v10` | 11.6070 | 9.2365 | 0.69416 | 0.25051 | 49.50% (449/907) | 28-37 (43.1%, -6.22u) | 28-37 (43.1%, -6.22u) | 0-1 (0.0%, -1.00u) |
| `ncaab-spread-v11` | 11.6099 | 9.2361 | 0.69369 | 0.25027 | 49.06% (445/907) | 45-50 (47.4%, -2.18u) | 45-50 (47.4%, -2.18u) | 0-0 (+0.00u) |
| `ncaab-spread-v12` | 11.6119 | 9.2375 | 0.69387 | 0.25036 | 48.73% (442/907) | 45-54 (45.5%, -6.15u) | 45-54 (45.5%, -6.15u) | 1-1 (50.0%, -0.09u) |

- **Spread Daily Head-to-Head (`v12` vs `v11` over `22` days):** `v12` wins RMSE on **`9/22`** days (`40.9%`) and Brier on **`8/22`** days (`36.4%`).

## 2. Moneyline — Current 2026-27 Season (`1694` Quoted Games)

| Model | Raw RMSE | ML LogLoss | ML Brier | **Winner Hit%** | `>=5%` Ask Trades | Cohort `>=12%` Ask |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ncaab-spread-v8` | 12.8258 | 0.47989 | 0.16256 | 75.21% (1274/1694) | 109-138 (44.1%, -6.77u) | 18-27 (40.0%, -2.25u) |
| `ncaab-spread-v10` | 12.6061 | 0.47094 | 0.15910 | 74.97% (1270/1694) | 86-94 (47.8%, -17.78u) | 4-6 (40.0%, -2.88u) |
| `ncaab-spread-v11` | 12.6378 | 0.47126 | 0.15919 | 74.79% (1267/1694) | 96-107 (47.3%, -3.04u) | 4-8 (33.3%, -4.88u) |
| `ncaab-spread-v12` | 12.6229 | 0.47075 | 0.15904 | 75.44% (1278/1694) | 99-101 (49.5%, -3.66u) | 6-9 (40.0%, -3.63u) |

## 3. Total — Current 2026-27 Season (`918` Non-Push Games)

| Model | Total RMSE | MAE | O/U LogLoss | O/U Brier | **All Games Hit%** | `>0%` Ask Trades | `>=2.0%` Ask Trades | Paper `[0%, 12%)` Ask |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ncaab-total-v6` | 16.6874 | 13.2049 | 0.70620 | 0.25631 | 49.78% (457/918) | 388-372 (51.1%, +12.76u) | 316-308 (50.6%, +5.30u) | 350-324 (51.9%, +22.53u) |
| `ncaab-total-v10` | 16.3886 | 12.8982 | 0.69408 | 0.25046 | 51.31% (471/918) | 327-332 (49.6%, +1.97u) | 126-130 (49.2%, +3.85u) | 327-332 (49.6%, +1.97u) |
| `ncaab-total-v11` | 16.3587 | 12.8708 | 0.69268 | 0.24977 | 52.29% (480/918) | 309-311 (49.8%, +5.91u) | 99-95 (51.0%, +11.82u) | 309-311 (49.8%, +5.91u) |
| `ncaab-total-v12` | 16.3552 | 12.8534 | 0.69190 | 0.24938 | 52.18% (479/918) | 315-301 (51.1%, +22.60u) | 76-79 (49.0%, +4.07u) | 315-301 (51.1%, +22.60u) |

- **Total Daily Head-to-Head (`v12` vs `v11` over `35` days):** `v12` wins RMSE on **`17/35`** days (`48.6%`) and Brier on **`21/35`** days (`60.0%`).
