# E3: NFL paired scorer from the ledger

Generated 2026-12-18T08:00:26.260881+00:00. Forward window starts 2026-12-19T05:00:00+00:00.
Settled rows dropped because they were created after kickoff: 0.

## seen (descriptive only)

### moneyline

| Model | n | Brier | Log loss | Side hit |
|---|---|---|---|---|
| nfl-elo-trend-lr-v4 | 128 | 0.2145 | 0.6193 | 66.4% |
| nfl-moneyline-line-lr-v5 | 29 | 0.2002 | 0.5810 | 65.5% |
| nfl-moneyline-margin-v1 | 61 | 0.2004 | 0.5793 | 67.2% |

| A | B | n paired | Log-loss A-B | SE | Brier A-B | line mismatches dropped |
|---|---|---|---|---|---|---|
| nfl-elo-trend-lr-v4 | nfl-moneyline-margin-v1 | 32 | +0.0266 | 0.0369 | +0.0075 | 0 |
| nfl-moneyline-line-lr-v5 | nfl-moneyline-margin-v1 | 29 | -0.0059 | 0.0151 | -0.0034 | 0 |

### spread

| Model | n | Brier | Log loss | Side hit |
|---|---|---|---|---|
| nfl-spread-structural-v5 | 41 | 0.2891 | 0.7788 | 48.8% |
| nfl-spread-structural-v6 | 1 | 0.2750 | 0.7431 | 0.0% |
| nfl-spread-structural-v7 | 43 | 0.2542 | 0.7015 | 41.9% |
| nfl-spread-structural-v7.2 | 47 | 0.2503 | 0.6938 | 53.2% |

### total

| Model | n | Brier | Log loss | Side hit |
|---|---|---|---|---|
| nfl-total-structural-v5 | 34 | 0.2938 | 0.7991 | 47.1% |
| nfl-total-structural-v7 | 43 | 0.2541 | 0.7015 | 44.2% |
| nfl-total-structural-v7.1 | 47 | 0.2557 | 0.7045 | 44.7% |

## forward

### moneyline

| Model | n | Brier | Log loss | Side hit |
|---|---|---|---|---|

### spread

| Model | n | Brier | Log loss | Side hit |
|---|---|---|---|---|

### total

| Model | n | Brier | Log loss | Side hit |
|---|---|---|---|---|

