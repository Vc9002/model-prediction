# E1: NFL moneyline from spread and total (closing lines, season-forward, 2017-2024)

Plan and pass rule: `docs/research/nfl_next_models_2026-12-18.md` (committed before scoring). Seasons loaded: 2015-2024. Scored games: 2201 (ties excluded). Line sign agrees with the moneylines in 99.5% of games.

| Model | n | Log loss | Brier | Winner | Cal. slope | Cal. intercept |
|---|---|---|---|---|---|---|
| BASE | 2201 | 0.6070 | 0.2097 | 66.6% | 1.048 | -0.014 |
| N0 | 2201 | 0.6067 | 0.2096 | 66.6% | 1.084 | -0.016 |
| C1 | 2201 | 0.6066 | 0.2095 | 66.6% | 1.078 | -0.015 |
| C2 | 2201 | 0.6088 | 0.2103 | 66.6% | 1.024 | -0.013 |

Paired against BASE (negative is better; 95% block bootstrap by season-week):

| Model | Log-loss diff | 95% CI | Brier diff | 95% CI | p | Holm p | Seasons better | Verdict |
|---|---|---|---|---|---|---|---|---|
| N0 | -0.00030 | [-0.00145, +0.00089] | -0.00018 | [-0.00062, +0.00026] | 0.618 | nan | 6 of 8 | reference |
| C1 | -0.00040 | [-0.00160, +0.00084] | -0.00023 | [-0.00068, +0.00023] | 0.523 | 0.523 | 5 of 8 | INCONCLUSIVE |
| C2 | +0.00173 | [+0.00055, +0.00319] | +0.00061 | [+0.00021, +0.00105] | 0.010 | 0.021 | 2 of 8 | REJECTED |

Per-season log-loss difference vs BASE:

| Season | N0 | C1 | C2 |
|---|---|---|---|
| 2017 | -0.00210 | -0.00208 | +0.00432 |
| 2018 | -0.00040 | -0.00266 | +0.00432 |
| 2019 | -0.00086 | +0.00108 | +0.00274 |
| 2020 | -0.00008 | -0.00129 | -0.00046 |
| 2021 | -0.00251 | -0.00182 | +0.00296 |
| 2022 | +0.00057 | +0.00052 | +0.00019 |
| 2023 | -0.00011 | -0.00014 | -0.00017 |
| 2024 | +0.00294 | +0.00295 | +0.00018 |
