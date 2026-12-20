# E0b: served v7.2 / v7.1 vs a constant 50%, 2021-2024 (design-informed)

Negative is better than 50%. 95% block bootstrap by season-week, 5,000 draws. Pushes excluded.

| Probability | n | Brier | Brier - 0.25 | Log-loss diff vs 50% [95% CI] | Seasons better |
|---|---|---|---|---|---|
| p_home_cover_v72 | 1107 | 0.2496 | -0.00040 | -0.00081 [-0.00200, +0.00039] | 2 of 4 |
| p_home_cover_raw | 1107 | 0.2493 | -0.00065 | -0.00130 [-0.00457, +0.00207] | 2 of 4 |
| p_over_v71_a | 1126 | 0.2505 | +0.00049 | +0.00098 [-0.00174, +0.00373] | 2 of 4 |
| p_over_v71_b | 1126 | 0.2497 | -0.00027 | -0.00054 [-0.00350, +0.00233] | 3 of 4 |

`p_over_v71_b` uses recorded game-time weather (leak); shown only to size the leak.
