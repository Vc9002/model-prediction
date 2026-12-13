# NBA Moneyline & Spread — Same-Game, Day-by-Day & Game-by-Game Comparison (`2026-10-21 .. 2026-12-12`)

Percentages and probability cents ONLY. All Polymarket P&L is flat 1U net of `6% * p * (1 - p)` taker fee on identical games.

## Part 1 — Executive Summary (What Performs Best)

### A. Moneyline (Identical `n=295` S27 Games)
| Model | Role | Winner % (100%) | Brier | LogLoss | MajAll Net / ROI | Best-EV (100%) Net / ROI | EV Net>=0% (`n` / Net) | EV Raw>=5% (`n` / Net) |
|---|---|---:|---:|---:|---|---|---|---|
| `v5` | Old champion (`nba-elo-trend-lr-v5`) | 65.76% | 0.2193 | 0.6290 | -6.12U (-2.1%) | -43.78U (-14.8%) | 251 / -30.13U (-12.0%) | 162 / -16.08U (-9.9%) |
| `v11` | Shadow (`nba-elo-logit-v11`) | 65.76% | 0.2203 | 0.6323 | -5.94U (-2.0%) | -23.05U (-7.8%) | 261 / -28.63U (-11.0%) | 161 / -26.82U (-16.7%) |
| `pm_mid` | Market (`pm_mid`) | 65.76% | 0.2091 | 0.6038 | -16.49U (-5.6%) | -16.49U (-5.6%) | 0 / +0.00U (+0.0%) | 0 / +0.00U (+0.0%) |
| `nba-ml-v13` | **New champion (`nba-ml-v13`)** | 67.46% | 0.2088 | 0.6033 | -2.64U (-0.9%) | +17.33U (+5.9%) | 228 / +13.19U (+5.8%) | 116 / -3.14U (-2.7%) |

### B. Spread (Identical `n=308` S27 Games)
| Model | Role | ATS % (100%) | Brier | LogLoss | MajAll Net / ROI | Raw>=0% (`n` / Net / ROI) | Best-EV (100%) Net / ROI |
|---|---|---:|---:|---:|---|---|---|
| `nba-anchor-v12-spread` | Old / Current (`v12` anchor `lambda=0`) | 50.97% | 0.2489 | 0.6906 | -12.78U (-4.2%) | 44 / -4.70U (-10.7%) | -41.87U (-13.6%) |
| `v10_avail` | `nba-player-v10 (avail)` | 53.90% | 0.2495 | 0.6919 | +8.16U (+2.7%) | 268 / +10.04U (+3.7%) | +5.00U (+1.6%) |
| `pm_mid` | Market (`pm_mid`) | 52.27% | 0.2483 | 0.6893 | -7.13U (-2.3%) | 0 / +0.00U (+0.0%) | -7.13U (-2.3%) |
| `ATS_Res_Ridge` | New candidate (`ATS_Res_Ridge`) | 55.19% | 0.2471 | 0.6872 | +16.38U (+5.3%) | 217 / +18.89U (+8.7%) | +20.76U (+6.7%) |
| `nba-spread-v13` | **New ensemble (`nba-spread-v13`)** | 56.49% | 0.2468 | 0.6866 | +24.08U (+7.8%) | 236 / +26.30U (+11.1%) | +21.49U (+7.0%) |

## Part 2 — Day-by-Day Same-Game Summary

| Date | ML `n` | ML `v5` W-L / EV Net | ML `v13` W-L / EV Net | ML Δ EV | SP `n` | SP `v12` W-L / Net | SP `v13` W-L / Net | SP Δ Net |
|---|---:|---|---|---:|---:|---|---|---:|
| `2026-10-21` | 6 | 5-1 / -0.32U | 3-3 / -1.65U | -1.33U | 8 | 4-4 / -0.68U | 4-4 / -0.38U | +0.30U |
| `2026-10-22` | 2 | 2-0 / -0.29U | 1-1 / -2.00U | -1.71U | 2 | 1-1 / -0.10U | 0-2 / -2.00U | -1.90U |
| `2026-10-23` | 10 | 4-6 / -8.20U | 6-4 / +0.66U | +8.85U | 12 | 11-1 / +8.45U | 6-6 / -0.84U | -9.29U |
| `2026-10-24` | 5 | 3-2 / -2.70U | 2-3 / -1.48U | +1.22U | 8 | 4-4 / -0.52U | 5-3 / +1.60U | +2.12U |
| `2026-10-26` | 8 | 5-3 / +1.25U | 5-3 / -2.43U | -3.68U | 9 | 2-7 / -5.52U | 5-4 / +0.35U | +5.86U |
| `2026-10-27` | 4 | 3-1 / -4.00U | 3-1 / -2.83U | +1.17U | 4 | 2-2 / -0.30U | 2-2 / -0.15U | +0.15U |
| `2026-10-28` | 12 | 9-3 / -6.13U | 9-3 / -3.46U | +2.67U | 12 | 7-5 / +1.12U | 7-5 / +1.23U | +0.11U |
| `2026-10-29` | 3 | 1-2 / -3.00U | 2-1 / +3.84U | +6.84U | 3 | 0-3 / -3.00U | 2-1 / +0.92U | +3.92U |
| `2026-10-31` | 4 | 3-1 / -0.76U | 3-1 / +1.71U | +2.47U | 5 | 2-3 / -1.19U | 3-2 / +0.75U | +1.94U |
| `2026-11-01` | 3 | 2-1 / -1.23U | 2-1 / +1.24U | +2.47U | 3 | 1-2 / -1.16U | 2-1 / +0.96U | +2.13U |
| `2026-11-02` | 1 | 1-0 / +1.47U | 0-1 / -1.00U | -2.47U | 2 | 1-1 / -0.13U | 0-2 / -2.00U | -1.87U |
| `2026-11-04` | 5 | 5-0 / -3.29U | 5-0 / -3.29U | +0.00U | 6 | 4-2 / +0.70U | 5-1 / +2.68U | +1.98U |
| `2026-11-05` | 2 | 2-0 / -2.00U | 2-0 / -0.16U | +1.84U | 2 | 1-1 / -0.13U | 0-2 / -2.00U | -1.87U |
| `2026-11-06` | 9 | 8-1 / +0.75U | 9-0 / -1.11U | -1.86U | 9 | 4-5 / -1.48U | 5-4 / +0.50U | +1.98U |
| `2026-11-07` | 7 | 6-1 / -2.44U | 5-2 / +0.11U | +2.55U | 7 | 3-4 / -1.32U | 3-4 / -1.17U | +0.15U |
| `2026-11-08` | 6 | 5-1 / -0.88U | 5-1 / +0.28U | +1.17U | 7 | 4-3 / +0.41U | 3-4 / -1.39U | -1.80U |
| `2026-11-09` | 7 | 5-2 / +0.58U | 5-2 / -3.25U | -3.83U | 8 | 1-7 / -6.13U | 3-5 / -2.17U | +3.96U |
| `2026-11-10` | 6 | 4-2 / -6.00U | 6-0 / -2.14U | +3.86U | 6 | 2-4 / -2.23U | 3-3 / -0.21U | +2.02U |
| `2026-11-11` | 10 | 7-3 / -6.98U | 8-2 / +2.88U | +9.86U | 10 | 6-4 / +1.32U | 7-3 / +3.45U | +2.13U |
| `2026-11-12` | 4 | 4-0 / -2.54U | 4-0 / -1.30U | +1.24U | 4 | 3-1 / +1.61U | 1-3 / -2.06U | -3.67U |
| `2026-11-13` | 8 | 5-3 / -1.49U | 6-2 / +3.09U | +4.59U | 8 | 3-5 / -2.43U | 5-3 / +1.61U | +4.03U |
| `2026-11-14` | 5 | 3-2 / +8.30U | 2-3 / +10.71U | +2.41U | 5 | 4-1 / +2.55U | 1-4 / -3.10U | -5.64U |
| `2026-11-15` | 9 | 9-0 / -2.81U | 9-0 / -4.15U | -1.35U | 9 | 2-7 / -5.26U | 7-2 / +4.52U | +9.78U |
| `2026-11-16` | 8 | 4-4 / +3.42U | 4-4 / +7.21U | +3.79U | 8 | 4-4 / -0.49U | 5-3 / +1.72U | +2.20U |
| `2026-11-17` | 5 | 3-2 / +4.17U | 3-2 / +2.46U | -1.71U | 5 | 2-3 / -1.23U | 2-3 / -1.15U | +0.07U |
| `2026-11-18` | 12 | 5-7 / -3.27U | 6-6 / -2.75U | +0.52U | 12 | 4-8 / -4.45U | 9-3 / +5.41U | +9.86U |
| `2026-11-19` | 4 | 3-1 / -4.00U | 3-1 / -2.54U | +1.46U | 4 | 2-2 / -0.19U | 3-1 / +1.79U | +1.98U |
| `2026-11-20` | 9 | 6-3 / -6.03U | 7-2 / -3.13U | +2.90U | 9 | 5-4 / +0.42U | 4-5 / -1.38U | -1.79U |
| `2026-11-21` | 6 | 5-1 / +1.62U | 4-2 / +1.62U | +0.00U | 6 | 3-3 / -0.36U | 1-5 / -4.13U | -3.77U |
| `2026-11-22` | 7 | 3-4 / -0.18U | 4-3 / +2.63U | +2.82U | 7 | 5-2 / +2.49U | 4-3 / +0.62U | -1.87U |
| `2026-11-23` | 10 | 6-4 / +2.91U | 7-3 / +7.36U | +4.44U | 10 | 8-2 / +5.47U | 7-3 / +3.57U | -1.90U |
| `2026-11-24` | 3 | 2-1 / +2.30U | 2-1 / -0.80U | -3.10U | 3 | 1-2 / -0.98U | 1-2 / -0.98U | +0.00U |
| `2026-11-25` | 9 | 6-3 / +2.92U | 6-3 / -1.96U | -4.88U | 9 | 6-3 / +2.43U | 4-5 / -1.38U | -3.81U |
| `2026-11-27` | 11 | 6-5 / -1.74U | 6-5 / -0.71U | +1.03U | 11 | 4-7 / -3.41U | 8-3 / +4.14U | +7.56U |
| `2026-11-28` | 5 | 3-2 / +6.30U | 2-3 / +7.76U | +1.46U | 5 | 2-3 / -1.26U | 5-0 / +4.60U | +5.87U |
| `2026-11-29` | 10 | 6-4 / -3.49U | 5-5 / -3.36U | +0.13U | 10 | 6-4 / +1.36U | 6-4 / +1.36U | +0.00U |
| `2026-11-30` | 7 | 6-1 / -3.52U | 6-1 / +1.99U | +5.51U | 7 | 4-3 / +0.48U | 4-3 / +0.48U | +0.00U |
| `2026-12-01` | 8 | 3-5 / +1.06U | 3-5 / +5.19U | +4.12U | 8 | 5-3 / +1.56U | 5-3 / +1.56U | +0.00U |
| `2026-12-02` | 11 | 7-4 / +3.06U | 6-5 / +5.94U | +2.88U | 11 | 10-1 / +7.81U | 8-3 / +4.15U | -3.66U |
| `2026-12-03` | 3 | 2-1 / -1.75U | 3-0 / -0.20U | +1.55U | 3 | 1-2 / -1.06U | 3-0 / +2.72U | +3.78U |
| `2026-12-04` | 2 | 1-1 / -2.00U | 2-0 / -0.02U | +1.98U | 2 | 2-0 / +1.89U | 2-0 / +1.89U | +0.00U |
| `2026-12-05` | 2 | 0-2 / -2.00U | 0-2 / +0.36U | +2.36U | 2 | 1-1 / -0.06U | 1-1 / -0.06U | +0.00U |
| `2026-12-06` | 7 | 6-1 / -1.54U | 5-2 / -0.41U | +1.13U | 7 | 2-5 / -3.15U | 4-3 / +0.66U | +3.81U |
| `2026-12-07` | 4 | 2-2 / -2.26U | 3-1 / -0.93U | +1.33U | 4 | 2-2 / -0.08U | 3-1 / +1.75U | +1.83U |
| `2026-12-08` | 2 | 2-0 / -2.00U | 2-0 / -2.00U | +0.00U | 2 | 0-2 / -2.00U | 0-2 / -2.00U | +0.00U |
| `2026-12-10` | 13 | 5-8 / +3.63U | 7-6 / -1.96U | -5.59U | 13 | 5-8 / -3.55U | 5-8 / -3.36U | +0.18U |
| `2026-12-11` | 1 | 1-0 / +1.30U | 1-0 / +1.30U | +0.00U | 1 | 1-0 / +0.98U | 1-0 / +0.98U | +0.00U |

## Part 3 — Moneyline Game-by-Game (`n=295`)

| Date | Matchup | Score | Winner | PM Mid (H) | Ask (A/H) | `v5` Pick (P / EV Net) | `v11` Pick (P / EV Net) | **`nba-ml-v13` Pick (P / EV Net)** |
|---|---|---|---|---|---|---|---|---|
| `2026-10-21` | Milwaukee Bucks @ Washington Wizards | 116-128 | home | 60.5% | 40¢ / 61¢ | EV:Bucks(59.3%, L, -1.00U) / W:A | EV:Bucks(54.0%, L, -1.00U) / W:A | **EV:Bucks(55.2%, L, -1.00U) / W:A** |
| `2026-10-21` | Minnesota Timberwolves @ Miami Heat | 131-106 | away | 51.5% | 49¢ / 52¢ | EV:Timberwolves(52.9%, W, +0.98U) / W:A | EV:Timberwolves(49.4%, W, +0.98U) / W:H | **EV:Heat(62.7%, L, -1.00U) / W:H** |
| `2026-10-21` | Charlotte Hornets @ Brooklyn Nets | 110-103 | away | 48.5% | 52¢ / 49¢ | EV:Hornets(74.7%, W, +0.87U) / W:A | EV:Hornets(64.9%, W, +0.87U) / W:A | **EV:Hornets(87.0%, W, +0.87U) / W:A** |
| `2026-10-21` | Chicago Bulls @ Toronto Raptors | 92-135 | home | 79.5% | 21¢ / 80¢ | EV:Bulls(29.6%, L, -1.00U) / W:H | EV:Bulls(35.0%, L, -1.00U) / W:H | **EV:Raptors(83.6%, W, +0.24U) / W:H** |
| `2026-10-21` | Utah Jazz @ Memphis Grizzlies | 103-123 | home | 52.5% | 48¢ / 53¢ | EV:Grizzlies(54.1%, W, +0.84U) / W:H | EV:Grizzlies(54.3%, W, +0.84U) / W:H | **EV:Jazz(61.0%, L, -1.00U) / W:A** |
| `2026-10-21` | Dallas Mavericks @ Houston Rockets | 110-128 | home | 78.5% | 22¢ / 79¢ | EV:Mavericks(29.3%, L, -1.00U) / W:H | EV:Mavericks(33.4%, L, -1.00U) / W:H | **EV:Rockets(79.3%, W, +0.25U) / W:H** |
| `2026-10-22` | Cleveland Cavaliers @ Philadelphia 76ers | 106-114 | home | 56.5% | 44¢ / 57¢ | EV:76ers(56.7%, W, +0.71U) / W:H | EV:Cavaliers(45.9%, L, -1.00U) / W:H | **EV:Cavaliers(54.3%, L, -1.00U) / W:A** |
| `2026-10-22` | Denver Nuggets @ Oklahoma City Thunder | 84-96 | home | 73.5% | 27¢ / 74¢ | EV:Nuggets(30.1%, L, -1.00U) / W:H | EV:Nuggets(35.9%, L, -1.00U) / W:H | **EV:Nuggets(32.5%, L, -1.00U) / W:H** |
| `2026-10-23` | Chicago Bulls @ Milwaukee Bucks | 132-125 | away | 51.5% | 49¢ / 52¢ | EV:Bucks(55.0%, L, -1.00U) / W:H | EV:Bucks(55.1%, L, -1.00U) / W:H | **EV:Bucks(63.4%, L, -1.00U) / W:H** |
| `2026-10-23` | New York Knicks @ Boston Celtics | 103-107 | home | 55.5% | 45¢ / 56¢ | EV:Knicks(61.9%, L, -1.00U) / W:A | EV:Knicks(52.5%, L, -1.00U) / W:A | **EV:Celtics(70.6%, W, +0.74U) / W:H** |
| `2026-10-23` | Atlanta Hawks @ Charlotte Hornets | 128-81 | away | 43.5% | 57¢ / 44¢ | EV:Hornets(60.5%, L, -1.00U) / W:H | EV:Hornets(57.5%, L, -1.00U) / W:H | **EV:Hornets(57.6%, L, -1.00U) / W:H** |
| `2026-10-23` | Toronto Raptors @ Washington Wizards | 112-102 | away | 25.5% | 75¢ / 26¢ | EV:Wizards(28.0%, L, -1.00U) / W:A | EV:Wizards(36.4%, L, -1.00U) / W:A | **EV:Raptors(79.1%, W, +0.31U) / W:A** |
| `2026-10-23` | Detroit Pistons @ Miami Heat | 128-111 | away | 46.5% | 54¢ / 47¢ | EV:Pistons(60.3%, W, +0.80U) / W:A | EV:Pistons(57.8%, W, +0.80U) / W:A | **EV:Pistons(62.5%, W, +0.80U) / W:A** |
| `2026-10-23` | Houston Rockets @ San Antonio Spurs | 114-110 | away | 64.5% | 36¢ / 65¢ | EV:Spurs(67.6%, L, -1.00U) / W:H | EV:Rockets(40.0%, W, +1.68U) / W:H | **EV:Rockets(35.8%, W, +1.68U) / W:H** |
| `2026-10-23` | New Orleans Pelicans @ Utah Jazz | 119-120 | home | 50.5% | 50¢ / 51¢ | EV:Pelicans(60.0%, L, -1.00U) / W:A | EV:Pelicans(53.2%, L, -1.00U) / W:A | **EV:Jazz(64.1%, W, +0.90U) / W:H** |
| `2026-10-23` | Memphis Grizzlies @ Golden State Warriors | 111-108 | away | 61.5% | 39¢ / 62¢ | EV:Warriors(65.1%, L, -1.00U) / W:H | EV:Grizzlies(40.9%, W, +1.47U) / W:H | **EV:Warriors(76.4%, L, -1.00U) / W:H** |
| `2026-10-23` | LA Clippers @ Los Angeles Lakers | 117-125 | home | 76.5% | 24¢ / 77¢ | EV:Clippers(37.4%, L, -1.00U) / W:H | EV:Clippers(41.8%, L, -1.00U) / W:H | **EV:Clippers(37.8%, L, -1.00U) / W:H** |
| `2026-10-23` | Portland Trail Blazers @ Sacramento Kings | 128-120 | away | 19.5% | 81¢ / 20¢ | EV:Kings(34.2%, L, -1.00U) / W:A | EV:Kings(39.7%, L, -1.00U) / W:A | **EV:Blazers(85.7%, W, +0.22U) / W:A** |
| `2026-10-24` | Miami Heat @ Charlotte Hornets | 110-115 | home | 41.5% | 59¢ / 42¢ | EV:Hornets(65.0%, W, +1.30U) / W:H | EV:Hornets(62.3%, W, +1.30U) / W:H | **EV:Hornets(45.7%, W, +1.30U) / W:A** |
| `2026-10-24` | Brooklyn Nets @ Cleveland Cavaliers | 121-125 | home | 80.5% | 20¢ / 81¢ | EV:Nets(23.5%, L, -1.00U) / W:H | EV:Nets(28.6%, L, -1.00U) / W:H | **EV:Cavaliers(87.4%, W, +0.22U) / W:H** |
| `2026-10-24` | Washington Wizards @ Chicago Bulls | 124-120 | away | 52.5% | 48¢ / 53¢ | EV:Bulls(67.6%, L, -1.00U) / W:H | EV:Bulls(61.6%, L, -1.00U) / W:H | **EV:Bulls(53.4%, L, -1.00U) / W:H** |
| `2026-10-24` | San Antonio Spurs @ Dallas Mavericks | 122-106 | away | 14.5% | 86¢ / 15¢ | EV:Mavericks(27.5%, L, -1.00U) / W:A | EV:Mavericks(37.9%, L, -1.00U) / W:A | **EV:Mavericks(23.7%, L, -1.00U) / W:A** |
| `2026-10-24` | Houston Rockets @ Atlanta Hawks | 121-114 | away | 50.5% | 50¢ / 51¢ | EV:Hawks(56.6%, L, -1.00U) / W:H | EV:Hawks(55.2%, L, -1.00U) / W:H | **EV:Hawks(52.6%, L, -1.00U) / W:H** |
| `2026-10-26` | Washington Wizards @ Charlotte Hornets | 103-110 | home | 59.5% | 41¢ / 60¢ | EV:Hornets(77.8%, W, +0.63U) / W:H | EV:Hornets(71.4%, W, +0.63U) / W:H | **EV:Hornets(64.9%, W, +0.63U) / W:H** |
| `2026-10-26` | Minnesota Timberwolves @ Cleveland Cavaliers | 125-127 | home | 57.5% | 43¢ / 58¢ | EV:Timberwolves(54.1%, L, -1.00U) / W:A | EV:Timberwolves(53.4%, L, -1.00U) / W:A | **EV:Timberwolves(47.9%, L, -1.00U) / W:H** |
| `2026-10-26` | Chicago Bulls @ Boston Celtics | 99-134 | home | 86.5% | 14¢ / 87¢ | EV:Bulls(24.3%, L, -1.00U) / W:H | EV:Bulls(29.1%, L, -1.00U) / W:H | **EV:Bulls(14.1%, L, -1.00U) / W:H** |
| `2026-10-26` | Dallas Mavericks @ Miami Heat | 113-109 | away | 71.5% | 29¢ / 72¢ | EV:Mavericks(37.1%, W, +2.31U) / W:H | EV:Mavericks(42.8%, W, +2.31U) / W:H | **EV:Heat(73.3%, L, -1.00U) / W:H** |
| `2026-10-26` | Indiana Pacers @ Milwaukee Bucks | 102-110 | home | 39.5% | 61¢ / 40¢ | EV:Bucks(48.7%, W, +1.41U) / W:A | EV:Bucks(49.9%, W, +1.41U) / W:A | **EV:Bucks(42.8%, W, +1.41U) / W:A** |
| `2026-10-26` | Phoenix Suns @ Oklahoma City Thunder | 114-125 | home | 75.5% | 25¢ / 76¢ | EV:Suns(25.0%, L, -1.00U) / W:H | EV:Suns(28.3%, L, -1.00U) / W:H | **EV:Suns(25.9%, L, -1.00U) / W:H** |
| `2026-10-26` | Atlanta Hawks @ Houston Rockets | 110-120 | home | 63.5% | 37¢ / 64¢ | EV:Hawks(39.5%, L, -1.00U) / W:H | EV:Hawks(42.5%, L, -1.00U) / W:H | **EV:Rockets(64.7%, W, +0.53U) / W:H** |
| `2026-10-26` | Memphis Grizzlies @ Utah Jazz | 110-105 | away | 49.5% | 51¢ / 50¢ | EV:Grizzlies(54.0%, W, +0.90U) / W:A | EV:Grizzlies(54.6%, W, +0.90U) / W:A | **EV:Jazz(51.3%, L, -1.00U) / W:H** |
| `2026-10-27` | Brooklyn Nets @ Boston Celtics | 124-125 | home | 84.5% | 16¢ / 85¢ | EV:Nets(21.6%, L, -1.00U) / W:H | EV:Nets(22.1%, L, -1.00U) / W:H | **EV:Celtics(88.1%, W, +0.17U) / W:H** |
| `2026-10-27` | Detroit Pistons @ New York Knicks | 97-111 | home | 60.5% | 40¢ / 61¢ | EV:Pistons(45.0%, L, -1.00U) / W:H | EV:Pistons(51.3%, L, -1.00U) / W:A | **EV:Pistons(49.7%, L, -1.00U) / W:H** |
| `2026-10-27` | Sacramento Kings @ San Antonio Spurs | 103-130 | home | 92.5% | 8¢ / 93¢ | EV:Kings(20.9%, L, -1.00U) / W:H | EV:Kings(22.2%, L, -1.00U) / W:H | **EV:Kings(9.5%, L, -1.00U) / W:H** |
| `2026-10-27` | Portland Trail Blazers @ Los Angeles Lakers | 136-129 | away | 52.5% | 48¢ / 53¢ | EV:Lakers(60.0%, L, -1.00U) / W:H | EV:Lakers(57.9%, L, -1.00U) / W:H | **EV:Lakers(54.1%, L, -1.00U) / W:H** |
| `2026-10-28` | Miami Heat @ Atlanta Hawks | 129-117 | away | 56.5% | 44¢ / 57¢ | EV:Hawks(69.1%, L, -1.00U) / W:H | EV:Hawks(66.2%, L, -1.00U) / W:H | **EV:Hawks(62.0%, L, -1.00U) / W:H** |
| `2026-10-28` | Washington Wizards @ Cleveland Cavaliers | 111-121 | home | 77.5% | 23¢ / 78¢ | EV:Cavaliers(79.2%, W, +0.27U) / W:H | EV:Wizards(27.3%, L, -1.00U) / W:H | **EV:Cavaliers(81.9%, W, +0.27U) / W:H** |
| `2026-10-28` | Charlotte Hornets @ Detroit Pistons | 89-97 | home | 71.5% | 29¢ / 72¢ | EV:Hornets(35.4%, L, -1.00U) / W:H | EV:Hornets(38.3%, L, -1.00U) / W:H | **EV:Pistons(75.7%, W, +0.37U) / W:H** |
| `2026-10-28` | Philadelphia 76ers @ Indiana Pacers | 114-109 | away | 29.5% | 71¢ / 30¢ | EV:Pacers(29.5%, L, -1.00U) / W:A | EV:Pacers(39.5%, L, -1.00U) / W:A | **EV:Pacers(39.7%, L, -1.00U) / W:A** |
| `2026-10-28` | Orlando Magic @ Toronto Raptors | 99-129 | home | 63.5% | 37¢ / 64¢ | EV:Magic(45.6%, L, -1.00U) / W:H | EV:Magic(43.0%, L, -1.00U) / W:H | **EV:Magic(37.4%, L, -1.00U) / W:H** |
| `2026-10-28` | New York Knicks @ Chicago Bulls | 133-127 | away | 28.5% | 72¢ / 29¢ | EV:Knicks(77.6%, W, +0.37U) / W:A | EV:Bulls(32.4%, L, -1.00U) / W:A | **EV:Knicks(73.6%, W, +0.37U) / W:A** |
| `2026-10-28` | Houston Rockets @ Milwaukee Bucks | 132-100 | away | 24.5% | 76¢ / 25¢ | EV:Rockets(75.9%, W, +0.30U) / W:A | EV:Bucks(32.3%, L, -1.00U) / W:A | **EV:Bucks(32.4%, L, -1.00U) / W:A** |
| `2026-10-28` | Golden State Warriors @ Minnesota Timberwolves | 119-114 | away | 60.5% | 40¢ / 61¢ | EV:Timberwolves(74.3%, L, -1.00U) / W:H | EV:Timberwolves(69.1%, L, -1.00U) / W:H | **EV:Timberwolves(70.2%, L, -1.00U) / W:H** |
| `2026-10-28` | Denver Nuggets @ New Orleans Pelicans | 104-91 | away | 38.5% | 62¢ / 39¢ | EV:Pelicans(38.5%, L, -1.00U) / W:A | EV:Pelicans(43.6%, L, -1.00U) / W:A | **EV:Pelicans(41.5%, L, -1.00U) / W:A** |
| `2026-10-28` | San Antonio Spurs @ Utah Jazz | 117-111 | away | 14.5% | 86¢ / 15¢ | EV:Jazz(18.6%, L, -1.00U) / W:A | EV:Jazz(26.1%, L, -1.00U) / W:A | **EV:Jazz(20.1%, L, -1.00U) / W:A** |
| `2026-10-28` | Oklahoma City Thunder @ Dallas Mavericks | 96-120 | home | 36.5% | 64¢ / 37¢ | EV:Thunder(78.2%, L, -1.00U) / W:A | EV:Thunder(71.0%, L, -1.00U) / W:A | **EV:Mavericks(37.0%, W, +1.60U) / W:A** |
| `2026-10-28` | Los Angeles Lakers @ LA Clippers | 103-87 | away | 50.5% | 50¢ / 51¢ | EV:Lakers(55.9%, W, +0.94U) / W:A | EV:Lakers(52.2%, W, +0.94U) / W:A | **EV:Lakers(53.7%, W, +0.94U) / W:A** |
| `2026-10-29` | Cleveland Cavaliers @ Atlanta Hawks | 111-114 | home | 51.5% | 49¢ / 52¢ | EV:Cavaliers(52.7%, L, -1.00U) / W:A | EV:Cavaliers(49.9%, L, -1.00U) / W:H | **EV:Hawks(55.2%, W, +0.87U) / W:H** |
| `2026-10-29` | Sacramento Kings @ New Orleans Pelicans | 120-132 | home | 68.5% | 32¢ / 69¢ | EV:Kings(38.9%, L, -1.00U) / W:H | EV:Kings(40.7%, L, -1.00U) / W:H | **EV:Pelicans(74.4%, W, +0.42U) / W:H** |
| `2026-10-29` | Memphis Grizzlies @ Portland Trail Blazers | 124-103 | away | 73.5% | 27¢ / 74¢ | EV:Blazers(75.4%, L, -1.00U) / W:H | EV:Grizzlies(33.5%, W, +2.55U) / W:H | **EV:Grizzlies(29.4%, W, +2.55U) / W:H** |
| `2026-10-31` | Portland Trail Blazers @ Utah Jazz | 112-90 | away | 26.5% | 74¢ / 27¢ | EV:Blazers(75.8%, W, +0.33U) / W:A | EV:Jazz(32.7%, L, -1.00U) / W:A | **EV:Blazers(75.0%, W, +0.33U) / W:A** |
| `2026-10-31` | Philadelphia 76ers @ Charlotte Hornets | 109-104 | away | 49.5% | 51¢ / 50¢ | EV:76ers(57.4%, W, +0.90U) / W:A | EV:76ers(51.7%, W, +0.90U) / W:A | **EV:76ers(50.7%, W, +0.90U) / W:A** |
| `2026-10-31` | Atlanta Hawks @ New Orleans Pelicans | 99-121 | home | 38.5% | 62¢ / 39¢ | EV:Hawks(63.0%, L, -1.00U) / W:A | EV:Pelicans(41.9%, W, +1.47U) / W:A | **EV:Pelicans(40.3%, W, +1.47U) / W:A** |
| `2026-10-31` | Minnesota Timberwolves @ San Antonio Spurs | 111-121 | home | 81.5% | 19¢ / 82¢ | EV:Timberwolves(37.9%, L, -1.00U) / W:H | EV:Timberwolves(42.2%, L, -1.00U) / W:H | **EV:Timberwolves(28.7%, L, -1.00U) / W:H** |
| `2026-11-01` | Boston Celtics @ Orlando Magic | 108-97 | away | 29.5% | 71¢ / 30¢ | EV:Magic(47.5%, L, -1.00U) / W:A | EV:Magic(46.0%, L, -1.00U) / W:A | **EV:Magic(29.7%, L, -1.00U) / W:A** |
| `2026-11-01` | Brooklyn Nets @ Indiana Pacers | 98-90 | away | 61.5% | 39¢ / 62¢ | EV:Pacers(64.7%, L, -1.00U) / W:H | EV:Nets(38.7%, W, +1.47U) / W:H | **EV:Nets(43.3%, W, +1.47U) / W:H** |
| `2026-11-01` | LA Clippers @ Golden State Warriors | 112-124 | home | 54.5% | 46¢ / 55¢ | EV:Warriors(59.3%, W, +0.77U) / W:H | EV:Warriors(57.6%, W, +0.77U) / W:H | **EV:Warriors(55.9%, W, +0.77U) / W:H** |
| `2026-11-02` | Oklahoma City Thunder @ Cleveland Cavaliers | 117-112 | away | 61.5% | 39¢ / 62¢ | EV:Thunder(54.6%, W, +1.47U) / W:A | EV:Thunder(52.6%, W, +1.47U) / W:A | **EV:Cavaliers(72.7%, L, -1.00U) / W:H** |
| `2026-11-04` | Toronto Raptors @ Denver Nuggets | 109-128 | home | 64.5% | 36¢ / 65¢ | EV:Raptors(45.1%, L, -1.00U) / W:H | EV:Raptors(45.9%, L, -1.00U) / W:H | **EV:Raptors(40.0%, L, -1.00U) / W:H** |
| `2026-11-04` | Portland Trail Blazers @ Phoenix Suns | 132-119 | away | 43.5% | 57¢ / 44¢ | EV:Blazers(59.2%, W, +0.71U) / W:A | EV:Blazers(57.9%, W, +0.71U) / W:A | **EV:Blazers(63.1%, W, +0.71U) / W:A** |
| `2026-11-04` | Dallas Mavericks @ San Antonio Spurs | 111-112 | home | 83.5% | 17¢ / 84¢ | EV:Mavericks(23.0%, L, -1.00U) / W:H | EV:Mavericks(26.1%, L, -1.00U) / W:H | **EV:Mavericks(19.5%, L, -1.00U) / W:H** |
| `2026-11-04` | Los Angeles Lakers @ Sacramento Kings | 116-103 | away | 16.5% | 84¢ / 17¢ | EV:Kings(26.4%, L, -1.00U) / W:A | EV:Kings(30.6%, L, -1.00U) / W:A | **EV:Kings(21.0%, L, -1.00U) / W:A** |
| `2026-11-04` | Miami Heat @ LA Clippers | 117-116 | away | 34.5% | 66¢ / 35¢ | EV:Clippers(49.7%, L, -1.00U) / W:A | EV:Clippers(51.4%, L, -1.00U) / W:H | **EV:Clippers(40.3%, L, -1.00U) / W:A** |
| `2026-11-05` | Orlando Magic @ Phoenix Suns | 104-117 | home | 52.5% | 48¢ / 53¢ | EV:Magic(48.9%, L, -1.00U) / W:H | EV:Magic(48.4%, L, -1.00U) / W:H | **EV:Suns(57.6%, W, +0.84U) / W:H** |
| `2026-11-05` | Miami Heat @ Golden State Warriors | 100-120 | home | 60.5% | 40¢ / 61¢ | EV:Heat(40.2%, L, -1.00U) / W:H | EV:Heat(40.6%, L, -1.00U) / W:H | **EV:Heat(45.9%, L, -1.00U) / W:H** |
| `2026-11-06` | Washington Wizards @ Atlanta Hawks | 132-139 | home | 73.5% | 27¢ / 74¢ | EV:Hawks(73.9%, W, +0.33U) / W:H | EV:Wizards(30.2%, L, -1.00U) / W:H | **EV:Hawks(84.1%, W, +0.33U) / W:H** |
| `2026-11-06` | Boston Celtics @ Charlotte Hornets | 119-80 | away | 21.5% | 79¢ / 22¢ | EV:Hornets(33.5%, L, -1.00U) / W:A | EV:Hornets(38.4%, L, -1.00U) / W:A | **EV:Celtics(79.3%, W, +0.25U) / W:A** |
| `2026-11-06` | Philadelphia 76ers @ Cleveland Cavaliers | 95-119 | home | 41.5% | 59¢ / 42¢ | EV:Cavaliers(43.9%, W, +1.30U) / W:A | EV:Cavaliers(46.8%, W, +1.30U) / W:A | **EV:Cavaliers(57.0%, W, +1.30U) / W:H** |
| `2026-11-06` | Utah Jazz @ Dallas Mavericks | 100-112 | home | 70.5% | 30¢ / 71¢ | EV:Mavericks(73.5%, W, +0.38U) / W:H | EV:Jazz(31.0%, L, -1.00U) / W:H | **EV:Mavericks(71.5%, W, +0.38U) / W:H** |
| `2026-11-06` | Oklahoma City Thunder @ Memphis Grizzlies | 128-97 | away | 38.5% | 62¢ / 39¢ | EV:Thunder(76.0%, W, +0.58U) / W:A | EV:Thunder(65.2%, W, +0.58U) / W:A | **EV:Grizzlies(49.6%, L, -1.00U) / W:A** |
| `2026-11-06` | Toronto Raptors @ Milwaukee Bucks | 121-107 | away | 36.5% | 64¢ / 37¢ | EV:Raptors(71.4%, W, +0.53U) / W:A | EV:Raptors(65.3%, W, +0.53U) / W:A | **EV:Bucks(40.3%, L, -1.00U) / W:A** |
| `2026-11-06` | Minnesota Timberwolves @ New Orleans Pelicans | 115-109 | away | 40.5% | 60¢ / 41¢ | EV:Timberwolves(69.1%, W, +0.63U) / W:A | EV:Timberwolves(63.5%, W, +0.63U) / W:A | **EV:Timberwolves(66.2%, W, +0.63U) / W:A** |
| `2026-11-06` | Portland Trail Blazers @ Los Angeles Lakers | 118-124 | home | 58.5% | 42¢ / 59¢ | EV:Blazers(43.5%, L, -1.00U) / W:H | EV:Blazers(45.0%, L, -1.00U) / W:H | **EV:Blazers(42.6%, L, -1.00U) / W:H** |
| `2026-11-06` | San Antonio Spurs @ Sacramento Kings | 124-109 | away | 10.5% | 90¢ / 11¢ | EV:Kings(20.0%, L, -1.00U) / W:A | EV:Kings(24.2%, L, -1.00U) / W:A | **EV:Kings(14.3%, L, -1.00U) / W:A** |
| `2026-11-07` | Denver Nuggets @ Indiana Pacers | 114-102 | away | 26.5% | 74¢ / 27¢ | EV:Pacers(26.7%, L, -1.00U) / W:A | EV:Pacers(34.2%, L, -1.00U) / W:A | **EV:Pacers(26.6%, L, -1.00U) / W:A** |
| `2026-11-07` | Brooklyn Nets @ Atlanta Hawks | 121-124 | home | 71.5% | 29¢ / 72¢ | EV:Hawks(76.0%, W, +0.37U) / W:H | EV:Hawks(73.4%, W, +0.37U) / W:H | **EV:Hawks(73.5%, W, +0.37U) / W:H** |
| `2026-11-07` | New York Knicks @ Cleveland Cavaliers | 109-97 | away | 35.5% | 65¢ / 36¢ | EV:Cavaliers(44.3%, L, -1.00U) / W:A | EV:Cavaliers(48.7%, L, -1.00U) / W:A | **EV:Cavaliers(56.0%, L, -1.00U) / W:H** |
| `2026-11-07` | Washington Wizards @ Oklahoma City Thunder | 75-114 | home | 83.5% | 17¢ / 84¢ | EV:Wizards(19.0%, L, -1.00U) / W:H | EV:Wizards(18.5%, L, -1.00U) / W:H | **EV:Thunder(84.5%, W, +0.18U) / W:H** |
| `2026-11-07` | Orlando Magic @ Golden State Warriors | 119-126 | home | 71.5% | 29¢ / 72¢ | EV:Magic(36.4%, L, -1.00U) / W:H | EV:Magic(37.4%, L, -1.00U) / W:H | **EV:Warriors(72.3%, W, +0.37U) / W:H** |
| `2026-11-07` | Houston Rockets @ Phoenix Suns | 99-102 | home | 29.5% | 71¢ / 30¢ | EV:Suns(34.3%, W, +2.20U) / W:A | EV:Suns(37.2%, W, +2.20U) / W:A | **EV:Suns(33.5%, W, +2.20U) / W:A** |
| `2026-11-07` | San Antonio Spurs @ Portland Trail Blazers | 125-103 | away | 34.5% | 66¢ / 35¢ | EV:Blazers(41.0%, L, -1.00U) / W:A | EV:Blazers(46.0%, L, -1.00U) / W:A | **EV:Blazers(42.5%, L, -1.00U) / W:A** |
| `2026-11-08` | Philadelphia 76ers @ Chicago Bulls | 127-121 | away | 21.5% | 79¢ / 22¢ | EV:Bulls(24.8%, L, -1.00U) / W:A | EV:Bulls(29.6%, L, -1.00U) / W:A | **EV:Bulls(24.2%, L, -1.00U) / W:A** |
| `2026-11-08` | Los Angeles Lakers @ Detroit Pistons | 121-116 | away | 69.5% | 31¢ / 70¢ | EV:Lakers(40.7%, W, +2.10U) / W:H | EV:Lakers(42.5%, W, +2.10U) / W:H | **EV:Lakers(32.8%, W, +2.10U) / W:H** |
| `2026-11-08` | Utah Jazz @ Minnesota Timberwolves | 100-115 | home | 84.5% | 16¢ / 85¢ | EV:Jazz(18.4%, L, -1.00U) / W:H | EV:Jazz(16.2%, L, -1.00U) / W:H | **EV:Timberwolves(84.5%, W, +0.17U) / W:H** |
| `2026-11-08` | Boston Celtics @ Milwaukee Bucks | 117-97 | away | 13.5% | 87¢ / 14¢ | EV:Bucks(21.4%, L, -1.00U) / W:A | EV:Bucks(23.7%, L, -1.00U) / W:A | **EV:Bucks(19.0%, L, -1.00U) / W:A** |
| `2026-11-08` | New Orleans Pelicans @ LA Clippers | 123-139 | home | 47.5% | 53¢ / 48¢ | EV:Clippers(55.0%, W, +1.02U) / W:H | EV:Clippers(53.5%, W, +1.02U) / W:H | **EV:Clippers(54.8%, W, +1.02U) / W:H** |
| `2026-11-08` | Miami Heat @ Sacramento Kings | 114-108 | away | 16.5% | 84¢ / 17¢ | EV:Kings(38.1%, L, -1.00U) / W:A | EV:Kings(41.1%, L, -1.00U) / W:A | **EV:Kings(22.3%, L, -1.00U) / W:A** |
| `2026-11-09` | Los Angeles Lakers @ Atlanta Hawks | 124-114 | away | 55.5% | 45¢ / 56¢ | EV:Lakers(57.8%, W, +1.15U) / W:A | EV:Lakers(55.0%, W, +1.15U) / W:A | **EV:Lakers(54.5%, W, +1.15U) / W:A** |
| `2026-11-09` | Cleveland Cavaliers @ Charlotte Hornets | 112-124 | home | 24.5% | 76¢ / 25¢ | EV:Hornets(37.4%, W, +2.83U) / W:A | EV:Hornets(41.8%, W, +2.83U) / W:A | **EV:Cavaliers(77.5%, L, -1.00U) / W:A** |
| `2026-11-09` | Memphis Grizzlies @ Toronto Raptors | 118-102 | away | 56.5% | 44¢ / 57¢ | EV:Raptors(70.5%, L, -1.00U) / W:H | EV:Raptors(63.7%, L, -1.00U) / W:H | **EV:Raptors(59.1%, L, -1.00U) / W:H** |
| `2026-11-09` | Indiana Pacers @ Dallas Mavericks | 122-125 | home | 60.5% | 40¢ / 61¢ | EV:Mavericks(70.2%, W, +0.60U) / W:H | EV:Mavericks(66.4%, W, +0.60U) / W:H | **EV:Mavericks(72.2%, W, +0.60U) / W:H** |
| `2026-11-09` | Denver Nuggets @ Houston Rockets | 100-110 | home | 61.5% | 39¢ / 62¢ | EV:Nuggets(39.1%, L, -1.00U) / W:H | EV:Nuggets(42.0%, L, -1.00U) / W:H | **EV:Nuggets(42.8%, L, -1.00U) / W:H** |
| `2026-11-09` | San Antonio Spurs @ Phoenix Suns | 122-96 | away | 23.5% | 77¢ / 24¢ | EV:Suns(26.9%, L, -1.00U) / W:A | EV:Suns(31.4%, L, -1.00U) / W:A | **EV:Suns(27.3%, L, -1.00U) / W:A** |
| `2026-11-09` | New Orleans Pelicans @ Golden State Warriors | 87-138 | home | 82.5% | 18¢ / 83¢ | EV:Pelicans(30.7%, L, -1.00U) / W:H | EV:Pelicans(33.4%, L, -1.00U) / W:H | **EV:Pelicans(24.1%, L, -1.00U) / W:H** |
| `2026-11-10` | Milwaukee Bucks @ New York Knicks | 85-117 | home | 89.5% | 11¢ / 90¢ | EV:Bucks(19.2%, L, -1.00U) / W:H | EV:Bucks(16.7%, L, -1.00U) / W:H | **EV:Bucks(18.1%, L, -1.00U) / W:H** |
| `2026-11-10` | Boston Celtics @ Philadelphia 76ers | 123-101 | away | 47.5% | 53¢ / 48¢ | EV:76ers(54.1%, L, -1.00U) / W:H | EV:76ers(50.0%, L, -1.00U) / W:A | **EV:Celtics(62.3%, W, +0.84U) / W:A** |
| `2026-11-10` | LA Clippers @ Phoenix Suns | 110-133 | home | 61.5% | 39¢ / 62¢ | EV:Clippers(42.2%, L, -1.00U) / W:H | EV:Clippers(45.4%, L, -1.00U) / W:H | **EV:Clippers(44.4%, L, -1.00U) / W:H** |
| `2026-11-10` | Miami Heat @ Utah Jazz | 115-109 | away | 23.5% | 77¢ / 24¢ | EV:Jazz(27.0%, L, -1.00U) / W:A | EV:Jazz(34.6%, L, -1.00U) / W:A | **EV:Jazz(28.6%, L, -1.00U) / W:A** |
| `2026-11-10` | Orlando Magic @ Sacramento Kings | 107-100 | away | 34.5% | 66¢ / 35¢ | EV:Kings(37.0%, L, -1.00U) / W:A | EV:Kings(40.7%, L, -1.00U) / W:A | **EV:Kings(44.0%, L, -1.00U) / W:A** |
| `2026-11-10` | Oklahoma City Thunder @ Portland Trail Blazers | 103-123 | home | 47.5% | 53¢ / 48¢ | EV:Thunder(60.7%, L, -1.00U) / W:A | EV:Thunder(59.4%, L, -1.00U) / W:A | **EV:Blazers(53.0%, W, +1.02U) / W:H** |
| `2026-11-11` | Washington Wizards @ Indiana Pacers | 101-114 | home | 58.5% | 42¢ / 59¢ | EV:Wizards(48.1%, L, -1.00U) / W:H | EV:Wizards(47.9%, L, -1.00U) / W:H | **EV:Pacers(68.3%, W, +0.65U) / W:H** |
| `2026-11-11` | Cleveland Cavaliers @ New York Knicks | 115-107 | away | 65.5% | 35¢ / 66¢ | EV:Knicks(70.5%, L, -1.00U) / W:H | EV:Knicks(66.5%, L, -1.00U) / W:H | **EV:Cavaliers(40.7%, W, +1.75U) / W:H** |
| `2026-11-11` | Boston Celtics @ Toronto Raptors | 98-93 | away | 33.5% | 67¢ / 34¢ | EV:Celtics(66.6%, W, +0.46U) / W:A | EV:Raptors(36.9%, L, -1.00U) / W:A | **EV:Celtics(67.2%, W, +0.46U) / W:A** |
| `2026-11-11` | San Antonio Spurs @ Chicago Bulls | 124-119 | away | 9.5% | 91¢ / 10¢ | EV:Bulls(18.9%, L, -1.00U) / W:A | EV:Bulls(19.6%, L, -1.00U) / W:A | **EV:Bulls(15.9%, L, -1.00U) / W:A** |
| `2026-11-11` | Denver Nuggets @ Memphis Grizzlies | 123-118 | away | 39.5% | 61¢ / 40¢ | EV:Grizzlies(40.6%, L, -1.00U) / W:A | EV:Grizzlies(45.8%, L, -1.00U) / W:A | **EV:Nuggets(65.7%, W, +0.60U) / W:A** |
| `2026-11-11` | Los Angeles Lakers @ Milwaukee Bucks | 123-112 | away | 11.5% | 89¢ / 12¢ | EV:Bucks(18.9%, L, -1.00U) / W:A | EV:Bucks(20.4%, L, -1.00U) / W:A | **EV:Bucks(17.2%, L, -1.00U) / W:A** |
| `2026-11-11` | Brooklyn Nets @ New Orleans Pelicans | 145-111 | away | 56.5% | 44¢ / 57¢ | EV:Pelicans(66.7%, L, -1.00U) / W:H | EV:Pelicans(62.1%, L, -1.00U) / W:H | **EV:Nets(44.5%, W, +1.20U) / W:H** |
| `2026-11-11` | Orlando Magic @ Utah Jazz | 123-108 | away | 37.5% | 63¢ / 38¢ | EV:Magic(73.2%, W, +0.55U) / W:A | EV:Magic(65.6%, W, +0.55U) / W:A | **EV:Magic(62.9%, W, +0.55U) / W:A** |
| `2026-11-11` | Golden State Warriors @ Houston Rockets | 108-115 | home | 68.5% | 32¢ / 69¢ | EV:Warriors(35.5%, L, -1.00U) / W:H | EV:Warriors(39.2%, L, -1.00U) / W:H | **EV:Warriors(36.5%, L, -1.00U) / W:H** |
| `2026-11-11` | Oklahoma City Thunder @ Portland Trail Blazers | 108-118 | home | 58.5% | 42¢ / 59¢ | EV:Thunder(53.3%, L, -1.00U) / W:A | EV:Thunder(54.7%, L, -1.00U) / W:A | **EV:Blazers(67.1%, W, +0.65U) / W:H** |
| `2026-11-12` | Toronto Raptors @ Philadelphia 76ers | 112-123 | home | 72.5% | 28¢ / 73¢ | EV:Raptors(32.0%, L, -1.00U) / W:H | EV:Raptors(37.5%, L, -1.00U) / W:H | **EV:Raptors(42.8%, L, -1.00U) / W:H** |
| `2026-11-12` | Detroit Pistons @ Washington Wizards | 144-140 | away | 20.5% | 80¢ / 21¢ | EV:Wizards(20.6%, L, -1.00U) / W:A | EV:Wizards(25.5%, L, -1.00U) / W:A | **EV:Pistons(81.7%, W, +0.24U) / W:A** |
| `2026-11-12` | Dallas Mavericks @ Minnesota Timberwolves | 94-133 | home | 66.5% | 34¢ / 67¢ | EV:Timberwolves(73.9%, W, +0.46U) / W:H | EV:Timberwolves(70.5%, W, +0.46U) / W:H | **EV:Timberwolves(67.4%, W, +0.46U) / W:H** |
| `2026-11-12` | Charlotte Hornets @ Phoenix Suns | 96-101 | home | 66.5% | 34¢ / 67¢ | EV:Hornets(40.4%, L, -1.00U) / W:H | EV:Hornets(43.7%, L, -1.00U) / W:H | **EV:Hornets(34.0%, L, -1.00U) / W:H** |
| `2026-11-13` | Milwaukee Bucks @ Orlando Magic | 99-107 | home | 77.5% | 23¢ / 78¢ | EV:Bucks(26.1%, L, -1.00U) / W:H | EV:Bucks(27.3%, L, -1.00U) / W:H | **EV:Bucks(26.8%, L, -1.00U) / W:H** |
| `2026-11-13` | Cleveland Cavaliers @ Miami Heat | 121-133 | home | 55.5% | 45¢ / 56¢ | EV:Cavaliers(56.8%, L, -1.00U) / W:A | EV:Cavaliers(53.2%, L, -1.00U) / W:A | **EV:Heat(55.9%, W, +0.74U) / W:H** |
| `2026-11-13` | Atlanta Hawks @ Chicago Bulls | 117-125 | home | 28.5% | 72¢ / 29¢ | EV:Bulls(30.2%, W, +2.31U) / W:A | EV:Bulls(34.0%, W, +2.31U) / W:A | **EV:Bulls(36.2%, W, +2.31U) / W:A** |
| `2026-11-13` | Memphis Grizzlies @ New Orleans Pelicans | 142-111 | away | 40.5% | 60¢ / 41¢ | EV:Pelicans(46.8%, L, -1.00U) / W:A | EV:Pelicans(43.5%, L, -1.00U) / W:A | **EV:Grizzlies(61.6%, W, +0.63U) / W:A** |
| `2026-11-13` | Utah Jazz @ Houston Rockets | 118-125 | home | 91.5% | 9¢ / 92¢ | EV:Jazz(18.4%, L, -1.00U) / W:H | EV:Jazz(14.3%, L, -1.00U) / W:H | **EV:Jazz(10.1%, L, -1.00U) / W:H** |
| `2026-11-13` | Golden State Warriors @ San Antonio Spurs | 85-123 | home | 84.5% | 16¢ / 85¢ | EV:Warriors(25.5%, L, -1.00U) / W:H | EV:Warriors(28.9%, L, -1.00U) / W:H | **EV:Warriors(22.4%, L, -1.00U) / W:H** |
| `2026-11-13` | Portland Trail Blazers @ Sacramento Kings | 120-107 | away | 19.5% | 81¢ / 20¢ | EV:Kings(21.5%, L, -1.00U) / W:A | EV:Kings(24.7%, L, -1.00U) / W:A | **EV:Blazers(80.9%, W, +0.22U) / W:A** |
| `2026-11-13` | Oklahoma City Thunder @ LA Clippers | 112-113 | home | 29.5% | 71¢ / 30¢ | EV:Clippers(29.6%, W, +2.20U) / W:A | EV:Clippers(31.3%, W, +2.20U) / W:A | **EV:Clippers(44.1%, W, +2.20U) / W:A** |
| `2026-11-14` | Denver Nuggets @ New Orleans Pelicans | 116-108 | away | 16.5% | 84¢ / 17¢ | EV:Pelicans(28.2%, L, -1.00U) / W:A | EV:Pelicans(30.0%, L, -1.00U) / W:A | **EV:Pelicans(19.9%, L, -1.00U) / W:A** |
| `2026-11-14` | Dallas Mavericks @ Cleveland Cavaliers | 117-127 | home | 24.5% | 76¢ / 25¢ | EV:Cavaliers(66.3%, W, +2.83U) / W:H | EV:Cavaliers(62.0%, W, +2.83U) / W:H | **EV:Cavaliers(34.5%, W, +2.83U) / W:A** |
| `2026-11-14` | Detroit Pistons @ Miami Heat | 117-137 | home | 39.5% | 61¢ / 40¢ | EV:Pistons(64.5%, L, -1.00U) / W:A | EV:Pistons(61.1%, L, -1.00U) / W:A | **EV:Heat(43.2%, W, +1.41U) / W:A** |
| `2026-11-14` | Brooklyn Nets @ Memphis Grizzlies | 110-129 | home | 62.5% | 38¢ / 63¢ | EV:Grizzlies(66.5%, W, +0.55U) / W:H | EV:Grizzlies(67.0%, W, +0.55U) / W:H | **EV:Grizzlies(70.0%, W, +0.55U) / W:H** |
| `2026-11-14` | Chicago Bulls @ Minnesota Timberwolves | 117-106 | away | 88.5% | 12¢ / 89¢ | EV:Bulls(22.0%, W, +6.92U) / W:H | EV:Bulls(19.3%, W, +6.92U) / W:H | **EV:Bulls(13.0%, W, +6.92U) / W:H** |
| `2026-11-15` | Indiana Pacers @ Philadelphia 76ers | 124-131 | home | 72.5% | 28¢ / 73¢ | EV:76ers(78.1%, W, +0.35U) / W:H | EV:76ers(75.3%, W, +0.35U) / W:H | **EV:Pacers(34.7%, L, -1.00U) / W:H** |
| `2026-11-15` | Los Angeles Lakers @ Phoenix Suns | 131-123 | away | 40.5% | 60¢ / 41¢ | EV:Lakers(67.1%, W, +0.63U) / W:A | EV:Lakers(65.6%, W, +0.63U) / W:A | **EV:Lakers(62.4%, W, +0.63U) / W:A** |
| `2026-11-15` | Charlotte Hornets @ LA Clippers | 105-113 | home | 50.5% | 50¢ / 51¢ | EV:Clippers(55.7%, W, +0.90U) / W:H | EV:Clippers(53.9%, W, +0.90U) / W:H | **EV:Clippers(63.6%, W, +0.90U) / W:H** |
| `2026-11-15` | San Antonio Spurs @ Utah Jazz | 110-102 | away | 10.5% | 90¢ / 11¢ | EV:Jazz(15.4%, L, -1.00U) / W:A | EV:Jazz(13.0%, L, -1.00U) / W:A | **EV:Jazz(12.1%, L, -1.00U) / W:A** |
| `2026-11-15` | Dallas Mavericks @ Boston Celtics | 94-131 | home | 87.0% | 14¢ / 88¢ | EV:Mavericks(24.4%, L, -1.00U) / W:H | EV:Mavericks(23.5%, L, -1.00U) / W:H | **EV:Mavericks(15.8%, L, -1.00U) / W:H** |
| `2026-11-15` | New York Knicks @ Toronto Raptors | 112-108 | away | 33.5% | 67¢ / 34¢ | EV:Raptors(34.7%, L, -1.00U) / W:A | EV:Raptors(41.0%, L, -1.00U) / W:A | **EV:Raptors(47.5%, L, -1.00U) / W:A** |
| `2026-11-15` | Houston Rockets @ Washington Wizards | 147-119 | away | 25.5% | 75¢ / 26¢ | EV:Rockets(79.0%, W, +0.31U) / W:A | EV:Rockets(75.0%, W, +0.31U) / W:A | **EV:Rockets(79.0%, W, +0.31U) / W:A** |
| `2026-11-15` | Atlanta Hawks @ Milwaukee Bucks | 113-106 | away | 25.5% | 75¢ / 26¢ | EV:Bucks(28.2%, L, -1.00U) / W:A | EV:Bucks(30.6%, L, -1.00U) / W:A | **EV:Bucks(28.9%, L, -1.00U) / W:A** |
| `2026-11-15` | Oklahoma City Thunder @ Sacramento Kings | 125-103 | away | 16.5% | 84¢ / 17¢ | EV:Kings(19.8%, L, -1.00U) / W:A | EV:Kings(20.4%, L, -1.00U) / W:A | **EV:Kings(23.4%, L, -1.00U) / W:A** |
| `2026-11-16` | Orlando Magic @ Boston Celtics | 115-105 | away | 76.5% | 24¢ / 77¢ | EV:Magic(25.6%, W, +2.98U) / W:H | EV:Magic(25.5%, W, +2.98U) / W:H | **EV:Magic(24.4%, W, +2.98U) / W:H** |
| `2026-11-16` | Chicago Bulls @ Cleveland Cavaliers | 115-126 | home | 74.5% | 26¢ / 75¢ | EV:Bulls(27.2%, L, -1.00U) / W:H | EV:Bulls(30.3%, L, -1.00U) / W:H | **EV:Cavaliers(76.2%, W, +0.31U) / W:H** |
| `2026-11-16` | Memphis Grizzlies @ Washington Wizards | 136-120 | away | 40.5% | 60¢ / 41¢ | EV:Grizzlies(64.8%, W, +0.63U) / W:A | EV:Grizzlies(65.1%, W, +0.63U) / W:A | **EV:Grizzlies(68.5%, W, +0.63U) / W:A** |
| `2026-11-16` | Philadelphia 76ers @ Brooklyn Nets | 135-123 | away | 33.5% | 67¢ / 34¢ | EV:76ers(74.6%, W, +0.46U) / W:A | EV:76ers(69.9%, W, +0.46U) / W:A | **EV:Nets(38.2%, L, -1.00U) / W:A** |
| `2026-11-16` | Houston Rockets @ Miami Heat | 110-128 | home | 43.5% | 57¢ / 44¢ | EV:Rockets(60.6%, L, -1.00U) / W:A | EV:Rockets(59.4%, L, -1.00U) / W:A | **EV:Heat(44.4%, W, +1.20U) / W:A** |
| `2026-11-16` | Portland Trail Blazers @ Minnesota Timberwolves | 98-106 | home | 55.5% | 45¢ / 56¢ | EV:Blazers(46.5%, L, -1.00U) / W:H | EV:Blazers(45.8%, L, -1.00U) / W:H | **EV:Timberwolves(55.7%, W, +0.74U) / W:H** |
| `2026-11-16` | Golden State Warriors @ New Orleans Pelicans | 94-115 | home | 41.5% | 59¢ / 42¢ | EV:Warriors(70.7%, L, -1.00U) / W:A | EV:Warriors(67.6%, L, -1.00U) / W:A | **EV:Warriors(62.5%, L, -1.00U) / W:A** |
| `2026-11-16` | Phoenix Suns @ Denver Nuggets | 117-105 | away | 78.5% | 22¢ / 79¢ | EV:Suns(33.7%, W, +3.34U) / W:H | EV:Suns(32.9%, W, +3.34U) / W:H | **EV:Suns(24.4%, W, +3.34U) / W:H** |
| `2026-11-17` | New York Knicks @ Toronto Raptors | 111-102 | away | 43.5% | 57¢ / 44¢ | EV:Knicks(67.9%, W, +0.71U) / W:A | EV:Knicks(61.6%, W, +0.71U) / W:A | **EV:Raptors(44.3%, L, -1.00U) / W:A** |
| `2026-11-17` | Portland Trail Blazers @ Minnesota Timberwolves | 105-106 | home | 54.5% | 46¢ / 55¢ | EV:Timberwolves(57.7%, W, +0.77U) / W:H | EV:Timberwolves(56.7%, W, +0.77U) / W:H | **EV:Timberwolves(59.3%, W, +0.77U) / W:H** |
| `2026-11-17` | Detroit Pistons @ San Antonio Spurs | 105-93 | away | 78.5% | 22¢ / 79¢ | EV:Pistons(32.7%, W, +3.34U) / W:H | EV:Pistons(33.9%, W, +3.34U) / W:H | **EV:Pistons(35.3%, W, +3.34U) / W:H** |
| `2026-11-17` | Utah Jazz @ LA Clippers | 132-107 | away | 67.5% | 33¢ / 68¢ | EV:Clippers(77.3%, L, -1.00U) / W:H | EV:Clippers(74.0%, L, -1.00U) / W:H | **EV:Clippers(75.0%, L, -1.00U) / W:H** |
| `2026-11-17` | Charlotte Hornets @ Los Angeles Lakers | 114-118 | home | 72.5% | 28¢ / 73¢ | EV:Lakers(77.5%, W, +0.35U) / W:H | EV:Lakers(77.9%, W, +0.35U) / W:H | **EV:Lakers(78.9%, W, +0.35U) / W:H** |
| `2026-11-18` | Memphis Grizzlies @ Cleveland Cavaliers | 124-121 | away | 62.5% | 38¢ / 63¢ | EV:Cavaliers(64.7%, L, -1.00U) / W:H | EV:Grizzlies(42.7%, W, +1.54U) / W:H | **EV:Cavaliers(64.5%, L, -1.00U) / W:H** |
| `2026-11-18` | Houston Rockets @ Indiana Pacers | 119-104 | away | 24.5% | 76¢ / 25¢ | EV:Rockets(77.1%, W, +0.30U) / W:A | EV:Pacers(27.4%, L, -1.00U) / W:A | **EV:Pacers(33.1%, L, -1.00U) / W:A** |
| `2026-11-18` | Milwaukee Bucks @ Miami Heat | 130-137 | home | 84.5% | 16¢ / 85¢ | EV:Bucks(21.3%, L, -1.00U) / W:H | EV:Bucks(20.6%, L, -1.00U) / W:H | **EV:Bucks(19.5%, L, -1.00U) / W:H** |
| `2026-11-18` | Philadelphia 76ers @ Orlando Magic | 121-116 | away | 61.5% | 39¢ / 62¢ | EV:76ers(58.6%, W, +1.47U) / W:A | EV:76ers(55.7%, W, +1.47U) / W:A | **EV:76ers(48.6%, W, +1.47U) / W:H** |
| `2026-11-18` | Chicago Bulls @ Brooklyn Nets | 137-107 | away | 53.5% | 47¢ / 54¢ | EV:Bulls(49.7%, W, +1.06U) / W:H | EV:Bulls(50.0%, W, +1.06U) / W:A | **EV:Nets(54.6%, L, -1.00U) / W:H** |
| `2026-11-18` | Washington Wizards @ Toronto Raptors | 103-99 | away | 61.5% | 39¢ / 62¢ | EV:Raptors(70.8%, L, -1.00U) / W:H | EV:Raptors(69.7%, L, -1.00U) / W:H | **EV:Raptors(72.0%, L, -1.00U) / W:H** |
| `2026-11-18` | Detroit Pistons @ New Orleans Pelicans | 122-109 | away | 36.5% | 64¢ / 37¢ | EV:Pistons(77.9%, W, +0.53U) / W:A | EV:Pistons(75.2%, W, +0.53U) / W:A | **EV:Pistons(81.1%, W, +0.53U) / W:A** |
| `2026-11-18` | Atlanta Hawks @ Oklahoma City Thunder | 117-112 | away | 69.5% | 31¢ / 70¢ | EV:Thunder(70.3%, L, -1.00U) / W:H | EV:Hawks(32.2%, W, +2.10U) / W:H | **EV:Hawks(38.6%, W, +2.10U) / W:H** |
| `2026-11-18` | Golden State Warriors @ Dallas Mavericks | 94-116 | home | 63.5% | 37¢ / 64¢ | EV:Warriors(50.8%, L, -1.00U) / W:A | EV:Warriors(53.2%, L, -1.00U) / W:A | **EV:Warriors(39.2%, L, -1.00U) / W:H** |
| `2026-11-18` | Boston Celtics @ Denver Nuggets | 101-105 | home | 44.5% | 56¢ / 45¢ | EV:Celtics(58.5%, L, -1.00U) / W:A | EV:Celtics(57.2%, L, -1.00U) / W:A | **EV:Nuggets(52.0%, W, +1.15U) / W:H** |
| `2026-11-18` | Utah Jazz @ Los Angeles Lakers | 109-97 | away | 82.5% | 18¢ / 83¢ | EV:Lakers(82.9%, L, -1.00U) / W:H | EV:Lakers(86.8%, L, -1.00U) / W:H | **EV:Lakers(82.9%, L, -1.00U) / W:H** |
| `2026-11-18` | Phoenix Suns @ Sacramento Kings | 128-107 | away | 28.5% | 72¢ / 29¢ | EV:Suns(72.9%, W, +0.37U) / W:A | EV:Kings(31.8%, L, -1.00U) / W:A | **EV:Kings(28.6%, L, -1.00U) / W:A** |
| `2026-11-19` | Golden State Warriors @ Memphis Grizzlies | 98-126 | home | 66.5% | 34¢ / 67¢ | EV:Warriors(39.1%, L, -1.00U) / W:H | EV:Warriors(40.5%, L, -1.00U) / W:H | **EV:Grizzlies(69.6%, W, +0.46U) / W:H** |
| `2026-11-19` | Portland Trail Blazers @ Milwaukee Bucks | 124-114 | away | 18.5% | 82¢ / 19¢ | EV:Bucks(21.0%, L, -1.00U) / W:A | EV:Bucks(22.0%, L, -1.00U) / W:A | **EV:Bucks(28.9%, L, -1.00U) / W:A** |
| `2026-11-19` | New York Knicks @ Minnesota Timberwolves | 102-99 | away | 49.5% | 51¢ / 50¢ | EV:Timberwolves(51.2%, L, -1.00U) / W:H | EV:Timberwolves(53.0%, L, -1.00U) / W:H | **EV:Timberwolves(53.1%, L, -1.00U) / W:H** |
| `2026-11-19` | LA Clippers @ San Antonio Spurs | 112-124 | home | 87.5% | 13¢ / 88¢ | EV:Clippers(22.2%, L, -1.00U) / W:H | EV:Clippers(18.8%, L, -1.00U) / W:H | **EV:Clippers(17.4%, L, -1.00U) / W:H** |
| `2026-11-20` | Charlotte Hornets @ Atlanta Hawks | 97-111 | home | 70.5% | 30¢ / 71¢ | EV:Hornets(32.5%, L, -1.00U) / W:H | EV:Hornets(33.2%, L, -1.00U) / W:H | **EV:Hawks(72.6%, W, +0.38U) / W:H** |
| `2026-11-20` | Orlando Magic @ Brooklyn Nets | 113-111 | away | 30.5% | 70¢ / 31¢ | EV:Nets(31.5%, L, -1.00U) / W:A | EV:Nets(34.4%, L, -1.00U) / W:A | **EV:Nets(32.7%, L, -1.00U) / W:A** |
| `2026-11-20` | Indiana Pacers @ Cleveland Cavaliers | 119-128 | home | 67.5% | 33¢ / 68¢ | EV:Cavaliers(75.7%, W, +0.44U) / W:H | EV:Cavaliers(73.0%, W, +0.44U) / W:H | **EV:Cavaliers(69.2%, W, +0.44U) / W:H** |
| `2026-11-20` | Toronto Raptors @ Detroit Pistons | 105-102 | away | 70.5% | 30¢ / 71¢ | EV:Pistons(77.1%, L, -1.00U) / W:H | EV:Pistons(75.7%, L, -1.00U) / W:H | **EV:Pistons(72.6%, L, -1.00U) / W:H** |
| `2026-11-20` | Washington Wizards @ Chicago Bulls | 98-94 | away | 54.5% | 46¢ / 55¢ | EV:Bulls(66.6%, L, -1.00U) / W:H | EV:Bulls(63.5%, L, -1.00U) / W:H | **EV:Bulls(64.1%, L, -1.00U) / W:H** |
| `2026-11-20` | New Orleans Pelicans @ Oklahoma City Thunder | 120-126 | home | 81.5% | 19¢ / 82¢ | EV:Pelicans(22.3%, L, -1.00U) / W:H | EV:Pelicans(19.2%, L, -1.00U) / W:H | **EV:Pelicans(19.5%, L, -1.00U) / W:H** |
| `2026-11-20` | Phoenix Suns @ Utah Jazz | 111-101 | away | 36.5% | 64¢ / 37¢ | EV:Suns(70.8%, W, +0.53U) / W:A | EV:Suns(65.2%, W, +0.53U) / W:A | **EV:Jazz(39.0%, L, -1.00U) / W:A** |
| `2026-11-20` | Houston Rockets @ Denver Nuggets | 124-133 | home | 50.5% | 50¢ / 51¢ | EV:Rockets(55.8%, L, -1.00U) / W:A | EV:Rockets(53.8%, L, -1.00U) / W:A | **EV:Nuggets(55.6%, W, +0.90U) / W:H** |
| `2026-11-20` | Sacramento Kings @ Los Angeles Lakers | 104-106 | home | 86.5% | 14¢ / 87¢ | EV:Kings(19.4%, L, -1.00U) / W:H | EV:Kings(13.8%, L, -1.00U) / W:H | **EV:Lakers(87.9%, W, +0.14U) / W:H** |
| `2026-11-21` | Milwaukee Bucks @ Philadelphia 76ers | 129-132 | home | 81.5% | 19¢ / 82¢ | EV:Bucks(19.0%, L, -1.00U) / W:H | EV:76ers(85.2%, W, +0.21U) / W:H | **EV:Bucks(19.3%, L, -1.00U) / W:H** |
| `2026-11-21` | Portland Trail Blazers @ New York Knicks | 96-97 | home | 47.5% | 53¢ / 48¢ | EV:Knicks(63.6%, W, +1.02U) / W:H | EV:Knicks(58.8%, W, +1.02U) / W:H | **EV:Knicks(49.6%, W, +1.02U) / W:A** |
| `2026-11-21` | LA Clippers @ Dallas Mavericks | 100-110 | home | 64.5% | 36¢ / 65¢ | EV:Clippers(36.1%, L, -1.00U) / W:H | EV:Clippers(39.4%, L, -1.00U) / W:H | **EV:Clippers(40.0%, L, -1.00U) / W:H** |
| `2026-11-21` | Memphis Grizzlies @ Minnesota Timberwolves | 95-104 | home | 66.5% | 34¢ / 67¢ | EV:Grizzlies(34.4%, L, -1.00U) / W:H | EV:Grizzlies(39.5%, L, -1.00U) / W:H | **EV:Grizzlies(43.4%, L, -1.00U) / W:H** |
| `2026-11-21` | New Orleans Pelicans @ San Antonio Spurs | 91-114 | home | 92.5% | 8¢ / 93¢ | EV:Pelicans(19.8%, L, -1.00U) / W:H | EV:Pelicans(14.4%, L, -1.00U) / W:H | **EV:Pelicans(11.5%, L, -1.00U) / W:H** |
| `2026-11-21` | Boston Celtics @ Sacramento Kings | 96-97 | home | 16.5% | 84¢ / 17¢ | EV:Kings(19.2%, W, +4.60U) / W:A | EV:Kings(17.6%, W, +4.60U) / W:A | **EV:Kings(20.8%, W, +4.60U) / W:A** |
| `2026-11-22` | Detroit Pistons @ Atlanta Hawks | 97-107 | home | 44.5% | 56¢ / 45¢ | EV:Pistons(58.5%, L, -1.00U) / W:A | EV:Hawks(44.6%, W, +1.15U) / W:A | **EV:Pistons(59.3%, L, -1.00U) / W:A** |
| `2026-11-22` | Oklahoma City Thunder @ Miami Heat | 113-123 | home | 62.5% | 38¢ / 63¢ | EV:Thunder(50.3%, L, -1.00U) / W:A | EV:Thunder(55.6%, L, -1.00U) / W:A | **EV:Heat(69.5%, W, +0.55U) / W:H** |
| `2026-11-22` | Orlando Magic @ Washington Wizards | 96-116 | home | 35.5% | 65¢ / 36¢ | EV:Magic(68.2%, L, -1.00U) / W:A | EV:Wizards(36.5%, W, +1.68U) / W:A | **EV:Magic(67.0%, L, -1.00U) / W:A** |
| `2026-11-22` | Denver Nuggets @ Chicago Bulls | 151-145 | away | 22.5% | 78¢ / 23¢ | EV:Bulls(30.9%, L, -1.00U) / W:A | EV:Bulls(34.4%, L, -1.00U) / W:A | **EV:Nuggets(77.6%, W, +0.27U) / W:A** |
| `2026-11-22` | Dallas Mavericks @ Utah Jazz | 116-114 | away | 43.5% | 57¢ / 44¢ | EV:Mavericks(66.0%, W, +0.71U) / W:A | EV:Mavericks(62.9%, W, +0.71U) / W:A | **EV:Mavericks(59.2%, W, +0.71U) / W:A** |
| `2026-11-22` | Indiana Pacers @ New York Knicks | 106-113 | home | 68.5% | 32¢ / 69¢ | EV:Knicks(80.0%, W, +0.42U) / W:H | EV:Knicks(82.1%, W, +0.42U) / W:H | **EV:Knicks(74.7%, W, +0.42U) / W:H** |
| `2026-11-22` | Boston Celtics @ Golden State Warriors | 87-88 | home | 25.5% | 75¢ / 26¢ | EV:Warriors(34.5%, W, +2.68U) / W:A | EV:Warriors(36.2%, W, +2.68U) / W:A | **EV:Warriors(29.4%, W, +2.68U) / W:A** |
| `2026-11-23` | Memphis Grizzlies @ Charlotte Hornets | 117-111 | away | 42.5% | 58¢ / 43¢ | EV:Grizzlies(58.8%, W, +0.68U) / W:A | EV:Grizzlies(60.0%, W, +0.68U) / W:A | **EV:Grizzlies(60.8%, W, +0.68U) / W:A** |
| `2026-11-23` | Portland Trail Blazers @ Philadelphia 76ers | 128-111 | away | 49.5% | 51¢ / 50¢ | EV:76ers(61.5%, L, -1.00U) / W:H | EV:76ers(56.3%, L, -1.00U) / W:H | **EV:Blazers(53.4%, W, +0.90U) / W:A** |
| `2026-11-23` | Oklahoma City Thunder @ Indiana Pacers | 120-125 | home | 37.5% | 63¢ / 38¢ | EV:Thunder(76.2%, L, -1.00U) / W:A | EV:Thunder(74.5%, L, -1.00U) / W:A | **EV:Pacers(43.8%, W, +1.54U) / W:A** |
| `2026-11-23` | Milwaukee Bucks @ Toronto Raptors | 116-111 | away | 79.5% | 21¢ / 80¢ | EV:Bucks(27.1%, W, +3.55U) / W:H | EV:Bucks(26.0%, W, +3.55U) / W:H | **EV:Bucks(23.5%, W, +3.55U) / W:H** |
| `2026-11-23` | Brooklyn Nets @ Minnesota Timberwolves | 116-142 | home | 81.5% | 19¢ / 82¢ | EV:Nets(22.3%, L, -1.00U) / W:H | EV:Timberwolves(82.4%, W, +0.21U) / W:H | **EV:Nets(20.0%, L, -1.00U) / W:H** |
| `2026-11-23` | Cleveland Cavaliers @ Chicago Bulls | 108-122 | home | 25.5% | 75¢ / 26¢ | EV:Bulls(33.3%, W, +2.68U) / W:A | EV:Bulls(36.8%, W, +2.68U) / W:A | **EV:Bulls(36.5%, W, +2.68U) / W:A** |
| `2026-11-23` | Phoenix Suns @ New Orleans Pelicans | 123-119 | away | 41.5% | 59¢ / 42¢ | EV:Suns(69.7%, W, +0.65U) / W:A | EV:Suns(66.3%, W, +0.65U) / W:A | **EV:Suns(63.6%, W, +0.65U) / W:A** |
| `2026-11-23` | LA Clippers @ Houston Rockets | 104-116 | home | 85.5% | 15¢ / 86¢ | EV:Clippers(23.2%, L, -1.00U) / W:H | EV:Clippers(23.2%, L, -1.00U) / W:H | **EV:Clippers(21.5%, L, -1.00U) / W:H** |
| `2026-11-23` | Utah Jazz @ Los Angeles Lakers | 94-109 | home | 85.5% | 15¢ / 86¢ | EV:Jazz(19.4%, L, -1.00U) / W:H | EV:Jazz(16.2%, L, -1.00U) / W:H | **EV:Jazz(17.9%, L, -1.00U) / W:H** |
| `2026-11-23` | San Antonio Spurs @ Sacramento Kings | 123-107 | away | 27.5% | 73¢ / 28¢ | EV:Spurs(83.4%, W, +0.35U) / W:A | EV:Spurs(85.6%, W, +0.35U) / W:A | **EV:Spurs(74.7%, W, +0.35U) / W:A** |
| `2026-11-24` | Detroit Pistons @ Orlando Magic | 104-86 | away | 56.5% | 44¢ / 57¢ | EV:Pistons(61.5%, W, +1.20U) / W:A | EV:Pistons(61.1%, W, +1.20U) / W:A | **EV:Pistons(59.6%, W, +1.20U) / W:A** |
| `2026-11-24` | Boston Celtics @ Washington Wizards | 131-116 | away | 21.5% | 79¢ / 22¢ | EV:Wizards(27.0%, L, -1.00U) / W:A | EV:Wizards(26.8%, L, -1.00U) / W:A | **EV:Wizards(24.4%, L, -1.00U) / W:A** |
| `2026-11-24` | Dallas Mavericks @ Denver Nuggets | 120-101 | away | 69.5% | 31¢ / 70¢ | EV:Mavericks(30.8%, W, +2.10U) / W:H | EV:Mavericks(33.8%, W, +2.10U) / W:H | **EV:Nuggets(76.6%, L, -1.00U) / W:H** |
| `2026-11-25` | Miami Heat @ Philadelphia 76ers | 104-111 | home | 49.5% | 51¢ / 50¢ | EV:76ers(58.3%, W, +0.94U) / W:H | EV:76ers(57.5%, W, +0.94U) / W:H | **EV:Heat(50.8%, L, -1.00U) / W:A** |
| `2026-11-25` | Chicago Bulls @ Charlotte Hornets | 107-105 | away | 62.5% | 38¢ / 63¢ | EV:Bulls(47.5%, W, +1.54U) / W:H | EV:Bulls(46.6%, W, +1.54U) / W:H | **EV:Bulls(44.7%, W, +1.54U) / W:H** |
| `2026-11-25` | Cleveland Cavaliers @ New York Knicks | 102-121 | home | 62.5% | 38¢ / 63¢ | EV:Knicks(71.3%, W, +0.55U) / W:H | EV:Knicks(67.8%, W, +0.55U) / W:H | **EV:Cavaliers(38.7%, L, -1.00U) / W:H** |
| `2026-11-25` | Minnesota Timberwolves @ Oklahoma City Thunder | 113-106 | away | 55.5% | 45¢ / 56¢ | EV:Timberwolves(51.6%, W, +1.15U) / W:A | EV:Timberwolves(48.6%, W, +1.15U) / W:H | **EV:Timberwolves(52.0%, W, +1.15U) / W:A** |
| `2026-11-25` | LA Clippers @ Memphis Grizzlies | 97-115 | home | 70.5% | 30¢ / 71¢ | EV:Grizzlies(70.9%, W, +0.38U) / W:H | EV:Grizzlies(71.7%, W, +0.38U) / W:H | **EV:Clippers(36.3%, L, -1.00U) / W:H** |
| `2026-11-25` | Brooklyn Nets @ Milwaukee Bucks | 104-97 | away | 51.5% | 49¢ / 52¢ | EV:Bucks(52.7%, L, -1.00U) / W:H | EV:Bucks(51.7%, L, -1.00U) / W:H | **EV:Bucks(54.3%, L, -1.00U) / W:H** |
| `2026-11-25` | Phoenix Suns @ Houston Rockets | 104-116 | home | 76.5% | 24¢ / 77¢ | EV:Suns(35.6%, L, -1.00U) / W:H | EV:Suns(35.8%, L, -1.00U) / W:H | **EV:Suns(30.9%, L, -1.00U) / W:H** |
| `2026-11-25` | Sacramento Kings @ Golden State Warriors | 110-129 | home | 74.5% | 26¢ / 75¢ | EV:Kings(26.3%, L, -1.00U) / W:H | EV:Warriors(75.6%, W, +0.31U) / W:H | **EV:Kings(26.6%, L, -1.00U) / W:H** |
| `2026-11-25` | San Antonio Spurs @ Portland Trail Blazers | 111-116 | home | 40.5% | 60¢ / 41¢ | EV:Blazers(45.3%, W, +1.36U) / W:A | EV:Blazers(44.4%, W, +1.36U) / W:A | **EV:Blazers(50.6%, W, +1.36U) / W:H** |
| `2026-11-27` | Miami Heat @ New York Knicks | 108-105 | away | 57.5% | 43¢ / 58¢ | EV:Knicks(68.1%, L, -1.00U) / W:H | EV:Knicks(66.1%, L, -1.00U) / W:H | **EV:Knicks(60.0%, L, -1.00U) / W:H** |
| `2026-11-27` | Milwaukee Bucks @ Detroit Pistons | 98-113 | home | 78.5% | 22¢ / 79¢ | EV:Pistons(80.2%, W, +0.25U) / W:H | EV:Pistons(86.5%, W, +0.25U) / W:H | **EV:Pistons(86.7%, W, +0.25U) / W:H** |
| `2026-11-27` | Philadelphia 76ers @ Indiana Pacers | 111-87 | away | 37.5% | 63¢ / 38¢ | EV:76ers(75.5%, W, +0.55U) / W:A | EV:76ers(71.5%, W, +0.55U) / W:A | **EV:Pacers(43.8%, L, -1.00U) / W:A** |
| `2026-11-27` | Brooklyn Nets @ Toronto Raptors | 100-124 | home | 75.5% | 25¢ / 76¢ | EV:Nets(34.2%, L, -1.00U) / W:H | EV:Nets(34.0%, L, -1.00U) / W:H | **EV:Nets(24.9%, L, -1.00U) / W:H** |
| `2026-11-27` | Atlanta Hawks @ Boston Celtics | 87-86 | away | 76.5% | 24¢ / 77¢ | EV:Hawks(35.9%, W, +2.98U) / W:H | EV:Hawks(37.3%, W, +2.98U) / W:H | **EV:Hawks(28.7%, W, +2.98U) / W:H** |
| `2026-11-27` | Memphis Grizzlies @ Minnesota Timberwolves | 114-109 | away | 57.5% | 43¢ / 58¢ | EV:Timberwolves(68.5%, L, -1.00U) / W:H | EV:Timberwolves(62.8%, L, -1.00U) / W:H | **EV:Timberwolves(61.1%, L, -1.00U) / W:H** |
| `2026-11-27` | Dallas Mavericks @ Phoenix Suns | 113-109 | away | 61.5% | 39¢ / 62¢ | EV:Mavericks(42.1%, W, +1.47U) / W:H | EV:Mavericks(44.5%, W, +1.47U) / W:H | **EV:Mavericks(39.2%, W, +1.47U) / W:H** |
| `2026-11-27` | Los Angeles Lakers @ San Antonio Spurs | 96-99 | home | 67.5% | 33¢ / 68¢ | EV:Lakers(35.1%, L, -1.00U) / W:H | EV:Lakers(39.2%, L, -1.00U) / W:H | **EV:Lakers(34.4%, L, -1.00U) / W:H** |
| `2026-11-27` | Denver Nuggets @ Utah Jazz | 120-107 | away | 22.5% | 78¢ / 23¢ | EV:Jazz(24.6%, L, -1.00U) / W:A | EV:Jazz(27.5%, L, -1.00U) / W:A | **EV:Nuggets(78.2%, W, +0.27U) / W:A** |
| `2026-11-27` | New Orleans Pelicans @ LA Clippers | 105-104 | away | 54.5% | 46¢ / 55¢ | EV:Clippers(59.5%, L, -1.00U) / W:H | EV:Clippers(59.6%, L, -1.00U) / W:H | **EV:Clippers(64.6%, L, -1.00U) / W:H** |
| `2026-11-27` | Golden State Warriors @ Portland Trail Blazers | 94-116 | home | 74.5% | 26¢ / 75¢ | EV:Warriors(25.8%, L, -1.00U) / W:H | EV:Warriors(29.9%, L, -1.00U) / W:H | **EV:Blazers(74.8%, W, +0.31U) / W:H** |
| `2026-11-28` | Orlando Magic @ Washington Wizards | 116-91 | away | 33.5% | 67¢ / 34¢ | EV:Wizards(42.5%, L, -1.00U) / W:A | EV:Wizards(42.2%, L, -1.00U) / W:A | **EV:Magic(67.5%, W, +0.46U) / W:A** |
| `2026-11-28` | Brooklyn Nets @ Charlotte Hornets | 118-116 | away | 70.5% | 30¢ / 71¢ | EV:Nets(36.5%, W, +2.20U) / W:H | EV:Nets(37.4%, W, +2.20U) / W:H | **EV:Nets(36.5%, W, +2.20U) / W:H** |
| `2026-11-28` | Indiana Pacers @ Chicago Bulls | 107-108 | home | 44.5% | 56¢ / 45¢ | EV:Bulls(64.8%, W, +1.15U) / W:H | EV:Bulls(62.3%, W, +1.15U) / W:H | **EV:Bulls(49.8%, W, +1.15U) / W:A** |
| `2026-11-28` | Oklahoma City Thunder @ Milwaukee Bucks | 111-119 | home | 15.5% | 85¢ / 16¢ | EV:Bucks(22.1%, W, +4.95U) / W:A | EV:Bucks(21.9%, W, +4.95U) / W:A | **EV:Bucks(24.4%, W, +4.95U) / W:A** |
| `2026-11-28` | Philadelphia 76ers @ Houston Rockets | 93-131 | home | 82.5% | 18¢ / 83¢ | EV:76ers(42.8%, L, -1.00U) / W:H | EV:76ers(43.7%, L, -1.00U) / W:H | **EV:76ers(18.4%, L, -1.00U) / W:H** |
| `2026-11-29` | Miami Heat @ Cleveland Cavaliers | 124-119 | away | 50.5% | 50¢ / 51¢ | EV:Heat(55.2%, W, +0.94U) / W:A | EV:Heat(51.9%, W, +0.94U) / W:A | **EV:Cavaliers(60.0%, L, -1.00U) / W:H** |
| `2026-11-29` | Los Angeles Lakers @ Memphis Grizzlies | 103-95 | away | 35.5% | 65¢ / 36¢ | EV:Grizzlies(48.6%, L, -1.00U) / W:A | EV:Grizzlies(48.2%, L, -1.00U) / W:A | **EV:Grizzlies(49.0%, L, -1.00U) / W:A** |
| `2026-11-29` | Boston Celtics @ San Antonio Spurs | 105-126 | home | 60.5% | 40¢ / 61¢ | EV:Spurs(66.9%, W, +0.60U) / W:H | EV:Spurs(61.9%, W, +0.60U) / W:H | **EV:Celtics(41.0%, L, -1.00U) / W:H** |
| `2026-11-29` | Phoenix Suns @ Utah Jazz | 105-112 | home | 36.5% | 64¢ / 37¢ | EV:Suns(73.0%, L, -1.00U) / W:A | EV:Suns(69.3%, L, -1.00U) / W:A | **EV:Jazz(37.5%, W, +1.60U) / W:A** |
| `2026-11-29` | Orlando Magic @ Detroit Pistons | 108-101 | away | 59.5% | 41¢ / 60¢ | EV:Pistons(70.8%, L, -1.00U) / W:H | EV:Pistons(70.7%, L, -1.00U) / W:H | **EV:Pistons(71.9%, L, -1.00U) / W:H** |
| `2026-11-29` | Atlanta Hawks @ New York Knicks | 132-108 | away | 65.5% | 35¢ / 66¢ | EV:Knicks(68.8%, L, -1.00U) / W:H | EV:Hawks(37.9%, W, +1.75U) / W:H | **EV:Hawks(39.9%, W, +1.75U) / W:H** |
| `2026-11-29` | Denver Nuggets @ Toronto Raptors | 105-118 | home | 43.5% | 57¢ / 44¢ | EV:Nuggets(62.9%, L, -1.00U) / W:A | EV:Nuggets(59.7%, L, -1.00U) / W:A | **EV:Nuggets(60.5%, L, -1.00U) / W:A** |
| `2026-11-29` | New Orleans Pelicans @ Portland Trail Blazers | 109-112 | home | 82.5% | 18¢ / 83¢ | EV:Pelicans(20.8%, L, -1.00U) / W:H | EV:Blazers(82.9%, W, +0.19U) / W:H | **EV:Pelicans(21.3%, L, -1.00U) / W:H** |
| `2026-11-29` | LA Clippers @ Golden State Warriors | 103-105 | home | 57.5% | 43¢ / 58¢ | EV:Warriors(67.5%, W, +0.68U) / W:H | EV:Warriors(65.6%, W, +0.68U) / W:H | **EV:Clippers(46.6%, L, -1.00U) / W:H** |
| `2026-11-29` | Minnesota Timberwolves @ Sacramento Kings | 116-98 | away | 23.5% | 77¢ / 24¢ | EV:Timberwolves(80.4%, W, +0.28U) / W:A | EV:Timberwolves(81.6%, W, +0.28U) / W:A | **EV:Timberwolves(81.5%, W, +0.28U) / W:A** |
| `2026-11-30` | Washington Wizards @ Charlotte Hornets | 103-115 | home | 57.5% | 43¢ / 58¢ | EV:Hornets(59.8%, W, +0.68U) / W:H | EV:Hornets(59.3%, W, +0.68U) / W:H | **EV:Hornets(63.1%, W, +0.68U) / W:H** |
| `2026-11-30` | Denver Nuggets @ Detroit Pistons | 99-112 | home | 64.5% | 36¢ / 65¢ | EV:Nuggets(37.6%, L, -1.00U) / W:H | EV:Nuggets(38.3%, L, -1.00U) / W:H | **EV:Nuggets(43.8%, L, -1.00U) / W:H** |
| `2026-11-30` | Oklahoma City Thunder @ Brooklyn Nets | 109-101 | away | 25.5% | 75¢ / 26¢ | EV:Nets(30.6%, L, -1.00U) / W:A | EV:Nets(29.2%, L, -1.00U) / W:A | **EV:Nets(32.4%, L, -1.00U) / W:A** |
| `2026-11-30` | Los Angeles Lakers @ Houston Rockets | 105-110 | home | 64.5% | 36¢ / 65¢ | EV:Lakers(41.3%, L, -1.00U) / W:H | EV:Lakers(45.8%, L, -1.00U) / W:H | **EV:Lakers(36.7%, L, -1.00U) / W:H** |
| `2026-11-30` | Boston Celtics @ Dallas Mavericks | 125-101 | away | 42.5% | 58¢ / 43¢ | EV:Mavericks(47.4%, L, -1.00U) / W:A | EV:Mavericks(43.3%, L, -1.00U) / W:A | **EV:Celtics(59.4%, W, +0.68U) / W:A** |
| `2026-11-30` | San Antonio Spurs @ Milwaukee Bucks | 125-132 | home | 24.5% | 76¢ / 25¢ | EV:Spurs(83.0%, L, -1.00U) / W:A | EV:Spurs(85.8%, L, -1.00U) / W:A | **EV:Bucks(28.3%, W, +2.83U) / W:A** |
| `2026-11-30` | New Orleans Pelicans @ Sacramento Kings | 113-105 | away | 46.5% | 54¢ / 47¢ | EV:Pelicans(54.4%, W, +0.80U) / W:A | EV:Pelicans(55.5%, W, +0.80U) / W:A | **EV:Pelicans(53.8%, W, +0.80U) / W:A** |
| `2026-12-01` | Indiana Pacers @ Cleveland Cavaliers | 124-107 | away | 53.5% | 47¢ / 54¢ | EV:Cavaliers(72.8%, L, -1.00U) / W:H | EV:Cavaliers(70.7%, L, -1.00U) / W:H | **EV:Cavaliers(72.1%, L, -1.00U) / W:H** |
| `2026-12-01` | Memphis Grizzlies @ Philadelphia 76ers | 97-103 | home | 61.5% | 39¢ / 62¢ | EV:76ers(63.9%, W, +0.58U) / W:H | EV:Grizzlies(41.9%, L, -1.00U) / W:H | **EV:Grizzlies(47.6%, L, -1.00U) / W:H** |
| `2026-12-01` | Atlanta Hawks @ Miami Heat | 100-105 | home | 57.5% | 43¢ / 58¢ | EV:Hawks(43.4%, L, -1.00U) / W:H | EV:Hawks(48.8%, L, -1.00U) / W:H | **EV:Hawks(43.8%, L, -1.00U) / W:H** |
| `2026-12-01` | New York Knicks @ Chicago Bulls | 117-123 | home | 26.5% | 74¢ / 27¢ | EV:Bulls(29.4%, W, +2.55U) / W:A | EV:Bulls(33.2%, W, +2.55U) / W:A | **EV:Bulls(39.2%, W, +2.55U) / W:A** |
| `2026-12-01` | Toronto Raptors @ Houston Rockets | 114-119 | home | 66.5% | 34¢ / 67¢ | EV:Rockets(75.3%, W, +0.46U) / W:H | EV:Rockets(74.3%, W, +0.46U) / W:H | **EV:Rockets(69.5%, W, +0.46U) / W:H** |
| `2026-12-01` | LA Clippers @ Phoenix Suns | 104-94 | away | 69.5% | 31¢ / 70¢ | EV:Suns(71.3%, L, -1.00U) / W:H | EV:Clippers(32.5%, W, +2.10U) / W:H | **EV:Clippers(34.6%, W, +2.10U) / W:H** |
| `2026-12-01` | Utah Jazz @ Golden State Warriors | 114-110 | away | 63.5% | 37¢ / 64¢ | EV:Warriors(71.0%, L, -1.00U) / W:H | EV:Warriors(71.8%, L, -1.00U) / W:H | **EV:Jazz(37.2%, W, +1.60U) / W:H** |
| `2026-12-01` | Minnesota Timberwolves @ Portland Trail Blazers | 113-104 | away | 61.5% | 39¢ / 62¢ | EV:Timberwolves(39.9%, W, +1.47U) / W:H | EV:Timberwolves(44.0%, W, +1.47U) / W:H | **EV:Timberwolves(50.0%, W, +1.47U) / W:H** |
| `2026-12-02` | Memphis Grizzlies @ Detroit Pistons | 89-97 | home | 59.5% | 41¢ / 60¢ | EV:Pistons(65.0%, W, +0.63U) / W:H | EV:Pistons(62.5%, W, +0.63U) / W:H | **EV:Pistons(66.3%, W, +0.63U) / W:H** |
| `2026-12-02` | Denver Nuggets @ Philadelphia 76ers | 103-119 | home | 29.5% | 71¢ / 30¢ | EV:76ers(65.8%, W, +2.20U) / W:H | EV:76ers(61.5%, W, +2.20U) / W:H | **EV:76ers(32.2%, W, +2.20U) / W:A** |
| `2026-12-02` | Charlotte Hornets @ Boston Celtics | 99-105 | home | 83.5% | 17¢ / 84¢ | EV:Hornets(23.3%, L, -1.00U) / W:H | EV:Hornets(20.8%, L, -1.00U) / W:H | **EV:Celtics(83.9%, W, +0.18U) / W:H** |
| `2026-12-02` | Orlando Magic @ Dallas Mavericks | 104-96 | away | 50.5% | 50¢ / 51¢ | EV:Mavericks(56.0%, L, -1.00U) / W:H | EV:Mavericks(53.1%, L, -1.00U) / W:H | **EV:Mavericks(52.2%, L, -1.00U) / W:H** |
| `2026-12-02` | New York Knicks @ Milwaukee Bucks | 103-114 | home | 33.5% | 67¢ / 34¢ | EV:Knicks(76.3%, L, -1.00U) / W:A | EV:Knicks(75.4%, L, -1.00U) / W:A | **EV:Knicks(73.1%, L, -1.00U) / W:A** |
| `2026-12-02` | Los Angeles Lakers @ New Orleans Pelicans | 129-123 | away | 24.5% | 76¢ / 25¢ | EV:Lakers(75.8%, W, +0.30U) / W:A | EV:Lakers(76.2%, W, +0.30U) / W:A | **EV:Pelicans(26.9%, L, -1.00U) / W:A** |
| `2026-12-02` | Brooklyn Nets @ Oklahoma City Thunder | 119-111 | away | 81.5% | 19¢ / 82¢ | EV:Nets(23.7%, W, +4.02U) / W:H | EV:Nets(21.0%, W, +4.02U) / W:H | **EV:Nets(23.0%, W, +4.02U) / W:H** |
| `2026-12-02` | Indiana Pacers @ Atlanta Hawks | 127-119 | away | 68.5% | 32¢ / 69¢ | EV:Hawks(74.8%, L, -1.00U) / W:H | EV:Hawks(76.4%, L, -1.00U) / W:H | **EV:Pacers(34.0%, W, +2.00U) / W:H** |
| `2026-12-02` | Toronto Raptors @ San Antonio Spurs | 109-120 | home | 89.5% | 11¢ / 90¢ | EV:Raptors(23.4%, L, -1.00U) / W:H | EV:Raptors(22.7%, L, -1.00U) / W:H | **EV:Raptors(19.1%, L, -1.00U) / W:H** |
| `2026-12-02` | Sacramento Kings @ Phoenix Suns | 101-116 | home | 74.5% | 26¢ / 75¢ | EV:Suns(75.4%, W, +0.31U) / W:H | EV:Suns(77.3%, W, +0.31U) / W:H | **EV:Suns(84.3%, W, +0.31U) / W:H** |
| `2026-12-02` | Minnesota Timberwolves @ LA Clippers | 124-122 | away | 39.5% | 61¢ / 40¢ | EV:Timberwolves(76.5%, W, +0.60U) / W:A | EV:Timberwolves(73.5%, W, +0.60U) / W:A | **EV:Timberwolves(61.9%, W, +0.60U) / W:A** |
| `2026-12-03` | Washington Wizards @ Miami Heat | 121-125 | home | 78.5% | 22¢ / 79¢ | EV:Wizards(21.6%, L, -1.00U) / W:H | EV:Heat(80.0%, W, +0.25U) / W:H | **EV:Heat(79.9%, W, +0.25U) / W:H** |
| `2026-12-03` | Cleveland Cavaliers @ Chicago Bulls | 116-104 | away | 37.5% | 63¢ / 38¢ | EV:Bulls(54.9%, L, -1.00U) / W:H | EV:Bulls(51.1%, L, -1.00U) / W:H | **EV:Cavaliers(62.9%, W, +0.55U) / W:A** |
| `2026-12-03` | Utah Jazz @ Portland Trail Blazers | 109-118 | home | 78.5% | 22¢ / 79¢ | EV:Blazers(79.4%, W, +0.25U) / W:H | EV:Blazers(82.0%, W, +0.25U) / W:H | **EV:Jazz(23.3%, L, -1.00U) / W:H** |
| `2026-12-04` | Philadelphia 76ers @ Atlanta Hawks | 98-107 | home | 48.5% | 52¢ / 49¢ | EV:76ers(52.7%, L, -1.00U) / W:A | EV:76ers(51.6%, L, -1.00U) / W:A | **EV:Hawks(56.7%, W, +0.98U) / W:H** |
| `2026-12-04` | San Antonio Spurs @ Dallas Mavericks | 129-122 | away | 25.5% | 75¢ / 26¢ | EV:Mavericks(29.7%, L, -1.00U) / W:A | EV:Mavericks(30.6%, L, -1.00U) / W:A | **EV:Mavericks(32.1%, L, -1.00U) / W:A** |
| `2026-12-05` | Boston Celtics @ Detroit Pistons | 117-103 | away | 35.5% | 65¢ / 36¢ | EV:Pistons(52.3%, L, -1.00U) / W:H | EV:Pistons(52.7%, L, -1.00U) / W:H | **EV:Pistons(54.1%, L, -1.00U) / W:H** |
| `2026-12-05` | Memphis Grizzlies @ Portland Trail Blazers | 102-88 | away | 59.5% | 41¢ / 60¢ | EV:Blazers(69.9%, L, -1.00U) / W:H | EV:Blazers(63.6%, L, -1.00U) / W:H | **EV:Grizzlies(44.8%, W, +1.36U) / W:H** |
| `2026-12-06` | Phoenix Suns @ Houston Rockets | 110-121 | home | 78.5% | 22¢ / 79¢ | EV:Suns(24.1%, L, -1.00U) / W:H | EV:Suns(25.7%, L, -1.00U) / W:H | **EV:Suns(24.7%, L, -1.00U) / W:H** |
| `2026-12-06` | Milwaukee Bucks @ Utah Jazz | 109-136 | home | 57.5% | 43¢ / 58¢ | EV:Bucks(48.0%, L, -1.00U) / W:H | EV:Bucks(46.9%, L, -1.00U) / W:H | **EV:Bucks(46.0%, L, -1.00U) / W:H** |
| `2026-12-06` | Orlando Magic @ Cleveland Cavaliers | 118-105 | away | 52.5% | 48¢ / 53¢ | EV:Magic(51.7%, W, +1.02U) / W:A | EV:Magic(51.1%, W, +1.02U) / W:A | **EV:Magic(49.0%, W, +1.02U) / W:H** |
| `2026-12-06` | Washington Wizards @ New York Knicks | 115-112 | away | 76.5% | 24¢ / 77¢ | EV:Knicks(78.0%, L, -1.00U) / W:H | EV:Knicks(78.8%, L, -1.00U) / W:H | **EV:Knicks(80.1%, L, -1.00U) / W:H** |
| `2026-12-06` | LA Clippers @ Minnesota Timberwolves | 104-105 | home | 66.5% | 34¢ / 67¢ | EV:Timberwolves(78.6%, W, +0.46U) / W:H | EV:Timberwolves(80.3%, W, +0.46U) / W:H | **EV:Timberwolves(73.5%, W, +0.46U) / W:H** |
| `2026-12-06` | Los Angeles Lakers @ Oklahoma City Thunder | 117-113 | away | 51.5% | 49¢ / 52¢ | EV:Lakers(62.9%, W, +0.98U) / W:A | EV:Lakers(58.5%, W, +0.98U) / W:A | **EV:Lakers(53.6%, W, +0.98U) / W:A** |
| `2026-12-06` | Sacramento Kings @ Denver Nuggets | 102-115 | home | 87.5% | 13¢ / 88¢ | EV:Kings(21.3%, L, -1.00U) / W:H | EV:Kings(17.5%, L, -1.00U) / W:H | **EV:Nuggets(90.0%, W, +0.13U) / W:H** |
| `2026-12-07` | Miami Heat @ Indiana Pacers | 110-138 | home | 59.5% | 41¢ / 60¢ | EV:Heat(70.1%, L, -1.00U) / W:A | EV:Heat(66.8%, L, -1.00U) / W:A | **EV:Pacers(60.2%, W, +0.63U) / W:H** |
| `2026-12-07` | Charlotte Hornets @ Toronto Raptors | 111-117 | home | 67.5% | 33¢ / 68¢ | EV:Hornets(35.5%, L, -1.00U) / W:H | EV:Hornets(38.3%, L, -1.00U) / W:H | **EV:Raptors(69.6%, W, +0.44U) / W:H** |
| `2026-12-07` | Brooklyn Nets @ Chicago Bulls | 118-91 | away | 52.5% | 48¢ / 53¢ | EV:Bulls(64.4%, L, -1.00U) / W:H | EV:Bulls(61.9%, L, -1.00U) / W:H | **EV:Bulls(55.8%, L, -1.00U) / W:H** |
| `2026-12-07` | Golden State Warriors @ New Orleans Pelicans | 120-119 | away | 44.5% | 56¢ / 45¢ | EV:Warriors(56.5%, W, +0.74U) / W:A | EV:Warriors(59.3%, W, +0.74U) / W:A | **EV:Pelicans(49.8%, L, -1.00U) / W:A** |
| `2026-12-08` | Boston Celtics @ Atlanta Hawks | 111-97 | away | 35.5% | 65¢ / 36¢ | EV:Hawks(43.4%, L, -1.00U) / W:A | EV:Hawks(43.5%, L, -1.00U) / W:A | **EV:Hawks(38.8%, L, -1.00U) / W:A** |
| `2026-12-08` | San Antonio Spurs @ Memphis Grizzlies | 109-91 | away | 21.5% | 79¢ / 22¢ | EV:Grizzlies(34.6%, L, -1.00U) / W:A | EV:Grizzlies(38.9%, L, -1.00U) / W:A | **EV:Grizzlies(33.7%, L, -1.00U) / W:A** |
| `2026-12-10` | New York Knicks @ Charlotte Hornets | 114-103 | away | 37.5% | 63¢ / 38¢ | EV:Knicks(67.7%, W, +0.55U) / W:A | EV:Knicks(65.1%, W, +0.55U) / W:A | **EV:Hornets(38.8%, L, -1.00U) / W:A** |
| `2026-12-10` | Chicago Bulls @ Orlando Magic | 106-101 | away | 75.5% | 25¢ / 76¢ | EV:Bulls(26.9%, W, +2.83U) / W:H | EV:Bulls(27.6%, W, +2.83U) / W:H | **EV:Magic(76.2%, L, -1.00U) / W:H** |
| `2026-12-10` | Indiana Pacers @ Washington Wizards | 105-106 | home | 34.5% | 66¢ / 35¢ | EV:Wizards(38.6%, W, +1.75U) / W:A | EV:Wizards(43.6%, W, +1.75U) / W:A | **EV:Pacers(65.6%, L, -1.00U) / W:A** |
| `2026-12-10` | Detroit Pistons @ Philadelphia 76ers | 110-93 | away | 64.5% | 36¢ / 65¢ | EV:Pistons(43.2%, W, +1.68U) / W:H | EV:Pistons(46.9%, W, +1.68U) / W:H | **EV:Pistons(49.9%, W, +1.68U) / W:H** |
| `2026-12-10` | New Orleans Pelicans @ Brooklyn Nets | 116-121 | home | 48.5% | 52¢ / 49¢ | EV:Nets(60.8%, W, +0.98U) / W:H | EV:Nets(58.8%, W, +0.98U) / W:H | **EV:Nets(59.5%, W, +0.98U) / W:H** |
| `2026-12-10` | Cleveland Cavaliers @ Miami Heat | 89-139 | home | 55.5% | 45¢ / 56¢ | EV:Heat(69.5%, W, +0.74U) / W:H | EV:Heat(65.4%, W, +0.74U) / W:H | **EV:Cavaliers(47.2%, L, -1.00U) / W:H** |
| `2026-12-10` | Toronto Raptors @ Milwaukee Bucks | 130-119 | away | 26.5% | 74¢ / 27¢ | EV:Bucks(40.6%, L, -1.00U) / W:A | EV:Bucks(38.0%, L, -1.00U) / W:A | **EV:Bucks(33.7%, L, -1.00U) / W:A** |
| `2026-12-10` | Portland Trail Blazers @ Dallas Mavericks | 95-129 | home | 52.5% | 48¢ / 53¢ | EV:Blazers(60.1%, L, -1.00U) / W:A | EV:Blazers(60.6%, L, -1.00U) / W:A | **EV:Mavericks(56.0%, W, +0.84U) / W:H** |
| `2026-12-10` | Oklahoma City Thunder @ Phoenix Suns | 123-104 | away | 40.5% | 60¢ / 41¢ | EV:Suns(51.2%, L, -1.00U) / W:H | EV:Suns(46.8%, L, -1.00U) / W:A | **EV:Suns(47.5%, L, -1.00U) / W:A** |
| `2026-12-10` | Denver Nuggets @ Golden State Warriors | 117-142 | home | 45.5% | 55¢ / 46¢ | EV:Warriors(46.7%, W, +1.11U) / W:A | EV:Warriors(46.5%, W, +1.11U) / W:A | **EV:Nuggets(64.2%, L, -1.00U) / W:A** |
| `2026-12-10` | Utah Jazz @ Los Angeles Lakers | 120-119 | away | 68.5% | 32¢ / 69¢ | EV:Lakers(78.8%, L, -1.00U) / W:H | EV:Lakers(83.5%, L, -1.00U) / W:H | **EV:Lakers(75.5%, L, -1.00U) / W:H** |
| `2026-12-10` | Minnesota Timberwolves @ Sacramento Kings | 106-109 | home | 20.5% | 80¢ / 21¢ | EV:Timberwolves(83.5%, L, -1.00U) / W:A | EV:Timberwolves(86.3%, L, -1.00U) / W:A | **EV:Kings(20.9%, W, +3.55U) / W:A** |
| `2026-12-10` | Houston Rockets @ LA Clippers | 127-113 | away | 21.5% | 79¢ / 22¢ | EV:Clippers(21.6%, L, -1.00U) / W:A | EV:Clippers(24.3%, L, -1.00U) / W:A | **EV:Clippers(30.4%, L, -1.00U) / W:A** |
| `2026-12-11` | San Antonio Spurs @ Boston Celtics | 84-94 | home | 41.5% | 59¢ / 42¢ | EV:Celtics(50.8%, W, +1.30U) / W:H | EV:Celtics(50.3%, W, +1.30U) / W:H | **EV:Celtics(60.2%, W, +1.30U) / W:H** |

## Part 4 — Spread Game-by-Game (`n=308`)

| Date | Matchup | Margin | Line(H) | PM Ask (A/H) | `v12_anchor` Side (P / Net) | `v10_avail` Side (P / Net) | `ATS_Res` Side (P / Net) | **`nba-spread-v13` Side (P / Net)** |
|---|---|---:|---:|---|---|---|---|---|
| `2026-10-21` | Atlanta Hawks @ Orlando Magic | -7 | -2.5 | 51¢ / 50¢ | Hawks(50.5%, W, +0.90U) | Hawks(51.2%, W, +0.90U) | Hawks(50.4%, W, +0.90U) | **Hawks(50.4%, W, +0.90U)** |
| `2026-10-21` | Milwaukee Bucks @ Washington Wizards | +12 | -4.5 | 52¢ / 49¢ | Bucks(51.5%, L, -1.00U) | Bucks(66.7%, L, -1.00U) | Bucks(54.0%, L, -1.00U) | **Bucks(56.5%, L, -1.00U)** |
| `2026-10-21` | Minnesota Timberwolves @ Miami Heat | -25 | +1.5 | 46¢ / 55¢ | Heat(54.5%, L, -1.00U) | Heat(66.3%, L, -1.00U) | Heat(53.8%, L, -1.00U) | **Heat(55.9%, L, -1.00U)** |
| `2026-10-21` | Charlotte Hornets @ Brooklyn Nets | -7 | +1.5 | 50¢ / 51¢ | Nets(50.5%, L, -1.00U) | Hornets(83.3%, W, +0.94U) | Hornets(60.2%, W, +0.94U) | **Hornets(64.5%, W, +0.94U)** |
| `2026-10-21` | Chicago Bulls @ Toronto Raptors | +43 | -10.5 | 51¢ / 50¢ | Bulls(50.5%, L, -1.00U) | Raptors(56.9%, W, +0.94U) | Raptors(54.0%, W, +0.94U) | **Raptors(54.7%, W, +0.94U)** |
| `2026-10-21` | Utah Jazz @ Memphis Grizzlies | +20 | -1.5 | 49¢ / 52¢ | Grizzlies(51.5%, W, +0.87U) | Jazz(65.0%, L, -1.00U) | Jazz(53.7%, L, -1.00U) | **Jazz(55.0%, L, -1.00U)** |
| `2026-10-21` | Indiana Pacers @ New Orleans Pelicans | -3 | +1.5 | 57¢ / 44¢ | Pacers(56.5%, W, +0.71U) | Pelicans(59.5%, L, -1.00U) | Pelicans(51.6%, L, -1.00U) | **Pelicans(53.6%, L, -1.00U)** |
| `2026-10-21` | Dallas Mavericks @ Houston Rockets | +18 | -9.5 | 48¢ / 53¢ | Rockets(52.5%, W, +0.84U) | Rockets(52.4%, W, +0.84U) | Rockets(51.5%, W, +0.84U) | **Rockets(52.0%, W, +0.84U)** |
| `2026-10-22` | Cleveland Cavaliers @ Philadelphia 76ers | +8 | -2.5 | 50¢ / 51¢ | 76ers(50.5%, W, +0.90U) | Cavaliers(61.7%, L, -1.00U) | Cavaliers(53.4%, L, -1.00U) | **Cavaliers(54.5%, L, -1.00U)** |
| `2026-10-22` | Denver Nuggets @ Oklahoma City Thunder | +12 | -8.5 | 52¢ / 49¢ | Nuggets(51.5%, L, -1.00U) | Nuggets(59.5%, L, -1.00U) | Nuggets(51.3%, L, -1.00U) | **Nuggets(52.4%, L, -1.00U)** |
| `2026-10-23` | Chicago Bulls @ Milwaukee Bucks | -7 | -1.5 | 51¢ / 50¢ | Bulls(50.5%, W, +0.90U) | Bucks(58.2%, L, -1.00U) | Bucks(50.8%, L, -1.00U) | **Bucks(52.3%, L, -1.00U)** |
| `2026-10-23` | New York Knicks @ Boston Celtics | +4 | -1.5 | 45¢ / 56¢ | Celtics(55.5%, W, +0.74U) | Celtics(64.8%, W, +0.74U) | Celtics(54.7%, W, +0.74U) | **Celtics(56.6%, W, +0.74U)** |
| `2026-10-23` | Atlanta Hawks @ Charlotte Hornets | -47 | +2.5 | 51¢ / 50¢ | Hawks(50.5%, W, +0.90U) | Hornets(66.6%, L, -1.00U) | Hornets(51.1%, L, -1.00U) | **Hornets(53.4%, L, -1.00U)** |
| `2026-10-23` | Dallas Mavericks @ Indiana Pacers | -16 | -7.5 | 52¢ / 49¢ | Mavericks(51.5%, W, +0.87U) | Mavericks(67.1%, W, +0.87U) | Mavericks(54.7%, W, +0.87U) | **Mavericks(56.9%, W, +0.87U)** |
| `2026-10-23` | Minnesota Timberwolves @ Orlando Magic | -22 | -1.5 | 51¢ / 50¢ | Timberwolves(50.5%, W, +0.90U) | Magic(59.4%, L, -1.00U) | Magic(52.6%, L, -1.00U) | **Magic(54.1%, L, -1.00U)** |
| `2026-10-23` | Toronto Raptors @ Washington Wizards | -10 | +8.5 | 51¢ / 50¢ | Raptors(50.5%, W, +0.90U) | Raptors(55.2%, W, +0.90U) | Raptors(53.8%, W, +0.90U) | **Raptors(54.7%, W, +0.90U)** |
| `2026-10-23` | Detroit Pistons @ Miami Heat | -17 | +1.5 | 52¢ / 49¢ | Pistons(51.5%, W, +0.87U) | Pistons(55.9%, W, +0.87U) | Pistons(53.2%, W, +0.87U) | **Pistons(53.7%, W, +0.87U)** |
| `2026-10-23` | Houston Rockets @ San Antonio Spurs | -4 | -5.5 | 53¢ / 48¢ | Rockets(52.5%, W, +0.84U) | Rockets(50.3%, W, +0.84U) | Rockets(52.3%, W, +0.84U) | **Rockets(52.3%, W, +0.84U)** |
| `2026-10-23` | New Orleans Pelicans @ Utah Jazz | +1 | -2.5 | 56¢ / 45¢ | Pelicans(55.5%, W, +0.74U) | Jazz(57.3%, L, -1.00U) | Jazz(51.2%, L, -1.00U) | **Jazz(51.7%, L, -1.00U)** |
| `2026-10-23` | Memphis Grizzlies @ Golden State Warriors | -3 | -4.5 | 51¢ / 50¢ | Grizzlies(50.5%, W, +0.90U) | Warriors(63.2%, L, -1.00U) | Warriors(53.1%, L, -1.00U) | **Warriors(55.2%, L, -1.00U)** |
| `2026-10-23` | LA Clippers @ Los Angeles Lakers | +8 | -8.5 | 50¢ / 51¢ | Lakers(50.5%, L, -1.00U) | Clippers(61.9%, W, +0.94U) | Clippers(53.2%, W, +0.94U) | **Clippers(55.1%, W, +0.94U)** |
| `2026-10-23` | Portland Trail Blazers @ Sacramento Kings | -8 | +10.5 | 49¢ / 52¢ | Kings(51.5%, W, +0.87U) | Blazers(60.0%, L, -1.00U) | Blazers(54.7%, L, -1.00U) | **Blazers(56.1%, L, -1.00U)** |
| `2026-10-24` | Miami Heat @ Charlotte Hornets | +5 | +3.5 | 52¢ / 49¢ | Heat(51.5%, L, -1.00U) | Hornets(55.7%, W, +0.98U) | Heat(51.3%, L, -1.00U) | **Hornets(50.2%, W, +0.98U)** |
| `2026-10-24` | Brooklyn Nets @ Cleveland Cavaliers | +4 | -10.5 | 48¢ / 53¢ | Cavaliers(52.5%, L, -1.00U) | Cavaliers(63.1%, L, -1.00U) | Cavaliers(52.8%, L, -1.00U) | **Cavaliers(55.1%, L, -1.00U)** |
| `2026-10-24` | Milwaukee Bucks @ Philadelphia 76ers | +11 | -12.5 | 51¢ / 50¢ | Bucks(50.5%, W, +0.90U) | Bucks(57.4%, W, +0.90U) | 76ers(50.5%, L, -1.00U) | **Bucks(52.2%, W, +0.90U)** |
| `2026-10-24` | Washington Wizards @ Chicago Bulls | -4 | -1.5 | 50¢ / 51¢ | Bulls(50.5%, L, -1.00U) | Wizards(50.7%, W, +0.94U) | Wizards(52.0%, W, +0.94U) | **Wizards(51.5%, W, +0.94U)** |
| `2026-10-24` | San Antonio Spurs @ Dallas Mavericks | -16 | +13.5 | 53¢ / 48¢ | Spurs(52.5%, W, +0.84U) | Mavericks(61.8%, L, -1.00U) | Mavericks(52.2%, L, -1.00U) | **Mavericks(53.0%, L, -1.00U)** |
| `2026-10-24` | Houston Rockets @ Atlanta Hawks | -7 | -1.5 | 53¢ / 48¢ | Rockets(52.5%, W, +0.84U) | Rockets(53.3%, W, +0.84U) | Hawks(50.2%, L, -1.00U) | **Rockets(50.0%, W, +0.84U)** |
| `2026-10-24` | New Orleans Pelicans @ Denver Nuggets | +6 | -11.5 | 51¢ / 50¢ | Pelicans(50.5%, W, +0.90U) | Nuggets(55.1%, L, -1.00U) | Nuggets(51.3%, L, -1.00U) | **Nuggets(50.5%, L, -1.00U)** |
| `2026-10-24` | Golden State Warriors @ Phoenix Suns | +9 | -9.5 | 50¢ / 51¢ | Suns(50.5%, L, -1.00U) | Warriors(56.7%, W, +0.94U) | Suns(50.9%, L, -1.00U) | **Warriors(51.1%, W, +0.94U)** |
| `2026-10-26` | Washington Wizards @ Charlotte Hornets | +7 | -3.5 | 52¢ / 49¢ | Wizards(51.5%, L, -1.00U) | Hornets(53.6%, W, +0.98U) | Wizards(50.0%, L, -1.00U) | **Hornets(51.5%, W, +0.98U)** |
| `2026-10-26` | Minnesota Timberwolves @ Cleveland Cavaliers | +2 | -3.5 | 50¢ / 51¢ | Cavaliers(50.5%, L, -1.00U) | Timberwolves(52.4%, W, +0.94U) | Cavaliers(51.7%, L, -1.00U) | **Cavaliers(50.3%, L, -1.00U)** |
| `2026-10-26` | Chicago Bulls @ Boston Celtics | +35 | -14.5 | 51¢ / 50¢ | Bulls(50.5%, L, -1.00U) | Bulls(51.8%, L, -1.00U) | Celtics(52.4%, W, +0.94U) | **Celtics(52.2%, W, +0.94U)** |
| `2026-10-26` | Dallas Mavericks @ Miami Heat | -4 | -7.5 | 50¢ / 51¢ | Heat(50.5%, L, -1.00U) | Heat(52.2%, L, -1.00U) | Heat(51.2%, L, -1.00U) | **Heat(51.2%, L, -1.00U)** |
| `2026-10-26` | Indiana Pacers @ Milwaukee Bucks | +8 | +3.5 | 51¢ / 50¢ | Pacers(50.5%, L, -1.00U) | Bucks(59.2%, W, +0.94U) | Bucks(50.3%, W, +0.94U) | **Bucks(50.5%, W, +0.94U)** |
| `2026-10-26` | Phoenix Suns @ Oklahoma City Thunder | +11 | -8.5 | 52¢ / 49¢ | Suns(51.5%, L, -1.00U) | Suns(60.2%, L, -1.00U) | Suns(51.4%, L, -1.00U) | **Suns(50.9%, L, -1.00U)** |
| `2026-10-26` | Atlanta Hawks @ Houston Rockets | +10 | -4.5 | 50¢ / 51¢ | Rockets(50.5%, W, +0.90U) | Rockets(51.6%, W, +0.90U) | Rockets(50.8%, W, +0.90U) | **Rockets(51.0%, W, +0.90U)** |
| `2026-10-26` | Memphis Grizzlies @ Utah Jazz | -5 | +1.5 | 48¢ / 53¢ | Jazz(52.5%, L, -1.00U) | Jazz(56.6%, L, -1.00U) | Jazz(53.4%, L, -1.00U) | **Jazz(53.5%, L, -1.00U)** |
| `2026-10-26` | Golden State Warriors @ Denver Nuggets | -20 | -10.5 | 62¢ / 39¢ | Warriors(61.5%, W, +0.58U) | Warriors(62.0%, W, +0.58U) | Warriors(53.0%, W, +0.58U) | **Warriors(54.1%, W, +0.58U)** |
| `2026-10-27` | Brooklyn Nets @ Boston Celtics | +1 | -12.5 | 50¢ / 51¢ | Celtics(50.5%, L, -1.00U) | Celtics(51.4%, L, -1.00U) | Celtics(50.4%, L, -1.00U) | **Celtics(52.4%, L, -1.00U)** |
| `2026-10-27` | Detroit Pistons @ New York Knicks | +14 | -3.5 | 48¢ / 53¢ | Knicks(52.5%, W, +0.84U) | Pistons(58.0%, L, -1.00U) | Pistons(52.5%, L, -1.00U) | **Pistons(53.5%, L, -1.00U)** |
| `2026-10-27` | Sacramento Kings @ San Antonio Spurs | +27 | -18.5 | 49¢ / 52¢ | Spurs(51.5%, W, +0.87U) | Kings(52.1%, L, -1.00U) | Spurs(52.7%, W, +0.87U) | **Spurs(51.9%, W, +0.87U)** |
| `2026-10-27` | Portland Trail Blazers @ Los Angeles Lakers | -7 | -1.5 | 49¢ / 52¢ | Lakers(51.5%, L, -1.00U) | Lakers(51.2%, L, -1.00U) | Blazers(51.4%, W, +0.98U) | **Blazers(51.3%, W, +0.98U)** |
| `2026-10-28` | Miami Heat @ Atlanta Hawks | -12 | -2.5 | 50¢ / 51¢ | Hawks(50.5%, L, -1.00U) | Hawks(52.3%, L, -1.00U) | Heat(53.0%, W, +0.94U) | **Heat(51.1%, W, +0.94U)** |
| `2026-10-28` | Washington Wizards @ Cleveland Cavaliers | +10 | -9.5 | 49¢ / 52¢ | Cavaliers(51.5%, W, +0.87U) | Cavaliers(56.0%, W, +0.87U) | Cavaliers(51.4%, W, +0.87U) | **Cavaliers(52.9%, W, +0.87U)** |
| `2026-10-28` | Charlotte Hornets @ Detroit Pistons | +8 | -7.5 | 51¢ / 50¢ | Hornets(50.5%, L, -1.00U) | Hornets(52.9%, L, -1.00U) | Pistons(51.1%, W, +0.94U) | **Pistons(52.3%, W, +0.94U)** |
| `2026-10-28` | Philadelphia 76ers @ Indiana Pacers | -5 | +7.5 | 50¢ / 51¢ | Pacers(50.5%, W, +0.90U) | Pacers(63.3%, W, +0.90U) | 76ers(50.6%, L, -1.00U) | **Pacers(51.0%, W, +0.90U)** |
| `2026-10-28` | Orlando Magic @ Toronto Raptors | +30 | -4.5 | 49¢ / 52¢ | Raptors(51.5%, W, +0.87U) | Magic(51.0%, L, -1.00U) | Magic(52.4%, L, -1.00U) | **Magic(52.2%, L, -1.00U)** |
| `2026-10-28` | New York Knicks @ Chicago Bulls | -6 | +7.5 | 50¢ / 51¢ | Bulls(50.5%, W, +0.90U) | Bulls(54.1%, W, +0.90U) | Bulls(50.0%, W, +0.90U) | **Knicks(51.1%, L, -1.00U)** |
| `2026-10-28` | Houston Rockets @ Milwaukee Bucks | -32 | +8.5 | 50¢ / 51¢ | Bucks(50.5%, L, -1.00U) | Bucks(59.6%, L, -1.00U) | Rockets(50.4%, W, +0.94U) | **Bucks(50.5%, L, -1.00U)** |
| `2026-10-28` | Golden State Warriors @ Minnesota Timberwolves | -5 | -3.5 | 49¢ / 52¢ | Timberwolves(51.5%, L, -1.00U) | Timberwolves(60.8%, L, -1.00U) | Timberwolves(50.8%, L, -1.00U) | **Timberwolves(52.9%, L, -1.00U)** |
| `2026-10-28` | Denver Nuggets @ New Orleans Pelicans | -13 | +4.5 | 50¢ / 51¢ | Pelicans(50.5%, L, -1.00U) | Pelicans(53.9%, L, -1.00U) | Pelicans(51.1%, L, -1.00U) | **Pelicans(51.4%, L, -1.00U)** |
| `2026-10-28` | San Antonio Spurs @ Utah Jazz | -6 | +14.5 | 49¢ / 52¢ | Jazz(51.5%, W, +0.87U) | Jazz(68.0%, W, +0.87U) | Jazz(53.5%, W, +0.87U) | **Jazz(53.1%, W, +0.87U)** |
| `2026-10-28` | Oklahoma City Thunder @ Dallas Mavericks | +24 | +5.5 | 49¢ / 52¢ | Mavericks(51.5%, W, +0.87U) | Mavericks(55.0%, W, +0.87U) | Mavericks(53.6%, W, +0.87U) | **Mavericks(54.2%, W, +0.87U)** |
| `2026-10-28` | Los Angeles Lakers @ LA Clippers | -16 | -1.5 | 53¢ / 48¢ | Lakers(52.5%, W, +0.84U) | Lakers(51.9%, W, +0.84U) | Lakers(50.9%, W, +0.84U) | **Lakers(51.6%, W, +0.84U)** |
| `2026-10-29` | Cleveland Cavaliers @ Atlanta Hawks | +3 | -1.5 | 51¢ / 50¢ | Cavaliers(50.5%, L, -1.00U) | Cavaliers(51.5%, L, -1.00U) | Hawks(50.6%, W, +0.94U) | **Hawks(50.7%, W, +0.94U)** |
| `2026-10-29` | Sacramento Kings @ New Orleans Pelicans | +12 | -6.5 | 51¢ / 50¢ | Kings(50.5%, L, -1.00U) | Pelicans(50.9%, W, +0.94U) | Kings(51.1%, L, -1.00U) | **Kings(50.1%, L, -1.00U)** |
| `2026-10-29` | Memphis Grizzlies @ Portland Trail Blazers | -21 | -7.5 | 49¢ / 52¢ | Blazers(51.5%, L, -1.00U) | Grizzlies(51.2%, W, +0.98U) | Grizzlies(51.7%, W, +0.98U) | **Grizzlies(51.7%, W, +0.98U)** |
| `2026-10-31` | Portland Trail Blazers @ Utah Jazz | -22 | +8.5 | 50¢ / 51¢ | Jazz(50.5%, L, -1.00U) | Jazz(51.6%, L, -1.00U) | Blazers(50.7%, W, +0.94U) | **Blazers(51.6%, W, +0.94U)** |
| `2026-10-31` | Philadelphia 76ers @ Charlotte Hornets | -5 | +1.5 | 49¢ / 52¢ | Hornets(51.5%, L, -1.00U) | Hornets(53.6%, L, -1.00U) | Hornets(50.5%, L, -1.00U) | **Hornets(50.7%, L, -1.00U)** |
| `2026-10-31` | Atlanta Hawks @ New Orleans Pelicans | +22 | +4.5 | 50¢ / 51¢ | Pelicans(50.5%, W, +0.90U) | Pelicans(56.7%, W, +0.90U) | Pelicans(50.4%, W, +0.90U) | **Pelicans(50.5%, W, +0.90U)** |
| `2026-10-31` | Sacramento Kings @ Memphis Grizzlies | +31 | -9.5 | 54¢ / 47¢ | Kings(53.5%, L, -1.00U) | Grizzlies(52.7%, W, +1.06U) | Kings(52.6%, L, -1.00U) | **Kings(52.4%, L, -1.00U)** |
| `2026-10-31` | Minnesota Timberwolves @ San Antonio Spurs | +10 | -12.5 | 51¢ / 50¢ | Timberwolves(50.5%, W, +0.90U) | Timberwolves(60.2%, W, +0.90U) | Timberwolves(51.7%, W, +0.90U) | **Timberwolves(54.2%, W, +0.90U)** |
| `2026-11-01` | Boston Celtics @ Orlando Magic | -11 | +7.5 | 49¢ / 52¢ | Magic(51.5%, L, -1.00U) | Magic(55.0%, L, -1.00U) | Celtics(51.3%, W, +0.98U) | **Celtics(50.6%, W, +0.98U)** |
| `2026-11-01` | Brooklyn Nets @ Indiana Pacers | -8 | -3.5 | 49¢ / 52¢ | Pacers(51.5%, L, -1.00U) | Nets(54.0%, W, +0.98U) | Nets(52.9%, W, +0.98U) | **Nets(52.8%, W, +0.98U)** |
| `2026-11-01` | LA Clippers @ Golden State Warriors | +12 | -1.5 | 48¢ / 53¢ | Warriors(52.5%, W, +0.84U) | Warriors(52.7%, W, +0.84U) | Clippers(51.6%, L, -1.00U) | **Clippers(51.5%, L, -1.00U)** |
| `2026-11-02` | Oklahoma City Thunder @ Cleveland Cavaliers | -5 | -4.5 | 52¢ / 49¢ | Thunder(51.5%, W, +0.87U) | Cavaliers(59.5%, L, -1.00U) | Cavaliers(53.7%, L, -1.00U) | **Cavaliers(54.9%, L, -1.00U)** |
| `2026-11-02` | Chicago Bulls @ Philadelphia 76ers | +19 | -12.5 | 60¢ / 41¢ | Bulls(59.5%, L, -1.00U) | Bulls(59.6%, L, -1.00U) | Bulls(51.0%, L, -1.00U) | **Bulls(51.8%, L, -1.00U)** |
| `2026-11-04` | Philadelphia 76ers @ Detroit Pistons | -6 | -19.5 | 94¢ / 10¢ | 76ers(92.0%, W, +0.06U) | 76ers(83.6%, W, +0.06U) | 76ers(56.4%, W, +0.06U) | **76ers(61.3%, W, +0.06U)** |
| `2026-11-04` | Toronto Raptors @ Denver Nuggets | +19 | -4.5 | 49¢ / 52¢ | Nuggets(51.5%, W, +0.87U) | Raptors(54.5%, L, -1.00U) | Nuggets(50.6%, W, +0.87U) | **Nuggets(50.2%, W, +0.87U)** |
| `2026-11-04` | Portland Trail Blazers @ Phoenix Suns | -13 | +2.5 | 52¢ / 49¢ | Blazers(51.5%, W, +0.87U) | Blazers(54.9%, W, +0.87U) | Blazers(54.2%, W, +0.87U) | **Blazers(54.4%, W, +0.87U)** |
| `2026-11-04` | Dallas Mavericks @ San Antonio Spurs | +1 | -12.5 | 51¢ / 50¢ | Mavericks(50.5%, W, +0.90U) | Mavericks(53.7%, W, +0.90U) | Mavericks(52.4%, W, +0.90U) | **Mavericks(52.9%, W, +0.90U)** |
| `2026-11-04` | Los Angeles Lakers @ Sacramento Kings | -13 | +12.5 | 50¢ / 51¢ | Kings(50.5%, L, -1.00U) | Kings(56.0%, L, -1.00U) | Kings(50.2%, L, -1.00U) | **Kings(51.3%, L, -1.00U)** |
| `2026-11-04` | Miami Heat @ LA Clippers | -1 | +5.5 | 52¢ / 49¢ | Heat(51.5%, L, -1.00U) | Clippers(56.7%, W, +0.98U) | Heat(50.8%, L, -1.00U) | **Clippers(50.7%, W, +0.98U)** |
| `2026-11-05` | Orlando Magic @ Phoenix Suns | +13 | -1.5 | 51¢ / 50¢ | Magic(50.5%, L, -1.00U) | Magic(56.0%, L, -1.00U) | Magic(52.0%, L, -1.00U) | **Magic(50.8%, L, -1.00U)** |
| `2026-11-05` | Miami Heat @ Golden State Warriors | +20 | -3.5 | 49¢ / 52¢ | Warriors(51.5%, W, +0.87U) | Warriors(50.4%, W, +0.87U) | Heat(51.4%, L, -1.00U) | **Heat(52.4%, L, -1.00U)** |
| `2026-11-06` | Washington Wizards @ Atlanta Hawks | +7 | -7.5 | 48¢ / 53¢ | Hawks(52.5%, L, -1.00U) | Hawks(63.4%, L, -1.00U) | Hawks(54.9%, L, -1.00U) | **Hawks(57.9%, L, -1.00U)** |
| `2026-11-06` | Boston Celtics @ Charlotte Hornets | -39 | +10.5 | 50¢ / 51¢ | Hornets(50.5%, L, -1.00U) | Hornets(51.5%, L, -1.00U) | Celtics(53.3%, W, +0.94U) | **Celtics(53.5%, W, +0.94U)** |
| `2026-11-06` | Philadelphia 76ers @ Cleveland Cavaliers | +24 | +2.5 | 51¢ / 50¢ | 76ers(50.5%, L, -1.00U) | Cavaliers(65.4%, W, +0.94U) | Cavaliers(50.5%, W, +0.94U) | **Cavaliers(52.6%, W, +0.94U)** |
| `2026-11-06` | Utah Jazz @ Dallas Mavericks | +12 | -6.5 | 50¢ / 51¢ | Mavericks(50.5%, W, +0.90U) | Mavericks(50.7%, W, +0.90U) | Mavericks(50.2%, W, +0.90U) | **Mavericks(51.2%, W, +0.90U)** |
| `2026-11-06` | Oklahoma City Thunder @ Memphis Grizzlies | -31 | +4.5 | 50¢ / 51¢ | Grizzlies(50.5%, L, -1.00U) | Grizzlies(61.9%, L, -1.00U) | Grizzlies(52.8%, L, -1.00U) | **Grizzlies(53.8%, L, -1.00U)** |
| `2026-11-06` | Toronto Raptors @ Milwaukee Bucks | -14 | +4.5 | 51¢ / 50¢ | Raptors(50.5%, W, +0.90U) | Bucks(54.7%, L, -1.00U) | Bucks(50.8%, L, -1.00U) | **Bucks(51.7%, L, -1.00U)** |
| `2026-11-06` | Minnesota Timberwolves @ New Orleans Pelicans | -6 | +3.5 | 51¢ / 50¢ | Timberwolves(50.5%, W, +0.90U) | Timberwolves(55.2%, W, +0.90U) | Timberwolves(52.1%, W, +0.90U) | **Timberwolves(52.9%, W, +0.90U)** |
| `2026-11-06` | Portland Trail Blazers @ Los Angeles Lakers | +6 | -3.5 | 52¢ / 49¢ | Blazers(51.5%, L, -1.00U) | Blazers(52.4%, L, -1.00U) | Blazers(51.8%, L, -1.00U) | **Blazers(52.0%, L, -1.00U)** |
| `2026-11-06` | San Antonio Spurs @ Sacramento Kings | -15 | +18.5 | 47¢ / 54¢ | Kings(53.5%, W, +0.80U) | Kings(64.1%, W, +0.80U) | Kings(52.8%, W, +0.80U) | **Kings(54.0%, W, +0.80U)** |
| `2026-11-07` | Denver Nuggets @ Indiana Pacers | -12 | +8.5 | 48¢ / 53¢ | Pacers(52.5%, L, -1.00U) | Pacers(51.6%, L, -1.00U) | Pacers(50.3%, L, -1.00U) | **Pacers(50.4%, L, -1.00U)** |
| `2026-11-07` | Brooklyn Nets @ Atlanta Hawks | +3 | -6.5 | 49¢ / 52¢ | Hawks(51.5%, L, -1.00U) | Nets(54.2%, W, +0.98U) | Nets(52.7%, W, +0.98U) | **Nets(50.5%, W, +0.98U)** |
| `2026-11-07` | New York Knicks @ Cleveland Cavaliers | -12 | +4.5 | 52¢ / 49¢ | Knicks(51.5%, W, +0.87U) | Cavaliers(64.1%, L, -1.00U) | Cavaliers(50.4%, L, -1.00U) | **Cavaliers(53.4%, L, -1.00U)** |
| `2026-11-07` | Washington Wizards @ Oklahoma City Thunder | +39 | -12.5 | 51¢ / 50¢ | Wizards(50.5%, L, -1.00U) | Thunder(50.9%, W, +0.94U) | Thunder(50.8%, W, +0.94U) | **Thunder(51.4%, W, +0.94U)** |
| `2026-11-07` | Orlando Magic @ Golden State Warriors | +7 | -7.5 | 51¢ / 50¢ | Magic(50.5%, W, +0.90U) | Magic(52.1%, W, +0.90U) | Magic(50.5%, W, +0.90U) | **Magic(50.6%, W, +0.90U)** |
| `2026-11-07` | Houston Rockets @ Phoenix Suns | +3 | +6.5 | 50¢ / 51¢ | Suns(50.5%, W, +0.90U) | Suns(53.8%, W, +0.90U) | Rockets(51.0%, L, -1.00U) | **Rockets(50.5%, L, -1.00U)** |
| `2026-11-07` | San Antonio Spurs @ Portland Trail Blazers | -22 | +5.5 | 50¢ / 51¢ | Blazers(50.5%, L, -1.00U) | Blazers(60.0%, L, -1.00U) | Blazers(51.0%, L, -1.00U) | **Blazers(51.9%, L, -1.00U)** |
| `2026-11-08` | Philadelphia 76ers @ Chicago Bulls | -6 | +9.5 | 49¢ / 52¢ | Bulls(51.5%, W, +0.87U) | Bulls(53.3%, W, +0.87U) | 76ers(51.7%, L, -1.00U) | **76ers(51.4%, L, -1.00U)** |
| `2026-11-08` | Los Angeles Lakers @ Detroit Pistons | -5 | -7.5 | 52¢ / 49¢ | Lakers(51.5%, W, +0.87U) | Lakers(56.3%, W, +0.87U) | Pistons(53.7%, L, -1.00U) | **Pistons(52.6%, L, -1.00U)** |
| `2026-11-08` | Utah Jazz @ Minnesota Timberwolves | +15 | -11.5 | 47¢ / 54¢ | Timberwolves(53.5%, W, +0.80U) | Timberwolves(55.1%, W, +0.80U) | Timberwolves(50.0%, W, +0.80U) | **Timberwolves(51.0%, W, +0.80U)** |
| `2026-11-08` | Brooklyn Nets @ Dallas Mavericks | +37 | -8.5 | 55¢ / 46¢ | Nets(54.5%, L, -1.00U) | Nets(51.4%, L, -1.00U) | Nets(50.8%, L, -1.00U) | **Nets(51.9%, L, -1.00U)** |
| `2026-11-08` | Boston Celtics @ Milwaukee Bucks | -20 | +12.5 | 52¢ / 49¢ | Celtics(51.5%, W, +0.87U) | Bucks(54.6%, L, -1.00U) | Celtics(51.1%, W, +0.87U) | **Celtics(50.7%, W, +0.87U)** |
| `2026-11-08` | New Orleans Pelicans @ LA Clippers | +16 | +1.5 | 51¢ / 50¢ | Pelicans(50.5%, L, -1.00U) | Clippers(57.7%, W, +0.94U) | Clippers(50.5%, W, +0.94U) | **Clippers(52.4%, W, +0.94U)** |
| `2026-11-08` | Miami Heat @ Sacramento Kings | -6 | +11.5 | 51¢ / 50¢ | Heat(50.5%, L, -1.00U) | Kings(55.9%, W, +0.94U) | Heat(50.7%, L, -1.00U) | **Heat(50.0%, L, -1.00U)** |
| `2026-11-09` | Los Angeles Lakers @ Atlanta Hawks | -10 | -2.5 | 50¢ / 51¢ | Hawks(50.5%, L, -1.00U) | Lakers(58.2%, W, +0.94U) | Lakers(52.0%, W, +0.94U) | **Lakers(53.4%, W, +0.94U)** |
| `2026-11-09` | Cleveland Cavaliers @ Charlotte Hornets | +12 | +8.5 | 51¢ / 50¢ | Cavaliers(50.5%, L, -1.00U) | Cavaliers(53.8%, L, -1.00U) | Cavaliers(53.6%, L, -1.00U) | **Cavaliers(53.9%, L, -1.00U)** |
| `2026-11-09` | Washington Wizards @ Detroit Pistons | +11 | -9.5 | 51¢ / 50¢ | Wizards(50.5%, L, -1.00U) | Pistons(57.7%, W, +0.94U) | Pistons(53.9%, W, +0.94U) | **Pistons(56.3%, W, +0.94U)** |
| `2026-11-09` | Memphis Grizzlies @ Toronto Raptors | -16 | -2.5 | 50¢ / 51¢ | Raptors(50.5%, L, -1.00U) | Raptors(50.1%, L, -1.00U) | Grizzlies(51.6%, W, +0.94U) | **Grizzlies(51.0%, W, +0.94U)** |
| `2026-11-09` | Indiana Pacers @ Dallas Mavericks | +3 | -4.5 | 52¢ / 49¢ | Pacers(51.5%, W, +0.87U) | Mavericks(51.2%, L, -1.00U) | Mavericks(50.7%, L, -1.00U) | **Mavericks(52.7%, L, -1.00U)** |
| `2026-11-09` | Denver Nuggets @ Houston Rockets | +10 | -4.5 | 52¢ / 49¢ | Nuggets(51.5%, L, -1.00U) | Nuggets(57.5%, L, -1.00U) | Nuggets(52.4%, L, -1.00U) | **Nuggets(52.7%, L, -1.00U)** |
| `2026-11-09` | San Antonio Spurs @ Phoenix Suns | -26 | +9.5 | 48¢ / 53¢ | Suns(52.5%, L, -1.00U) | Suns(55.4%, L, -1.00U) | Suns(51.6%, L, -1.00U) | **Suns(51.8%, L, -1.00U)** |
| `2026-11-09` | New Orleans Pelicans @ Golden State Warriors | +51 | -11.5 | 52¢ / 49¢ | Pelicans(51.5%, L, -1.00U) | Warriors(50.5%, W, +0.98U) | Pelicans(50.8%, L, -1.00U) | **Pelicans(52.3%, L, -1.00U)** |
| `2026-11-10` | Milwaukee Bucks @ New York Knicks | +32 | -15.5 | 51¢ / 50¢ | Bucks(50.5%, L, -1.00U) | Bucks(60.4%, L, -1.00U) | Bucks(51.3%, L, -1.00U) | **Bucks(53.1%, L, -1.00U)** |
| `2026-11-10` | Boston Celtics @ Philadelphia 76ers | -22 | +1.5 | 52¢ / 49¢ | Celtics(51.5%, W, +0.87U) | Celtics(57.1%, W, +0.87U) | Celtics(53.6%, W, +0.87U) | **Celtics(53.9%, W, +0.87U)** |
| `2026-11-10` | LA Clippers @ Phoenix Suns | +23 | -3.5 | 51¢ / 50¢ | Clippers(50.5%, L, -1.00U) | Clippers(61.9%, L, -1.00U) | Clippers(51.8%, L, -1.00U) | **Clippers(52.0%, L, -1.00U)** |
| `2026-11-10` | Miami Heat @ Utah Jazz | -6 | +8.5 | 52¢ / 49¢ | Heat(51.5%, L, -1.00U) | Jazz(54.6%, W, +0.98U) | Jazz(51.7%, W, +0.98U) | **Jazz(51.9%, W, +0.98U)** |
| `2026-11-10` | Orlando Magic @ Sacramento Kings | -7 | +5.5 | 51¢ / 50¢ | Magic(50.5%, W, +0.90U) | Kings(58.4%, L, -1.00U) | Kings(51.3%, L, -1.00U) | **Kings(52.6%, L, -1.00U)** |
| `2026-11-10` | Oklahoma City Thunder @ Portland Trail Blazers | +20 | +1.5 | 51¢ / 50¢ | Thunder(50.5%, L, -1.00U) | Blazers(56.5%, W, +0.94U) | Blazers(52.4%, W, +0.94U) | **Blazers(53.4%, W, +0.94U)** |
| `2026-11-11` | Washington Wizards @ Indiana Pacers | +13 | -3.5 | 52¢ / 49¢ | Wizards(51.5%, L, -1.00U) | Pacers(57.3%, W, +0.98U) | Pacers(50.0%, W, +0.98U) | **Pacers(51.6%, W, +0.98U)** |
| `2026-11-11` | Cleveland Cavaliers @ New York Knicks | -8 | -4.5 | 49¢ / 52¢ | Knicks(51.5%, L, -1.00U) | Cavaliers(61.7%, W, +0.98U) | Cavaliers(52.9%, W, +0.98U) | **Cavaliers(52.7%, W, +0.98U)** |
| `2026-11-11` | Boston Celtics @ Toronto Raptors | -5 | +5.5 | 49¢ / 52¢ | Raptors(51.5%, W, +0.87U) | Raptors(57.9%, W, +0.87U) | Celtics(50.7%, L, -1.00U) | **Celtics(51.4%, L, -1.00U)** |
| `2026-11-11` | San Antonio Spurs @ Chicago Bulls | -5 | +15.5 | 50¢ / 51¢ | Bulls(50.5%, W, +0.90U) | Bulls(58.0%, W, +0.90U) | Bulls(53.1%, W, +0.90U) | **Bulls(52.9%, W, +0.90U)** |
| `2026-11-11` | Denver Nuggets @ Memphis Grizzlies | -5 | +3.5 | 52¢ / 49¢ | Nuggets(51.5%, W, +0.87U) | Nuggets(54.4%, W, +0.87U) | Nuggets(51.7%, W, +0.87U) | **Nuggets(52.3%, W, +0.87U)** |
| `2026-11-11` | Los Angeles Lakers @ Milwaukee Bucks | -11 | +14.5 | 50¢ / 51¢ | Bucks(50.5%, W, +0.90U) | Bucks(50.4%, W, +0.90U) | Lakers(52.0%, L, -1.00U) | **Lakers(51.0%, L, -1.00U)** |
| `2026-11-11` | Brooklyn Nets @ New Orleans Pelicans | -34 | -2.5 | 50¢ / 51¢ | Pelicans(50.5%, L, -1.00U) | Nets(53.4%, W, +0.94U) | Nets(54.4%, W, +0.94U) | **Nets(53.6%, W, +0.94U)** |
| `2026-11-11` | Orlando Magic @ Utah Jazz | -15 | +4.5 | 49¢ / 52¢ | Jazz(51.5%, L, -1.00U) | Jazz(50.1%, L, -1.00U) | Jazz(52.8%, L, -1.00U) | **Jazz(51.9%, L, -1.00U)** |
| `2026-11-11` | Golden State Warriors @ Houston Rockets | +7 | -6.5 | 50¢ / 51¢ | Rockets(50.5%, W, +0.90U) | Warriors(57.2%, L, -1.00U) | Rockets(51.8%, W, +0.90U) | **Rockets(50.7%, W, +0.90U)** |
| `2026-11-11` | Oklahoma City Thunder @ Portland Trail Blazers | +10 | -2.5 | 49¢ / 52¢ | Blazers(51.5%, W, +0.87U) | Blazers(57.5%, W, +0.87U) | Blazers(53.7%, W, +0.87U) | **Blazers(54.8%, W, +0.87U)** |
| `2026-11-12` | Toronto Raptors @ Philadelphia 76ers | +11 | -7.5 | 50¢ / 51¢ | 76ers(50.5%, W, +0.90U) | Raptors(59.3%, L, -1.00U) | Raptors(52.5%, L, -1.00U) | **Raptors(54.4%, L, -1.00U)** |
| `2026-11-12` | Detroit Pistons @ Washington Wizards | -4 | +10.5 | 49¢ / 52¢ | Wizards(51.5%, W, +0.87U) | Pistons(59.4%, L, -1.00U) | Pistons(54.3%, L, -1.00U) | **Pistons(54.5%, L, -1.00U)** |
| `2026-11-12` | Dallas Mavericks @ Minnesota Timberwolves | +39 | -5.5 | 48¢ / 53¢ | Timberwolves(52.5%, W, +0.84U) | Timberwolves(51.7%, W, +0.84U) | Mavericks(52.1%, L, -1.00U) | **Mavericks(51.4%, L, -1.00U)** |
| `2026-11-12` | Charlotte Hornets @ Phoenix Suns | +5 | -6.5 | 50¢ / 51¢ | Suns(50.5%, L, -1.00U) | Hornets(54.5%, W, +0.94U) | Hornets(50.1%, W, +0.94U) | **Hornets(50.7%, W, +0.94U)** |
| `2026-11-13` | Milwaukee Bucks @ Orlando Magic | +8 | -9.5 | 50¢ / 51¢ | Magic(50.5%, L, -1.00U) | Bucks(54.6%, W, +0.94U) | Bucks(51.3%, W, +0.94U) | **Bucks(51.8%, W, +0.94U)** |
| `2026-11-13` | Cleveland Cavaliers @ Miami Heat | +12 | -2.5 | 51¢ / 50¢ | Cavaliers(50.5%, L, -1.00U) | Cavaliers(51.2%, L, -1.00U) | Cavaliers(52.2%, L, -1.00U) | **Cavaliers(51.5%, L, -1.00U)** |
| `2026-11-13` | Atlanta Hawks @ Chicago Bulls | +8 | +7.5 | 48¢ / 53¢ | Bulls(52.5%, W, +0.84U) | Bulls(59.9%, W, +0.84U) | Bulls(51.4%, W, +0.84U) | **Bulls(52.4%, W, +0.84U)** |
| `2026-11-13` | Memphis Grizzlies @ New Orleans Pelicans | -31 | +3.5 | 50¢ / 51¢ | Pelicans(50.5%, L, -1.00U) | Grizzlies(50.7%, W, +0.94U) | Grizzlies(50.9%, W, +0.94U) | **Grizzlies(50.4%, W, +0.94U)** |
| `2026-11-13` | Utah Jazz @ Houston Rockets | +7 | -15.5 | 52¢ / 49¢ | Jazz(51.5%, W, +0.87U) | Rockets(53.1%, L, -1.00U) | Rockets(52.5%, L, -1.00U) | **Rockets(53.1%, L, -1.00U)** |
| `2026-11-13` | Golden State Warriors @ San Antonio Spurs | +38 | -12.5 | 51¢ / 50¢ | Warriors(50.5%, L, -1.00U) | Warriors(58.8%, L, -1.00U) | Warriors(51.4%, L, -1.00U) | **Warriors(52.6%, L, -1.00U)** |
| `2026-11-13` | Portland Trail Blazers @ Sacramento Kings | -13 | +10.5 | 48¢ / 53¢ | Kings(52.5%, L, -1.00U) | Blazers(51.9%, W, +1.02U) | Blazers(51.4%, W, +1.02U) | **Blazers(52.0%, W, +1.02U)** |
| `2026-11-13` | Oklahoma City Thunder @ LA Clippers | +1 | +7.5 | 49¢ / 52¢ | Clippers(51.5%, W, +0.87U) | Clippers(65.7%, W, +0.87U) | Clippers(53.7%, W, +0.87U) | **Clippers(55.8%, W, +0.87U)** |
| `2026-11-14` | Denver Nuggets @ New Orleans Pelicans | -8 | +12.5 | 50¢ / 51¢ | Pelicans(50.5%, W, +0.90U) | Nuggets(51.8%, L, -1.00U) | Nuggets(51.0%, L, -1.00U) | **Nuggets(50.1%, L, -1.00U)** |
| `2026-11-14` | Dallas Mavericks @ Cleveland Cavaliers | +10 | +8.5 | 49¢ / 52¢ | Cavaliers(51.5%, W, +0.87U) | Cavaliers(54.7%, W, +0.87U) | Mavericks(55.0%, L, -1.00U) | **Mavericks(52.9%, L, -1.00U)** |
| `2026-11-14` | Detroit Pistons @ Miami Heat | +20 | +4.5 | 49¢ / 52¢ | Heat(51.5%, W, +0.87U) | Heat(51.8%, W, +0.87U) | Pistons(51.5%, L, -1.00U) | **Pistons(50.0%, L, -1.00U)** |
| `2026-11-14` | Brooklyn Nets @ Memphis Grizzlies | +19 | -3.5 | 50¢ / 51¢ | Grizzlies(50.5%, W, +0.90U) | Grizzlies(51.2%, W, +0.90U) | Nets(50.6%, L, -1.00U) | **Grizzlies(51.6%, W, +0.90U)** |
| `2026-11-14` | Chicago Bulls @ Minnesota Timberwolves | -11 | -15.5 | 48¢ / 53¢ | Timberwolves(52.5%, L, -1.00U) | Timberwolves(54.6%, L, -1.00U) | Timberwolves(51.7%, L, -1.00U) | **Timberwolves(50.7%, L, -1.00U)** |
| `2026-11-15` | Indiana Pacers @ Philadelphia 76ers | +7 | -8.5 | 50¢ / 51¢ | 76ers(50.5%, L, -1.00U) | Pacers(60.7%, W, +0.94U) | Pacers(53.2%, W, +0.94U) | **Pacers(54.1%, W, +0.94U)** |
| `2026-11-15` | Los Angeles Lakers @ Phoenix Suns | -8 | +3.5 | 49¢ / 52¢ | Suns(51.5%, L, -1.00U) | Lakers(52.9%, W, +0.98U) | Lakers(50.7%, W, +0.98U) | **Lakers(50.4%, W, +0.98U)** |
| `2026-11-15` | Charlotte Hornets @ LA Clippers | +8 | +1.5 | 48¢ / 53¢ | Clippers(52.5%, W, +0.84U) | Clippers(66.3%, W, +0.84U) | Clippers(52.5%, W, +0.84U) | **Clippers(55.4%, W, +0.84U)** |
| `2026-11-15` | San Antonio Spurs @ Utah Jazz | -8 | +14.5 | 51¢ / 50¢ | Spurs(50.5%, L, -1.00U) | Spurs(51.9%, L, -1.00U) | Spurs(50.4%, L, -1.00U) | **Spurs(51.8%, L, -1.00U)** |
| `2026-11-15` | Dallas Mavericks @ Boston Celtics | +37 | -14.5 | 51¢ / 50¢ | Mavericks(50.5%, L, -1.00U) | Celtics(51.6%, W, +0.94U) | Celtics(51.5%, W, +0.94U) | **Celtics(50.0%, W, +0.94U)** |
| `2026-11-15` | New York Knicks @ Toronto Raptors | -4 | +5.5 | 51¢ / 50¢ | Knicks(50.5%, L, -1.00U) | Raptors(64.1%, W, +0.94U) | Raptors(52.4%, W, +0.94U) | **Raptors(53.8%, W, +0.94U)** |
| `2026-11-15` | Houston Rockets @ Washington Wizards | -28 | +8.5 | 50¢ / 51¢ | Wizards(50.5%, L, -1.00U) | Rockets(54.4%, W, +0.94U) | Rockets(51.1%, W, +0.94U) | **Rockets(52.0%, W, +0.94U)** |
| `2026-11-15` | Atlanta Hawks @ Milwaukee Bucks | -7 | +8.5 | 51¢ / 50¢ | Hawks(50.5%, L, -1.00U) | Bucks(55.3%, W, +0.94U) | Hawks(50.5%, L, -1.00U) | **Bucks(50.0%, W, +0.94U)** |
| `2026-11-15` | Oklahoma City Thunder @ Sacramento Kings | -22 | +12.5 | 51¢ / 50¢ | Thunder(50.5%, W, +0.90U) | Kings(59.2%, L, -1.00U) | Kings(53.8%, L, -1.00U) | **Kings(54.8%, L, -1.00U)** |
| `2026-11-16` | Orlando Magic @ Boston Celtics | -10 | -8.5 | 49¢ / 52¢ | Celtics(51.5%, L, -1.00U) | Magic(56.9%, W, +0.98U) | Magic(52.6%, W, +0.98U) | **Magic(51.6%, W, +0.98U)** |
| `2026-11-16` | Chicago Bulls @ Cleveland Cavaliers | +11 | -8.5 | 51¢ / 50¢ | Bulls(50.5%, L, -1.00U) | Cavaliers(53.5%, W, +0.94U) | Cavaliers(51.7%, W, +0.94U) | **Cavaliers(51.8%, W, +0.94U)** |
| `2026-11-16` | Memphis Grizzlies @ Washington Wizards | -16 | +4.5 | 48¢ / 53¢ | Wizards(52.5%, L, -1.00U) | Grizzlies(60.9%, W, +1.02U) | Grizzlies(50.7%, W, +1.02U) | **Grizzlies(50.9%, W, +1.02U)** |
| `2026-11-16` | Philadelphia 76ers @ Brooklyn Nets | -12 | +4.5 | 53¢ / 48¢ | 76ers(52.5%, W, +0.84U) | Nets(60.2%, L, -1.00U) | Nets(50.8%, L, -1.00U) | **Nets(50.4%, L, -1.00U)** |
| `2026-11-16` | Houston Rockets @ Miami Heat | +18 | +2.5 | 50¢ / 51¢ | Heat(50.5%, W, +0.90U) | Heat(60.6%, W, +0.90U) | Heat(50.4%, W, +0.90U) | **Heat(50.4%, W, +0.90U)** |
| `2026-11-16` | Portland Trail Blazers @ Minnesota Timberwolves | +8 | -2.5 | 52¢ / 49¢ | Blazers(51.5%, L, -1.00U) | Blazers(50.5%, L, -1.00U) | Blazers(50.4%, L, -1.00U) | **Blazers(50.7%, L, -1.00U)** |
| `2026-11-16` | Golden State Warriors @ New Orleans Pelicans | +21 | +3.5 | 50¢ / 51¢ | Pelicans(50.5%, W, +0.90U) | Warriors(51.2%, L, -1.00U) | Warriors(50.1%, L, -1.00U) | **Warriors(50.2%, L, -1.00U)** |
| `2026-11-16` | Phoenix Suns @ Denver Nuggets | -12 | -10.5 | 52¢ / 49¢ | Suns(51.5%, W, +0.87U) | Nuggets(52.3%, L, -1.00U) | Nuggets(50.4%, L, -1.00U) | **Suns(51.0%, W, +0.87U)** |
| `2026-11-17` | New York Knicks @ Toronto Raptors | -9 | +2.5 | 50¢ / 51¢ | Raptors(50.5%, L, -1.00U) | Raptors(52.5%, L, -1.00U) | Raptors(50.4%, L, -1.00U) | **Raptors(50.6%, L, -1.00U)** |
| `2026-11-17` | Portland Trail Blazers @ Minnesota Timberwolves | +1 | -2.5 | 51¢ / 50¢ | Blazers(50.5%, W, +0.90U) | Timberwolves(53.2%, L, -1.00U) | Blazers(51.7%, W, +0.90U) | **Blazers(51.6%, W, +0.90U)** |
| `2026-11-17` | Detroit Pistons @ San Antonio Spurs | -12 | -9.5 | 50¢ / 51¢ | Spurs(50.5%, L, -1.00U) | Pistons(62.6%, W, +0.94U) | Pistons(57.2%, W, +0.94U) | **Pistons(58.9%, W, +0.94U)** |
| `2026-11-17` | Utah Jazz @ LA Clippers | -25 | -6.5 | 52¢ / 49¢ | Jazz(51.5%, W, +0.87U) | Clippers(55.3%, L, -1.00U) | Clippers(50.5%, L, -1.00U) | **Clippers(52.3%, L, -1.00U)** |
| `2026-11-17` | Charlotte Hornets @ Los Angeles Lakers | +4 | -6.5 | 48¢ / 53¢ | Lakers(52.5%, L, -1.00U) | Lakers(62.7%, L, -1.00U) | Lakers(50.1%, L, -1.00U) | **Lakers(51.8%, L, -1.00U)** |
| `2026-11-18` | Memphis Grizzlies @ Cleveland Cavaliers | -3 | -4.5 | 50¢ / 51¢ | Cavaliers(50.5%, L, -1.00U) | Cavaliers(51.5%, L, -1.00U) | Grizzlies(50.0%, W, +0.94U) | **Cavaliers(50.4%, L, -1.00U)** |
| `2026-11-18` | Houston Rockets @ Indiana Pacers | -15 | +8.5 | 50¢ / 51¢ | Pacers(50.5%, L, -1.00U) | Pacers(60.4%, L, -1.00U) | Pacers(50.9%, L, -1.00U) | **Pacers(51.8%, L, -1.00U)** |
| `2026-11-18` | Milwaukee Bucks @ Miami Heat | +7 | -11.5 | 48¢ / 53¢ | Heat(52.5%, L, -1.00U) | Bucks(50.7%, W, +1.02U) | Heat(50.2%, L, -1.00U) | **Bucks(50.1%, W, +1.02U)** |
| `2026-11-18` | Philadelphia 76ers @ Orlando Magic | -5 | -3.5 | 50¢ / 52¢ | Magic(51.0%, L, -1.00U) | 76ers(59.2%, W, +0.94U) | 76ers(50.8%, W, +0.94U) | **76ers(52.4%, W, +0.94U)** |
| `2026-11-18` | Chicago Bulls @ Brooklyn Nets | -30 | -1.5 | 50¢ / 51¢ | Nets(50.5%, L, -1.00U) | Nets(50.9%, L, -1.00U) | Bulls(50.2%, W, +0.94U) | **Bulls(50.2%, W, +0.94U)** |
| `2026-11-18` | Washington Wizards @ Toronto Raptors | -4 | -4.5 | 52¢ / 49¢ | Wizards(51.5%, W, +0.87U) | Raptors(53.3%, L, -1.00U) | Raptors(50.2%, L, -1.00U) | **Raptors(52.3%, L, -1.00U)** |
| `2026-11-18` | Detroit Pistons @ New Orleans Pelicans | -13 | +4.5 | 50¢ / 51¢ | Pelicans(50.5%, L, -1.00U) | Pistons(61.3%, W, +0.94U) | Pistons(54.8%, W, +0.94U) | **Pistons(58.2%, W, +0.94U)** |
| `2026-11-18` | Atlanta Hawks @ Oklahoma City Thunder | -5 | -6.5 | 51¢ / 50¢ | Hawks(50.5%, W, +0.90U) | Hawks(59.2%, W, +0.90U) | Hawks(54.6%, W, +0.90U) | **Hawks(55.6%, W, +0.90U)** |
| `2026-11-18` | Golden State Warriors @ Dallas Mavericks | +22 | -4.5 | 49¢ / 52¢ | Mavericks(51.5%, W, +0.87U) | Warriors(54.4%, L, -1.00U) | Mavericks(50.5%, W, +0.87U) | **Mavericks(50.2%, W, +0.87U)** |
| `2026-11-18` | Boston Celtics @ Denver Nuggets | +4 | +2.5 | 50¢ / 51¢ | Nuggets(50.5%, W, +0.90U) | Nuggets(60.0%, W, +0.90U) | Nuggets(50.1%, W, +0.90U) | **Nuggets(51.6%, W, +0.90U)** |
| `2026-11-18` | Utah Jazz @ Los Angeles Lakers | -12 | -11.5 | 50¢ / 51¢ | Lakers(50.5%, L, -1.00U) | Lakers(52.2%, L, -1.00U) | Jazz(50.9%, W, +0.94U) | **Jazz(50.5%, W, +0.94U)** |
| `2026-11-18` | Phoenix Suns @ Sacramento Kings | -21 | +7.5 | 50¢ / 51¢ | Kings(50.5%, L, -1.00U) | Kings(51.4%, L, -1.00U) | Suns(50.5%, W, +0.94U) | **Suns(50.3%, W, +0.94U)** |
| `2026-11-19` | Golden State Warriors @ Memphis Grizzlies | +28 | -5.5 | 50¢ / 51¢ | Grizzlies(50.5%, W, +0.90U) | Grizzlies(52.4%, W, +0.90U) | Grizzlies(50.6%, W, +0.90U) | **Grizzlies(51.0%, W, +0.90U)** |
| `2026-11-19` | Portland Trail Blazers @ Milwaukee Bucks | -10 | +11.5 | 52¢ / 49¢ | Blazers(51.5%, L, -1.00U) | Bucks(57.4%, W, +0.98U) | Bucks(50.9%, W, +0.98U) | **Bucks(52.8%, W, +0.98U)** |
| `2026-11-19` | New York Knicks @ Minnesota Timberwolves | -3 | +1.5 | 48¢ / 53¢ | Timberwolves(52.5%, L, -1.00U) | Timberwolves(57.5%, L, -1.00U) | Knicks(50.2%, W, +1.02U) | **Timberwolves(51.0%, L, -1.00U)** |
| `2026-11-19` | LA Clippers @ San Antonio Spurs | +12 | -15.5 | 51¢ / 50¢ | Clippers(50.5%, W, +0.90U) | Clippers(58.4%, W, +0.90U) | Clippers(50.4%, W, +0.90U) | **Clippers(52.4%, W, +0.90U)** |
| `2026-11-20` | Charlotte Hornets @ Atlanta Hawks | +14 | -7.5 | 50¢ / 51¢ | Hawks(50.5%, W, +0.90U) | Hornets(50.4%, L, -1.00U) | Hawks(51.5%, W, +0.90U) | **Hawks(51.7%, W, +0.90U)** |
| `2026-11-20` | Orlando Magic @ Brooklyn Nets | -2 | +6.5 | 51¢ / 50¢ | Magic(50.5%, L, -1.00U) | Nets(53.6%, W, +0.94U) | Magic(51.1%, L, -1.00U) | **Magic(50.7%, L, -1.00U)** |
| `2026-11-20` | Indiana Pacers @ Cleveland Cavaliers | +9 | -5.5 | 50¢ / 51¢ | Cavaliers(50.5%, W, +0.90U) | Cavaliers(54.0%, W, +0.90U) | Pacers(51.0%, L, -1.00U) | **Pacers(50.3%, L, -1.00U)** |
| `2026-11-20` | Toronto Raptors @ Detroit Pistons | -3 | -6.5 | 49¢ / 52¢ | Pistons(51.5%, L, -1.00U) | Pistons(51.9%, L, -1.00U) | Raptors(51.7%, W, +0.98U) | **Raptors(50.4%, W, +0.98U)** |
| `2026-11-20` | Washington Wizards @ Chicago Bulls | -4 | -1.5 | 49¢ / 52¢ | Bulls(51.5%, L, -1.00U) | Bulls(59.1%, L, -1.00U) | Bulls(50.7%, L, -1.00U) | **Bulls(52.4%, L, -1.00U)** |
| `2026-11-20` | New Orleans Pelicans @ Oklahoma City Thunder | +6 | -11.5 | 53¢ / 48¢ | Pelicans(52.5%, W, +0.84U) | Pelicans(51.1%, W, +0.84U) | Pelicans(51.5%, W, +0.84U) | **Pelicans(51.6%, W, +0.84U)** |
| `2026-11-20` | Phoenix Suns @ Utah Jazz | -10 | +4.5 | 52¢ / 49¢ | Suns(51.5%, W, +0.87U) | Jazz(54.9%, L, -1.00U) | Jazz(50.2%, L, -1.00U) | **Jazz(50.4%, L, -1.00U)** |
| `2026-11-20` | Houston Rockets @ Denver Nuggets | +9 | -1.5 | 52¢ / 49¢ | Rockets(51.5%, L, -1.00U) | Nuggets(51.8%, W, +0.98U) | Rockets(50.8%, L, -1.00U) | **Rockets(50.5%, L, -1.00U)** |
| `2026-11-20` | Sacramento Kings @ Los Angeles Lakers | +2 | -14.5 | 51¢ / 50¢ | Kings(50.5%, W, +0.90U) | Lakers(53.7%, L, -1.00U) | Kings(50.6%, W, +0.90U) | **Kings(50.4%, W, +0.90U)** |
| `2026-11-21` | Milwaukee Bucks @ Philadelphia 76ers | +3 | -10.5 | 52¢ / 49¢ | Bucks(51.5%, W, +0.87U) | 76ers(51.2%, L, -1.00U) | 76ers(51.4%, L, -1.00U) | **76ers(51.9%, L, -1.00U)** |
| `2026-11-21` | Portland Trail Blazers @ New York Knicks | +1 | +1.5 | 50¢ / 51¢ | Knicks(50.0%, W, +0.90U) | Knicks(54.4%, W, +0.90U) | Blazers(51.1%, L, -1.00U) | **Blazers(50.2%, L, -1.00U)** |
| `2026-11-21` | LA Clippers @ Dallas Mavericks | +10 | -4.5 | 48¢ / 53¢ | Clippers(50.0%, L, -1.00U) | Clippers(52.6%, L, -1.00U) | Clippers(51.7%, L, -1.00U) | **Clippers(51.9%, L, -1.00U)** |
| `2026-11-21` | Memphis Grizzlies @ Minnesota Timberwolves | +9 | -5.5 | 48¢ / 53¢ | Grizzlies(50.0%, L, -1.00U) | Grizzlies(60.3%, L, -1.00U) | Grizzlies(53.3%, L, -1.00U) | **Grizzlies(54.4%, L, -1.00U)** |
| `2026-11-21` | New Orleans Pelicans @ San Antonio Spurs | +23 | -19.5 | 50¢ / 51¢ | Pelicans(50.0%, L, -1.00U) | Pelicans(52.8%, L, -1.00U) | Pelicans(51.4%, L, -1.00U) | **Pelicans(54.0%, L, -1.00U)** |
| `2026-11-21` | Boston Celtics @ Sacramento Kings | +1 | +12.5 | 49¢ / 52¢ | Kings(50.0%, W, +0.87U) | Kings(52.1%, W, +0.87U) | Kings(50.4%, W, +0.87U) | **Kings(52.2%, W, +0.87U)** |
| `2026-11-22` | Detroit Pistons @ Atlanta Hawks | +10 | +2.5 | 49¢ / 52¢ | Hawks(50.0%, W, +0.87U) | Hawks(50.1%, W, +0.87U) | Pistons(53.2%, L, -1.00U) | **Pistons(52.9%, L, -1.00U)** |
| `2026-11-22` | Oklahoma City Thunder @ Miami Heat | +10 | -4.5 | 50¢ / 51¢ | Heat(50.0%, W, +0.90U) | Heat(55.2%, W, +0.90U) | Heat(55.9%, W, +0.90U) | **Heat(56.5%, W, +0.90U)** |
| `2026-11-22` | Orlando Magic @ Washington Wizards | +20 | +4.5 | 52¢ / 49¢ | Magic(50.0%, L, -1.00U) | Magic(53.0%, L, -1.00U) | Magic(53.6%, L, -1.00U) | **Magic(53.6%, L, -1.00U)** |
| `2026-11-22` | Denver Nuggets @ Chicago Bulls | -6 | +9.5 | 53¢ / 49¢ | Nuggets(50.0%, L, -1.00U) | Nuggets(50.0%, L, -1.00U) | Nuggets(50.5%, L, -1.00U) | **Nuggets(50.9%, L, -1.00U)** |
| `2026-11-22` | Dallas Mavericks @ Utah Jazz | -2 | +2.5 | 50¢ / 52¢ | Jazz(50.0%, W, +0.87U) | Jazz(56.0%, W, +0.87U) | Jazz(51.4%, W, +0.87U) | **Jazz(50.4%, W, +0.87U)** |
| `2026-11-22` | Indiana Pacers @ New York Knicks | +7 | -6.5 | 52¢ / 49¢ | Knicks(50.0%, W, +0.98U) | Knicks(50.8%, W, +0.98U) | Pacers(51.0%, L, -1.00U) | **Knicks(50.8%, W, +0.98U)** |
| `2026-11-22` | Boston Celtics @ Golden State Warriors | +1 | +8.5 | 49¢ / 52¢ | Warriors(50.0%, W, +0.87U) | Warriors(62.6%, W, +0.87U) | Warriors(50.5%, W, +0.87U) | **Warriors(50.6%, W, +0.87U)** |
| `2026-11-23` | Memphis Grizzlies @ Charlotte Hornets | -6 | +2.5 | 50¢ / 51¢ | Grizzlies(50.0%, W, +0.94U) | Grizzlies(51.4%, W, +0.94U) | Grizzlies(50.4%, W, +0.94U) | **Grizzlies(50.5%, W, +0.94U)** |
| `2026-11-23` | Portland Trail Blazers @ Philadelphia 76ers | -17 | +1.5 | 48¢ / 53¢ | 76ers(50.0%, L, -1.00U) | 76ers(51.6%, L, -1.00U) | Blazers(51.8%, W, +1.02U) | **Blazers(50.9%, W, +1.02U)** |
| `2026-11-23` | Oklahoma City Thunder @ Indiana Pacers | +5 | +4.5 | 50¢ / 51¢ | Pacers(50.0%, W, +0.90U) | Pacers(55.2%, W, +0.90U) | Pacers(52.7%, W, +0.90U) | **Pacers(53.1%, W, +0.90U)** |
| `2026-11-23` | Milwaukee Bucks @ Toronto Raptors | -5 | -10.5 | 52¢ / 49¢ | Bucks(50.0%, W, +0.87U) | Bucks(53.2%, W, +0.87U) | Bucks(50.0%, W, +0.87U) | **Bucks(50.5%, W, +0.87U)** |
| `2026-11-23` | Brooklyn Nets @ Minnesota Timberwolves | +26 | -10.5 | 50¢ / 51¢ | Timberwolves(50.0%, W, +0.90U) | Timberwolves(50.6%, W, +0.90U) | Nets(51.7%, L, -1.00U) | **Nets(51.1%, L, -1.00U)** |
| `2026-11-23` | Cleveland Cavaliers @ Chicago Bulls | +14 | +8.5 | 52¢ / 49¢ | Bulls(50.0%, W, +0.98U) | Bulls(54.9%, W, +0.98U) | Bulls(50.2%, W, +0.98U) | **Bulls(52.5%, W, +0.98U)** |
| `2026-11-23` | Phoenix Suns @ New Orleans Pelicans | -4 | +3.5 | 49¢ / 52¢ | Suns(50.0%, W, +0.98U) | Suns(51.9%, W, +0.98U) | Suns(50.5%, W, +0.98U) | **Suns(50.8%, W, +0.98U)** |
| `2026-11-23` | LA Clippers @ Houston Rockets | +12 | -13.5 | 52¢ / 49¢ | Clippers(50.0%, W, +0.87U) | Clippers(60.6%, W, +0.87U) | Clippers(53.0%, W, +0.87U) | **Clippers(54.4%, W, +0.87U)** |
| `2026-11-23` | Utah Jazz @ Los Angeles Lakers | +15 | -13.5 | 53¢ / 48¢ | Lakers(50.0%, W, +1.02U) | Lakers(52.3%, W, +1.02U) | Jazz(50.3%, L, -1.00U) | **Jazz(51.3%, L, -1.00U)** |
| `2026-11-23` | San Antonio Spurs @ Sacramento Kings | -16 | +8.5 | 48¢ / 53¢ | Kings(50.0%, L, -1.00U) | Kings(52.0%, L, -1.00U) | Kings(53.0%, L, -1.00U) | **Kings(54.1%, L, -1.00U)** |
| `2026-11-24` | Detroit Pistons @ Orlando Magic | -18 | -2.5 | 48¢ / 53¢ | Pistons(50.0%, W, +1.02U) | Pistons(64.4%, W, +1.02U) | Pistons(53.7%, W, +1.02U) | **Pistons(56.0%, W, +1.02U)** |
| `2026-11-24` | Boston Celtics @ Washington Wizards | -15 | +10.5 | 53¢ / 48¢ | Wizards(50.0%, L, -1.00U) | Wizards(56.1%, L, -1.00U) | Wizards(54.8%, L, -1.00U) | **Wizards(54.6%, L, -1.00U)** |
| `2026-11-24` | Dallas Mavericks @ Denver Nuggets | -19 | -7.5 | 50¢ / 51¢ | Nuggets(50.0%, L, -1.00U) | Nuggets(55.7%, L, -1.00U) | Nuggets(50.4%, L, -1.00U) | **Nuggets(51.4%, L, -1.00U)** |
| `2026-11-25` | Miami Heat @ Philadelphia 76ers | +7 | +1.5 | 50¢ / 51¢ | 76ers(50.0%, W, +0.90U) | 76ers(54.0%, W, +0.90U) | Heat(51.2%, L, -1.00U) | **Heat(50.1%, L, -1.00U)** |
| `2026-11-25` | Chicago Bulls @ Charlotte Hornets | -2 | -4.5 | 51¢ / 50¢ | Bulls(50.0%, W, +0.90U) | Bulls(57.7%, W, +0.90U) | Bulls(51.2%, W, +0.90U) | **Bulls(52.4%, W, +0.90U)** |
| `2026-11-25` | Cleveland Cavaliers @ New York Knicks | +19 | -4.5 | 51¢ / 50¢ | Cavaliers(50.0%, L, -1.00U) | Cavaliers(51.4%, L, -1.00U) | Cavaliers(50.8%, L, -1.00U) | **Cavaliers(50.8%, L, -1.00U)** |
| `2026-11-25` | Minnesota Timberwolves @ Oklahoma City Thunder | -7 | -2.5 | 51¢ / 50¢ | Timberwolves(50.0%, W, +0.90U) | Timberwolves(58.6%, W, +0.90U) | Timberwolves(53.0%, W, +0.90U) | **Timberwolves(53.5%, W, +0.90U)** |
| `2026-11-25` | LA Clippers @ Memphis Grizzlies | +18 | -7.5 | 52¢ / 49¢ | Clippers(50.0%, L, -1.00U) | Clippers(58.5%, L, -1.00U) | Clippers(52.9%, L, -1.00U) | **Clippers(54.2%, L, -1.00U)** |
| `2026-11-25` | Brooklyn Nets @ Milwaukee Bucks | -7 | -1.5 | 52¢ / 49¢ | Nets(50.0%, W, +0.87U) | Nets(50.5%, W, +0.87U) | Nets(52.1%, W, +0.87U) | **Nets(51.5%, W, +0.87U)** |
| `2026-11-25` | Phoenix Suns @ Houston Rockets | +12 | -9.5 | 53¢ / 48¢ | Suns(50.0%, L, -1.00U) | Suns(60.3%, L, -1.00U) | Suns(51.6%, L, -1.00U) | **Suns(52.9%, L, -1.00U)** |
| `2026-11-25` | Sacramento Kings @ Golden State Warriors | +19 | -8.5 | 50¢ / 51¢ | Warriors(50.0%, W, +0.90U) | Warriors(50.3%, W, +0.90U) | Kings(52.4%, L, -1.00U) | **Kings(52.9%, L, -1.00U)** |
| `2026-11-25` | San Antonio Spurs @ Portland Trail Blazers | +5 | +3.5 | 51¢ / 50¢ | Blazers(50.0%, W, +0.94U) | Blazers(59.5%, W, +0.94U) | Blazers(52.8%, W, +0.94U) | **Blazers(54.4%, W, +0.94U)** |
| `2026-11-27` | Miami Heat @ New York Knicks | -3 | -3.5 | 55¢ / 46¢ | Knicks(50.0%, L, -1.00U) | Knicks(51.7%, L, -1.00U) | Heat(51.6%, W, +0.77U) | **Heat(51.3%, W, +0.77U)** |
| `2026-11-27` | Milwaukee Bucks @ Detroit Pistons | +15 | -9.5 | 49¢ / 52¢ | Pistons(50.0%, W, +0.87U) | Pistons(62.5%, W, +0.87U) | Pistons(54.9%, W, +0.87U) | **Pistons(57.2%, W, +0.87U)** |
| `2026-11-27` | Philadelphia 76ers @ Indiana Pacers | -24 | +4.5 | 47¢ / 54¢ | Pacers(50.0%, L, -1.00U) | Pacers(57.6%, L, -1.00U) | Pacers(50.8%, L, -1.00U) | **Pacers(51.4%, L, -1.00U)** |
| `2026-11-27` | Brooklyn Nets @ Toronto Raptors | +24 | -9.5 | 51¢ / 50¢ | Nets(50.0%, L, -1.00U) | Nets(52.5%, L, -1.00U) | Raptors(50.9%, W, +0.94U) | **Raptors(50.5%, W, +0.94U)** |
| `2026-11-27` | Atlanta Hawks @ Boston Celtics | -1 | -9.5 | 52¢ / 49¢ | Hawks(50.0%, W, +0.87U) | Hawks(57.8%, W, +0.87U) | Hawks(50.9%, W, +0.87U) | **Hawks(52.0%, W, +0.87U)** |
| `2026-11-27` | Memphis Grizzlies @ Minnesota Timberwolves | -5 | -2.5 | 49¢ / 52¢ | Timberwolves(50.0%, L, -1.00U) | Timberwolves(53.0%, L, -1.00U) | Grizzlies(50.9%, W, +0.98U) | **Timberwolves(50.0%, L, -1.00U)** |
| `2026-11-27` | Dallas Mavericks @ Phoenix Suns | -4 | -4.5 | 51¢ / 50¢ | Mavericks(50.0%, W, +0.90U) | Mavericks(53.2%, W, +0.90U) | Mavericks(50.9%, W, +0.90U) | **Mavericks(51.0%, W, +0.90U)** |
| `2026-11-27` | Los Angeles Lakers @ San Antonio Spurs | +3 | -6.5 | 50¢ / 51¢ | Lakers(50.0%, W, +0.94U) | Lakers(54.3%, W, +0.94U) | Lakers(51.8%, W, +0.94U) | **Lakers(51.9%, W, +0.94U)** |
| `2026-11-27` | Denver Nuggets @ Utah Jazz | -13 | +9.5 | 51¢ / 50¢ | Jazz(50.0%, L, -1.00U) | Jazz(50.4%, L, -1.00U) | Nuggets(51.6%, W, +0.90U) | **Nuggets(52.3%, W, +0.90U)** |
| `2026-11-27` | New Orleans Pelicans @ LA Clippers | -1 | -2.5 | 53¢ / 48¢ | Clippers(50.0%, L, -1.00U) | Clippers(55.9%, L, -1.00U) | Clippers(50.7%, L, -1.00U) | **Clippers(52.2%, L, -1.00U)** |
| `2026-11-27` | Golden State Warriors @ Portland Trail Blazers | +22 | -8.5 | 51¢ / 50¢ | Warriors(50.0%, L, -1.00U) | Warriors(50.2%, L, -1.00U) | Blazers(50.3%, W, +0.94U) | **Blazers(50.8%, W, +0.94U)** |
| `2026-11-28` | Orlando Magic @ Washington Wizards | -25 | +6.5 | 49¢ / 53¢ | Wizards(50.0%, L, -1.00U) | Wizards(52.6%, L, -1.00U) | Magic(52.3%, W, +0.98U) | **Magic(51.6%, W, +0.98U)** |
| `2026-11-28` | Brooklyn Nets @ Charlotte Hornets | -2 | -6.5 | 49¢ / 52¢ | Hornets(50.0%, L, -1.00U) | Hornets(50.2%, L, -1.00U) | Nets(51.4%, W, +0.98U) | **Nets(52.4%, W, +0.98U)** |
| `2026-11-28` | Indiana Pacers @ Chicago Bulls | +1 | +2.5 | 49¢ / 52¢ | Bulls(50.0%, W, +0.87U) | Bulls(65.6%, W, +0.87U) | Bulls(50.6%, W, +0.87U) | **Bulls(51.3%, W, +0.87U)** |
| `2026-11-28` | Oklahoma City Thunder @ Milwaukee Bucks | +8 | +13.5 | 49¢ / 52¢ | Bucks(50.0%, W, +0.87U) | Bucks(55.0%, W, +0.87U) | Bucks(52.9%, W, +0.87U) | **Bucks(54.5%, W, +0.87U)** |
| `2026-11-28` | Philadelphia 76ers @ Houston Rockets | +38 | -13.5 | 50¢ / 51¢ | 76ers(50.0%, L, -1.00U) | 76ers(51.1%, L, -1.00U) | Rockets(54.5%, W, +0.90U) | **Rockets(52.3%, W, +0.90U)** |
| `2026-11-29` | Miami Heat @ Cleveland Cavaliers | -5 | -1.5 | 52¢ / 49¢ | Cavaliers(50.0%, L, -1.00U) | Cavaliers(55.8%, L, -1.00U) | Cavaliers(50.6%, L, -1.00U) | **Cavaliers(51.4%, L, -1.00U)** |
| `2026-11-29` | Los Angeles Lakers @ Memphis Grizzlies | -8 | +4.5 | 51¢ / 50¢ | Grizzlies(50.0%, L, -1.00U) | Grizzlies(62.8%, L, -1.00U) | Grizzlies(50.9%, L, -1.00U) | **Grizzlies(52.6%, L, -1.00U)** |
| `2026-11-29` | Boston Celtics @ San Antonio Spurs | +21 | -3.5 | 50¢ / 51¢ | Celtics(50.0%, L, -1.00U) | Celtics(50.7%, L, -1.00U) | Celtics(51.5%, L, -1.00U) | **Celtics(51.4%, L, -1.00U)** |
| `2026-11-29` | Phoenix Suns @ Utah Jazz | +7 | +4.5 | 51¢ / 50¢ | Jazz(50.0%, W, +0.94U) | Jazz(53.0%, W, +0.94U) | Jazz(50.1%, W, +0.94U) | **Jazz(50.4%, W, +0.94U)** |
| `2026-11-29` | Orlando Magic @ Detroit Pistons | -7 | -3.5 | 50¢ / 51¢ | Pistons(50.0%, L, -1.00U) | Pistons(66.3%, L, -1.00U) | Pistons(52.6%, L, -1.00U) | **Pistons(54.3%, L, -1.00U)** |
| `2026-11-29` | Atlanta Hawks @ New York Knicks | -24 | -5.5 | 51¢ / 50¢ | Hawks(50.0%, W, +0.90U) | Hawks(55.8%, W, +0.90U) | Hawks(50.7%, W, +0.90U) | **Hawks(51.9%, W, +0.90U)** |
| `2026-11-29` | Denver Nuggets @ Toronto Raptors | +13 | +2.5 | 50¢ / 51¢ | Raptors(50.0%, W, +0.90U) | Raptors(50.4%, W, +0.90U) | Raptors(52.6%, W, +0.90U) | **Raptors(52.0%, W, +0.90U)** |
| `2026-11-29` | New Orleans Pelicans @ Portland Trail Blazers | +3 | -12.5 | 52¢ / 49¢ | Pelicans(50.0%, W, +0.87U) | Pelicans(56.7%, W, +0.87U) | Pelicans(51.6%, W, +0.87U) | **Pelicans(52.6%, W, +0.87U)** |
| `2026-11-29` | LA Clippers @ Golden State Warriors | +2 | -3.5 | 53¢ / 48¢ | Clippers(50.0%, W, +0.84U) | Clippers(55.6%, W, +0.84U) | Clippers(53.3%, W, +0.84U) | **Clippers(54.1%, W, +0.84U)** |
| `2026-11-29` | Minnesota Timberwolves @ Sacramento Kings | -18 | +9.5 | 51¢ / 50¢ | Timberwolves(50.0%, W, +0.90U) | Timberwolves(57.8%, W, +0.90U) | Kings(50.4%, L, -1.00U) | **Timberwolves(50.3%, W, +0.90U)** |
| `2026-11-30` | Washington Wizards @ Charlotte Hornets | +12 | -3.5 | 51¢ / 50¢ | Hornets(50.0%, W, +0.94U) | Hornets(52.4%, W, +0.94U) | Wizards(50.2%, L, -1.00U) | **Hornets(50.4%, W, +0.94U)** |
| `2026-11-30` | Denver Nuggets @ Detroit Pistons | +13 | -4.5 | 50¢ / 51¢ | Nuggets(50.0%, L, -1.00U) | Nuggets(60.2%, L, -1.00U) | Pistons(50.5%, W, +0.90U) | **Nuggets(51.5%, L, -1.00U)** |
| `2026-11-30` | Oklahoma City Thunder @ Brooklyn Nets | -8 | +9.5 | 48¢ / 53¢ | Nets(50.0%, W, +0.84U) | Nets(61.8%, W, +0.84U) | Nets(54.0%, W, +0.84U) | **Nets(54.8%, W, +0.84U)** |
| `2026-11-30` | Los Angeles Lakers @ Houston Rockets | +5 | -5.5 | 50¢ / 51¢ | Rockets(50.0%, L, -1.00U) | Rockets(51.6%, L, -1.00U) | Rockets(51.0%, L, -1.00U) | **Rockets(50.4%, L, -1.00U)** |
| `2026-11-30` | Boston Celtics @ Dallas Mavericks | -24 | +2.5 | 52¢ / 49¢ | Mavericks(50.0%, L, -1.00U) | Mavericks(56.6%, L, -1.00U) | Celtics(50.9%, W, +0.87U) | **Celtics(51.4%, W, +0.87U)** |
| `2026-11-30` | San Antonio Spurs @ Milwaukee Bucks | +7 | +8.5 | 48¢ / 53¢ | Bucks(50.0%, W, +0.84U) | Bucks(61.6%, W, +0.84U) | Bucks(53.3%, W, +0.84U) | **Bucks(53.1%, W, +0.84U)** |
| `2026-11-30` | New Orleans Pelicans @ Sacramento Kings | -8 | +1.5 | 52¢ / 49¢ | Pelicans(50.0%, W, +0.87U) | Pelicans(52.1%, W, +0.87U) | Kings(51.4%, L, -1.00U) | **Kings(52.2%, L, -1.00U)** |
| `2026-12-01` | Indiana Pacers @ Cleveland Cavaliers | -17 | -1.5 | 50¢ / 51¢ | Cavaliers(50.0%, L, -1.00U) | Cavaliers(68.0%, L, -1.00U) | Cavaliers(54.4%, L, -1.00U) | **Cavaliers(56.9%, L, -1.00U)** |
| `2026-12-01` | Memphis Grizzlies @ Philadelphia 76ers | +6 | -3.5 | 48¢ / 53¢ | Grizzlies(50.0%, L, -1.00U) | Grizzlies(58.8%, L, -1.00U) | Grizzlies(51.5%, L, -1.00U) | **Grizzlies(51.9%, L, -1.00U)** |
| `2026-12-01` | Atlanta Hawks @ Miami Heat | +5 | -3.5 | 53¢ / 48¢ | Hawks(50.0%, L, -1.00U) | Hawks(53.9%, L, -1.00U) | Hawks(51.2%, L, -1.00U) | **Hawks(51.5%, L, -1.00U)** |
| `2026-12-01` | New York Knicks @ Chicago Bulls | +6 | +8.5 | 49¢ / 52¢ | Bulls(50.0%, W, +0.87U) | Bulls(63.6%, W, +0.87U) | Bulls(52.5%, W, +0.87U) | **Bulls(54.3%, W, +0.87U)** |
| `2026-12-01` | Toronto Raptors @ Houston Rockets | +5 | -5.5 | 50¢ / 51¢ | Raptors(50.0%, W, +0.94U) | Raptors(55.4%, W, +0.94U) | Raptors(52.1%, W, +0.94U) | **Raptors(50.7%, W, +0.94U)** |
| `2026-12-01` | LA Clippers @ Phoenix Suns | -10 | -6.5 | 50¢ / 51¢ | Clippers(50.0%, W, +0.94U) | Clippers(53.7%, W, +0.94U) | Clippers(50.3%, W, +0.94U) | **Clippers(51.1%, W, +0.94U)** |
| `2026-12-01` | Utah Jazz @ Golden State Warriors | -4 | -4.5 | 51¢ / 50¢ | Jazz(50.0%, W, +0.90U) | Jazz(51.0%, W, +0.90U) | Jazz(52.7%, W, +0.90U) | **Jazz(52.5%, W, +0.90U)** |
| `2026-12-01` | Minnesota Timberwolves @ Portland Trail Blazers | -9 | -4.5 | 51¢ / 50¢ | Timberwolves(50.0%, W, +0.90U) | Timberwolves(62.7%, W, +0.90U) | Timberwolves(53.2%, W, +0.90U) | **Timberwolves(54.5%, W, +0.90U)** |
| `2026-12-02` | Memphis Grizzlies @ Detroit Pistons | +8 | -3.5 | 49¢ / 52¢ | Pistons(50.0%, W, +0.87U) | Pistons(61.1%, W, +0.87U) | Pistons(52.8%, W, +0.87U) | **Pistons(53.3%, W, +0.87U)** |
| `2026-12-02` | Denver Nuggets @ Philadelphia 76ers | +16 | +8.5 | 50¢ / 51¢ | 76ers(50.0%, W, +0.90U) | 76ers(54.0%, W, +0.90U) | Nuggets(53.5%, L, -1.00U) | **Nuggets(51.7%, L, -1.00U)** |
| `2026-12-02` | Charlotte Hornets @ Boston Celtics | +6 | -12.5 | 52¢ / 49¢ | Hornets(50.0%, W, +0.87U) | Hornets(50.4%, W, +0.87U) | Hornets(50.8%, W, +0.87U) | **Hornets(50.2%, W, +0.87U)** |
| `2026-12-02` | Orlando Magic @ Dallas Mavericks | -8 | -1.5 | 52¢ / 49¢ | Magic(50.0%, W, +0.87U) | Magic(52.0%, W, +0.87U) | Magic(52.0%, W, +0.87U) | **Magic(51.7%, W, +0.87U)** |
| `2026-12-02` | New York Knicks @ Milwaukee Bucks | +11 | +5.5 | 49¢ / 52¢ | Bucks(50.0%, W, +0.87U) | Bucks(51.2%, W, +0.87U) | Knicks(52.0%, L, -1.00U) | **Knicks(53.6%, L, -1.00U)** |
| `2026-12-02` | Los Angeles Lakers @ New Orleans Pelicans | -6 | +8.5 | 50¢ / 51¢ | Pelicans(50.0%, W, +0.90U) | Pelicans(53.4%, W, +0.90U) | Lakers(53.8%, L, -1.00U) | **Lakers(53.0%, L, -1.00U)** |
| `2026-12-02` | Brooklyn Nets @ Oklahoma City Thunder | -8 | -12.5 | 52¢ / 49¢ | Nets(50.0%, W, +0.87U) | Nets(59.8%, W, +0.87U) | Nets(53.6%, W, +0.87U) | **Nets(54.5%, W, +0.87U)** |
| `2026-12-02` | Indiana Pacers @ Atlanta Hawks | -8 | -6.5 | 53¢ / 48¢ | Pacers(50.0%, W, +0.84U) | Pacers(53.7%, W, +0.84U) | Pacers(51.7%, W, +0.84U) | **Pacers(52.0%, W, +0.84U)** |
| `2026-12-02` | Toronto Raptors @ San Antonio Spurs | +11 | -16.5 | 53¢ / 49¢ | Raptors(50.0%, W, +0.84U) | Raptors(58.2%, W, +0.84U) | Raptors(50.2%, W, +0.84U) | **Raptors(52.9%, W, +0.84U)** |
| `2026-12-02` | Sacramento Kings @ Phoenix Suns | +15 | -9.5 | 52¢ / 49¢ | Suns(50.0%, W, +0.98U) | Suns(53.9%, W, +0.98U) | Suns(51.6%, W, +0.98U) | **Suns(53.4%, W, +0.98U)** |
| `2026-12-02` | Minnesota Timberwolves @ LA Clippers | -2 | +3.5 | 53¢ / 48¢ | Timberwolves(50.0%, L, -1.00U) | Timberwolves(52.0%, L, -1.00U) | Clippers(51.2%, W, +1.02U) | **Clippers(51.6%, W, +1.02U)** |
| `2026-12-03` | Washington Wizards @ Miami Heat | +4 | -10.5 | 54¢ / 47¢ | Heat(50.0%, L, -1.00U) | Heat(50.7%, L, -1.00U) | Wizards(50.5%, W, +0.80U) | **Wizards(50.1%, W, +0.80U)** |
| `2026-12-03` | Cleveland Cavaliers @ Chicago Bulls | -12 | +4.5 | 49¢ / 52¢ | Bulls(50.0%, L, -1.00U) | Bulls(51.8%, L, -1.00U) | Cavaliers(51.9%, W, +0.98U) | **Cavaliers(51.3%, W, +0.98U)** |
| `2026-12-03` | Utah Jazz @ Portland Trail Blazers | +9 | -10.5 | 50¢ / 51¢ | Jazz(50.0%, W, +0.94U) | Jazz(53.3%, W, +0.94U) | Jazz(53.2%, W, +0.94U) | **Jazz(53.5%, W, +0.94U)** |
| `2026-12-04` | Philadelphia 76ers @ Atlanta Hawks | +9 | +1.5 | 49¢ / 52¢ | Hawks(50.0%, W, +0.87U) | Hawks(60.7%, W, +0.87U) | Hawks(50.9%, W, +0.87U) | **Hawks(52.5%, W, +0.87U)** |
| `2026-12-04` | San Antonio Spurs @ Dallas Mavericks | -7 | +8.5 | 53¢ / 48¢ | Mavericks(50.0%, W, +1.02U) | Mavericks(58.6%, W, +1.02U) | Mavericks(51.8%, W, +1.02U) | **Mavericks(52.7%, W, +1.02U)** |
| `2026-12-05` | Boston Celtics @ Detroit Pistons | -14 | +5.5 | 49¢ / 52¢ | Pistons(50.0%, L, -1.00U) | Pistons(69.7%, L, -1.00U) | Pistons(52.5%, L, -1.00U) | **Pistons(55.1%, L, -1.00U)** |
| `2026-12-05` | Memphis Grizzlies @ Portland Trail Blazers | -14 | -3.5 | 50¢ / 51¢ | Grizzlies(50.0%, W, +0.94U) | Grizzlies(54.8%, W, +0.94U) | Grizzlies(52.3%, W, +0.94U) | **Grizzlies(52.4%, W, +0.94U)** |
| `2026-12-06` | Phoenix Suns @ Houston Rockets | +11 | -9.5 | 50¢ / 51¢ | Suns(50.0%, L, -1.00U) | Suns(53.2%, L, -1.00U) | Rockets(51.1%, W, +0.90U) | **Rockets(50.7%, W, +0.90U)** |
| `2026-12-06` | Milwaukee Bucks @ Utah Jazz | +27 | -2.5 | 49¢ / 52¢ | Bucks(50.0%, L, -1.00U) | Bucks(54.2%, L, -1.00U) | Bucks(51.3%, L, -1.00U) | **Bucks(50.9%, L, -1.00U)** |
| `2026-12-06` | Orlando Magic @ Cleveland Cavaliers | -13 | -1.5 | 50¢ / 51¢ | Magic(50.0%, W, +0.94U) | Magic(53.2%, W, +0.94U) | Magic(52.4%, W, +0.94U) | **Magic(52.4%, W, +0.94U)** |
| `2026-12-06` | Washington Wizards @ New York Knicks | -3 | -9.5 | 51¢ / 50¢ | Knicks(50.0%, L, -1.00U) | Knicks(55.2%, L, -1.00U) | Wizards(51.2%, W, +0.90U) | **Wizards(50.3%, W, +0.90U)** |
| `2026-12-06` | LA Clippers @ Minnesota Timberwolves | +1 | -5.5 | 51¢ / 50¢ | Timberwolves(50.0%, L, -1.00U) | Timberwolves(58.5%, L, -1.00U) | Clippers(51.0%, W, +0.90U) | **Timberwolves(50.3%, L, -1.00U)** |
| `2026-12-06` | Los Angeles Lakers @ Oklahoma City Thunder | -4 | -1.5 | 51¢ / 50¢ | Lakers(50.0%, W, +0.90U) | Lakers(57.5%, W, +0.90U) | Lakers(52.4%, W, +0.90U) | **Lakers(53.0%, W, +0.90U)** |
| `2026-12-06` | Sacramento Kings @ Denver Nuggets | +13 | -14.5 | 50¢ / 51¢ | Nuggets(50.0%, L, -1.00U) | Nuggets(59.7%, L, -1.00U) | Nuggets(50.6%, L, -1.00U) | **Nuggets(51.8%, L, -1.00U)** |
| `2026-12-07` | Miami Heat @ Indiana Pacers | +28 | -3.5 | 49¢ / 52¢ | Heat(50.0%, L, -1.00U) | Heat(52.5%, L, -1.00U) | Pacers(51.6%, W, +0.87U) | **Pacers(51.5%, W, +0.87U)** |
| `2026-12-07` | Charlotte Hornets @ Toronto Raptors | +6 | -5.5 | 51¢ / 50¢ | Raptors(50.0%, W, +0.94U) | Raptors(53.1%, W, +0.94U) | Hornets(50.6%, L, -1.00U) | **Hornets(50.0%, L, -1.00U)** |
| `2026-12-07` | Brooklyn Nets @ Chicago Bulls | -27 | -1.5 | 51¢ / 50¢ | Bulls(50.0%, L, -1.00U) | Bulls(51.2%, L, -1.00U) | Nets(52.4%, W, +0.90U) | **Nets(51.6%, W, +0.90U)** |
| `2026-12-07` | Golden State Warriors @ New Orleans Pelicans | -1 | +2.5 | 52¢ / 49¢ | Pelicans(50.0%, W, +0.98U) | Pelicans(57.8%, W, +0.98U) | Pelicans(53.0%, W, +0.98U) | **Pelicans(54.1%, W, +0.98U)** |
| `2026-12-08` | Boston Celtics @ Atlanta Hawks | -14 | +5.5 | 48¢ / 53¢ | Hawks(50.0%, L, -1.00U) | Hawks(57.1%, L, -1.00U) | Celtics(51.0%, W, +1.02U) | **Hawks(50.0%, L, -1.00U)** |
| `2026-12-08` | San Antonio Spurs @ Memphis Grizzlies | -18 | +9.5 | 51¢ / 50¢ | Grizzlies(50.0%, L, -1.00U) | Grizzlies(62.9%, L, -1.00U) | Spurs(50.7%, W, +0.90U) | **Grizzlies(51.1%, L, -1.00U)** |
| `2026-12-10` | New York Knicks @ Charlotte Hornets | -11 | +4.5 | 49¢ / 52¢ | Hornets(50.0%, L, -1.00U) | Hornets(51.8%, L, -1.00U) | Hornets(50.1%, L, -1.00U) | **Hornets(50.7%, L, -1.00U)** |
| `2026-12-10` | Chicago Bulls @ Orlando Magic | -5 | -9.5 | 53¢ / 48¢ | Bulls(50.0%, W, +0.84U) | Bulls(51.1%, W, +0.84U) | Magic(51.8%, L, -1.00U) | **Magic(51.2%, L, -1.00U)** |
| `2026-12-10` | Indiana Pacers @ Washington Wizards | +1 | +5.5 | 51¢ / 51¢ | Wizards(50.0%, W, +0.90U) | Wizards(53.5%, W, +0.90U) | Pacers(51.6%, L, -1.00U) | **Pacers(51.1%, L, -1.00U)** |
| `2026-12-10` | Detroit Pistons @ Philadelphia 76ers | -17 | -4.5 | 51¢ / 50¢ | Pistons(50.0%, W, +0.90U) | Pistons(63.5%, W, +0.90U) | Pistons(52.7%, W, +0.90U) | **Pistons(53.9%, W, +0.90U)** |
| `2026-12-10` | New Orleans Pelicans @ Brooklyn Nets | +5 | +1.5 | 50¢ / 51¢ | Nets(50.0%, W, +0.90U) | Nets(63.4%, W, +0.90U) | Nets(52.6%, W, +0.90U) | **Nets(54.5%, W, +0.90U)** |
| `2026-12-10` | Cleveland Cavaliers @ Miami Heat | +50 | -2.5 | 52¢ / 49¢ | Cavaliers(50.0%, L, -1.00U) | Cavaliers(54.5%, L, -1.00U) | Cavaliers(52.1%, L, -1.00U) | **Cavaliers(52.3%, L, -1.00U)** |
| `2026-12-10` | Toronto Raptors @ Milwaukee Bucks | -11 | +7.5 | 49¢ / 52¢ | Bucks(50.0%, L, -1.00U) | Bucks(57.7%, L, -1.00U) | Raptors(52.3%, W, +0.98U) | **Raptors(50.9%, W, +0.98U)** |
| `2026-12-10` | Portland Trail Blazers @ Dallas Mavericks | +34 | -1.5 | 50¢ / 51¢ | Mavericks(50.0%, W, +0.90U) | Mavericks(50.7%, W, +0.90U) | Mavericks(52.6%, W, +0.90U) | **Mavericks(52.8%, W, +0.90U)** |
| `2026-12-10` | Oklahoma City Thunder @ Phoenix Suns | -19 | +3.5 | 51¢ / 50¢ | Suns(50.0%, L, -1.00U) | Suns(58.1%, L, -1.00U) | Suns(50.7%, L, -1.00U) | **Suns(52.2%, L, -1.00U)** |
| `2026-12-10` | Denver Nuggets @ Golden State Warriors | +25 | +1.5 | 52¢ / 49¢ | Nuggets(50.0%, L, -1.00U) | Nuggets(59.4%, L, -1.00U) | Nuggets(53.3%, L, -1.00U) | **Nuggets(54.5%, L, -1.00U)** |
| `2026-12-10` | Utah Jazz @ Los Angeles Lakers | -1 | -6.5 | 52¢ / 49¢ | Lakers(50.0%, L, -1.00U) | Lakers(56.6%, L, -1.00U) | Jazz(50.8%, W, +0.87U) | **Lakers(50.9%, L, -1.00U)** |
| `2026-12-10` | Minnesota Timberwolves @ Sacramento Kings | +3 | +10.5 | 51¢ / 50¢ | Timberwolves(50.0%, L, -1.00U) | Timberwolves(50.5%, L, -1.00U) | Kings(51.3%, W, +0.94U) | **Kings(51.4%, W, +0.94U)** |
| `2026-12-10` | Houston Rockets @ LA Clippers | -14 | +9.5 | 49¢ / 52¢ | Clippers(50.0%, L, -1.00U) | Clippers(59.6%, L, -1.00U) | Clippers(50.5%, L, -1.00U) | **Clippers(51.8%, L, -1.00U)** |
| `2026-12-11` | San Antonio Spurs @ Boston Celtics | +10 | +2.5 | 52¢ / 49¢ | Celtics(50.0%, W, +0.98U) | Celtics(64.1%, W, +0.98U) | Celtics(55.3%, W, +0.98U) | **Celtics(57.4%, W, +0.98U)** |
