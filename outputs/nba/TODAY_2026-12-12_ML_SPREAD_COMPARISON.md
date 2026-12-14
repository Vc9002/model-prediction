# NBA 2026-12-12 Slate — Old vs New Model Comparison (ML & Spread)

Generated `2026-12-13T06:48:21.016277+00:00` | ML live champion routed `nba-ml-v13`: `True` | Paper ML floor `[1.5%, 25%)`
Percentages (`%`) and cents (`¢`) ONLY. Net edge/P&L includes `6% * p * (1 - p)` taker fee at rounded limit price.

## 1. Moneyline (`n=8`): Old `v5` (`nba-elo-trend-lr-v5`) vs New `nba-ml-v13`

| Matchup | Result (Winner) | Ask (A/H) | Old `v5` P(H) / Best-EV Pick | **New `nba-ml-v13` P(H) / Best-EV Pick** | Paper Buy (`[1.5%,25%)`) |
|---|---|---|---|---|---|
| Milwaukee Bucks @ Memphis Grizzlies | 103-136 (**Grizzlies W**) | 26¢ / 75¢ | 73.0% / Bucks @ 26¢ (net -0.2%, **L -1.00U**) | **72.5% / Bucks @ 26¢ (raw +1.5%, net +0.3%, **L -1.00U**)** | **NO** |
| Charlotte Hornets @ Washington Wizards | 96-90 (**Hornets W**) | 52¢ / 49¢ | 54.7% / Wizards @ 49¢ (net +4.2%, **L -1.00U**) | **49.5% / Wizards @ 49¢ (raw +0.5%, net -1.0%, **L -1.00U**)** | **NO** |
| Orlando Magic @ Philadelphia 76ers | 118-100 (**Magic W**) | 45¢ / 56¢ | 60.2% / 76ers @ 56¢ (net +2.7%, **L -1.00U**) | **49.3% / Magic @ 45¢ (raw +5.7%, net +4.2%, **W +1.15U**)** | **YES** |
| Golden State Warriors @ Cleveland Cavaliers | 116-106 (**Warriors W**) | 44¢ / 57¢ | 52.9% / Warriors @ 44¢ (net +1.6%, **W +1.20U**) | **61.1% / Cavaliers @ 57¢ (raw +4.1%, net +2.6%, **L -1.00U**)** | **YES (NEW band)** |
| New York Knicks @ Miami Heat | 98-104 (**Heat W**) | 45¢ / 56¢ | 59.2% / Heat @ 56¢ (net +1.7%, **W +0.74U**) | **58.2% / Heat @ 56¢ (raw +2.2%, net +0.7%, **W +0.74U**)** | **YES (NEW band)** |
| Minnesota Timberwolves @ Phoenix Suns | 131-119 (**Timberwolves W**) | 53¢ / 48¢ | 28.6% / Timberwolves @ 53¢ (net +16.9%, **W +0.84U**) | **44.2% / Timberwolves @ 53¢ (raw +2.8%, net +1.3%, **W +0.84U**)** | **YES (NEW band)** |
| Denver Nuggets @ Utah Jazz | 137-123 (**Nuggets W**) | 67¢ / 34¢ | 41.4% / Jazz @ 34¢ (net +6.1%, **L -1.00U**) | **33.4% / Nuggets @ 67¢ (raw -0.4%, net -1.7%, **W +0.46U**)** | **NO** |
| Atlanta Hawks @ Portland Trail Blazers | 121-114 (**Hawks W**) | 48¢ / 53¢ | 57.4% / Blazers @ 53¢ (net +2.9%, **L -1.00U**) | **53.6% / Blazers @ 53¢ (raw +0.6%, net -0.9%, **L -1.00U**)** | **NO** |

- **ML Totals (`8` settled):** Winner Accuracy `v5=4/8 (50.0%)` vs **`nba-ml-v13=6/8 (75.0%)`** | Best-EV: `v5` 3-5 (`-2.23U`, `-27.8%`) vs **`nba-ml-v13` 4-4 (`-0.81U`, `-10.1%`)** | Paper `[1.5%,25%)`: 3-1 (`+1.73U`, `+43.2%`)

## 2. Spread (`n=8`): Old `v12` (`nba-anchor-v12-spread`) vs `v10_avail` vs New `nba-spread-v13`

| Matchup | Result (H-A / ATS Winner) | Spread (A / H) | Ask (A/H) | Proj (`v10` / `v13`) | Old `v12` Side | `v10_avail` Side | **`nba-spread-v13` Side** | `ATS_Res` Side |
|---|---|---|---|---|---|---|---|---|
| Milwaukee Bucks @ Memphis Grizzlies | 103-136 (`H+33` / **Grizzlies (-8.5)**) | +8.5 / -8.5 | 52¢ / 49¢ | +7.3 / +7.5 | Bucks (+8.5) (51.6%, net -1.9%, **L -1.00U**) | Bucks (+8.5) (53.4%, net -0.1%, **L -1.00U**) | **Bucks (+8.5) (51.8%, raw -0.2%, net -1.7%, **L -1.00U**)** | Bucks (+8.5) (51.6%, net -1.9%, **L -1.00U**) |
| Charlotte Hornets @ Washington Wizards | 96-90 (`H-6` / **Hornets (-1.5)**) | -1.5 / +1.5 | 50¢ / 51¢ | -0.7 / -1.4 | Wizards (+1.5) (50.0%, net -2.5%, **L -1.00U**) | Wizards (+1.5) (52.4%, net -0.1%, **L -1.00U**) | **Hornets (-1.5) (49.9%, raw -0.1%, net -1.6%, **W +0.94U**)** | Hornets (-1.5) (51.1%, net -0.4%, **W +0.94U**) |
| Orlando Magic @ Philadelphia 76ers | 118-100 (`H-18` / **Magic (+2.5)**) | +2.5 / -2.5 | 51¢ / 50¢ | -0.9 / -1.1 | Magic (+2.5) (52.5%, net -0.0%, **W +0.90U**) | Magic (+2.5) (59.9%, net +7.4%, **W +0.90U**) | **Magic (+2.5) (54.6%, raw +3.6%, net +2.1%, **W +0.90U**)** | Magic (+2.5) (54.2%, net +1.7%, **W +0.90U**) |
| Golden State Warriors @ Cleveland Cavaliers | 116-106 (`H-10` / **Warriors (+2.5)**) | +2.5 / -2.5 | 49¢ / 52¢ | +4.7 / +5.0 | Cavaliers (-2.5) (51.8%, net -1.7%, **L -1.00U**) | Cavaliers (-2.5) (56.5%, net +3.0%, **L -1.00U**) | **Cavaliers (-2.5) (55.8%, raw +3.8%, net +2.3%, **L -1.00U**)** | Cavaliers (-2.5) (55.3%, net +1.8%, **L -1.00U**) |
| New York Knicks @ Miami Heat | 98-104 (`H+6` / **Heat (-2.5)**) | +2.5 / -2.5 | 51¢ / 51¢ | +1.9 / +1.7 | Knicks (+2.5) (52.9%, net +0.4%, **L -1.00U**) | Knicks (+2.5) (51.7%, net -0.8%, **L -1.00U**) | **Knicks (+2.5) (51.1%, raw +0.1%, net -1.4%, **L -1.00U**)** | Knicks (+2.5) (51.6%, net -0.9%, **L -1.00U**) |
| Minnesota Timberwolves @ Phoenix Suns | 131-119 (`H-12` / **Timberwolves (-1.5)**) | -1.5 / +1.5 | 51¢ / 50¢ | -0.1 / -0.1 | Suns (+1.5) (51.7%, net +0.2%, **L -1.00U**) | Suns (+1.5) (54.1%, net +2.6%, **L -1.00U**) | **Suns (+1.5) (52.3%, raw +2.3%, net +0.8%, **L -1.00U**)** | Suns (+1.5) (51.8%, net +0.3%, **L -1.00U**) |
| Denver Nuggets @ Utah Jazz | 137-123 (`H-14` / **Nuggets (-6.5)**) | -6.5 / +6.5 | 49¢ / 52¢ | -5.8 / -5.5 | Jazz (+6.5) (51.7%, net -1.8%, **L -1.00U**) | Jazz (+6.5) (52.0%, net -1.5%, **L -1.00U**) | **Nuggets (-6.5) (49.4%, raw +0.4%, net -1.1%, **W +0.98U**)** | Nuggets (-6.5) (49.8%, net -0.7%, **W +0.98U**) |
| Atlanta Hawks @ Portland Trail Blazers | 121-114 (`H-7` / **Hawks (+1.5)**) | +1.5 / -1.5 | 51¢ / 50¢ | +1.9 / +1.2 | Hawks (+1.5) (50.4%, net -2.1%, **W +0.90U**) | Blazers (-1.5) (51.0%, net -0.5%, **L -1.00U**) | **Hawks (+1.5) (50.5%, raw -0.5%, net -2.0%, **W +0.90U**)** | Hawks (+1.5) (50.8%, net -1.7%, **W +0.90U**) |

- **Spread Totals (`8` settled):** `v12` 2-6 (`-4.19U`, `-52.4%`) | `v10_avail` 1-7 (`-6.10U`, `-76.2%`) | **`nba-spread-v13` 4-4 (`-0.27U`, `-3.4%`)** | `ATS_Res_Ridge` 4-4 (`-0.27U`, `-3.4%`)
