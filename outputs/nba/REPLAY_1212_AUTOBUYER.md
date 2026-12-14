# NBA 2026-12-12 Auto-Buyer Replay (Exact Production & Cohort Rules)

- **ML Rule:** Pure probability side (`P >= 50%`, fav only), PM ask inside `[T-35m, T-3m]` (`lookahead=35m`), flat 1U, bought if `raw_edge in [min_saved_edge, 25%)` (`5.0%` old `v5`, **`1.5%` new `nba-ml-v13`**).
- **Spread Rule:** Scored on the **EXACT same contract lines** logged in [ledgers.db](file:///E:/model-prediction-runtime/ledgers/ledgers.db) (`v12` actual live auto-buyer lines & `[T-3m]` asks), Pure probability side (`P >= 50%`), **`[-0.25, 0.25)` no edge floor**, flat 1U (plus `raw >= 0%` check).

## 1. `12/12` Moneyline Auto-Buyer (`n=8`)

| Matchup | Score (Winner) | Old `v5` Fav Side (Buy `>=5%`?) | **New `nba-ml-v13` Fav Side (Buy `[1.5%,25%)`?)** |
|---|---|---|---|
| Milwaukee Bucks @ Memphis Grizzlies | 103-136 (**Grizzlies W**) | Grizzlies 73.0% @ 75¢ (raw -2.0%) [skip] → **W +0.31U** | **Grizzlies 72.5% @ 75¢ (raw -2.5%) [skip] → W +0.31U** |
| Charlotte Hornets @ Washington Wizards | 96-90 (**Hornets W**) | Wizards 54.7% @ 48¢ (raw +6.7%) [BUY] → **L -1.00U** | **Wizards 50.1% @ 48¢ (raw +2.1%) [**BUY**] → L -1.00U** |
| Orlando Magic @ Philadelphia 76ers | 118-100 (**Magic W**) | 76ers 60.2% @ 54¢ (raw +6.2%) [BUY] → **L -1.00U** | **Magic 51.9% @ 47¢ (raw +4.9%) [**BUY**] → W +1.06U** |
| Golden State Warriors @ Cleveland Cavaliers | 116-106 (**Warriors W**) | Cavaliers 52.9% @ 57¢ (raw -4.1%) [skip] → **L -1.00U** | **Cavaliers 61.6% @ 57¢ (raw +4.6%) [**BUY**] → L -1.00U** |
| New York Knicks @ Miami Heat | 98-104 (**Heat W**) | Heat 59.2% @ 53¢ (raw +6.2%) [BUY] → **W +0.84U** | **Heat 57.0% @ 53¢ (raw +4.0%) [**BUY**] → W +0.84U** |
| Minnesota Timberwolves @ Phoenix Suns | 131-119 (**Timberwolves W**) | Timberwolves 71.4% @ 51¢ (raw +20.4%) [BUY] → **W +0.90U** | **Timberwolves 53.3% @ 51¢ (raw +2.3%) [**BUY**] → W +0.90U** |
| Denver Nuggets @ Utah Jazz | 137-123 (**Nuggets W**) | Nuggets 58.6% @ 67¢ (raw -8.4%) [skip] → **W +0.46U** | **Nuggets 65.2% @ 67¢ (raw -1.8%) [skip] → W +0.46U** |
| Atlanta Hawks @ Portland Trail Blazers | 121-114 (**Hawks W**) | Blazers 57.4% @ 52¢ (raw +5.4%) [BUY] → **L -1.00U** | **Blazers 53.6% @ 52¢ (raw +1.6%) [**BUY**] → L -1.00U** |

- **`12/12` ML Auto-Buyer Totals:** Old `v5 [5%,25%)` buys: **2-3 (`-1.26U`, `-25.2%`)** (all-8 favs: 4-4 (`-1.48U`, `-18.5%`)) vs **New `nba-ml-v13 [1.5%,25%)` buys: 3-3 (`-0.20U`, `-3.3%`)** *(note: `5%` band had 0-0 (+0.00U); all-8 favs: 5-3 (`+0.58U`, `+7.2%`))*

## 2. `12/12` Spread Auto-Buyer — Same Exact Contract Lines (`n=8`, `[-0.25, 0.25)` no edge floor)

| Matchup | Score (ATS Winner at Live Line) | Logged Line (`A / H`) | Ask `T-3m` (`A/H`) | **Old `v12` Live Actual** | `v10_avail` (`[-25%,25%)`) | **New `nba-spread-v13` (`[-25%,25%)`)** | `v13` Raw >= 0%? |
|---|---|---|---|---|---|---|---|
| Milwaukee Bucks @ Memphis Grizzlies | 103-136 (`H+33` / **Grizzlies (-8.5)**) | +8.5 / -8.5 | 52¢ / 49¢ | Bucks (+8.5) (51.6%) → **L -1.03U** *(ledger -1.00U)* | Bucks (+8.5) (53.4%, L -1.00U) | **Bucks (+8.5) (51.8%, raw -0.2%, L -1.00U)** | skip |
| Charlotte Hornets @ Washington Wizards | 96-90 (`H-6` / **Hornets (-1.5)**) | -1.5 / +1.5 | 52¢ / 49¢ | Wizards (+1.5) (50.6%) → **L -1.04U** *(ledger -1.00U)* | Wizards (+1.5) (52.4%, L -1.00U) | **Wizards (+1.5) (50.1%, raw +1.1%, L -1.00U)** | YES |
| Orlando Magic @ Philadelphia 76ers | 118-100 (`H-18` / **Magic (+1.5)**) | +1.5 / -1.5 | 50¢ / 51¢ | 76ers (-1.5) (50.4%) → **L -0.76U** *(ledger -1.00U)* | Magic (+1.5) (57.0%, W +0.94U) | **Magic (+1.5) (53.8%, raw +3.8%, W +0.94U)** | YES |
| Golden State Warriors @ Cleveland Cavaliers | 116-106 (`H-10` / **Warriors (+3.5)**) | +3.5 / -3.5 | 52¢ / 49¢ | Warriors (+3.5) (51.1%) → **W +0.89U** *(ledger +0.93U)* | Cavaliers (-3.5) (53.6%, L -1.00U) | **Cavaliers (-3.5) (54.9%, raw +5.9%, L -1.00U)** | YES |
| New York Knicks @ Miami Heat | 98-104 (`H+6` / **Heat (-1.5)**) | +1.5 / -1.5 | 50¢ / 51¢ | Heat (-1.5) (50.9%) → **W +0.93U** *(ledger +0.93U)* | Heat (-1.5) (51.3%, W +0.90U) | **Knicks (+1.5) (50.2%, raw +0.2%, L -1.00U)** | YES |
| Minnesota Timberwolves @ Phoenix Suns | 131-119 (`H-12` / **Timberwolves (-1.5)**) | -1.5 / +1.5 | 48¢ / 53¢ | Suns (+1.5) (51.0%) → **L -1.03U** *(ledger -1.00U)* | Suns (+1.5) (54.1%, L -1.00U) | **Suns (+1.5) (52.3%, raw -0.7%, L -1.00U)** | skip |
| Denver Nuggets @ Utah Jazz | 137-123 (`H-14` / **Nuggets (-5.5)**) | -5.5 / +5.5 | 51¢ / 50¢ | Nuggets (-5.5) (51.2%) → **W +0.93U** *(ledger +0.93U)* | Nuggets (-5.5) (51.0%, W +0.90U) | **Nuggets (-5.5) (50.3%, raw -0.7%, W +0.90U)** | skip |
| Atlanta Hawks @ Portland Trail Blazers | 121-114 (`H-7` / **Hawks (+1.5)**) | +1.5 / -1.5 | 50¢ / 51¢ | Hawks (+1.5) (50.4%) → **W +0.97U** *(ledger +0.96U)* | Blazers (-1.5) (51.0%, L -1.00U) | **Hawks (+1.5) (50.5%, raw +0.5%, W +0.94U)** | YES |

- **`12/12` Spread Auto-Buyer Totals (`n=8`):** Live Actual `v12` **4-4 (`-0.15U` actual live fills; paper twin `+1.42U`; ledger hypothetical `-0.26U`)** | `v10_avail [-25%,25%)` **3-5 (`-2.25U`, `-28.1%`)** | **New `nba-spread-v13 [-25%,25%)` 3-5 (`-2.21U`, `-27.6%`)** | `nba-spread-v13` (`raw >= 0%`) **2-3 (`-1.12U`, `-22.3%`)**

## 3. Full `2026-27` S27 Under Exact Auto-Buyer Settings (`10/20 .. 12/11`, `n=295` ML / `n=308` Spread)

- **ML Auto-Buyer (`P >= 50%` fav + edge floor):** Old `v5 [5%,25%)` `45-45` (`-10.61U`, `-11.8%`) vs **`nba-ml-v13 [1.5%,25%)` `66-37` (`+5.96U`, `+5.8%`)** *(under old `5%`: `35-23`, `+3.39U`)*
- **Spread Auto-Buyer (`P >= 50%`, `[-0.25,0.25)` no floor):** Old `v12` `157-151` (`-12.78U`, `-4.2%`) | `v10_avail` `166-142` (`+8.16U`, `+2.7%`) | **`nba-spread-v13` `174-134` (`+24.08U`, `+7.8%`)** *(if `raw >= 0%`: `136-100`, **`+26.30U`**, **`+11.1%`**)*
