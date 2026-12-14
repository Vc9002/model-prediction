# NCAAB Today's Pure Event Probability Comparison (`2026-12-13` ET — Strictly `>50%` Side Only, Zero Edge-Chasing)

- **Completed Games Matched on `2026-12-13` ET:** `27` (unresolved: `0`).
- **Strict Same-Game Intersections:** Spread = **`27`**, Moneyline = **`27`**, Total = **`27`**.
- **Selection Rule:** On every game, each model strictly picks its **`>50%` event side** (`max(P_side) > 50%`). **Zero `<50%` cheap-ask flips.** Ask columns show real Polymarket ask P&L **only on that `>50%` side** (`All >50%` vs `>50% & ask < P_side`). Percentages only.

## 1. Spread Pure `>50%` Event Probability (`N = 27` Games)

| Model | RMSE | LogLoss | Brier | Avg Conf | All `>50%` Hit% | All `>50%` Ask | `>50% & ask<P` | `>=51%` | `>=52%` | `>=53%` | `>=55%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ncaab-spread-v8` | 13.5569 | 0.76511 | 0.28493 | 57.4% | 37.04% (`10/27`) | `10-17` (37.0%, `-7.61u`) | `9-17` (34.6%, `-8.49u`) | `9-16` (36.0%) | `8-15` (34.8%) | `7-11` (38.9%) | `5-10` (33.3%) |
| `ncaab-spread-v10` | 12.7566 | 0.69644 | 0.25164 | 51.1% | 55.56% (`15/27`) | `15-12` (55.6%, `+2.16u`) | `7-7` (50.0%, `-0.12u`) | `5-8` (38.5%) | `0-3` (0.0%) | 0-0 | 0-0 |
| `ncaab-spread-v11` | 12.7691 | 0.69890 | 0.25288 | 51.5% | 37.04% (`10/27`) | `10-17` (37.0%, `-7.42u`) | `8-12` (40.0%, `-4.27u`) | `7-10` (41.2%) | `3-3` (50.0%) | `1-1` (50.0%) | 0-0 |
| `ncaab-spread-v12` | 12.7894 | 0.69943 | 0.25314 | 51.5% | 40.74% (`11/27`) | `11-16` (40.7%, `-5.50u`) | `8-12` (40.0%, `-4.27u`) | `7-12` (36.8%) | `3-4` (42.9%) | `0-1` (0.0%) | 0-0 |
| `ncaab-spread-v13` | 12.7342 | 0.69147 | 0.24916 | 51.9% | 48.15% (`13/27`) | `13-14` (48.1%, `-1.35u`) | `9-11` (45.0%, `-2.04u`) | `11-9` (55.0%) | `5-5` (50.0%) | `3-2` (60.0%) | 0-0 |
| `ncaab-spread-v13-raw` | 13.1151 | 0.71186 | 0.25924 | 54.2% | 51.85% (`14/27`) | `14-13` (51.9%, `+0.32u`) | `12-11` (52.2%, `+0.55u`) | `13-11` (54.2%) | `10-11` (47.6%) | `7-11` (38.9%) | `3-7` (30.0%) |

### Spread Pure `>50%` Pairwise Disagreements

| Row \ Col | `v8` | `v10` | `v11` | `v12` | `v13` | `v13-raw` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ncaab-spread-v8` (SP) | — | `2-7` (22.2%) | `6-6` (50.0%) | `6-7` (46.2%) | `7-10` (41.2%) | `2-6` (25.0%) |
| `ncaab-spread-v10` (SP) | `7-2` (77.8%) | — | `6-1` (85.7%) | `5-1` (83.3%) | `6-4` (60.0%) | `2-1` (66.7%) |
| `ncaab-spread-v11` (SP) | `6-6` (50.0%) | `1-6` (14.3%) | — | `0-1` (0.0%) | `2-5` (28.6%) | `3-7` (30.0%) |
| `ncaab-spread-v12` (SP) | `7-6` (53.8%) | `1-5` (16.7%) | `1-0` (100.0%) | — | `2-4` (33.3%) | `3-6` (33.3%) |
| `ncaab-spread-v13` (SP) | `10-7` (58.8%) | `4-6` (40.0%) | `5-2` (71.4%) | `4-2` (66.7%) | — | `5-6` (45.5%) |
| `ncaab-spread-v13-raw` (SP) | `6-2` (75.0%) | `1-2` (33.3%) | `7-3` (70.0%) | `6-3` (66.7%) | `6-5` (54.5%) | — |

## 2. Moneyline Pure `>50%` Event Probability (`N = 27` Games; `24` Polymarket Quoted)

| Model | Raw RMSE | LogLoss | Brier | Avg Conf | All `>50%` Hit% | All `>50%` Ask | `>50% & ask<P` | `>=55%` | `>=60%` | `>=65%` | `>=70%` | `>=80%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ncaab-spread-v8` | 13.5569 | 0.44188 | 0.15311 | 78.4% | 74.07% (`20/27`) | `17-7` (70.8%, `-1.55u`) | `9-4` (69.2%, `-0.05u`) | `18-7` (72.0%) | `18-4` (81.8%) | `17-3` (85.0%) | `16-2` (88.9%) | `12-1` (92.3%) |
| `ncaab-spread-v10` | 13.0720 | 0.45978 | 0.16148 | 78.7% | 70.37% (`19/27`) | `16-8` (66.7%, `-3.51u`) | `11-6` (64.7%, `-2.88u`) | `18-6` (75.0%) | `17-5` (77.3%) | `17-4` (81.0%) | `14-2` (87.5%) | `12-1` (92.3%) |
| `ncaab-spread-v11` | 13.2252 | 0.46039 | 0.16162 | 78.2% | 70.37% (`19/27`) | `16-8` (66.7%, `-3.51u`) | `9-4` (69.2%, `-1.00u`) | `18-6` (75.0%) | `17-6` (73.9%) | `16-3` (84.2%) | `14-1` (93.3%) | `12-1` (92.3%) |
| `ncaab-spread-v12` | 13.1673 | 0.46151 | 0.16213 | 78.4% | 70.37% (`19/27`) | `16-8` (66.7%, `-3.51u`) | `9-4` (69.2%, `-1.00u`) | `18-6` (75.0%) | `17-6` (73.9%) | `16-3` (84.2%) | `14-2` (87.5%) | `12-1` (92.3%) |
| `ncaab-spread-v13` | 13.1151 | 0.45732 | 0.15915 | 78.0% | 74.07% (`20/27`) | `17-7` (70.8%, `-1.55u`) | `10-3` (76.9%, `+0.68u`) | `19-6` (76.0%) | `17-5` (77.3%) | `16-3` (84.2%) | `14-1` (93.3%) | `12-1` (92.3%) |
| `ncaab-moneyline-v13` | 13.1509 | 0.46169 | 0.16081 | 78.6% | 74.07% (`20/27`) | `17-7` (70.8%, `-1.55u`) | `12-3` (80.0%, `+0.72u`) | `19-6` (76.0%) | `17-5` (77.3%) | `16-3` (84.2%) | `13-2` (86.7%) | `12-1` (92.3%) |

### Moneyline Pure `>50%` Pairwise Disagreements

| Row \ Col | `v8` | `v10` | `v11` | `v12` | `v13` | `ml-v13` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ncaab-spread-v8` (ML) | — | `1-0` (100.0%) | `1-0` (100.0%) | `1-0` (100.0%) | `0-0` | `0-0` |
| `ncaab-spread-v10` (ML) | `0-1` (0.0%) | — | `0-0` | `0-0` | `0-1` (0.0%) | `0-1` (0.0%) |
| `ncaab-spread-v11` (ML) | `0-1` (0.0%) | `0-0` | — | `0-0` | `0-1` (0.0%) | `0-1` (0.0%) |
| `ncaab-spread-v12` (ML) | `0-1` (0.0%) | `0-0` | `0-0` | — | `0-1` (0.0%) | `0-1` (0.0%) |
| `ncaab-spread-v13` (ML) | `0-0` | `1-0` (100.0%) | `1-0` (100.0%) | `1-0` (100.0%) | — | `0-0` |
| `ncaab-moneyline-v13` (ML) | `0-0` | `1-0` (100.0%) | `1-0` (100.0%) | `1-0` (100.0%) | `0-0` | — |

## 3. Total Pure `>50%` Event Probability (`N = 27` Games)

| Model | RMSE | LogLoss | Brier | Avg Conf | All `>50%` Hit% | All `>50%` Ask | `>50% & ask<P` | `>=51%` | `>=52%` | `>=53%` | `>=55%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ncaab-total-v6` | 18.5599 | 0.71949 | 0.26297 | 57.8% | 44.44% (`12/27`) | `12-15` (44.4%, `-3.64u`) | `10-15` (40.0%, `-5.25u`) | `11-13` (45.8%) | `10-12` (45.5%) | `10-12` (45.5%) | `8-10` (44.4%) |
| `ncaab-total-v10` | 18.7200 | 0.69441 | 0.25064 | 51.6% | 40.74% (`11/27`) | `11-16` (40.7%, `-5.69u`) | `7-12` (36.8%, `-5.10u`) | `7-12` (36.8%) | `5-2` (71.4%) | `3-0` (100.0%) | 0-0 |
| `ncaab-total-v11` | 18.6199 | 0.69383 | 0.25034 | 51.4% | 51.85% (`14/27`) | `14-13` (51.9%, `+0.06u`) | `5-9` (35.7%, `-3.87u`) | `8-6` (57.1%) | `3-4` (42.9%) | `0-2` (0.0%) | 0-0 |
| `ncaab-total-v12` | 18.5881 | 0.69623 | 0.25154 | 50.9% | 59.26% (`16/27`) | `16-11` (59.3%, `+4.10u`) | `6-8` (42.9%, `-1.79u`) | `4-5` (44.4%) | `0-2` (0.0%) | `0-1` (0.0%) | 0-0 |
| `ncaab-total-v13` | 18.6421 | 0.69773 | 0.25228 | 51.0% | 51.85% (`14/27`) | `14-13` (51.9%, `+0.36u`) | `5-11` (31.2%, `-5.75u`) | `3-7` (30.0%) | `1-3` (25.0%) | `0-2` (0.0%) | 0-0 |
| `ncaab-total-v13-raw` | 19.7896 | 0.68699 | 0.24665 | 56.9% | 59.26% (`16/27`) | `16-11` (59.3%, `+4.15u`) | `13-11` (54.2%, `+1.72u`) | `15-11` (57.7%) | `14-10` (58.3%) | `12-6` (66.7%) | `10-6` (62.5%) |

### Total Pure `>50%` Pairwise Disagreements

| Row \ Col | `v6` | `v10` | `v11` | `v12` | `v13` | `v13-raw` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ncaab-total-v6` (TOT) | — | `4-3` (57.1%) | `5-7` (41.7%) | `2-6` (25.0%) | `2-4` (33.3%) | `6-10` (37.5%) |
| `ncaab-total-v10` (TOT) | `3-4` (42.9%) | — | `3-6` (33.3%) | `3-8` (27.3%) | `3-6` (33.3%) | `2-7` (22.2%) |
| `ncaab-total-v11` (TOT) | `7-5` (58.3%) | `6-3` (66.7%) | — | `4-6` (40.0%) | `4-4` (50.0%) | `6-8` (42.9%) |
| `ncaab-total-v12` (TOT) | `6-2` (75.0%) | `8-3` (72.7%) | `6-4` (60.0%) | — | `2-0` (100.0%) | `7-7` (50.0%) |
| `ncaab-total-v13` (TOT) | `4-2` (66.7%) | `6-3` (66.7%) | `4-4` (50.0%) | `0-2` (0.0%) | — | `6-8` (42.9%) |
| `ncaab-total-v13-raw` (TOT) | `10-6` (62.5%) | `7-2` (77.8%) | `8-6` (57.1%) | `7-7` (50.0%) | `8-6` (57.1%) | — |

## 4. Game-by-Game Pure `>50%` Picks — Spread (`N = 27`)

| Matchup (Away @ Home) | Score | Line | Actual | Ask (A/H) | `v8` | `v10` | `v11` | `v12` | `v13` | `v13-raw` |
| :--- | :---: | :---: | :---: | :---: | --- | --- | --- | --- | --- | --- |
| Alcorn State Braves @ Florida Gulf Coast Eagles | `76-87` | `+19.5` | **A** | 52%/50% | H 62.0% L [ask<P] | H 52.6% L [ask<P] | H 51.3% L [ask<P] | H 51.3% L [ask<P] | H 52.0% L [ask<P] | H 59.5% L [ask<P] |
| Western Carolina Catamounts @ Virginia Cavaliers | `54-92` | `+27.5` | **H** | 56%/45% | A 59.5% L [ask<P] | A 50.9% L [ask>=P] | A 50.4% L [ask>=P] | A 50.3% L [ask>=P] | H 51.5% W [ask<P] | A 53.2% L [ask>=P] |
| East Carolina Pirates @ App State Mountaineers | `62-89` | `+5.5` | **H** | 51%/50% | H 62.4% W [ask<P] | H 51.3% W [ask<P] | A 50.8% L [ask>=P] | A 51.0% L [ask<P] | A 51.7% L [ask<P] | H 52.3% W [ask<P] |
| Navy Midshipmen @ West Florida Argonauts | `76-73` | `+4.5` | **A** | 50%/51% | H 52.6% L [ask<P] | A 50.2% W [ask<P] | A 51.8% W [ask<P] | A 52.0% W [ask<P] | A 51.3% W [ask<P] | A 53.1% W [ask<P] |
| Radford Highlanders @ Virginia Tech Hokies | `48-86` | `+19.5` | **H** | 51%/50% | A 58.9% L [ask<P] | H 50.5% W [ask<P] | H 51.2% W [ask<P] | H 51.0% W [ask<P] | H 52.8% W [ask<P] | H 52.3% W [ask<P] |
| USC Trojans @ Texas Tech Red Raiders | `69-63` | `+6.5` | **A** | 52%/49% | A 62.3% W [ask<P] | A 50.8% W [ask>=P] | H 51.7% L [ask<P] | H 51.6% L [ask<P] | H 51.9% L [ask<P] | A 56.3% W [ask<P] |
| Alabama A&M Bulldogs @ Georgia Bulldogs | `56-92` | `+29.5` | **H** | 49%/52% | A 65.5% L [ask<P] | H 50.4% W [ask>=P] | H 52.6% W [ask<P] | H 52.2% W [ask<P] | H 54.5% W [ask<P] | A 50.5% L [ask<P] |
| American University Eagles @ Maryland Eastern Shore Hawks | `75-42` | `-13.5` | **A** | 47%/54% | H 68.0% L [ask<P] | H 52.1% L [ask>=P] | H 51.5% L [ask>=P] | H 51.5% L [ask>=P] | H 51.4% L [ask>=P] | H 59.5% L [ask<P] |
| Monmouth Hawks @ Robert Morris Colonials | `57-76` | `-1.5` | **H** | 49%/52% | A 50.5% L [ask<P] | A 50.7% L [ask<P] | A 51.7% L [ask<P] | A 52.2% L [ask<P] | A 52.3% L [ask<P] | A 55.4% L [ask<P] |
| Coppin State Eagles @ West Virginia Mountaineers | `47-89` | `+37.5` | **H** | 49%/52% | A 52.0% L [ask<P] | H 51.5% W [ask>=P] | A 50.4% L [ask<P] | H 50.1% W [ask>=P] | H 51.9% W [ask>=P] | H 52.6% W [ask<P] |
| LSU New Orleans Privateers @ Grambling Tigers | `80-81` | `+4.5` | **A** | 48%/54% | H 54.1% L [ask<P] | H 50.5% L [ask>=P] | H 51.5% L [ask>=P] | H 51.5% L [ask>=P] | H 50.3% L [ask>=P] | A 50.5% W [ask<P] |
| Abilene Christian Wildcats @ Utah Utes | `96-100` | `+12.5` | **A** | 53%/49% | A 50.8% W [ask>=P] | H 51.6% L [ask<P] | H 50.9% L [ask<P] | H 50.9% L [ask<P] | H 52.3% L [ask<P] | H 53.9% L [ask<P] |
| LSU Tigers @ Houston Cougars | `76-63` | `+10.5` | **A** | 49%/52% | A 52.3% W [ask<P] | H 51.1% L [ask>=P] | H 52.2% L [ask<P] | H 52.3% L [ask<P] | H 52.9% L [ask<P] | H 56.3% L [ask<P] |
| Lipscomb Bisons @ Eastern Kentucky Colonels | `103-105` | `-1.5` | **H** | 48%/53% | H 58.8% W [ask<P] | H 51.0% W [ask>=P] | H 50.9% W [ask>=P] | H 51.2% W [ask>=P] | H 53.1% W [ask<P] | H 58.6% W [ask<P] |
| Alabama State Hornets @ Auburn Tigers | `44-88` | `+36.5` | **H** | 52%/49% | A 59.2% L [ask<P] | A 50.1% L [ask>=P] | A 51.6% L [ask>=P] | A 51.7% L [ask>=P] | H 51.4% W [ask<P] | A 50.9% L [ask>=P] |
| Northeastern Huskies @ Vermont Catamounts | `76-69` | `+3.5` | **A** | 51%/50% | A 57.9% W [ask<P] | A 50.5% W [ask>=P] | A 50.7% W [ask>=P] | A 51.0% W [ask>=P] | H 50.3% L [ask<P] | A 54.8% W [ask<P] |
| Drexel Dragons @ NJIT Highlanders | `62-50` | `-3.5` | **A** | 53%/48% | A 60.4% W [ask<P] | A 50.9% W [ask>=P] | H 52.5% L [ask<P] | H 52.4% L [ask<P] | H 53.3% L [ask<P] | A 51.3% W [ask>=P] |
| Eastern Washington Eagles @ Portland Pilots | `89-72` | `+3.5` | **A** | 52%/50% | H 63.2% L [ask<P] | H 51.4% L [ask<P] | A 53.3% W [ask<P] | A 53.0% W [ask<P] | A 51.9% W [ask>=P] | H 56.5% L [ask<P] |
| Texas State Bobcats @ North Texas Mean Green | `83-73` | `-3.5` | **A** | 53%/48% | A 53.4% W [ask<P] | A 50.8% W [ask>=P] | H 51.2% L [ask<P] | H 51.1% L [ask<P] | H 50.4% L [ask<P] | A 53.0% W [ask<P] |
| Central Connecticut Blue Devils @ Loyola Maryland Greyhounds | `53-69` | `-2.5` | **H** | 50%/51% | H 53.7% W [ask<P] | H 51.2% W [ask<P] | H 51.5% W [ask<P] | H 51.1% W [ask<P] | H 52.3% W [ask<P] | H 56.0% W [ask<P] |
| North Dakota State Bison @ Illinois State Redbirds | `73-94` | `+13.5` | **H** | 48%/53% | A 52.6% L [ask<P] | H 50.3% W [ask>=P] | A 50.4% L [ask<P] | A 50.7% L [ask<P] | H 50.1% W [ask>=P] | H 51.0% W [ask>=P] |
| UT Arlington Mavericks @ Arkansas Razorbacks | `71-101` | `+24.5` | **H** | 50%/51% | A 62.6% L [ask<P] | A 51.6% L [ask<P] | A 50.9% L [ask<P] | A 51.4% L [ask<P] | H 51.0% W [ask>=P] | A 53.4% L [ask<P] |
| Le Moyne Dolphins @ Fairfield Stags | `63-75` | `+6.5` | **H** | 51%/50% | A 51.3% L [ask<P] | H 50.1% W [ask<P] | H 50.6% W [ask<P] | H 50.8% W [ask<P] | A 51.0% L [ask>=P] | A 53.3% L [ask<P] |
| Pepperdine Waves @ Sacramento State Hornets | `76-63` | `-3.5` | **A** | 52%/49% | H 52.3% L [ask<P] | H 52.3% L [ask<P] | H 53.5% L [ask<P] | H 53.2% L [ask<P] | H 53.6% L [ask<P] | H 57.6% L [ask<P] |
| North Carolina Central Eagles @ Iowa State Cyclones | `42-93` | `+39.5` | **H** | 50%/51% | A 62.4% L [ask<P] | H 51.5% W [ask<P] | H 51.0% W [ask<P] | H 51.5% W [ask<P] | H 54.0% W [ask<P] | H 51.9% W [ask<P] |
| McNeese Cowboys @ Loyola Marymount Lions | `75-56` | `-3.5` | **A** | 53%/48% | H 59.6% L [ask<P] | H 51.4% L [ask<P] | H 50.7% L [ask<P] | H 50.7% L [ask<P] | H 50.1% L [ask<P] | H 55.3% L [ask<P] |
| UCLA Bruins @ Washington Huskies | `91-78` | `-9.5` | **A** | 51%/50% | A 51.7% W [ask<P] | A 51.3% W [ask<P] | A 52.5% W [ask<P] | A 52.3% W [ask<P] | A 51.3% W [ask<P] | A 53.3% W [ask<P] |

## 5. Game-by-Game Pure `>50%` Picks — Moneyline (`N = 27`)

| Matchup (Away @ Home) | Score | Winner | Ask (A/H) | `v8` | `v10` | `v11` | `v12` | `v13` | `ml-v13` |
| :--- | :---: | :---: | :---: | --- | --- | --- | --- | --- | --- |
| Alcorn State Braves @ Florida Gulf Coast Eagles | `76-87` | **H** | 4%/97% | H 98.1% W [ask<P] | H 98.0% W [ask<P] | H 98.0% W [ask<P] | H 98.0% W [ask<P] | H 97.6% W [ask<P] | H 98.0% W [ask<P] |
| Western Carolina Catamounts @ Virginia Cavaliers | `54-92` | **H** | 2%/99% | H 98.7% W [ask>=P] | H 99.0% W [ask<P] | H 98.9% W [ask>=P] | H 98.9% W [ask>=P] | H 99.0% W [ask>=P] | H 99.2% W [ask<P] |
| East Carolina Pirates @ App State Mountaineers | `62-89` | **H** | 33%/68% | H 80.4% W [ask<P] | H 75.4% W [ask<P] | H 75.2% W [ask<P] | H 75.5% W [ask<P] | H 72.1% W [ask<P] | H 73.4% W [ask<P] |
| Navy Midshipmen @ West Florida Argonauts | `76-73` | **A** | 35%/66% | H 69.4% L [ask<P] | H 66.2% L [ask<P] | H 64.1% L [ask>=P] | H 64.0% L [ask>=P] | H 63.7% L [ask>=P] | H 64.2% L [ask>=P] |
| Radford Highlanders @ Virginia Tech Hokies | `48-86` | **H** | 4%/97% | H 94.5% W [ask>=P] | H 96.7% W [ask>=P] | H 96.2% W [ask>=P] | H 96.4% W [ask>=P] | H 96.6% W [ask>=P] | H 97.1% W [ask<P] |
| USC Trojans @ Texas Tech Red Raiders | `69-63` | **A** | 30%/71% | H 62.3% L [ask>=P] | H 70.4% L [ask>=P] | H 69.2% L [ask>=P] | H 70.3% L [ask>=P] | H 67.7% L [ask>=P] | H 69.5% L [ask>=P] |
| Alabama A&M Bulldogs @ Georgia Bulldogs | `56-92` | **H** | 2%/99% | H 98.8% W [ask>=P] | H 99.5% W [ask<P] | H 99.4% W [ask<P] | H 99.5% W [ask<P] | H 99.4% W [ask<P] | H 99.5% W [ask<P] |
| American University Eagles @ Maryland Eastern Shore Hawks | `75-42` | **A** | 89%/12% | A 79.7% W [ask>=P] | A 85.3% W [ask>=P] | A 85.1% W [ask>=P] | A 85.5% W [ask>=P] | A 84.8% W [ask>=P] | A 86.0% W [ask>=P] |
| Monmouth Hawks @ Robert Morris Colonials | `57-76` | **H** | 52%/49% | A 56.4% L [ask<P] | A 59.3% L [ask<P] | A 60.2% L [ask<P] | A 60.8% L [ask<P] | A 61.2% L [ask<P] | A 62.7% L [ask<P] |
| Coppin State Eagles @ West Virginia Mountaineers | `47-89` | **H** | — | H 99.9% W | H 99.9% W | H 99.9% W | H 99.9% W | H 99.9% W | H 99.9% W |
| LSU New Orleans Privateers @ Grambling Tigers | `80-81` | **H** | 35%/66% | H 70.7% W [ask<P] | H 69.1% W [ask<P] | H 69.4% W [ask<P] | H 68.2% W [ask<P] | H 66.2% W [ask<P] | H 67.0% W [ask<P] |
| Abilene Christian Wildcats @ Utah Utes | `96-100` | **H** | 14%/87% | H 88.0% W [ask<P] | H 91.3% W [ask<P] | H 90.0% W [ask<P] | H 90.3% W [ask<P] | H 89.7% W [ask<P] | H 90.5% W [ask<P] |
| LSU Tigers @ Houston Cougars | `76-63` | **A** | 17%/84% | H 83.0% L [ask>=P] | H 87.1% L [ask<P] | H 86.8% L [ask<P] | H 87.0% L [ask<P] | H 87.4% L [ask<P] | H 88.6% L [ask<P] |
| Lipscomb Bisons @ Eastern Kentucky Colonels | `103-105` | **H** | 51%/51% | H 53.3% W [ask<P] | A 51.1% L [ask<P] | A 51.5% L [ask<P] | A 52.1% L [ask<P] | H 53.3% W [ask<P] | H 54.7% W [ask<P] |
| Alabama State Hornets @ Auburn Tigers | `44-88` | **H** | — | H 99.8% W | H 99.9% W | H 99.9% W | H 99.9% W | H 99.9% W | H 99.9% W |
| Northeastern Huskies @ Vermont Catamounts | `76-69` | **A** | 40%/61% | H 55.5% L [ask>=P] | H 61.1% L [ask<P] | H 60.0% L [ask>=P] | H 60.2% L [ask>=P] | H 58.4% L [ask>=P] | H 58.9% L [ask>=P] |
| Drexel Dragons @ NJIT Highlanders | `62-50` | **A** | 62%/39% | A 73.0% W [ask<P] | A 67.4% W [ask<P] | A 66.3% W [ask<P] | A 66.3% W [ask<P] | A 64.4% W [ask<P] | A 64.1% W [ask<P] |
| Eastern Washington Eagles @ Portland Pilots | `89-72` | **A** | 41%/60% | H 75.4% L [ask<P] | H 69.3% L [ask<P] | H 68.8% L [ask<P] | H 68.5% L [ask<P] | H 69.3% L [ask<P] | H 70.1% L [ask<P] |
| Texas State Bobcats @ North Texas Mean Green | `83-73` | **A** | 63%/38% | A 66.7% W [ask<P] | A 67.0% W [ask<P] | A 64.4% W [ask<P] | A 64.8% W [ask<P] | A 66.1% W [ask<P] | A 66.9% W [ask<P] |
| Central Connecticut Blue Devils @ Loyola Maryland Greyhounds | `53-69` | **H** | 55%/46% | A 56.0% L [ask<P] | A 53.9% L [ask>=P] | A 54.7% L [ask>=P] | A 54.9% L [ask>=P] | A 53.4% L [ask>=P] | A 53.7% L [ask>=P] |
| North Dakota State Bison @ Illinois State Redbirds | `73-94` | **H** | 11%/90% | H 88.9% W [ask>=P] | H 90.4% W [ask<P] | H 89.3% W [ask>=P] | H 89.3% W [ask>=P] | H 90.0% W [ask<P] | H 90.7% W [ask<P] |
| UT Arlington Mavericks @ Arkansas Razorbacks | `71-101` | **H** | 2%/99% | H 97.4% W [ask>=P] | H 97.9% W [ask>=P] | H 98.0% W [ask>=P] | H 98.0% W [ask>=P] | H 98.2% W [ask>=P] | H 98.5% W [ask>=P] |
| Le Moyne Dolphins @ Fairfield Stags | `63-75` | **H** | 29%/72% | H 72.6% W [ask<P] | H 74.1% W [ask<P] | H 73.9% W [ask<P] | H 74.7% W [ask<P] | H 70.4% W [ask>=P] | H 69.7% W [ask>=P] |
| Pepperdine Waves @ Sacramento State Hornets | `76-63` | **A** | 62%/39% | A 61.2% W [ask>=P] | A 52.5% W [ask>=P] | A 52.3% W [ask>=P] | A 52.8% W [ask>=P] | A 55.4% W [ask>=P] | A 56.2% W [ask>=P] |
| North Carolina Central Eagles @ Iowa State Cyclones | `42-93` | **H** | — | H 99.9% W | H 100.0% W | H 99.9% W | H 99.9% W | H 99.9% W | H 100.0% W |
| McNeese Cowboys @ Loyola Marymount Lions | `75-56` | **A** | 63%/38% | A 53.6% W [ask>=P] | A 56.8% W [ask>=P] | A 55.3% W [ask>=P] | A 56.2% W [ask>=P] | A 57.8% W [ask>=P] | A 58.5% W [ask>=P] |
| UCLA Bruins @ Washington Huskies | `91-78` | **A** | 81%/20% | A 83.1% W [ask<P] | A 85.5% W [ask<P] | A 85.6% W [ask<P] | A 85.7% W [ask<P] | A 83.6% W [ask<P] | A 85.1% W [ask<P] |

## 6. Game-by-Game Pure `>50%` Picks — Total (`N = 27`)

| Matchup (Away @ Home) | Total (Line) | Actual | Ask (O/U) | `v6` | `v10` | `v11` | `v12` | `v13` | `v13-raw` |
| :--- | :---: | :---: | :---: | --- | --- | --- | --- | --- | --- |
| Alcorn State Braves @ Florida Gulf Coast Eagles | `163` (`154.5`) | **O** | 57%/45% | O 50.3% W [ask>=P] | O 52.4% W [ask>=P] | O 51.8% W [ask>=P] | O 50.2% W [ask>=P] | O 51.0% W [ask>=P] | O 53.9% W [ask>=P] |
| Western Carolina Catamounts @ Virginia Cavaliers | `146` (`148.5`) | **U** | 47%/54% | O 57.2% L [ask<P] | O 50.4% L [ask<P] | U 50.2% W [ask>=P] | O 50.0% L [ask<P] | O 50.2% L [ask<P] | U 56.8% W [ask<P] |
| East Carolina Pirates @ App State Mountaineers | `151` (`139.5`) | **O** | 51%/50% | O 60.5% W [ask<P] | O 52.0% W [ask<P] | O 52.1% W [ask<P] | O 51.6% W [ask<P] | O 50.9% W [ask>=P] | U 52.0% L [ask<P] |
| Navy Midshipmen @ West Florida Argonauts | `149` (`133.5`) | **O** | 54%/48% | O 68.5% W [ask<P] | O 50.5% W [ask>=P] | O 50.8% W [ask>=P] | U 50.3% L [ask<P] | U 50.5% L [ask<P] | U 52.5% L [ask<P] |
| Radford Highlanders @ Virginia Tech Hokies | `134` (`142.5`) | **U** | 45%/56% | O 63.6% L [ask<P] | O 52.2% L [ask<P] | O 50.5% L [ask<P] | U 50.2% W [ask>=P] | O 50.2% L [ask<P] | U 52.4% W [ask>=P] |
| USC Trojans @ Texas Tech Red Raiders | `132` (`144.5`) | **U** | 50%/51% | O 54.6% L [ask<P] | U 52.5% W [ask<P] | U 51.3% W [ask<P] | U 50.1% W [ask>=P] | U 50.1% W [ask>=P] | U 68.1% W [ask<P] |
| Alabama A&M Bulldogs @ Georgia Bulldogs | `148` (`151.5`) | **U** | 53%/48% | O 57.6% L [ask<P] | O 51.8% L [ask>=P] | O 50.6% L [ask>=P] | O 50.8% L [ask>=P] | O 51.2% L [ask>=P] | U 56.1% W [ask<P] |
| American University Eagles @ Maryland Eastern Shore Hawks | `117` (`130.5`) | **U** | 46%/55% | O 54.1% L [ask<P] | O 51.8% L [ask<P] | O 52.2% L [ask<P] | O 51.6% L [ask<P] | O 51.0% L [ask<P] | O 52.2% L [ask<P] |
| Monmouth Hawks @ Robert Morris Colonials | `133` (`137.5`) | **U** | 52%/50% | O 59.8% L [ask<P] | O 50.3% L [ask>=P] | O 52.3% L [ask<P] | O 52.0% L [ask>=P] | O 52.3% L [ask<P] | U 55.6% W [ask<P] |
| Coppin State Eagles @ West Virginia Mountaineers | `136` (`130.5`) | **O** | 48%/54% | O 63.0% W [ask<P] | O 53.8% W [ask<P] | O 52.6% W [ask<P] | O 51.6% W [ask<P] | O 52.1% W [ask<P] | O 58.5% W [ask<P] |
| LSU New Orleans Privateers @ Grambling Tigers | `161` (`146.5`) | **O** | 53%/48% | O 62.6% W [ask<P] | O 53.7% W [ask<P] | U 50.0% L [ask<P] | O 50.1% W [ask>=P] | O 50.7% W [ask>=P] | O 55.1% W [ask<P] |
| Abilene Christian Wildcats @ Utah Utes | `196` (`141.5`) | **O** | 50%/51% | O 55.4% W [ask<P] | U 51.3% L [ask<P] | U 50.8% L [ask>=P] | O 50.1% W [ask<P] | O 50.1% W [ask<P] | U 58.3% L [ask<P] |
| LSU Tigers @ Houston Cougars | `139` (`145.5`) | **U** | 52%/49% | O 67.0% L [ask<P] | O 51.5% L [ask>=P] | U 52.4% W [ask<P] | U 50.8% W [ask<P] | U 51.9% W [ask<P] | U 57.3% W [ask<P] |
| Lipscomb Bisons @ Eastern Kentucky Colonels | `208` (`159.5`) | **O** | 52%/49% | U 50.4% L [ask<P] | U 52.0% L [ask<P] | O 51.9% W [ask>=P] | O 51.7% W [ask>=P] | O 50.4% W [ask>=P] | U 68.2% L [ask<P] |
| Alabama State Hornets @ Auburn Tigers | `132` (`142.5`) | **U** | 50%/51% | O 58.1% L [ask<P] | O 52.6% L [ask<P] | O 50.8% L [ask<P] | U 50.2% W [ask>=P] | O 51.0% L [ask<P] | O 57.2% L [ask<P] |
| Northeastern Huskies @ Vermont Catamounts | `145` (`146.5`) | **U** | 48%/53% | O 50.7% L [ask<P] | O 50.4% L [ask<P] | U 50.9% W [ask>=P] | O 50.8% L [ask<P] | O 50.9% L [ask<P] | O 51.7% L [ask<P] |
| Drexel Dragons @ NJIT Highlanders | `112` (`134.5`) | **U** | 50%/51% | O 60.6% L [ask<P] | O 51.5% L [ask<P] | O 51.5% L [ask<P] | O 51.7% L [ask<P] | O 51.6% L [ask<P] | O 52.2% L [ask<P] |
| Eastern Washington Eagles @ Portland Pilots | `161` (`157.5`) | **O** | 54%/47% | O 54.0% W [ask>=P] | U 51.5% L [ask<P] | O 51.4% W [ask>=P] | O 51.0% W [ask>=P] | O 51.3% W [ask>=P] | U 66.3% L [ask<P] |
| Texas State Bobcats @ North Texas Mean Green | `156` (`135.5`) | **O** | 51%/50% | O 65.0% W [ask<P] | U 50.9% L [ask<P] | O 50.3% W [ask>=P] | O 50.3% W [ask>=P] | O 50.2% W [ask>=P] | U 60.9% L [ask<P] |
| Central Connecticut Blue Devils @ Loyola Maryland Greyhounds | `122` (`131.5`) | **U** | 50%/51% | O 62.5% L [ask<P] | O 52.0% L [ask<P] | O 53.9% L [ask<P] | O 53.1% L [ask<P] | O 53.7% L [ask<P] | U 52.4% W [ask<P] |
| North Dakota State Bison @ Illinois State Redbirds | `167` (`146.5`) | **O** | 53%/49% | O 54.5% W [ask<P] | O 50.7% W [ask>=P] | U 50.9% L [ask<P] | O 50.6% W [ask>=P] | O 50.3% W [ask>=P] | O 51.8% W [ask>=P] |
| UT Arlington Mavericks @ Arkansas Razorbacks | `172` (`155.5`) | **O** | 49%/52% | O 56.6% W [ask<P] | U 51.3% L [ask>=P] | U 50.4% L [ask>=P] | O 50.4% W [ask<P] | O 50.3% W [ask<P] | U 56.8% L [ask<P] |
| Le Moyne Dolphins @ Fairfield Stags | `138` (`141.5`) | **U** | 52%/50% | U 51.8% W [ask<P] | U 50.1% W [ask<P] | O 51.3% L [ask>=P] | O 50.9% L [ask>=P] | O 50.9% L [ask>=P] | U 59.1% W [ask<P] |
| Pepperdine Waves @ Sacramento State Hornets | `139` (`155.5`) | **U** | 49%/52% | O 51.1% L [ask<P] | U 53.8% W [ask<P] | U 52.0% W [ask>=P] | U 50.7% W [ask>=P] | U 51.0% W [ask>=P] | U 66.5% W [ask<P] |
| North Carolina Central Eagles @ Iowa State Cyclones | `135` (`136.5`) | **U** | 50%/52% | O 56.3% L [ask<P] | O 51.0% L [ask<P] | O 53.1% L [ask<P] | O 52.7% L [ask<P] | O 53.1% L [ask<P] | U 53.7% W [ask<P] |
| McNeese Cowboys @ Loyola Marymount Lions | `131` (`145.5`) | **U** | 49%/52% | O 57.9% L [ask<P] | U 51.3% W [ask>=P] | U 50.3% W [ask>=P] | O 50.2% L [ask<P] | O 50.2% L [ask<P] | U 60.0% W [ask<P] |
| UCLA Bruins @ Washington Huskies | `169` (`145.5`) | **O** | 48%/53% | O 57.6% W [ask<P] | O 50.9% W [ask<P] | O 50.3% W [ask<P] | O 50.9% W [ask<P] | O 50.9% W [ask<P] | O 50.0% W [ask<P] |
