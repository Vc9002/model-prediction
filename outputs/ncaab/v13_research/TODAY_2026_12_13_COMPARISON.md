# NCAAB Today's Slate Comparison Across All Models (`2026-12-13` ET)

- **Matched Completed Games on `2026-12-13` ET:** `27` games (unresolved: `0`).
- **Exact Shared Non-Push D1 Intersections (Zero Fallback):** Spread = **`27`**, Moneyline = **`27`**, Total = **`27`**.
- **Percentages / probabilities exclusively (zero American odds).** Real Polymarket ask P&L uses 1u risk per trade.

## 1. Spread Summary (`N = 27` Common D1 Games)

| Model | Margin RMSE | MAE | Cover LogLoss | Cover Brier | All Hit% | `>=3.5%` Ask Trades | Paper `[3.5%, 12%)` Ask | `>=3.5%` @ `52.4%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ncaab-spread-v8` | 13.5569 | 11.8219 | 0.76511 | 0.28493 | 37.04% (`10/27`) | `5-11` (31.2%, `-6.34u`) | `4-5` (44.4%, `-1.34u`) | `5-10` (33.3%, `-5.46u`) |
| `ncaab-spread-v10` | 12.7566 | 11.1320 | 0.69644 | 0.25164 | 55.56% (`15/27`) | `1-0` (100.0%, `+1.22u`) | `1-0` (100.0%, `+1.22u`) | 0-0 (`+0.00u`) |
| `ncaab-spread-v11` | 12.7691 | 11.1619 | 0.69890 | 0.25288 | 37.04% (`10/27`) | `1-2` (33.3%, `-0.78u`) | `1-2` (33.3%, `-0.78u`) | 0-0 (`+0.00u`) |
| `ncaab-spread-v12` | 12.7894 | 11.1691 | 0.69943 | 0.25314 | 40.74% (`11/27`) | `1-2` (33.3%, `-0.78u`) | `1-2` (33.3%, `-0.78u`) | 0-0 (`+0.00u`) |
| `ncaab-spread-v13` | 12.7342 | 11.0570 | 0.69147 | 0.24916 | 48.15% (`13/27`) | `1-2` (33.3%, `-0.78u`) | `1-2` (33.3%, `-0.78u`) | 0-0 (`+0.00u`) |

### Spread Pairwise Disagreements

| Row \ Col | `v8` | `v10` | `v11` | `v12` | `v13` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ncaab-spread-v8` (SP) | — | `2-7` (22.2%) | `6-6` (50.0%) | `6-7` (46.2%) | `7-10` (41.2%) |
| `ncaab-spread-v10` (SP) | `7-2` (77.8%) | — | `6-1` (85.7%) | `5-1` (83.3%) | `6-4` (60.0%) |
| `ncaab-spread-v11` (SP) | `6-6` (50.0%) | `1-6` (14.3%) | — | `0-1` (0.0%) | `2-5` (28.6%) |
| `ncaab-spread-v12` (SP) | `7-6` (53.8%) | `1-5` (16.7%) | `1-0` (100.0%) | — | `2-4` (33.3%) |
| `ncaab-spread-v13` (SP) | `10-7` (58.8%) | `4-6` (40.0%) | `5-2` (71.4%) | `4-2` (66.7%) | — |

## 2. Moneyline Summary (`N = 27` Common D1 Games)

| Model | Raw RMSE | ML LogLoss | ML Brier | Winner Hit% | `>=5%` Ask Trades | Cohort `>=12%` Ask |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ncaab-spread-v8` | 13.5569 | 0.44188 | 0.15311 | 74.07% (`20/27`) | `3-3` (50.0%, `+0.42u`) | `1-1` (50.0%, `-0.53u`) |
| `ncaab-spread-v10` | 13.0720 | 0.45978 | 0.16148 | 70.37% (`19/27`) | `2-4` (33.3%, `-2.92u`) | 0-0 (`+0.00u`) |
| `ncaab-spread-v11` | 13.2252 | 0.46039 | 0.16162 | 70.37% (`19/27`) | `1-4` (20.0%, `-3.53u`) | 0-0 (`+0.00u`) |
| `ncaab-spread-v12` | 13.1673 | 0.46151 | 0.16213 | 70.37% (`19/27`) | `1-4` (20.0%, `-3.53u`) | 0-0 (`+0.00u`) |
| `ncaab-spread-v13` | 13.1151 | 0.45732 | 0.15915 | 74.07% (`20/27`) | `0-3` (0.0%, `-3.00u`) | 0-0 (`+0.00u`) |
| `ncaab-moneyline-v13` | 13.1509 | 0.46169 | 0.16081 | 74.07% (`20/27`) | `1-2` (33.3%, `-1.53u`) | 0-0 (`+0.00u`) |

### Moneyline Pairwise Disagreements

| Row \ Col | `v8` | `v10` | `v11` | `v12` | `v13` | `ml-v13` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ncaab-spread-v8` (ML) | — | `1-0` (100.0%) | `1-0` (100.0%) | `1-0` (100.0%) | `0-0` | `0-0` |
| `ncaab-spread-v10` (ML) | `0-1` (0.0%) | — | `0-0` | `0-0` | `0-1` (0.0%) | `0-1` (0.0%) |
| `ncaab-spread-v11` (ML) | `0-1` (0.0%) | `0-0` | — | `0-0` | `0-1` (0.0%) | `0-1` (0.0%) |
| `ncaab-spread-v12` (ML) | `0-1` (0.0%) | `0-0` | `0-0` | — | `0-1` (0.0%) | `0-1` (0.0%) |
| `ncaab-spread-v13` (ML) | `0-0` | `1-0` (100.0%) | `1-0` (100.0%) | `1-0` (100.0%) | — | `0-0` |
| `ncaab-moneyline-v13` (ML) | `0-0` | `1-0` (100.0%) | `1-0` (100.0%) | `1-0` (100.0%) | `0-0` | — |

## 3. Total Summary (`N = 27` Common D1 Games)

| Model | Total RMSE | MAE | O/U LogLoss | O/U Brier | All Hit% | `>0%` Ask Trades | `>=2.0%` Ask Trades | Paper `[0%, 12%)` Ask |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ncaab-total-v6` | 18.5599 | 14.1059 | 0.71949 | 0.26297 | 44.44% (`12/27`) | `10-16` (38.5%, `-6.25u`) | `8-15` (34.8%, `-7.13u`) | `7-13` (35.0%, `-6.14u`) |
| `ncaab-total-v10` | 18.7200 | 13.8809 | 0.69441 | 0.25064 | 40.74% (`11/27`) | `8-15` (34.8%, `-7.02u`) | `2-8` (20.0%, `-5.83u`) | `8-15` (34.8%, `-7.02u`) |
| `ncaab-total-v11` | 18.6199 | 13.8731 | 0.69383 | 0.25034 | 51.85% (`14/27`) | `7-15` (31.8%, `-7.75u`) | `3-7` (30.0%, `-3.79u`) | `7-15` (31.8%, `-7.75u`) |
| `ncaab-total-v12` | 18.5881 | 13.9203 | 0.69623 | 0.25154 | 59.26% (`16/27`) | `7-14` (33.3%, `-6.71u`) | `2-8` (20.0%, `-5.83u`) | `7-14` (33.3%, `-6.71u`) |
| `ncaab-total-v13` | 18.6421 | 13.9507 | 0.69773 | 0.25228 | 51.85% (`14/27`) | `6-17` (26.1%, `-10.67u`) | `3-8` (27.3%, `-4.79u`) | `6-17` (26.1%, `-10.67u`) |

### Total Pairwise Disagreements

| Row \ Col | `v6` | `v10` | `v11` | `v12` | `v13` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ncaab-total-v6` (TOT) | — | `4-3` (57.1%) | `5-7` (41.7%) | `2-6` (25.0%) | `2-4` (33.3%) |
| `ncaab-total-v10` (TOT) | `3-4` (42.9%) | — | `3-6` (33.3%) | `3-8` (27.3%) | `3-6` (33.3%) |
| `ncaab-total-v11` (TOT) | `7-5` (58.3%) | `6-3` (66.7%) | — | `4-6` (40.0%) | `4-4` (50.0%) |
| `ncaab-total-v12` (TOT) | `6-2` (75.0%) | `8-3` (72.7%) | `6-4` (60.0%) | — | `2-0` (100.0%) |
| `ncaab-total-v13` (TOT) | `4-2` (66.7%) | `6-3` (66.7%) | `4-4` (50.0%) | `0-2` (0.0%) | — |

## 4. Game-by-Game Spread (`N = 27` Common D1 Games)

| Matchup (Away @ Home) | Final (A-H) | Away Line | Winner | `v8` | `v10` | `v11` | `v12` | `v13` |
| :--- | :---: | :---: | :---: | --- | --- | --- | --- | --- |
| Alcorn State Braves @ Florida Gulf Coast Eagles | `76-87` | `+19.5` | **AWAY** | H 62.0% (m=+22.7) L [*H +12.0% L*] | H 52.6% (m=+20.2) L | H 51.3% (m=+19.9) L | H 51.3% (m=+19.9) L | H 52.0% (m=+20.0) L |
| Western Carolina Catamounts @ Virginia Cavaliers | `54-92` | `+27.5` | **HOME** | A 59.5% (m=+25.0) L [*A +3.5% L*] | A 50.9% (m=+27.3) L [*H +4.1% W*] | A 50.4% (m=+27.4) L [*H +4.6% W*] | A 50.3% (m=+27.4) L [*H +4.7% W*] | H 51.5% (m=+27.9) W [*H +6.5% W*] |
| East Carolina Pirates @ App State Mountaineers | `62-89` | `+5.5` | **HOME** | H 62.4% (m=+8.9) W [*H +12.4% W*] | H 51.3% (m=+5.8) W | A 50.8% (m=+5.3) L | A 51.0% (m=+5.2) L | A 51.7% (m=+5.1) L |
| Navy Midshipmen @ West Florida Argonauts | `76-73` | `+4.5` | **AWAY** | H 52.6% (m=+5.2) L | A 50.2% (m=+4.5) W | A 51.8% (m=+4.0) W | A 52.0% (m=+4.0) W | A 51.3% (m=+4.1) W |
| Radford Highlanders @ Virginia Tech Hokies | `48-86` | `+19.5` | **HOME** | A 58.9% (m=+17.1) L [*A +7.9% L*] | H 50.5% (m=+19.6) W | H 51.2% (m=+19.8) W | H 51.0% (m=+19.8) W | H 52.8% (m=+20.3) W |
| USC Trojans @ Texas Tech Red Raiders | `69-63` | `+6.5` | **AWAY** | A 62.3% (m=+3.2) W [*A +10.3% W*] | A 50.8% (m=+6.3) W | H 51.7% (m=+6.9) L | H 51.6% (m=+6.9) L | H 51.9% (m=+7.0) L |
| Alabama A&M Bulldogs @ Georgia Bulldogs | `56-92` | `+29.5` | **HOME** | A 65.5% (m=+25.3) L [*A +16.5% L*] | H 50.4% (m=+29.6) W | H 52.6% (m=+30.2) W | H 52.2% (m=+30.1) W | H 54.5% (m=+30.7) W |
| American University Eagles @ Maryland Eastern Shore Hawks | `75-42` | `-13.5` | **AWAY** | H 68.0% (m=-8.6) L [*H +14.0% L*] | H 52.1% (m=-13.0) L | H 51.5% (m=-13.1) L | H 51.5% (m=-13.1) L | H 51.4% (m=-13.1) L |
| Monmouth Hawks @ Robert Morris Colonials | `57-76` | `-1.5` | **HOME** | A 50.5% (m=-1.6) L | A 50.7% (m=-1.7) L | A 51.7% (m=-2.0) L | A 52.2% (m=-2.1) L | A 52.3% (m=-2.1) L |
| Coppin State Eagles @ West Virginia Mountaineers | `47-89` | `+37.5` | **HOME** | A 52.0% (m=+37.0) L | H 51.5% (m=+37.9) W | A 50.4% (m=+37.4) L | H 50.1% (m=+37.5) W | H 51.9% (m=+38.0) W |
| LSU New Orleans Privateers @ Grambling Tigers | `80-81` | `+4.5` | **AWAY** | H 54.1% (m=+5.6) L | H 50.5% (m=+4.6) L | H 51.5% (m=+4.9) L | H 51.5% (m=+4.9) L | H 50.3% (m=+4.6) L |
| Abilene Christian Wildcats @ Utah Utes | `96-100` | `+12.5` | **AWAY** | A 50.8% (m=+12.3) W | H 51.6% (m=+12.9) L | H 50.9% (m=+12.8) L | H 50.9% (m=+12.7) L | H 52.3% (m=+13.1) L |
| LSU Tigers @ Houston Cougars | `76-63` | `+10.5` | **AWAY** | A 52.3% (m=+9.9) W | H 51.1% (m=+10.8) L | H 52.2% (m=+11.1) L | H 52.3% (m=+11.1) L | H 52.9% (m=+11.3) L |
| Lipscomb Bisons @ Eastern Kentucky Colonels | `103-105` | `-1.5` | **HOME** | H 58.8% (m=+0.8) W [*H +5.8% W*] | H 51.0% (m=-1.2) W | H 50.9% (m=-1.3) W | H 51.2% (m=-1.2) W | H 53.1% (m=-0.7) W |
| Alabama State Hornets @ Auburn Tigers | `44-88` | `+36.5` | **HOME** | A 59.2% (m=+34.1) L [*A +7.2% L*] | A 50.1% (m=+36.5) L | A 51.6% (m=+36.1) L | A 51.7% (m=+36.1) L | H 51.4% (m=+36.9) W |
| Northeastern Huskies @ Vermont Catamounts | `76-69` | `+3.5` | **AWAY** | A 57.9% (m=+1.4) W [*A +6.9% W*] | A 50.5% (m=+3.4) W | A 50.7% (m=+3.3) W | A 51.0% (m=+3.2) W | H 50.3% (m=+3.6) L |
| Drexel Dragons @ NJIT Highlanders | `62-50` | `-3.5` | **AWAY** | A 60.4% (m=-6.3) W [*A +7.4% W*] | A 50.9% (m=-3.7) W | H 52.5% (m=-2.8) L [*H +4.5% L*] | H 52.4% (m=-2.9) L [*H +4.4% L*] | H 53.3% (m=-2.6) L [*H +5.3% L*] |
| Eastern Washington Eagles @ Portland Pilots | `89-72` | `+3.5` | **AWAY** | H 63.2% (m=+7.1) L [*H +13.2% L*] | H 51.4% (m=+3.9) L | A 53.3% (m=+2.6) W | A 53.0% (m=+2.7) W | A 51.9% (m=+3.0) W |
| Texas State Bobcats @ North Texas Mean Green | `83-73` | `-3.5` | **AWAY** | A 53.4% (m=-4.4) W | A 50.8% (m=-3.7) W | H 51.2% (m=-3.2) L | H 51.1% (m=-3.2) L | H 50.4% (m=-3.4) L |
| Central Connecticut Blue Devils @ Loyola Maryland Greyhounds | `53-69` | `-2.5` | **HOME** | H 53.7% (m=-1.5) W | H 51.2% (m=-2.2) W | H 51.5% (m=-2.1) W | H 51.1% (m=-2.2) W | H 52.3% (m=-1.9) W |
| North Dakota State Bison @ Illinois State Redbirds | `73-94` | `+13.5` | **HOME** | A 52.6% (m=+12.8) L [*A +4.6% L*] | H 50.3% (m=+13.6) W | A 50.4% (m=+13.4) L | A 50.7% (m=+13.3) L | H 50.1% (m=+13.5) W |
| UT Arlington Mavericks @ Arkansas Razorbacks | `71-101` | `+24.5` | **HOME** | A 62.6% (m=+21.1) L [*A +12.6% L*] | A 51.6% (m=+24.1) L | A 50.9% (m=+24.3) L | A 51.4% (m=+24.1) L | H 51.0% (m=+24.8) W |
| Le Moyne Dolphins @ Fairfield Stags | `63-75` | `+6.5` | **HOME** | A 51.3% (m=+6.2) L | H 50.1% (m=+6.5) W | H 50.6% (m=+6.7) W | H 50.8% (m=+6.7) W | A 51.0% (m=+6.2) L |
| Pepperdine Waves @ Sacramento State Hornets | `76-63` | `-3.5` | **AWAY** | H 52.3% (m=-2.9) L | H 52.3% (m=-2.9) L | H 53.5% (m=-2.6) L [*H +4.5% L*] | H 53.2% (m=-2.7) L [*H +4.2% L*] | H 53.6% (m=-2.5) L [*H +4.6% L*] |
| North Carolina Central Eagles @ Iowa State Cyclones | `42-93` | `+39.5` | **HOME** | A 62.4% (m=+36.2) L [*A +12.4% L*] | H 51.5% (m=+39.9) W | H 51.0% (m=+39.8) W | H 51.5% (m=+39.9) W | H 54.0% (m=+40.6) W |
| McNeese Cowboys @ Loyola Marymount Lions | `75-56` | `-3.5` | **AWAY** | H 59.6% (m=-0.9) L [*H +11.6% L*] | H 51.4% (m=-3.1) L | H 50.7% (m=-3.3) L | H 50.7% (m=-3.3) L | H 50.1% (m=-3.5) L |
| UCLA Bruins @ Washington Huskies | `91-78` | `-9.5` | **AWAY** | A 51.7% (m=-9.9) W | A 51.3% (m=-9.8) W | A 52.5% (m=-10.2) W | A 52.3% (m=-10.1) W | A 51.3% (m=-9.8) W |

## 5. Game-by-Game Moneyline (`N = 27` Common D1 Games)

| Matchup (Away @ Home) | Final (A-H) | Winner | Ask (A / H) | `sp-v8` | `sp-v10` | `sp-v11` | `sp-v12` | `sp-v13` | `ml-v13` |
| :--- | :---: | :---: | :---: | --- | --- | --- | --- | --- | --- |
| Alcorn State Braves @ Florida Gulf Coast Eagles | `76-87` | **HOME** | 4% / 97% | H 98.1% W | H 98.0% W | H 98.0% W | H 98.0% W | H 97.6% W | H 98.0% W |
| Western Carolina Catamounts @ Virginia Cavaliers | `54-92` | **HOME** | 2% / 99% | H 98.7% W | H 99.0% W | H 98.9% W | H 98.9% W | H 99.0% W | H 99.2% W |
| East Carolina Pirates @ App State Mountaineers | `62-89` | **HOME** | 33% / 68% | H 80.4% W [*H +12.4% W*] | H 75.4% W [*H +7.4% W*] | H 75.2% W [*H +7.2% W*] | H 75.5% W [*H +7.5% W*] | H 72.1% W | H 73.4% W [*H +5.4% W*] |
| Navy Midshipmen @ West Florida Argonauts | `76-73` | **AWAY** | 35% / 66% | H 69.4% L | H 66.2% L | H 64.1% L | H 64.0% L | H 63.7% L | H 64.2% L |
| Radford Highlanders @ Virginia Tech Hokies | `48-86` | **HOME** | 4% / 97% | H 94.5% W | H 96.7% W | H 96.2% W | H 96.4% W | H 96.6% W | H 97.1% W |
| USC Trojans @ Texas Tech Red Raiders | `69-63` | **AWAY** | 30% / 71% | H 62.3% L [*A +7.7% W*] | H 70.4% L | H 69.2% L | H 70.3% L | H 67.7% L | H 69.5% L |
| Alabama A&M Bulldogs @ Georgia Bulldogs | `56-92` | **HOME** | 2% / 99% | H 98.8% W | H 99.5% W | H 99.4% W | H 99.5% W | H 99.4% W | H 99.5% W |
| American University Eagles @ Maryland Eastern Shore Hawks | `75-42` | **AWAY** | 89% / 12% | A 79.7% W [*H +8.3% L*] | A 85.3% W | A 85.1% W | A 85.5% W | A 84.8% W | A 86.0% W |
| Monmouth Hawks @ Robert Morris Colonials | `57-76` | **HOME** | 52% / 49% | A 56.4% L | A 59.3% L [*A +7.3% L*] | A 60.2% L [*A +8.2% L*] | A 60.8% L [*A +8.8% L*] | A 61.2% L [*A +9.2% L*] | A 62.7% L [*A +10.7% L*] |
| Coppin State Eagles @ West Virginia Mountaineers | `47-89` | **HOME** | — | H 99.9% W | H 99.9% W | H 99.9% W | H 99.9% W | H 99.9% W | H 99.9% W |
| LSU New Orleans Privateers @ Grambling Tigers | `80-81` | **HOME** | 35% / 66% | H 70.7% W | H 69.1% W | H 69.4% W | H 68.2% W | H 66.2% W | H 67.0% W |
| Abilene Christian Wildcats @ Utah Utes | `96-100` | **HOME** | 14% / 87% | H 88.0% W | H 91.3% W | H 90.0% W | H 90.3% W | H 89.7% W | H 90.5% W |
| LSU Tigers @ Houston Cougars | `76-63` | **AWAY** | 17% / 84% | H 83.0% L | H 87.1% L | H 86.8% L | H 87.0% L | H 87.4% L | H 88.6% L |
| Lipscomb Bisons @ Eastern Kentucky Colonels | `103-105` | **HOME** | 51% / 51% | H 53.3% W | A 51.1% L | A 51.5% L | A 52.1% L | H 53.3% W | H 54.7% W |
| Alabama State Hornets @ Auburn Tigers | `44-88` | **HOME** | — | H 99.8% W | H 99.9% W | H 99.9% W | H 99.9% W | H 99.9% W | H 99.9% W |
| Northeastern Huskies @ Vermont Catamounts | `76-69` | **AWAY** | 40% / 61% | H 55.5% L | H 61.1% L | H 60.0% L | H 60.2% L | H 58.4% L | H 58.9% L |
| Drexel Dragons @ NJIT Highlanders | `62-50` | **AWAY** | 62% / 39% | A 73.0% W [*A +11.0% W*] | A 67.4% W [*A +5.4% W*] | A 66.3% W | A 66.3% W | A 64.4% W | A 64.1% W |
| Eastern Washington Eagles @ Portland Pilots | `89-72` | **AWAY** | 41% / 60% | H 75.4% L [*H +15.4% L*] | H 69.3% L [*H +9.3% L*] | H 68.8% L [*H +8.8% L*] | H 68.5% L [*H +8.5% L*] | H 69.3% L [*H +9.3% L*] | H 70.1% L [*H +10.1% L*] |
| Texas State Bobcats @ North Texas Mean Green | `83-73` | **AWAY** | 63% / 38% | A 66.7% W | A 67.0% W | A 64.4% W | A 64.8% W | A 66.1% W | A 66.9% W |
| Central Connecticut Blue Devils @ Loyola Maryland Greyhounds | `53-69` | **HOME** | 55% / 46% | A 56.0% L | A 53.9% L | A 54.7% L | A 54.9% L | A 53.4% L | A 53.7% L |
| North Dakota State Bison @ Illinois State Redbirds | `73-94` | **HOME** | 11% / 90% | H 88.9% W | H 90.4% W | H 89.3% W | H 89.3% W | H 90.0% W | H 90.7% W |
| UT Arlington Mavericks @ Arkansas Razorbacks | `71-101` | **HOME** | 2% / 99% | H 97.4% W | H 97.9% W | H 98.0% W | H 98.0% W | H 98.2% W | H 98.5% W |
| Le Moyne Dolphins @ Fairfield Stags | `63-75` | **HOME** | 29% / 72% | H 72.6% W | H 74.1% W | H 73.9% W | H 74.7% W | H 70.4% W | H 69.7% W |
| Pepperdine Waves @ Sacramento State Hornets | `76-63` | **AWAY** | 62% / 39% | A 61.2% W | A 52.5% W [*H +8.5% L*] | A 52.3% W [*H +8.7% L*] | A 52.8% W [*H +8.2% L*] | A 55.4% W [*H +5.6% L*] | A 56.2% W |
| North Carolina Central Eagles @ Iowa State Cyclones | `42-93` | **HOME** | — | H 99.9% W | H 100.0% W | H 99.9% W | H 99.9% W | H 99.9% W | H 100.0% W |
| McNeese Cowboys @ Loyola Marymount Lions | `75-56` | **AWAY** | 63% / 38% | A 53.6% W [*H +8.4% L*] | A 56.8% W [*H +5.2% L*] | A 55.3% W [*H +6.7% L*] | A 56.2% W [*H +5.8% L*] | A 57.8% W | A 58.5% W |
| UCLA Bruins @ Washington Huskies | `91-78` | **AWAY** | 81% / 20% | A 83.1% W | A 85.5% W | A 85.6% W | A 85.7% W | A 83.6% W | A 85.1% W |

## 6. Game-by-Game Total (`N = 27` Common D1 Games)

| Matchup (Away @ Home) | Total (Line) | Result | `v6` | `v10` | `v11` | `v12` | `v13` |
| :--- | :---: | :---: | --- | --- | --- | --- | --- |
| Alcorn State Braves @ Florida Gulf Coast Eagles | `163` (`154.5`) | **OVER** | O 50.3% (154.6) W [*U +4.7% L*] | O 52.4% (155.5) W [*U +2.6% L*] | O 51.8% (155.2) W [*U +3.2% L*] | O 50.2% (154.6) W [*U +4.8% L*] | O 51.0% (154.9) W [*U +4.0% L*] |
| Western Carolina Catamounts @ Virginia Cavaliers | `146` (`148.5`) | **UNDER** | O 57.2% (151.8) L [*O +10.2% L*] | O 50.4% (148.6) L [*O +3.4% L*] | U 50.2% (148.4) W [*O +2.8% L*] | O 50.0% (148.5) L [*O +3.0% L*] | O 50.2% (148.6) L [*O +3.2% L*] |
| East Carolina Pirates @ App State Mountaineers | `151` (`139.5`) | **OVER** | O 60.5% (144.3) W [*O +9.5% W*] | O 52.0% (140.3) W | O 52.1% (140.3) W | O 51.6% (140.1) W | O 50.9% (139.9) W |
| Navy Midshipmen @ West Florida Argonauts | `149` (`133.5`) | **OVER** | O 68.5% (142.2) W [*O +14.5% W*] | O 50.5% (133.7) W | O 50.8% (133.8) W | U 50.3% (133.4) L [*U +2.3% L*] | U 50.5% (133.3) L [*U +2.5% L*] |
| Radford Highlanders @ Virginia Tech Hokies | `134` (`142.5`) | **UNDER** | O 63.6% (148.8) L [*O +18.6% L*] | O 52.2% (143.4) L [*O +7.2% L*] | O 50.5% (142.7) L [*O +5.5% L*] | U 50.2% (142.4) W [*O +4.8% L*] | O 50.2% (142.6) L [*O +5.2% L*] |
| USC Trojans @ Texas Tech Red Raiders | `132` (`144.5`) | **UNDER** | O 54.6% (146.6) L [*O +4.6% L*] | U 52.5% (143.5) W | U 51.3% (144.0) W | U 50.1% (144.5) W | U 50.1% (144.5) W |
| Alabama A&M Bulldogs @ Georgia Bulldogs | `148` (`151.5`) | **UNDER** | O 57.6% (155.1) L [*O +4.6% L*] | O 51.8% (152.2) L | O 50.6% (151.7) L | O 50.8% (151.8) L | O 51.2% (152.0) L |
| American University Eagles @ Maryland Eastern Shore Hawks | `117` (`130.5`) | **UNDER** | O 54.1% (132.3) L [*O +8.1% L*] | O 51.8% (131.2) L [*O +5.8% L*] | O 52.2% (131.4) L [*O +6.2% L*] | O 51.6% (131.1) L [*O +5.6% L*] | O 51.0% (130.9) L [*O +5.0% L*] |
| Monmouth Hawks @ Robert Morris Colonials | `133` (`137.5`) | **UNDER** | O 59.8% (142.0) L [*O +7.8% L*] | O 50.3% (137.6) L | O 52.3% (138.4) L | O 52.0% (138.3) L | O 52.3% (138.4) L |
| Coppin State Eagles @ West Virginia Mountaineers | `136` (`130.5`) | **OVER** | O 63.0% (136.5) W [*O +15.0% W*] | O 53.8% (132.0) W [*O +5.8% W*] | O 52.6% (131.5) W [*O +4.6% W*] | O 51.6% (131.1) W [*O +3.6% W*] | O 52.1% (131.3) W [*O +4.1% W*] |
| LSU New Orleans Privateers @ Grambling Tigers | `161` (`146.5`) | **OVER** | O 62.6% (152.5) W [*O +9.6% W*] | O 53.7% (148.0) W | U 50.0% (146.5) L [*U +2.0% L*] | O 50.1% (146.6) W | O 50.7% (146.8) W |
| Abilene Christian Wildcats @ Utah Utes | `196` (`141.5`) | **OVER** | O 55.4% (144.0) W [*O +5.4% W*] | U 51.3% (141.0) L | U 50.8% (141.2) L | O 50.1% (141.5) W | O 50.1% (141.6) W |
| LSU Tigers @ Houston Cougars | `139` (`145.5`) | **UNDER** | O 67.0% (153.6) L [*O +15.0% L*] | O 51.5% (146.1) L | U 52.4% (144.6) W [*U +3.4% W*] | U 50.8% (145.2) W | U 51.9% (144.8) W [*U +2.9% W*] |
| Lipscomb Bisons @ Eastern Kentucky Colonels | `208` (`159.5`) | **OVER** | U 50.4% (159.3) L | U 52.0% (158.7) L [*U +3.0% L*] | O 51.9% (160.2) W | O 51.7% (160.2) W | O 50.4% (159.7) W |
| Alabama State Hornets @ Auburn Tigers | `132` (`142.5`) | **UNDER** | O 58.1% (146.3) L [*O +8.1% L*] | O 52.6% (143.5) L [*O +2.6% L*] | O 50.8% (142.8) L | U 50.2% (142.4) W | O 51.0% (142.9) L |
| Northeastern Huskies @ Vermont Catamounts | `145` (`146.5`) | **UNDER** | O 50.7% (146.8) L [*O +2.7% L*] | O 50.4% (146.7) L [*O +2.4% L*] | U 50.9% (146.1) W | O 50.8% (146.8) L [*O +2.8% L*] | O 50.9% (146.8) L [*O +2.9% L*] |
| Drexel Dragons @ NJIT Highlanders | `112` (`134.5`) | **UNDER** | O 60.6% (139.4) L [*O +10.6% L*] | O 51.5% (135.1) L | O 51.5% (135.1) L | O 51.7% (135.2) L | O 51.6% (135.1) L |
| Eastern Washington Eagles @ Portland Pilots | `161` (`157.5`) | **OVER** | O 54.0% (159.4) W | U 51.5% (156.9) L [*U +4.5% L*] | O 51.4% (158.1) W | O 51.0% (157.9) W | O 51.3% (158.0) W |
| Texas State Bobcats @ North Texas Mean Green | `156` (`135.5`) | **OVER** | O 65.0% (142.5) W [*O +14.0% W*] | U 50.9% (135.1) L | O 50.3% (135.6) W | O 50.3% (135.6) W | O 50.2% (135.6) W |
| Central Connecticut Blue Devils @ Loyola Maryland Greyhounds | `122` (`131.5`) | **UNDER** | O 62.5% (137.3) L [*O +12.5% L*] | O 52.0% (132.3) L | O 53.9% (133.1) L [*O +3.9% L*] | O 53.1% (132.7) L [*O +3.1% L*] | O 53.7% (133.0) L [*O +3.7% L*] |
| North Dakota State Bison @ Illinois State Redbirds | `167` (`146.5`) | **OVER** | O 54.5% (148.5) W | O 50.7% (146.8) W | U 50.9% (146.2) L | O 50.6% (146.7) W | O 50.3% (146.6) W |
| UT Arlington Mavericks @ Arkansas Razorbacks | `172` (`155.5`) | **OVER** | O 56.6% (158.6) W [*O +7.6% W*] | U 51.3% (155.0) L | U 50.4% (155.3) L | O 50.4% (155.7) W | O 50.3% (155.6) W |
| Le Moyne Dolphins @ Fairfield Stags | `138` (`141.5`) | **UNDER** | U 51.8% (140.7) W | U 50.1% (141.4) W | O 51.3% (142.0) L | O 50.9% (141.9) L | O 50.9% (141.9) L |
| Pepperdine Waves @ Sacramento State Hornets | `139` (`155.5`) | **UNDER** | O 51.1% (156.0) L [*O +2.1% L*] | U 53.8% (154.0) W | U 52.0% (154.7) W | U 50.7% (155.2) W | U 51.0% (155.1) W |
| North Carolina Central Eagles @ Iowa State Cyclones | `135` (`136.5`) | **UNDER** | O 56.3% (139.4) L [*O +6.3% L*] | O 51.0% (136.9) L | O 53.1% (137.7) L [*O +3.1% L*] | O 52.7% (137.5) L [*O +2.7% L*] | O 53.1% (137.7) L [*O +3.1% L*] |
| McNeese Cowboys @ Loyola Marymount Lions | `131` (`145.5`) | **UNDER** | O 57.9% (149.2) L [*O +8.9% L*] | U 51.3% (145.0) W | U 50.3% (145.4) W | O 50.2% (145.6) L | O 50.2% (145.6) L |
| UCLA Bruins @ Washington Huskies | `169` (`145.5`) | **OVER** | O 57.6% (149.0) W [*O +9.6% W*] | O 50.9% (145.9) W [*O +2.9% W*] | O 50.3% (145.6) W [*O +2.3% W*] | O 50.9% (145.8) W [*O +2.9% W*] | O 50.9% (145.8) W [*O +2.9% W*] |
