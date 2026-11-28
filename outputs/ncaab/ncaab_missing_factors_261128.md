# Why the NCAAB total and spread predictions missed big, and what the model did not know

Written for Vincent, 2026-11-28. Reasons, not numbers. Research only: nothing served, promoted, configured or bought was changed, and nothing new was fetched. Every fact below existed before the game (the library is cut at each decision time); anything else is marked POST-HOC.

## The answer

**None of the twelve pre-game factors we could check explains the big misses better than chance, for the total or the spread.** Big miss here means the worst 15% of games by how far the actual result landed from the served prediction: 92 of 609 games for the total (off by 23 points or more) and 45 of 300 games for the spread (off by 19 points or more).

- **Most big misses look like ordinary game-to-game swings, not a missing fact.** The model itself says a game total is uncertain by about 19 points and a margin by about 12; a miss of 23 and 19 points is only about 1.2 and 1.5 times that. The misses fall both ways (total: 45 higher than predicted, 47 lower; spread: 24 and 21), so this is not one hidden bias.
- **"No knowable reason" cannot be counted honestly.** Only 4 total and 2 spread big misses had none of the twelve flags, but the flags are broad: about 94% of ordinary games carry at least one too (2.3 on average), and the big misses carry them at the same rate. A flag being present is not an explanation.
- **The facts we are missing, not the ones we have, are the likely story.** Whether a starter was really out, a late scratch, a lineup or style change: none of that is stored before tip. That is the first thing to add.

### Missing factors, ranked

**None is confirmed**: the statistical test (game-date clusters, Holm over 24 tests) found no factor more common among big misses than among ordinary games, so raw counts of big misses cannot rank them (the table below has the counts). The order here is how plausible each is and how fixable, so every item is a CANDIDATE for the model builder, with its confidence stated. Spread v7 has only 7 game dates, so every spread verdict is INSUFFICIENT-N by the pinned rule.

**1. Who was actually playing (real availability).** The one thing we cannot see before tip is whether a starter or rotation player was out, was a late scratch, or was playing hurt. We only know whether a top-7 player missed the team's previous game, a weak stand-in; it was not more common in big misses. A big absence moves a game by several points and the model has nothing for it. Confidence the real thing matters: MEDIUM (it is the usual cause, but this proxy does not show it). Fix: NEEDS NEW DATA (a timestamped pre-tip injury / lineup feed).

**2. Ratings still mostly last year's.** Total: the less-experienced team had played two or fewer games in 40 of the 92 big total misses, but also in about the same share of ordinary games, so it is not special. The model's early-season uncertainty may already cover it. Confidence: LOW. Fix: DATA EXISTS NOW (faster in-season rating updating, a model change).

**3. Roster turnover.** Teams where almost no minutes come from last year's players: 26 total and 13 spread big misses; no more common than in ordinary games. Confidence: LOW. Fix: DATA EXISTS NOW.

**4. Rest and travel.** A team on 0-1 days of rest or a 4-day rest gap, and the long-trip / time-zone cases: common in big misses (20 total, 15 spread) but just as common in ordinary games. Confidence it matters here: LOW. Fix: DATA EXISTS NOW.

**5. Altitude home courts (small, POST-HOC lead).** Three of the ten largest total misses are Utah State and Air Force home games, all far OVER the predicted total (51, 43 and 43 points). Utah State's four home games in the cohort include two of them. The flag is not enriched overall (5 of 92 big total misses), so this is a lead from case notes, not a result. Confidence: LOW. Fix: DATA EXISTS NOW (elevation, plus a team-specific home-court or pace term).

**6. Team-specific misses that repeat (POST-HOC lead).** The same teams show up in several big misses on the same side: Siena had 4 of its 6 totals as big misses, all higher than predicted; Tennessee Tech 2 of 4, both higher; Michigan 2 of its 4 spread games, both far worse than predicted (it lost by 26 and 27 points at neutral-site tournament games where the model had it as the favourite by 11 and about even); Tennessee Volunteers 2 of 5 totals, both lower. This looks like a team playing differently from its rating (rating lag, a lineup or style change) rather than a one-night accident, but the repeats were counted after the read and not tested against chance. Confidence: LOW to MEDIUM. Fix: DATA EXISTS NOW (a faster team-specific residual update from the games already in the library).

**Checked and not it:** pace clash, hot/cold form, congested schedule, conference-tier mismatch, extreme predictions, neutral-site games (2 in 5 of the big spread misses, but half of ordinary games are neutral too). Each was no more common in big misses than elsewhere.

**What no one could know:** the remainder. The very largest misses are blowouts and shootouts (a 26-point spread miss, a total 50 points over) where the cause is in the game itself: shooting, pace, garbage time. Those are class (c), randomness; with no stored in-game or pre-tip lineup data they cannot be sorted further.

### Counts behind the ranking (games, not statistics)

| Factor | Total: big misses flagged / all big | Other games flagged | Spread: big flagged / all big | Other games flagged | Verdict (total / spread) |
|---|---|---|---|---|---|
| Conference-tier mismatch | 31 / 92 | 175 / 517 | 12 / 45 | 55 / 255 | NOT DISTINGUISHABLE / INSUFFICIENT-N |
| Early-season rating not settled | 40 / 92 | 205 / 517 | 0 / 45 | 8 / 255 | NOT DISTINGUISHABLE / INSUFFICIENT-N |
| Roster turnover (mostly new faces) | 26 / 92 | 151 / 517 | 13 / 45 | 67 / 255 | NOT DISTINGUISHABLE / INSUFFICIENT-N |
| Neutral-site game | 21 / 92 | 124 / 517 | 18 / 45 | 127 / 255 | NOT DISTINGUISHABLE / INSUFFICIENT-N |
| Short rest or a big rest gap | 20 / 91 | 115 / 506 | 15 / 45 | 84 / 255 | NOT DISTINGUISHABLE / INSUFFICIENT-N |
| A rotation player missing (injury / suspension proxy) | 16 / 66 | 119 / 390 | 12 / 45 | 92 / 253 | NOT DISTINGUISHABLE / INSUFFICIENT-N |
| Extreme prediction (model in its tails) | 13 / 92 | 63 / 517 | 8 / 45 | 41 / 255 | NOT DISTINGUISHABLE / INSUFFICIENT-N |
| Pace clash | 13 / 91 | 47 / 506 | 7 / 45 | 40 / 255 | NOT DISTINGUISHABLE / INSUFFICIENT-N |
| Team hotter or colder than its rating | 9 / 91 | 34 / 506 | 6 / 45 | 33 / 255 | INSUFFICIENT-N / INSUFFICIENT-N |
| Long trip / time-zone change for the visitor | 9 / 69 | 73 / 387 | 4 / 26 | 15 / 127 | INSUFFICIENT-N / INSUFFICIENT-N |
| Congested schedule | 5 / 92 | 37 / 517 | 5 / 45 | 27 / 255 | INSUFFICIENT-N / INSUFFICIENT-N |
| Altitude swing | 5 / 69 | 24 / 387 | 2 / 26 | 7 / 127 | INSUFFICIENT-N / INSUFFICIENT-N |

## Case notes

### Total (v6): the ten largest misses

- **2026-11-27, Northeastern Huskies at Northwestern Wildcats**: model expected a total of 147.1; recorded final is 0-0, which is a data defect (see caveats), not a real miss.
- **2026-11-10, Utah Tech Trailblazers at Utah State Aggies**: model expected a total of 153.4; actual 204 (final 118-86, +50.6 from the model). Known before tip: the less-experienced team had played only 1 game(s), so its rating was mostly last year's; rest days: home 3, away 8; high-tier conference team against a low-tier one.
- **2026-11-23, Illinois State Redbirds at Santa Clara Broncos**: model expected a total of 153.1; actual 201 (final 102-99, +47.9 from the model). Known before tip: 1 top-7 player(s) missed the previous game; pace gap of 5.3 possessions between the teams; neutral-site game (no true home court).
- **2026-11-16, Eastern Kentucky Colonels at Kent State Golden Flashes**: model expected a total of 161.8; actual 114 (final 49-65, -47.8 from the model). Known before tip: the less-experienced team had played only 1 game(s), so its rating was mostly last year's; model centre 161.8 is in its tail range.
- **2026-11-24, West Georgia Wolves at Tennessee Tech Golden Eagles**: model expected a total of 161.9; actual 209 (final 124-85, +47.1 from the model). Known before tip: rest days: home 3, away 10; 1 top-7 player(s) missed the previous game; recent form vs season average: home +3.1, away -0.1 points.
- **2026-11-17, Michigan State Spartans at Tennessee Volunteers**: model expected a total of 153.7; actual 107 (final 61-46, -46.7 from the model). Nothing in the pinned pre-game list fires: UNKNOWABLE from the data we hold.
- **2026-11-11, Loyola Chicago Ramblers at Air Force Falcons**: model expected a total of 156.5; actual 200 (final 107-93, +43.5 from the model). Known before tip: the less-experienced team had played only 2 game(s), so its rating was mostly last year's; elevation difference 6477 ft; pace gap of 4.0 possessions between the teams.
- **2026-11-13, UC San Diego Tritons at Utah State Aggies**: model expected a total of 158.6; actual 202 (final 120-82, +43.4 from the model). Known before tip: the less-experienced team had played only 1 game(s), so its rating was mostly last year's; elevation difference 4377 ft; high-tier conference team against a low-tier one.
- **2026-11-24, Alabama Crimson Tide at Baylor Bears**: model expected a total of 173.0; actual 131 (final 68-63, -42.0 from the model). Known before tip: neutral-site game (no true home court); model centre 173.0 is in its tail range.
- **2026-11-08, Saint Mary's Gaels at Nevada Wolf Pack**: model expected a total of 149.8; actual 191 (final 96-95, +41.2 from the model). Known before tip: the less-experienced team had played only 1 game(s), so its rating was mostly last year's; neutral-site game (no true home court).

### Total (v6): examples per factor (largest misses carrying the fact)

**Early-season rating not settled** (40 big misses)
- **2026-11-10, Utah Tech Trailblazers at Utah State Aggies**: model expected a total of 153.4; actual 204 (final 118-86, +50.6 from the model). Known before tip: the less-experienced team had played only 1 game(s), so its rating was mostly last year's.
- **2026-11-16, Eastern Kentucky Colonels at Kent State Golden Flashes**: model expected a total of 161.8; actual 114 (final 49-65, -47.8 from the model). Known before tip: the less-experienced team had played only 1 game(s), so its rating was mostly last year's.
- **2026-11-11, Loyola Chicago Ramblers at Air Force Falcons**: model expected a total of 156.5; actual 200 (final 107-93, +43.5 from the model). Known before tip: the less-experienced team had played only 2 game(s), so its rating was mostly last year's.

**Conference-tier mismatch** (31 big misses)
- **2026-11-10, Utah Tech Trailblazers at Utah State Aggies**: model expected a total of 153.4; actual 204 (final 118-86, +50.6 from the model). Known before tip: high-tier conference team against a low-tier one.
- **2026-11-11, Loyola Chicago Ramblers at Air Force Falcons**: model expected a total of 156.5; actual 200 (final 107-93, +43.5 from the model). Known before tip: high-tier conference team against a low-tier one.

**Roster turnover (mostly new faces)** (26 big misses)
- **2026-11-15, William & Mary Tribe at Michigan Wolverines**: model expected a total of 165.5; actual 202 (final 123-79, +36.5 from the model). Known before tip: share of minutes from last year's players: home 0.53, away 0.00.
- **2026-11-10, UL Monroe Warhawks at TCU Horned Frogs**: model expected a total of 156.3; actual 192 (final 100-92, +35.7 from the model). Known before tip: share of minutes from last year's players: home 0.47, away 0.00.
- **2026-11-20, Utah Utes at Dayton Flyers**: model expected a total of 144.2; actual 109 (final 63-46, -35.2 from the model). Known before tip: share of minutes from last year's players: home 0.25, away 0.01.

**Neutral-site game** (21 big misses)
- **2026-11-23, Illinois State Redbirds at Santa Clara Broncos**: model expected a total of 153.1; actual 201 (final 102-99, +47.9 from the model). Known before tip: neutral-site game (no true home court).
- **2026-11-24, Alabama Crimson Tide at Baylor Bears**: model expected a total of 173.0; actual 131 (final 68-63, -42.0 from the model). Known before tip: neutral-site game (no true home court).
- **2026-11-08, Saint Mary's Gaels at Nevada Wolf Pack**: model expected a total of 149.8; actual 191 (final 96-95, +41.2 from the model). Known before tip: neutral-site game (no true home court).

**Short rest or a big rest gap** (20 big misses)
- **2026-11-10, Utah Tech Trailblazers at Utah State Aggies**: model expected a total of 153.4; actual 204 (final 118-86, +50.6 from the model). Known before tip: rest days: home 3, away 8.
- **2026-11-24, West Georgia Wolves at Tennessee Tech Golden Eagles**: model expected a total of 161.9; actual 209 (final 124-85, +47.1 from the model). Known before tip: rest days: home 3, away 10.
- **2026-11-22, Valparaiso Beacons at Southern Miss Golden Eagles**: model expected a total of 147.8; actual 188 (final 99-89, +40.2 from the model). Known before tip: rest days: home 1, away 1.

**A rotation player missing (injury / suspension proxy)** (16 big misses)
- **2026-11-23, Illinois State Redbirds at Santa Clara Broncos**: model expected a total of 153.1; actual 201 (final 102-99, +47.9 from the model). Known before tip: 1 top-7 player(s) missed the previous game.
- **2026-11-24, West Georgia Wolves at Tennessee Tech Golden Eagles**: model expected a total of 161.9; actual 209 (final 124-85, +47.1 from the model). Known before tip: 1 top-7 player(s) missed the previous game.
- **2026-11-23, Winthrop Eagles at Illinois Fighting Illini**: model expected a total of 175.0; actual 216 (final 133-83, +41.0 from the model). Known before tip: 3 top-7 player(s) missed the previous game.

**Extreme prediction (model in its tails)** (13 big misses)
- **2026-11-16, Eastern Kentucky Colonels at Kent State Golden Flashes**: model expected a total of 161.8; actual 114 (final 49-65, -47.8 from the model). Known before tip: model centre 161.8 is in its tail range.
- **2026-11-24, West Georgia Wolves at Tennessee Tech Golden Eagles**: model expected a total of 161.9; actual 209 (final 124-85, +47.1 from the model). Known before tip: model centre 161.9 is in its tail range.
- **2026-11-24, Alabama Crimson Tide at Baylor Bears**: model expected a total of 173.0; actual 131 (final 68-63, -42.0 from the model). Known before tip: model centre 173.0 is in its tail range.

**Pace clash** (13 big misses)
- **2026-11-23, Illinois State Redbirds at Santa Clara Broncos**: model expected a total of 153.1; actual 201 (final 102-99, +47.9 from the model). Known before tip: pace gap of 5.3 possessions between the teams.
- **2026-11-11, Loyola Chicago Ramblers at Air Force Falcons**: model expected a total of 156.5; actual 200 (final 107-93, +43.5 from the model). Known before tip: pace gap of 4.0 possessions between the teams.

**Team hotter or colder than its rating** (9 big misses)
- **2026-11-24, West Georgia Wolves at Tennessee Tech Golden Eagles**: model expected a total of 161.9; actual 209 (final 124-85, +47.1 from the model). Known before tip: recent form vs season average: home +3.1, away -0.1 points.
- **2026-11-14, Central Michigan Chippewas at Northern Kentucky Norse**: model expected a total of 162.7; actual 125 (final 57-68, -37.7 from the model). Known before tip: recent form vs season average: home -4.5, away +0.3 points.
- **2026-11-22, Liberty Flames at Richmond Spiders**: model expected a total of 144.6; actual 180 (final 92-88, +35.4 from the model). Known before tip: recent form vs season average: home -3.2, away -0.2 points.

**Long trip / time-zone change for the visitor** (9 big misses)
- **2026-11-14, Colorado Buffaloes at Providence Friars**: model expected a total of 155.0; actual 120 (final 67-53, -35.0 from the model). Known before tip: visitor travelled 2833 km, 2 time zone(s).
- **2026-11-11, Oakland Golden Grizzlies at Boise State Broncos**: model expected a total of 156.8; actual 190 (final 111-79, +33.2 from the model). Known before tip: visitor travelled 2661 km, 2 time zone(s).
- **2026-11-16, Texas Southern Tigers at UC San Diego Tritons**: model expected a total of 158.6; actual 189 (final 97-92, +30.4 from the model). Known before tip: visitor travelled 2104 km, 2 time zone(s).

**Altitude swing** (5 big misses)
- **2026-11-11, Loyola Chicago Ramblers at Air Force Falcons**: model expected a total of 156.5; actual 200 (final 107-93, +43.5 from the model). Known before tip: elevation difference 6477 ft.
- **2026-11-13, UC San Diego Tritons at Utah State Aggies**: model expected a total of 158.6; actual 202 (final 120-82, +43.4 from the model). Known before tip: elevation difference 4377 ft.
- **2026-11-14, Colorado Buffaloes at Providence Friars**: model expected a total of 155.0; actual 120 (final 67-53, -35.0 from the model). Known before tip: elevation difference 5360 ft.

**Congested schedule** (5 big misses)
- **2026-11-22, Valparaiso Beacons at Southern Miss Golden Eagles**: model expected a total of 147.8; actual 188 (final 99-89, +40.2 from the model). Known before tip: 3 games in the last 7 days for one team.
- **2026-11-20, Murray State Racers at Wisconsin Badgers**: model expected a total of 158.4; actual 123 (final 53-70, -35.4 from the model). Known before tip: 3 games in the last 7 days for one team.
- **2026-11-11, Oakland Golden Grizzlies at Boise State Broncos**: model expected a total of 156.8; actual 190 (final 111-79, +33.2 from the model). Known before tip: 3 games in the last 7 days for one team.

### Total (v6): big misses with no pre-game flag (UNKNOWABLE from what we hold)

- **2026-11-17, Michigan State Spartans at Tennessee Volunteers**: model expected a total of 153.7; actual 107 (final 61-46, -46.7 from the model). Nothing in the pinned pre-game list fires: UNKNOWABLE from the data we hold.
- **2026-11-21, New Hampshire Wildcats at New Haven Chargers**: model expected a total of 134.1; actual 97 (final 50-47, -37.1 from the model). Nothing in the pinned pre-game list fires: UNKNOWABLE from the data we hold.
- **2026-11-15, UAlbany Great Danes at Holy Cross Crusaders**: model expected a total of 145.6; actual 122 (final 60-62, -23.6 from the model). Nothing in the pinned pre-game list fires: UNKNOWABLE from the data we hold.
- **2026-11-24, Southern Indiana Screaming Eagles at VMI Keydets**: model expected a total of 146.9; actual 170 (final 87-83, +23.1 from the model). Nothing in the pinned pre-game list fires: UNKNOWABLE from the data we hold.

### Spread (v7): the ten largest misses

- **2026-11-24, Michigan Wolverines at Creighton Bluejays**: model expected a home margin of -11.4; actual +26 (final 99-73, +37.4 from the model). Known before tip: neutral-site game (no true home court).
- **2026-11-27, Colgate Raiders at Hofstra Pride**: model expected a home margin of 6.8; actual -26 (final 49-75, -32.8 from the model). Known before tip: 1 top-7 player(s) missed the previous game.
- **2026-11-25, SMU Mustangs at Utah State Aggies**: model expected a home margin of 3.3; actual +34 (final 93-59, +30.7 from the model). Known before tip: neutral-site game (no true home court).
- **2026-11-26, Army Black Knights at UTSA Roadrunners**: model expected a home margin of 11.7; actual -18 (final 61-79, -29.7 from the model). Known before tip: visitor travelled 2576 km, 2 time zone(s); 1 top-7 player(s) missed the previous game; share of minutes from last year's players: home 0.02, away 0.82.
- **2026-11-24, Houston Christian Huskies at UL Monroe Warhawks**: model expected a home margin of 2.7; actual -26 (final 58-84, -28.7 from the model). Known before tip: 1 top-7 player(s) missed the previous game; share of minutes from last year's players: home 0.00, away 0.21.
- **2026-11-26, Michigan Wolverines at Miami Hurricanes**: model expected a home margin of -0.9; actual +27 (final 97-70, +27.9 from the model). Known before tip: neutral-site game (no true home court).
- **2026-11-23, Northern Iowa Panthers at Davidson Wildcats**: model expected a home margin of 3.4; actual +31 (final 79-48, +27.6 from the model). Known before tip: neutral-site game (no true home court); high-tier conference team against a low-tier one.
- **2026-11-22, Oklahoma State Cowboys at Virginia Tech Hokies**: model expected a home margin of 1.6; actual -26 (final 80-106, -27.6 from the model). Known before tip: recent form vs season average: home -1.1, away -3.0 points; neutral-site game (no true home court).
- **2026-11-21, New Mexico Lobos at Wichita State Shockers**: model expected a home margin of -1.9; actual +25 (final 85-60, +26.9 from the model). Known before tip: rest days: home 3, away 7; elevation difference 3734 ft.
- **2026-11-21, St. Thomas Tommies at Milwaukee Panthers**: model expected a home margin of -1.3; actual -28 (final 70-98, -26.7 from the model). Known before tip: rest days: home 8, away 2; pace gap of 4.4 possessions between the teams; 3 games in the last 7 days for one team.

### Spread (v7): examples per factor (largest misses carrying the fact)

**Neutral-site game** (18 big misses)
- **2026-11-24, Michigan Wolverines at Creighton Bluejays**: model expected a home margin of -11.4; actual +26 (final 99-73, +37.4 from the model). Known before tip: neutral-site game (no true home court).
- **2026-11-25, SMU Mustangs at Utah State Aggies**: model expected a home margin of 3.3; actual +34 (final 93-59, +30.7 from the model). Known before tip: neutral-site game (no true home court).
- **2026-11-26, Michigan Wolverines at Miami Hurricanes**: model expected a home margin of -0.9; actual +27 (final 97-70, +27.9 from the model). Known before tip: neutral-site game (no true home court).

**Short rest or a big rest gap** (15 big misses)
- **2026-11-21, New Mexico Lobos at Wichita State Shockers**: model expected a home margin of -1.9; actual +25 (final 85-60, +26.9 from the model). Known before tip: rest days: home 3, away 7.
- **2026-11-21, St. Thomas Tommies at Milwaukee Panthers**: model expected a home margin of -1.3; actual -28 (final 70-98, -26.7 from the model). Known before tip: rest days: home 8, away 2.
- **2026-11-24, West Georgia Wolves at Tennessee Tech Golden Eagles**: model expected a home margin of 13.1; actual +39 (final 124-85, +25.9 from the model). Known before tip: rest days: home 3, away 10.

**Roster turnover (mostly new faces)** (13 big misses)
- **2026-11-26, Army Black Knights at UTSA Roadrunners**: model expected a home margin of 11.7; actual -18 (final 61-79, -29.7 from the model). Known before tip: share of minutes from last year's players: home 0.02, away 0.82.
- **2026-11-24, Houston Christian Huskies at UL Monroe Warhawks**: model expected a home margin of 2.7; actual -26 (final 58-84, -28.7 from the model). Known before tip: share of minutes from last year's players: home 0.00, away 0.21.
- **2026-11-21, Northern Illinois Huskies at Bowling Green Falcons**: model expected a home margin of 8.5; actual -18 (final 68-86, -26.5 from the model). Known before tip: share of minutes from last year's players: home 0.50, away 0.00.

**A rotation player missing (injury / suspension proxy)** (12 big misses)
- **2026-11-27, Colgate Raiders at Hofstra Pride**: model expected a home margin of 6.8; actual -26 (final 49-75, -32.8 from the model). Known before tip: 1 top-7 player(s) missed the previous game.
- **2026-11-26, Army Black Knights at UTSA Roadrunners**: model expected a home margin of 11.7; actual -18 (final 61-79, -29.7 from the model). Known before tip: 1 top-7 player(s) missed the previous game.
- **2026-11-24, Houston Christian Huskies at UL Monroe Warhawks**: model expected a home margin of 2.7; actual -26 (final 58-84, -28.7 from the model). Known before tip: 1 top-7 player(s) missed the previous game.

**Conference-tier mismatch** (12 big misses)
- **2026-11-23, Northern Iowa Panthers at Davidson Wildcats**: model expected a home margin of 3.4; actual +31 (final 79-48, +27.6 from the model). Known before tip: high-tier conference team against a low-tier one.
- **2026-11-22, San Diego Toreros at Fordham Rams**: model expected a home margin of 3.8; actual -22 (final 58-80, -25.8 from the model). Known before tip: high-tier conference team against a low-tier one.
- **2026-11-24, New Hampshire Wildcats at Seton Hall Pirates**: model expected a home margin of 20.8; actual +46 (final 73-27, +25.2 from the model). Known before tip: high-tier conference team against a low-tier one.

**Extreme prediction (model in its tails)** (8 big misses)
- **2026-11-24, New Hampshire Wildcats at Seton Hall Pirates**: model expected a home margin of 20.8; actual +46 (final 73-27, +25.2 from the model). Known before tip: model centre 20.8 is in its tail range.
- **2026-11-24, Milwaukee Panthers at Florida Gators**: model expected a home margin of 33.4; actual +9 (final 76-67, -24.4 from the model). Known before tip: model centre 33.4 is in its tail range.
- **2026-11-23, Monmouth Hawks at North Carolina Tar Heels**: model expected a home margin of 17.4; actual +40 (final 85-45, +22.6 from the model). Known before tip: model centre 17.4 is in its tail range.

**Pace clash** (7 big misses)
- **2026-11-21, St. Thomas Tommies at Milwaukee Panthers**: model expected a home margin of -1.3; actual -28 (final 70-98, -26.7 from the model). Known before tip: pace gap of 4.4 possessions between the teams.
- **2026-11-24, Arkansas State Red Wolves at Long Beach State Beach**: model expected a home margin of -2.7; actual -25 (final 81-106, -22.3 from the model). Known before tip: pace gap of 4.1 possessions between the teams.
- **2026-11-21, Presbyterian Blue Hose at Tennessee Tech Golden Eagles**: model expected a home margin of 6.7; actual +28 (final 97-69, +21.3 from the model). Known before tip: pace gap of 4.5 possessions between the teams.

**Team hotter or colder than its rating** (6 big misses)
- **2026-11-22, Oklahoma State Cowboys at Virginia Tech Hokies**: model expected a home margin of 1.6; actual -26 (final 80-106, -27.6 from the model). Known before tip: recent form vs season average: home -1.1, away -3.0 points.
- **2026-11-24, West Georgia Wolves at Tennessee Tech Golden Eagles**: model expected a home margin of 13.1; actual +39 (final 124-85, +25.9 from the model). Known before tip: recent form vs season average: home +3.1, away -0.1 points.
- **2026-11-22, Western Illinois Leathernecks at Canisius Golden Griffins**: model expected a home margin of 5.0; actual -20 (final 46-66, -25.0 from the model). Known before tip: recent form vs season average: home +4.1, away +0.9 points.

**Congested schedule** (5 big misses)
- **2026-11-21, St. Thomas Tommies at Milwaukee Panthers**: model expected a home margin of -1.3; actual -28 (final 70-98, -26.7 from the model). Known before tip: 3 games in the last 7 days for one team.
- **2026-11-22, Western Illinois Leathernecks at Canisius Golden Griffins**: model expected a home margin of 5.0; actual -20 (final 46-66, -25.0 from the model). Known before tip: 3 games in the last 7 days for one team.
- **2026-11-24, Milwaukee Panthers at Florida Gators**: model expected a home margin of 33.4; actual +9 (final 76-67, -24.4 from the model). Known before tip: 3 games in the last 7 days for one team.

**Long trip / time-zone change for the visitor** (4 big misses)
- **2026-11-26, Army Black Knights at UTSA Roadrunners**: model expected a home margin of 11.7; actual -18 (final 61-79, -29.7 from the model). Known before tip: visitor travelled 2576 km, 2 time zone(s).
- **2026-11-24, Milwaukee Panthers at Florida Gators**: model expected a home margin of 33.4; actual +9 (final 76-67, -24.4 from the model). Known before tip: visitor travelled 1569 km, 1 time zone(s).
- **2026-11-23, UNC Greensboro Spartans at Pepperdine Waves**: model expected a home margin of 5.0; actual +27 (final 89-62, +22.0 from the model). Known before tip: visitor travelled 3523 km, 3 time zone(s).

**Altitude swing** (2 big misses)
- **2026-11-21, New Mexico Lobos at Wichita State Shockers**: model expected a home margin of -1.9; actual +25 (final 85-60, +26.9 from the model). Known before tip: elevation difference 3734 ft.
- **2026-11-25, Cal State Northridge Matadors at Weber State Wildcats**: model expected a home margin of -2.2; actual -22 (final 67-89, -19.8 from the model). Known before tip: elevation difference 3916 ft.

### Spread (v7): big misses with no pre-game flag (UNKNOWABLE from what we hold)

- **2026-11-21, Northeastern Huskies at Stonehill Skyhawks**: model expected a home margin of -9.4; actual +13 (final 95-82, +22.4 from the model). Nothing in the pinned pre-game list fires: UNKNOWABLE from the data we hold.
- **2026-11-21, Maine Black Bears at Massachusetts Minutemen**: model expected a home margin of 9.8; actual +32 (final 76-44, +22.2 from the model). Nothing in the pinned pre-game list fires: UNKNOWABLE from the data we hold.

## Data gaps (not testable from local data)

- **Real injury report / confirmed starting lineup / late scratch**: no timestamped pre-tip availability source is stored; 'player_out' is only last-game absence.
- **Referee crew**: no assignment source with a verifiable timestamp.
- **Coaching change or lineup/style change announced pre-game**: no source.
- **Shooting luck regression (3P%/FT% far from norm)**: the phase-1 library has a version (v7r_3p/ft) but it is a model-input regression, not a stored flag; not tested here.
- **Outside power ratings (Torvik, KenPom) and AP poll for 2026-27**: not cached for 2026-27; fetching is new scraping.
- **Roster height / class experience**: needs the 2027 CBBD roster, not cached.

## Caveats

- Three 2026-11-27 rows (Northeastern at Northwestern: spread and total; Penn State at Mississippi State: spread) were scored against a 0-0 'final': the local player-box files say Final but their point totals are empty. That is a data defect, not a result. It was found AFTER the one read, so the numbers below were not re-run; it moves at most one total big miss (the -147-point one, which is not a real miss) and no spread big miss, and every factor verdict is the same either way. The ledger's own grading of those games should be checked.
- Two more games had conflicting local finals and one had none; they were excluded and are not scored.
- The cohort is the last pre-tip served row per game, 2026-11-02 to 2026-11-27, every game with a local final (no quote, edge or D1 filter). Spread is v7 only (rows from 11-21: 7 game dates).
- The player-availability proxy is missing for games before about 11-12 (no earlier games to compare); those games are not flagged and not counted for that factor.
- The two POST-HOC leads (altitude, repeating teams) came from reading the case notes after the pinned test; they are suggestions for the model builder, not findings.
- Pinned before the read: the big-miss rule, the twelve flags, K = 24, the verdict rules. The addendum and its hash are in `scripts/ncaab_research/missing_factors_261128/`; the null-world check (20 worlds) and a positive control passed before the read; the one logged read is in `outputs/ncaab/missing_factors_261128/read_log.jsonl`.
- Disclosure: before the pin this task's orientation printed ledger totals by model and one settled total row; no outcome had been joined to this study's frame. Earlier scope versions were withdrawn before any read.
