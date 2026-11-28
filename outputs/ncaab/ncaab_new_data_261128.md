# New pre-game data for NCAAB: what we can get now (2026-11-28)

Written for Vincent. Research capture only: nothing served, configured, scheduled or scored was changed, and no 2026-27 game result was read or joined. The goal is more accurate predictions of results.

## The answer

**Four of the missing items are now captured (the coach data is noisy). Injuries are not: ESPN publishes nothing for men's college basketball, so there is nothing to accumulate.**

| Missing item | Result | Usable from |
|---|---|---|
| AP and Coaches polls | **Got it.** 360 weekly polls, 2017-18 to 2026-27, with release timestamps. 323 are safe to use; 37 (10%) have an unreliable release time and are excluded. | Back-testable on every prior season now. Every 2026-27 game so far had a poll known before tip. |
| Head coach per team-season | **Captured, treat as noisy.** 2017-18 to 2026-27, about 345-361 of 365 teams a season. 40 sampled team-seasons (including 20 from 2023-24, which shows an unusually high 90 changes) match ESPN's own per-season coach list; that is the same source, so it shows the capture is faithful, not that ESPN is right. A-B-A patterns (12 team-seasons) are flagged, not counted as changes. | Prior seasons now; the 2026-27 coach is today's value. |
| 2026-27 roster (height, weight, class, position) | **Got it** for 363 teams, 5,558 players. | Strictly before tip only from 2026-11-28 onward. Class and height do not change within a season, so joining them to earlier 2026-27 games is reasonable but is not a strict point-in-time number. |
| Previous-game starters and referee crew | **Got it** for 1,183 completed 2026-27 D1 games (starters also from the 1,500 local boxes). | Usable for the NEXT game of each team. Before tip, 87% of 2026-27 games have both teams' previous-game starters and 79% have both teams' previous referee crews. |
| Dated injury reports | **Not available.** 232 teams and 3,572 players checked: no injury entry on any of them, every player "Active", the league injury feed and 20 sampled team feeds empty. | Nothing to accumulate yet. A daily snapshot costs about 260 requests and would show the day ESPN starts publishing; I cannot give a days-until-testable figure until the first non-empty day. An empty report is not evidence a player is healthy. |
| Pre-game starting lineups | **Impossible from ESPN.** Starters appear only after the game. | - |
| This game's referee crew | **Impossible before tip** (post-game only). Previous-game crews are the only usable form. | - |
| Roster height and class for 2017-18 to 2025-26 | **Mostly impossible.** 2017-18 to 2021-22 rosters are empty (about 1 player per team); 2022-23 to 2025-26 are partial (2 to 10 per team) and show each player's latest profile, not what it was that season. | Do not use for past seasons. |

Not tried, by instruction: CBBD (needs a key we do not have). Other injury sources (school sites, social media, paid feeds) were not explored. Previous-game starters and referees for seasons before 2026-27 were not fetched: that is about 6,000 requests per season, an optional later run.

## Feasibility, with the point-in-time rule

Endpoints are public and need no key. Base `S` = `https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball`; base `C` = `https://sports.core.api.espn.com/v2/sports/basketball/leagues/mens-college-basketball`.

| Item | Class | Endpoint | Sample fields | Rule for using it |
|---|---|---|---|---|
| D1 team list | a | `S/teams?limit=500` | id, displayName, abbreviation | 365 teams; also the D1 filter (the local boxes include 319 games against non-D1 sides that this list excludes). |
| Injuries | d in practice (b if ESPN starts publishing) | `S/injuries`, `S/teams/{id}/injuries`, `C/teams/{id}/injuries`, `injuries` on each roster athlete | `injuries: []`, `status.name` | Keep our own `observed_at_utc`; usable only after it. Empty is not "healthy". |
| Rosters | b now, d for past seasons | `S/teams/{id}/roster?season=YYYY` | height, weight, experience.years/abbreviation, position, jersey, status, teams | 2026-27: our snapshot time. Past seasons: not usable (partial, latest profile). |
| Head coach | a (noisy) | same roster payload, `coach[]` | id, firstName, lastName | The value is end-of-season, so season S is only safe for season S+1 games. A,B,A patterns are flagged "suspect", not two changes (12 team-seasons). |
| Polls | a | `C/seasons/{Y}/rankings/{1 AP, 2 Coaches}`, then `.../types/{t}/weeks/{w}/rankings/{id}` | ranks[].current/previous/points/firstPlaceVotes, `date`, `lastUpdated` | Known at `lastUpdated` when it is later than `date` (a 07:00-08:00Z stamp, hours before the real release). If `lastUpdated` is missing or not later, the next Eastern day (2 rows). If it is more than 3 days after or 1 day before `date`, the poll is not used (37 rows). |
| Starters, this game | c | `S/summary?event={id}` boxscore `starter` flag | starter, athlete id | Post-game only. |
| Starters, previous game | a | same, from our stored games | starter flags | Knowable 6 hours after that game's tip (never the fetch time). |
| Referee crew | c for this game, a for previous game | `S/summary?event={id}` `gameInfo.officials` | fullName, position, order | Same 6-hour rule. 21 of 1,183 summaries list no officials. |
| Pre-game summary extras | not captured | `S/summary` `predictor`, scoreboard `curatedRank` | ESPN's own game odds | Outside-model output, noted only. |

Rate limits: about 5,450 requests in total (5,314 by the capture code plus about 130 small probes) over about 20 minutes. Each run sent one request at a time with a 0.3-second gap; two runs overlapped most of the time. No 429 and no 5xx were seen, so Retry-After was never exercised; the code honours it and backs off on 429/5xx (tested with simulated responses). The only failures were 404s: 6 team-seasons and 2 teams in today's snapshot.

## Coverage

By season (teams out of 365):

| Season | Coach found | Coach changed vs prior | Teams with any roster player | Avg players per team | AP weeks | Coaches weeks | Polls excluded |
|---|---|---|---|---|---|---|---|
| 2017-18 | 345 | n/a | 30 | 1.1 | 19 | 18 | 2 |
| 2018-19 | 347 | 53 | 58 | 1.1 | 20 | 20 | 6 |
| 2019-20 | 348 | 60 | 76 | 1.2 | 20 | 19 | 4 |
| 2020-21 | 342 | 28 | 112 | 1.3 | 17 | 17 | 3 |
| 2021-22 | 353 | 59 | 167 | 1.4 | 19 | 19 | 12 |
| 2022-23 | 358 | 59 | 321 | 2.2 | 19 | 20 | 9 |
| 2023-24 | 359 | 90 | 355 | 4.7 | 21 | 21 | 1 |
| 2024-25 | 360 | 64 | 362 | 8.0 | 21 | 21 | 0 |
| 2025-26 | 359 | 57 | 361 | 10.2 | 20 | 21 | 0 |
| 2026-27 | 361 | 31 | 363 | 15.3 | 4 | 4 | 0 |

Share of the 1,181 completed 2026-27 D1-vs-D1 games that could have each feature known before tip (ids and tip times only; no results read):

| Feature | Share |
|---|---|
| AP poll / Coaches poll known | 100% / 100% |
| Both teams' prior-season coach known | 96.7% |
| Both teams' previous-game starters known | 87.3% |
| Both teams' previous-game referee crews known | 79.3% |
| Roster height/class joined to previous-game starters (static, not strict point-in-time) | 86.5% |
| 2026-27 roster snapshot knowable strictly before tip | 0% (snapshot taken today) |
| Injuries | 0% (no history exists) |

Today's forward snapshot (3-day window): 141 scheduled events, 118 D1-vs-D1; 232 teams snapshotted; both teams covered for 117 of 118 D1-vs-D1 games and 62 of today's 63. Two teams returned 404.

## Daily commands (nothing is scheduled)

Injury and roster snapshot, about 260 requests, about 90 seconds:

```
E:\MP\.venv\Scripts\python.exe E:\MP\scripts\ncaab_research\data_261128\capture.py injuries --days 3
```

This form was checked in PowerShell from another directory, on the 0-request `starters-local` command.

To keep the other items current, run the same way, with yesterday's date: `capture.py officials --start 2026-11-28 --end 2026-11-28` (about 1 request per game), `capture.py polls --seasons 2027` (a few requests on Monday), `capture.py starters-local` (0 requests). Scheduling would mean one Windows task through `run_supervisor` at a fixed morning time, below normal priority, with the 6,000-request cap as the safety stop. I did not register anything. Because injuries are empty, the injury snapshot has no value until ESPN starts publishing; running it weekly is enough to notice.

## Files

Code: `scripts/ncaab_research/data_261128/` (`capture.py`, `nd_common.py`, `nd_pit.py`, `coverage.py`). Tests: `tests/research/test_ncaab_newdata_261128.py` (27 tests: 24 offline, 3 read the untracked data and skip if it is absent). Data (untracked): `data/research/ncaab_market/new_261128/` (`rosters`, `polls`, `game_facts`, `injuries`, `slate`, `teams`, `skips`, `run_log` JSONL). Tracked sample and coverage: `outputs/ncaab/new_data_261128/`.

## Disclosures

- Game summaries are parsed for officials, starter flags and ids; the raw 370 KB payload is not stored (only its hash), because it holds scores. Roster and poll payloads are stored slimmed.
- `polls.jsonl` keeps each ranked team's win-loss record as printed in the poll. It is known at release, but it is an aggregate of past results; drop the field for a strict no-results store.
- The poll release rule was tightened after review (two rows had a `lastUpdated` at or before the week stamp). Stored rows were recomputed from their raw fields; nothing was refetched.
- While probing the local box schema I saw one 2026-11-02 game's final score on screen. It was not used.
- The 1,500 local player boxes include 319 games against non-D1 teams; their starters are stored but excluded from coverage.
