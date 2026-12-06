# External feature-source register (quick 261127-2zu, Task 1)

Probed 2026-11-27 between 07:45 and 08:30 UTC. Rules followed:

- At most one GET per source endpoint, with a generic User-Agent: `Mozilla/5.0`, or for CBBD the client's `Mozilla/5.0 (compatible; research-data-client/1.0)`.
- No project or user detail was sent in any header, parameter or URL.
- Bodies are kept under the gitignored `data/research/ncaab_market/feature_lab_261127/probes/`.
- For historical events, only types, keys and counts were printed, never values.
- No request went to barttorvik.

Costs and terms are marked UNVERIFIED unless the source's own page was read in this task. An HTML page that answered with HTTP 403 was not read.

Some home-page URLs were GUESSED, not taken from a link: `cbbdata.aweatherman.com`, `synergysports.com`, `shotquality.com` and the ESPN core weekly-ranks path. A ConnectError or 404 on a guessed URL says nothing about the source itself.

API call budget used by this task:

- **CBBD:** 19 calls (7 probes and 12 season pulls), against a cap of 100. 2,731 calls remained after the last pull, as reported by `x-calllimit-remaining`. The CBBD home page says "Football and basketball API calls share one monthly limit".
- **cbbdata:** 0 calls, against a cap of 30. There are no credentials: `CBBDATA_API_KEY`, `CBBDATA_USERNAME` and `CBBDATA_PASSWORD` are all absent from the environment, and no login was attempted.

Point-in-time labels used in the table:

- **PIT backfill:** historical, point-in-time-safe.
- **History input:** a post-game record, usable only as history for later games.
- **Going-forward only:** usable only from a capture job started now.
- **Current-season-only:** unusable for walk-forward.
- **Leaky:** a season-final value served for in-season dates.

## Summary of verdicts

| # | Source | Verdict | Cost | Point in time |
|---|---|---|---|---|
| 1 | CBBD games/teams | USE (held 2014+, not needed: ESPN boxes cover the cohort) | free key, shared monthly limit | history input |
| 2 | CBBD games/players | USE (redundant with held ESPN player boxes, not fetched) | free key | history input |
| 3 | CBBD plays/game | DATA-GAP (one call per game, about 40k calls, more than 13 months of quota) | free key | history input |
| 4 | CBBD rankings (AP and Coaches poll weeks) | USE: N15 | free key, 7 calls | PIT backfill (poll date) |
| 5 | CBBD ratings/adjusted | DATA-GAP (leaky in season; prior-season use covered internally by V9/N12) | free key | leaky |
| 6 | CBBD teams/roster | USE: N13 | free key, 7 calls | PIT backfill (season roster; caveat below) |
| 7 | CBBD coaches | DATA-GAP (HTTP 404 on the single probe), so N14 is dropped | n/a | n/a |
| 8 | CBBD recruiting/players | USE (available; not used by this rule, candidate for a later grid) | free key | PIT backfill (pre-season) |
| 9 | cbbdata Torvik ratings archive | DATA-GAP (no cbbdata credentials) | UNVERIFIED (home page ConnectError) | PIT backfill, per the existing fetcher's docstring (UNVERIFIED here) |
| 10 | Barttorvik direct | EXCLUDED-OPERATOR-RULE (never scrape barttorvik; no request sent) | n/a | n/a |
| 11 | Sports-Reference CBB | DATA-GAP (HTTP 403 on both its bot-traffic and terms pages; terms UNVERIFIED) | UNVERIFIED | history input (scrape only) |
| 12 | stats.ncaa.org | DATA-GAP (no API; terms UNVERIFIED) | UNVERIFIED | history input |
| 13 | KenPom | DATA-GAP (HTTP 403; subscription site; archive PIT UNVERIFIED) | UNVERIFIED | UNVERIFIED |
| 14 | EvanMiya | DATA-GAP (subscription and login wall; cost UNVERIFIED) | UNVERIFIED | current-season-only as observed |
| 15 | Haslametrics | DATA-GAP (current ratings only; no dated archive seen) | free public pages (no price on the home page) | current-season-only (CAPTURE possible going forward) |
| 16 | ShotQuality / Synergy | DATA-GAP (commercial; ShotQuality returned a 3 KB app shell, Synergy a ConnectError) | UNVERIFIED | UNVERIFIED |
| 17a | ESPN summary: play-by-play | EXCLUDED-TERMS pending an operator decision (see the ESPN terms note) | free, about 4.5 h at 0.4 s | history input |
| 17b | ESPN core predictor (BPI) | EXCLUDED-TERMS pending an operator decision; CAPTURE candidate | free, about 4.5 h for one call per game | PIT on one probe, UNVERIFIED in general |
| 17c | ESPN core officials | DATA-GAP (assignment time unknowable; only post-game evidence) | free | not PIT-verifiable |
| 17d | ESPN team roster | DATA-GAP (current-season-only: the 2026-27 roster) | free | current-season-only |
| 17e | ESPN rankings | DATA-GAP (current week only); historical weekly path 404 (guessed path) | free | current-season-only |
| 18 | AP poll history | USE via CBBD rankings (row 4) | see row 4 | PIT backfill |
| 19 | 247Sports / On3 recruiting and transfer trackers | DATA-GAP (247: 3 KB shell; On3: HTTP 403; terms UNVERIFIED). Transfers are derived internally from ESPN athlete ids (N8) | UNVERIFIED | going-forward only |
| 20 | Held cbbdata arena table | USE: V8, N11 | held | today's arenas applied to the past (caveat) |
| 21 | ESPN play-by-play backfill (garbage time, shot zones) | EXCLUDED-TERMS pending an operator decision; design below | about 4.5 h of requests, about 15 GB raw | history input |

## Source details

**1-8. CollegeBasketballData (CBBD) API**

Base URL: `https://api.collegebasketballdata.com`. The key is loaded only through `runtime_paths.load_dotenv_into_environ` and was never printed. Probes ran with season 2024, plus one 2018 game for plays.

- **Terms and cost:** read from `collegebasketballdata.com` (home page, one fetch).
  - Football and basketball API calls share one monthly limit.
  - API keys, packs, website accounts and Patreon membership are separate.
  - The page lists paid CSV packs ($39 Starter Pack, $25 March Madness Pack). Those are packs, not API access.
  - The API tier prices were not parsed, so they are UNVERIFIED.
  - This account's limit is 3,000 calls a month, per the client docstring and the quota header.
- **games/players:** HTTP 200, 236 team-games for one day.
  - Per player: athleteSourceId, minutes, usage, offensiveRating, defensiveRating, shooting splits and more.
- **plays/game/{id}:** HTTP 200, 342 plays.
  - Each play has playType, score state, secondsRemaining, shootingPlay, scoreValue and `shotInfo`.
  - `shotInfo` was null on this 2018 game, so shot zones are UNVERIFIED for older seasons.
- **rankings:** HTTP 200, 1,825 rows for 2024: AP Top 25 (926) and Coaches Poll (899), regular season and postseason.
  - Each row has pollDate (the first is 2023-10-16, the pre-season poll), week, ranking, points and firstPlaceVotes.
  - The team id crosswalks through `teams/roster.teamSourceId`, which is the ESPN team id.
- **ratings/adjusted:** HTTP 200, 362 rows, with one season-level offensive, defensive and net rating per team.
  - There is no date, so the values are season-final, which is leaky for in-season games.
- **teams/roster:** HTTP 200, 1,546 teams (all divisions).
  - Players have sourceId (the ESPN athlete id), height in inches (12,696 of 14,058 players), startSeason and endSeason.
  - startSeason is the first season **with that program**: 7,450 of 14,058 players in 2024 have startSeason 2024. It measures tenure with the program, not class or experience.
- **coaches:** HTTP 404 on `coaches?season=2024`. One probe only; the path may differ, but a second probe was not spent.
- **recruiting/players:** HTTP 200, 289 recruits for 2023, with stars, rating, ranking, committedTo and athleteId.

**9. cbbdata (Torvik archive)**

Endpoint `https://www.cbbdata.com/api`, through `scripts/fetch_ncaab_cbbdata_archive.py`.

- The account key is absent, so the source was not used and no login was attempted.
- The public home page `cbbdata.aweatherman.com` returned a ConnectError, so the terms and cost are UNVERIFIED.
- The fetcher describes daily T-Rank snapshots: a PIT backfill if available. This is the strongest external-rating candidate.
- It needs the operator to register a cbbdata account. Free or paid is UNVERIFIED.

**11-16. Public analytics sites**

| Site | Result |
|---|---|
| Sports-Reference | 403 on both `bot-traffic.html` and `termsofuse.html` |
| KenPom | 403 on the home page |
| On3 | 403 on the home page |
| stats.ncaa.org | 200 on the home page; the terms link was not followed |
| EvanMiya | 200; "Subscribe", "Log In", "Sign Up"; price tokens without context |
| Haslametrics | 200; free pages, current ratings only |
| ShotQuality | 200 (3 KB shell) |
| Synergy | ConnectError |

None was used. Every cost and term for these sites is UNVERIFIED.

**17. ESPN site and core APIs: terms note (important)**

The page `disneytermsofuse.com/english/` (the Disney Terms of Use) was read in one fetch. Its clause (x) prohibits users to "access, monitor, copy or extract the Disney Products using a robot, spider, script, or other automated means, including ... data mining or web scraping or otherwise compiling, building, creating or contributing to any collection of data, data set or database".

That ESPN's API endpoints are governed by these terms is UNVERIFIED: no ESPN page was read to confirm the link. Treat this as a flag for the operator, not a finding.

The project's existing ESPN archives predate this task and were not re-fetched here. Any NEW bulk ESPN backfill would fall under the clause if it applies: play-by-play (17a, 21) and the predictor (17b). Each is therefore labelled EXCLUDED-TERMS pending an explicit operator decision, rather than USE.

Probe results, one each, on a 2018 burn-in event outside the cohort:

- **Summary:** HTTP 200, 375 KB.
  - Keys: boxscore, gameInfo (venue, attendance, officials), plays, winprobability, pickcenter, odds, againstTheSpread, standings.
  - 331 plays, all with `coordinate`; 165 shooting plays; 18 play types. Shot zones and garbage time are therefore derivable.
- **Core predictor:** HTTP 200. Statistics are teampredwinpct, teampredmov, gameProjection, matchupquality and others.
  - `lastModified` was 2017-12-01T08:35Z against a tip at 2017-12-02T01:00Z, so pre-tip on this one probe.
  - PIT is UNVERIFIED for other events, because a later edit would move lastModified past the tip.
- **Core officials:** HTTP 200, 3 officials. There is no assignment timestamp, so the data is not PIT-verifiable and is post-game evidence only.
- **Team roster:** 2026-27 roster only, with height, weight and experience years: current-season-only.
- **Rankings:** current week only. The guessed historical weekly path returned 404.

**20. Held arena table**

`data/research/ncaab_external/cbbdata/data__teams/all_44136fa355b3.parquet`: 364 teams with espn_id, arena latitude and longitude, elevation and primary arena. It holds TODAY's arenas, applied to past seasons (caveat). It gives travel km, time-zone change and elevation difference (V8, N11).

**21. Play-by-play backfill design (not built)**

- **Scope:** cohort seasons 2019-2026, about 40,000 games, plus history seasons.
- **Requests:** one ESPN summary GET per game at 0.4 s, about 4.5 h with a single worker, about 15 GB raw. Alternatively CBBD plays/game at one call per game, which the 3,000-a-month quota rules out.
- **What it adds:** garbage-time-adjusted margins (drop possessions once the win probability or the score margin passes a pinned cut late in the game) and rim/mid/three shot shares from coordinates.
- **PIT:** history input only, strictly-before-day like every other box feature.
- **Blocker:** the ESPN terms note above. The operator must decide before any build.
