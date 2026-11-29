# NCAAB: other data sources that could improve result prediction (2026-11-28)

Written for Vincent. Research only: nothing served, configured, scheduled, scored or bought was changed. The goal is
more accurate predictions of margin, total and winner, not betting. No account was created, nothing behind a login was
touched, and every site below was checked for robots.txt and a terms page before any data was pulled.

## The answer in plain words

**Almost every independent ratings and injury site is closed to us, and the open ones add little. Two things are worth
building, and both are built and captured.**

1. **Who actually starts, known at tip (best new idea).** ESPN lists the starting five only once the game is live, so
   the closing line cannot contain it. A regular starter missing from the starting five (late scratch, rest, hurt) is
   the closest public stand-in for the injury feed ESPN does not publish. History is free: 4 prior seasons already sit in
   our local player boxes (zero requests). Honest label: this is tip-time information, later than the close, so a
   model can use it at tip (for example a live or at-tip read), not before the line is posted. Forward capture polls live
   games after tip.
2. **ESPN's own pre-game forecast (BPI win probability and predicted margin).** Available for every past game, with a
   stamp for when it was computed. Different model, same kind of information as the line (team strength), so I expect
   little, but it is the only independent ratings engine we are allowed to read with history. History is "PIT-probable"
   (stamped before tip for 97% of sampled games, 116 of 120; unchanged on a re-fetch of 60 games), not proven frozen.
3. **Open-to-close line movement** needs no new data (the ESPN lines we already hold have the opening number). Tested
   because it was on the task list; expected to add nothing.

**Refused (FORBIDDEN, not scraped):** Barttorvik (robots.txt blocks ClaudeBot and anthropic-ai outright, plus its
time-machine pages and every `.json` file), KenPom (same AI-bot block; paid), TeamRankings (terms: no copying or
storing, only through their interface), ScoresAndOdds (terms ban scraping and automated access), Massey (robots blocks
`/data/` and `/scores.php`, which is where the page loads its data from). I loaded one or two pages of TeamRankings and
ScoresAndOdds before reading their terms (probes; nothing kept, files deleted).

**Not available at all:** public injury reports for men's college basketball (ScoresAndOdds' NCAAB injury page says
"No injuries to report" for all 532 teams listed; the CBS Sports injury page has no entries; ESPN is empty, per the
earlier study). Referee crews are only published after the game. Social posts need a login (Bluesky answered 403).

**Backtestable now:** BPI forecast (2 prior seasons captured, a third optional), starters at tip (4 prior seasons, local),
line movement (4 prior seasons, local). **Forward-only:** everything else (Haslametrics, Polymarket price series,
NET and similar current snapshots).

The prior-season usefulness result is in the last section.

## Ranked shortlist (new information x availability)

| Rank | Source | New info beyond the line | Availability | Status |
|---|---|---|---|---|
| 1 | Same-game starters at tip (ESPN boxes) | MEDIUM (the one fact the close cannot hold; but stand-in for injuries, not injuries) | 4 seasons local, forward poll | built, captured |
| 2 | ESPN BPI predictor | LOW (team strength again) | history 2022-23 onward, PIT-probable | built, 2 seasons captured |
| 3 | Open-to-close movement (ESPN lines held) | LOW | 4 seasons local | tested, no new capture |
| 4 | Polymarket price series (own archive) | LOW to MEDIUM (a second market's belief) | forward only: 629 NCAAB events since 11-10 | not built (already archived) |
| 5 | Haslametrics (shot profile, momentum, last-5) | LOW to MEDIUM | current snapshot only, forward-only; terms not found | not built |
| 6 | Multi-book lines (The Odds API, paid) | LOW to MEDIUM (noise reduction of the number) | paid key, history from 2020 | operator decision |
| 7 | Sports-Reference, Warren Nolan, NCAA NET | LOW (result-based ratings) | season-end or current only | not built |

## Feasibility table

Legend. Terms: ALLOWED (robots permit it and I found no ban), UNCLEAR (could not read the terms or robots; same
status as the ESPN endpoints the repo already uses), FORBIDDEN (robots or terms ban automated access; not scraped).
History: PIT = timestamped pre-game values usable for backtests; SNAPSHOT = only current or season-end values.

| Source | URL | Contains | Cost | Terms | History and PIT | Use for result prediction | New info beyond the line | Rate limit seen | Effort |
|---|---|---|---|---|---|---|---|---|---|
| ESPN predictor (BPI) | `sports.core.api.espn.com/v2/sports/basketball/leagues/mens-college-basketball/events/{id}/competitions/{id}/predictor` | per game: predicted win %, predicted margin, matchup quality, `lastModified` | free, no key | UNCLEAR (robots.txt of the API hosts returns 403; the repo already uses these hosts) | 2022-23 onward answers; PIT-probable: stamp before tip in 116 of 120 sampled games (median 12-15 h), 4 early-season games stamped after tip are excluded by rule; 60 of 60 unchanged on re-fetch | margin and winner: add (BPI minus line) | LOW: a ratings forecast of the same strength the line already prices; may carry a different preseason prior | none in about 2,000 requests at 4 per second | done (`d2_predictor.py`) |
| ESPN game boxes (starters) | `site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/summary?event={id}` | starter flag per player, shown only once the game is live | free | UNCLEAR (same as above) | 2017 onward locally; 2023-2026 used; flag is fixed at tip so it is PIT at tip, NOT before the close | margin and total: regular starters missing from the five | MEDIUM at tip (cannot be in the close if unannounced); LOW before tip (no pre-tip feed) | none | done (`d2_starters.py`) |
| ESPN open/close lines | `.../events/{id}/competitions/{id}/odds` (already in `espn_lines.jsonl`) | one book, open and close number | free | UNCLEAR | 4 seasons local | movement as a feature | LOW (the close absorbs the move) | none | 0 requests |
| Barttorvik T-Rank | `barttorvik.com` | daily ratings (time machine), game predictions, player data, transfers | free | **FORBIDDEN**: robots disallow ClaudeBot and anthropic-ai, `/*.json`, time-machine, `matchup.php`, `playerstat.php`; Crawl-Delay 10 | would be the best PIT history (time machine) but cannot be read | n/a | would be MEDIUM | n/a | not scraped |
| KenPom | `kenpom.com` | ratings, FanMatch predictions | paid | **FORBIDDEN** (robots block ClaudeBot, anthropic-ai; subscription) | archived daily only for subscribers | n/a | LOW to MEDIUM | n/a | not scraped; price not checked |
| TeamRankings | `teamrankings.com/ncaa-basketball/ranking/predictive-by-other?date=YYYY-MM-DD` | daily team ratings back several seasons (the `date` parameter works) | free pages | **FORBIDDEN**: terms bar copying or storing contents and access other than through their interface | PIT by date | n/a | LOW (another ratings engine) | n/a | not scraped (3 probe pages loaded, deleted) |
| ScoresAndOdds | `scoresandodds.com/ncaab` | several books' open/current numbers, consensus, injuries page | free | **FORBIDDEN**: terms ban spidering, scraping and automated means | current day only (date parameter ignored in my probe) | n/a | would be LOW to MEDIUM | n/a | not scraped (3 probe pages, deleted) |
| Massey Ratings | `masseyratings.com/cb/ncaa-d1/ratings` | composite and own ratings, game predictions | free | **FORBIDDEN** for bots: robots disallow `/data/` and `/scores.php`; the page loads data from there | n/a | n/a | LOW | n/a | not scraped |
| Haslametrics | `haslametrics.com/ratings.php?yr=YYYY` | efficiency, shot-type profile, momentum, last-5 | free | UNCLEAR (empty robots.txt, no terms page found) | season-end per year; Wayback keeps only a few snapshots a season, not daily; forward-only for PIT | team strength and style | LOW to MEDIUM | none (1 page) | forward snapshot ~1 request/day; not built |
| EvanMiya | `evanmiya.com` | player-based ratings, game predictions | home page free; the rest needs login/subscription | UNCLEAR (no robots.txt; gated) | n/a | player-level availability adjustment (this is the model type that could matter) | MEDIUM if it were open | n/a | not scraped; one public home page loaded |
| Sports-Reference CBB | `sports-reference.com/cbb/` | season SRS, game logs | free | UNCLEAR (robots allow most `/cbb/`, 20-requests-a-minute convention; terms not read) | season-end values, not PIT | none | LOW | n/a | not scraped |
| NCAA NET / Warren Nolan | `warrennolan.com/basketball/2027/net`, `ncaa.com` rankings | NET ranks, quadrants | free | Warren Nolan robots allow all, no terms page found; ncaa.com robots allow rankings (UNCLEAR) | current snapshot; result-based | none | LOW | 1 page | not built |
| CBS Sports injuries | `cbssports.com/college-basketball/injuries/` | injury list | free | robots allow; terms not read | page held no entries on 11-28 | injury flag | none today | 1 page | not built (empty) |
| Rotowire | `rotowire.com` | player news | free/paid | UNCLEAR (robots and an AI policy file; not scraped) | current only | injury text | unknown | n/a | not scraped |
| Sportsbook Review Online archive | `sportsbookreviewsonline.com/scoresoddsarchives/ncaabasketball/` | open and close for 2007-08 to 2020-21 (xlsx) | free | robots allow all; terms not read | PIT-ish, but no overlap with our seasons | extra seasons of a second line | LOW | 1 page | not built |
| Bluesky / Reddit / X | public posts | beat-writer availability news | free in theory | Bluesky search answered 403 without a login; Reddit/X need login or forbid scraping | n/a | availability | would be MEDIUM if reachable | n/a | not used |
| Polymarket NCAAB prices | our own `market_quotes.db` | 288,587 quotes, 629 events, 2026-11-10 to 2026-11-28 | already held | ours | forward only (no prior-season prices) | a second market's belief | LOW to MEDIUM | n/a | already archived |
| ESPN play-by-play | `.../summary?event={id}` `plays` | plays, scoring, clock | free | UNCLEAR | no shot coordinates in the sampled game, so shot quality is not buildable | pace and style | LOW (box scores already hold it) | n/a | not built |
| Referees | ESPN `gameInfo.officials` | crew | free | UNCLEAR | post-game only | totals | none before tip | n/a | previous-crew capture exists (other session) |
| Wikipedia page views | `wikimedia.org/api/rest_v1/metrics/pageviews` | daily views per article | free, open API | ALLOWED (public API) | daily history PIT | spike as a star-injury detector | LOW (stars only; needs player-to-page mapping) | not probed | not built |

**Paid, for the operator to decide (nothing bought):** The Odds API (`the-odds-api.com`): free plan 500 credits a month with
no history; USD 30 a month for 20,000 credits with historical odds, USD 59 for 100,000, USD 119 for 5 million. A key
is required, so I did not use it. It would give many books' lines, which can reduce the noise in the number. KenPom is a
paid subscription whose price I did not check. CBBD needs a key (earlier decision).

## Capture design (what was built)

Code: `scripts/ncaab_research/data2_261128/` (`d2_common.py`, `d2_predictor.py`, `d2_starters.py`,
`d2_usefulness.py`). One request in flight, 0.25 to 0.3 s between calls, exponential backoff, `Retry-After`
honoured, a hard cap of 4,000 requests per source per run (the code refuses more), resume by skipping stored events,
append-only JSONL under `data/research/ncaab_market/new2_261128/` (git-ignored). Nothing is scheduled.

Daily commands for the forward captures (one line each, run from the repo root; not scheduled):

```
E:\MP\.venv\Scripts\python.exe E:\MP\scripts\ncaab_research\data2_261128\d2_predictor.py forward --days 3
E:\MP\.venv\Scripts\python.exe E:\MP\scripts\ncaab_research\data2_261128\d2_starters.py forward
```

The predictor snapshot is about 1 request per scheduled game plus 3 scoreboard calls, once a day in the morning.
The starters poll must run repeatedly through the evening to catch each game just after tip (for example every 10
minutes from 11:00 to 23:30 ET); each run costs 1 to 2 scoreboard calls plus 1 per newly live game. If the operator
schedules it, use one Windows task through `run_supervisor`, below normal priority, the cap as the safety stop.

PENDING-RESULTS-MARKER
