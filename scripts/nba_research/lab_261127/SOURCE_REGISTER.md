# NBA lab 261127 - source register (quick-261127-3kr T1)

Probed 2026-11-27 between 03:27 and 03:30 ET: 21 public GETs in total (cap 25). Each used the generic
User-Agent `Mozilla/5.0` (the one Wikipedia retry used a generic browser string), paced 2 s apart, with no
retries and nothing about the project or user in headers, parameters or URLs. Responses are saved under
`data/research/nba_lab_261127/external/probes/`, with their sha256 values in `probe_log.json` and in
`base_manifest.json`.

No data fetch followed the probes. The two candidate data sources failed their gate: the arena coordinates
were refused and Basketball-Reference's terms could not be read. The cost, limit and terms cells quote only
the source's own page. Anything not read is marked UNVERIFIED.

Time-status key:
- **HIST-PIT**: historical and timestamped.
- **FWD-ONLY**: usable going forward only.
- **CURRENT-ONLY**: unusable for walk-forward.

Verdicts: USE, CAPTURE, DATA-GAP, EXCLUDED-TERMS.

| source | URL / API | key | cost | rate limit / terms (as read) | time status | would supply | probe (HTTP) | verdict |
|---|---|---|---|---|---|---|---|---|
| ESPN site scoreboard | `site.api.espn.com/.../nba/scoreboard?dates=` | none | free | Disney terms (read) forbid "access, monitor, copy or extract ... using robot, spider, script, or other automated means ... data mining or web scraping"; no published limit | HIST (post-game facts) | schedule, scores | 200, 154 KB | USE (held index only; terms flag for the operator) |
| ESPN summary (boxscore / plays / gameInfo) | `.../nba/summary?event=` | none | free | same Disney terms | HIST post-game; fetch-time keys LEAKY | box, play-by-play, officials | 200, 398 KB | USE (held files, allowlisted keys); no new bulk capture (terms) |
| ESPN injuries endpoint | `.../nba/injuries` | none | free | same Disney terms | CURRENT-ONLY (live snapshot) | live injury list | 200, 1.1 MB | DATA-GAP for walk-forward (current-only) |
| ESPN core odds / movement | `sports.core.api.espn.com/.../events/{id}/competitions/{id}/odds` | none | free | same Disney terms | close BENCHMARK; teamrankings movement HIST-PIT 2016-17 .. 2022-23 only | per-book close, opens 2023-24 on, movement | 200, 13 KB | USE (held archive only) |
| Official NBA injury report PDFs | `official.nba.com/nba-injury-report-2025-26-season/` | none | free | NBA.com terms page fetched; no match for scrape / robot / spider / crawl / data mining / automated means in its 72k characters of server-rendered text, but the page may load part of the terms client-side, so completeness is UNVERIFIED; the report page says reports "are updated on continual basis throughout day" (PDF links) | HIST-PIT (held 2021-22 on, `observed_at_utc`) | official status by report time | 200, 207 KB | USE (held) |
| NBA referee assignments | `official.nba.com/referee-assignments/` | none | free | page states "Referee assignments are posted at approximately 9:00am ET each game day" | FWD-ONLY: the page shows the current day only; no held pregame capture with a fetch time | crew per game before tip | 200, 36 KB | CAPTURE (proposal). Historical officials come from post-game summaries only: PIT_UNVERIFIED-HISTORICAL. N12 gate: the publication time was read (9:00am ET, pregame) |
| stats.nba.com public endpoints | `stats.nba.com/stats/leaguedashlineups?...` | none (unofficial) | free | NBA.com terms (above); endpoint undocumented | HIST (season aggregates; no per-game PIT stamp) | tracking, lineups, on/off, hustle | ReadTimeout (15 s, no retry) | DATA-GAP (probe failed) |
| pbpstats | `api.pbpstats.com/get-totals/nba?...` | none | free | terms UNVERIFIED (the home page is a JS shell, 517 bytes) | HIST season totals; per-game PIT not verified | possession-level team and lineup stats | 200, 217 KB JSON (team totals) | DATA-GAP (terms UNVERIFIED; held play-by-play covers the same possessions in-lab) |
| Basketball-Reference preseason odds / win totals | `basketball-reference.com/leagues/NBA_2025_preseason_odds.html` | none | free | terms and bot-traffic pages returned 403 to the generic client: UNVERIFIED | preseason (pre-opener) numbers, no capture time | preseason win totals (N14) | 200, 149 KB (page); terms 403, bot policy 403 | DATA-GAP (terms unreadable and the bot page refused the client: no further fetch; N14 dropped) |
| Basketball-Reference lineup pages | same site | none | free | as above | HIST season aggregates | lineup data | not probed (same terms gate) | DATA-GAP |
| Cleaning the Glass | `cleaningtheglass.com` | account | subscription; price not found in the page text read: UNVERIFIED | UNVERIFIED | HIST (garbage-time-filtered team stats) | filtered four factors | 200, 27 KB | DATA-GAP (paid, terms unread; in-lab garbage-time filter replaces it) |
| Synergy / Second Spectrum | `secondspectrum.com` | enterprise | UNVERIFIED | UNVERIFIED | HIST tracking (licensed) | player tracking, rim deterrence | 401, 35 bytes | DATA-GAP (licensed, not reachable) |
| The Odds API historical odds | `the-odds-api.com`, `/historical-odds-data/` | API key | pricing page: free 500 credits per month; paid "20K" $30 per month and "100K" $59 per month list historical odds; whether the free tier includes historical odds cannot be read from the stripped page text (UNVERIFIED) | per-plan credits (page); terms UNVERIFIED | HIST-PIT: "featured markets available from June 6th 2020, snapshots taken at 10 minute intervals. From September 2022 ... 5 minute intervals" | timestamped book snapshots (a captured close, line movement) | 200 / 200 | CAPTURE (operator decision: paid key; would replace the uncaptured close for 2020-21 on) |
| Kaggle closing lines | held (`closing_lines/PROVENANCE.json`) | none | free | CC0-1.0 and CC BY 4.0 (provenance file) | BENCHMARK (no capture time) | closing spread, total, ML devig | held, not probed | USE (benchmark only) |
| Polymarket US / intl | held (runtime snapshots, `polymarket_intl/`) | none / held | free | Polymarket terms (read) forbid "data mining tools, robots, crawlers, or similar data gathering and extraction tools" on the Site; the held US data comes from the gateway API the system already uses | CURRENT-ONLY | executable asks, ladders | terms page 200 | USE for outcome-free current-season descriptives only (Task 3) |
| Arena coordinates (30 arenas) | Wikipedia `List_of_National_Basketball_Association_arenas` (API and page) | none | free | Wikipedia refused the generic User-Agent (403 twice; its policy wants an identifying UA, which this task may not send) | static | arena latitude / longitude (N7 travel km) | 403 / 403 | DATA-GAP (N7 keeps its schedule-only parts: time zones from team identity, consecutive road games, altitude by team) |

## Gate inputs for Task 2

- **N7 travel km**: DATA-GAP (no arena source). Schedule-only parts remain.
- **N12 referee crew**: the publication time was read: "approximately 9:00am ET each game day", pregame.
  The held historical officials come from post-game summaries with no pregame fetch time, so N12 stays
  PIT_UNVERIFIED-HISTORICAL and can never carry a GO alone.
- **N13 stint RAPM**: stints NOT-BUILT in Task 1 (see `base_manifest.json`), so the gate fails closed.
- **N14 preseason win totals**: DATA-GAP. The Basketball-Reference terms could not be read and the bot page
  refused the client, so nothing was fetched.
- **Player tracking (rim deterrence, hustle)**: DATA-GAP. stats.nba.com timed out and Second Spectrum and
  Synergy are licensed.
- **Trade-deadline dates**: not probed; proxied by the All-Star break (PROXY), as the plan allows.
- **anchor-v10 proxy (Task 1 baseline)**: a post-commit scan of every provider key in `espn_lines.jsonl`, all
  seasons, found ML price keys only (`ml_implied_*`); there are no spread or total price keys. The rule's
  NOT-COMPUTABLE status for the devig-lean proxy therefore holds in every season.

## Terms flags for the operator

- **ESPN (Disney) terms.** They prohibit automated extraction. The project's existing ingestion and the held
  research files depend on ESPN. This task adds no new ESPN capture.
- **Polymarket site terms.** They prohibit robots and crawlers on the Site. The held data comes from the
  Polymarket US gateway API.
