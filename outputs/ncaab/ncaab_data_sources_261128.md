# NCAAB: other data sources that could improve result prediction (2026-11-28)

Written for Vincent. Research only: nothing served, configured, scheduled, scored or bought was changed. The goal is
more accurate predictions of margin, total and winner, not betting. No account was created, nothing behind a login was
touched. For every site I read robots.txt first; for the few where I had to load a page to find the terms link
(TeamRankings, ScoresAndOdds) I loaded a handful of probe pages before I could read the terms, and kept none of them.

## The answer in plain words

**Almost every independent ratings and injury site is closed to us, and the open ones add little. I built and captured the
two best open candidates, plus tested line movement, on four prior seasons. None of the three improves margin, total or
winner prediction beyond the closing line: all 10 pre-registered tests came back NO-GAIN (the fitted weights on the new
features are close to zero, and no improvement interval reaches above +0.02 points of average error).** The line already
holds what these sources know.
The one thing that could still help, a real timestamped injury and lineup feed, does not exist publicly for men's
college basketball.

1. **Who actually starts, known at tip.** ESPN lists the starting five only once the game is live, so the closing line
   cannot contain it. A regular starter missing from the starting five is the closest public stand-in for the injury feed
   ESPN does not publish. History is free (4 prior seasons already in our local player boxes, zero requests).
   Honest label: this is tip-time information, later than the close. **Result: no gain** (regular starters missing from
   the five, two definitions, margin, total and winner; 4,109 to 4,125 holdout games each).
2. **ESPN's own pre-game forecast (BPI win probability and predicted margin).** Available for every past game with a
   stamp for when it was computed. **Result: no gain**: ESPN's forecast correlates 0.96 with the line and the line
   fully absorbs it (weight on the difference: -0.004). History is "PIT-probable" (stamped before tip for 94% of
   2024-25 and 99% of 2025-26 games; 160 of 160 same-evening re-fetches unchanged), not proven frozen.
3. **Open-to-close line movement** needs no new data (the ESPN lines we hold have the opening number). **Result: no
   gain**, as expected.

**Refused (FORBIDDEN, not scraped):** Barttorvik (robots.txt blocks ClaudeBot and anthropic-ai outright, plus its
time-machine pages and every `.json` file), KenPom (same AI-bot block; paid), TeamRankings (terms: no copying or
storing, only through their interface), ScoresAndOdds (terms ban scraping and automated access), Massey (robots blocks
`/data/` and `/scores.php`, which is where the page loads its data from). I loaded one or two pages of TeamRankings and
ScoresAndOdds before reading their terms (probes; nothing kept, files deleted).

**Not available at all:** public injury reports for men's college basketball (ScoresAndOdds' NCAAB injury page says
"No injuries to report" for all 532 teams listed; the CBS Sports injury page has no entries; ESPN is empty, per the
earlier study). Referee crews are only published after the game. Social posts need a login (Bluesky answered 403).

**Backtestable now (and now tested):** BPI forecast (2024-25 and 2025-26 captured), starters at tip (2022-23 to 2025-26,
local), line movement (2023-24 to 2025-26; the stored 2022-23 lines have no opening number). **Forward-only:** everything
else (Haslametrics, Polymarket price series, NET and similar current snapshots); see the last section for how long each
would need before it can be read.

The full prior-season result, coverage, mapping and disclosures are in the last section.

## Ranked shortlist (new information x availability)

| Rank | Source | New info beyond the line | Availability | Status |
|---|---|---|---|---|
| 1 | Same-game starters at tip (ESPN boxes) | expected MEDIUM, measured: none detectable (the line already prices known absences; this is a stand-in for injuries, not injuries) | 4 seasons local, forward poll | built, captured, tested |
| 2 | ESPN BPI predictor | expected LOW, measured: none (line absorbs it) | answers back to 2022-23; 2 seasons captured; PIT-probable | built, captured, tested |
| 3 | Open-to-close movement (ESPN lines held) | expected LOW, measured: none | 3 seasons local | tested, no new capture |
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
| ESPN predictor (BPI) | `sports.core.api.espn.com/v2/sports/basketball/leagues/mens-college-basketball/events/{id}/competitions/{id}/predictor` | per game: predicted win %, predicted margin, matchup quality, `lastModified` | free, no key | UNCLEAR (robots.txt of the API hosts returns 403; the repo already uses these hosts) | answers back to 2022-23; PIT-probable: stamp before tip for 94% (2024-25) and 99% (2025-26) of games (median 12-14 h before tip); later-stamped rows are excluded by rule; 160 of 160 unchanged on re-fetch | margin and winner: add (BPI minus line) | LOW, and measured as none (correlation with the line 0.96; weight on the difference -0.004) | no 429 or 5xx in 12,347 requests at about 4 per second | done (`d2_predictor.py`) |
| ESPN game boxes (starters) | `site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/summary?event={id}` | starter flag per player, shown only once the game is live | free | UNCLEAR (same as above) | 2017 onward locally; 2023-2026 used; flag is fixed at tip so it is PIT at tip, NOT before the close | margin and total: regular starters missing from the five | expected MEDIUM at tip; measured none detectable | none | done (`d2_starters.py`) |
| ESPN open/close lines | `.../events/{id}/competitions/{id}/odds` (already in `espn_lines.jsonl`) | one book, open and close number | free | UNCLEAR | 3 seasons local (2023-24 on) | movement as a feature | LOW, measured none | none | 0 requests |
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
| Wikipedia page views | `wikimedia.org/api/rest_v1/metrics/pageviews` | daily views per article | free, open API | UNVERIFIED (public API, not probed) | daily history PIT | spike as a star-injury detector | LOW (stars only; needs player-to-page mapping) | not probed | not built |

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

## Prior-season usefulness check (what was found)

Pre-registered before any prior-season outcome was read: addendum 1 (`scripts/ncaab_research/data2_261128/addendum_data2_261128.json`,
sha256 `2f63750d1de6`, commit `270b2a03`), then addendum 2 (`..._v2.json`, sha256 `47f9cec2790e`, commit `f49ef18e`) which
added three exploratory tests after the first read (K=10, Holm over all ten; the first seven reproduce exactly). Outcomes were
read for 2022-23 to 2025-26 only; season 2026-27 is refused in code and was never read or joined. Decision: baseline is the
closing line plus a fitted intercept; the extension adds one feature with one coefficient (OLS for margin and total, logistic
for winner), fitted on the first 60% of dates only; 60/20/20 by complete dates; the holdout is read once; uncertainty is a
2,000-resample bootstrap over game dates. **Delta = baseline loss minus extension loss; positive means the new information
helps.** CONFIRMED needs a positive holdout delta, a Holm-adjusted p below 0.05 and a positive validation delta.

| Test | Target | Feature (what it is) | Holdout n | Baseline loss | With feature | Holdout delta [95%] | Validation delta | Holm p | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| T1 | margin MAE | ESPN BPI margin minus line | 1,929 | 8.7344 | 8.7346 | -0.0002 [-0.0004, +0.0001] | -0.0001 | 1.00 | NO-GAIN |
| T2 | winner Brier | same, in a logistic with the line | 1,929 | 0.1973 | 0.1973 | -0.0000 [-0.0001, +0.0001] | -0.0000 | 1.00 | NO-GAIN |
| T3 | margin MAE | regular starters missing from the five (season-to-date regulars), away minus home | 4,109 | 8.7943 | 8.7953 | -0.0010 [-0.0073, +0.0054] | +0.0006 | 1.00 | NO-GAIN |
| T3w | winner Brier | same | 4,109 | 0.1890 | 0.1889 | +0.0001 [-0.0000, +0.0001] | +0.0001 | 0.82 | NO-GAIN |
| T4 | total MAE | same, both teams summed | 4,109 | 13.3726 | 13.3680 | +0.0046 [-0.0087, +0.0182] | -0.0061 | 1.00 | NO-GAIN |
| T5 | margin MAE | line moved toward home (open to close) | 3,456 | 8.7785 | 8.7746 | +0.0039 [-0.0018, +0.0094] | -0.0064 | 0.82 | NO-GAIN |
| T6 | total MAE | total moved up (open to close) | 3,456 | 13.3876 | 13.3878 | -0.0002 [-0.0019, +0.0016] | -0.0021 | 1.00 | NO-GAIN |
| T3b | margin MAE | exploratory: recent regulars (3 of last 4 starts) missing, away minus home | 4,125 | 8.7900 | 8.7945 | -0.0045 [-0.0116, +0.0024] | +0.0029 | 1.00 | NO-GAIN |
| T3bw | winner Brier | same | 4,125 | 0.1888 | 0.1888 | +0.0000 [-0.0001, +0.0002] | +0.0001 | 1.00 | NO-GAIN |
| T4b | total MAE | same, both teams summed | 4,125 | 13.3843 | 13.3779 | +0.0064 [-0.0026, +0.0150] | +0.0020 | 0.82 | NO-GAIN |

K = 10. Units: margin and total in points of average absolute error, winner in Brier score. Bias and RMSE barely move
(for example T3 margin RMSE 11.045 to 11.040; holdout bias, prediction minus actual, is +0.54 for both: the line plus its
fitted shift ran about half a point too favourable to home teams on this holdout, and no feature fixes it). Full numbers, coefficients and log loss:
`outputs/ncaab/data2_261128/usefulness_result.json`.

What this means in plain words:

- **ESPN's BPI forecast is the line.** It correlates 0.96 with the closing margin line; the part where they differ
  (standard deviation 2.6 points) does not predict the result at all (weight -0.004).
- **Regular starters missing from the starting five do not help**, even though the feature is known only at tip, after the
  line is set. The line (or the team's ordinary lineup churn) already covers it. Honest limits: this is a crude stand-in
  (minutes of players who usually start, not player quality; 58% of team-games flag at least one season regular absent
  and 33% flag a recent regular, because coaches rotate starters a lot), and it cannot see a long-term injury that began
  before the window. It says "who starts" adds nothing; it does not say real injury knowledge would add nothing.
- **Movement from open to close adds nothing**, as an efficient close predicts.
- What the tests can and cannot say: the fitted weights are near zero (BPI difference -0.004; starters 0.007 points per
  minute missing) and no interval's upper end exceeds +0.02 points of average error, so a gain of any practical size is
  not there for these definitions. That is a statement about these features, not a bound on every possible use of BPI or
  of lineup information.

## Coverage (share of games with the feature known at its decision time)

Population: completed D1-vs-D1 games with a resolved closing line (2022-23 to 2025-26). For 2026-27 the table row covers
the 603 D1 finals in the archived scoreboard (it stops mid-November); a later fetch of the remaining finals gives the
BPI share for all 1,185 completed 2026-27 D1 games: 1,174 have a forecast and **1,170 (98.7%) were stamped at or before
tip** (11 had no forecast, 4 stamped after tip). "Known before tip" holds for BPI and movement; starters are known only
AT tip, so the share shown is what a tip-time read could use. Counts only, no outcomes.

| Season | Games | BPI forecast stamped before tip | Both teams' starter features (tip-time) | Open and close line | Notes |
|---|---|---|---|---|---|
| 2022-23 | 5,639 | not captured | 73.0% | 0% (stored lines have no opening number) | BPI answers for this season; capture optional |
| 2023-24 | 5,698 | not captured | 80.0% | 100.0% | |
| 2024-25 | 5,733 | 93.9% (349 stamped after tip: Nov 2024, Jan and Mar 2025) | 85.1% | 100.0% | |
| 2025-26 | 5,723 | 99.3% (34 after tip) | 85.3% | 99.9% | |
| 2026-27 so far | 603 | 99.3% (599 valid, 4 after tip) | 0% from boxes (no boxes exist before 11-28); the live poll started 11-28 (20 team rows from 11 live games, all with 5 starters, observed 82-141 minutes after tip because it was run once, not every 10 minutes) | 100.0% | forward capture runs only when the commands below are run |

Starter features need five earlier boxes for each team in the same season, which is why the share is below 100% (and
early-season games are excluded). A later-stamped BPI row is never used.

## ESPN id mapping

Both captures use ESPN's own ids, so no name matching was needed. Predictor team ids (from the `$ref` urls) were compared
with the scoreboard home and away ids for all 12,108 stored rows: **12,108 match (100%), 0 swapped home and away, 0
unmatched**. Starter and athlete ids are ESPN ids as stored in the boxes. The only gaps are one event whose predictor URL
returned HTTP 400 (`401735273`, logged in `skips.jsonl`) and two live-poll team rows with no starter flags yet.

## Request counts, rate limits, tests

Capture code: 12,347 requests (predictor sample 120, backfill 11,930 in four runs under the 4,000 cap each, drift 160,
forward 124, starters live poll 13; starters history 0). Status mix: all 200 except one 400. No 429, no 5xx, no retry,
so `Retry-After` was never exercised live (tested with simulated 429 and 503). Speed about 4 requests a second with one
request in flight and a 0.25 to 0.3 s gap. Hand probes (robots.txt files, terms pages, one or two pages per site, a
few ESPN probes): about 60 requests. The 2026-27 completion fetch added 582 requests (capture total above is 12,347
before it; with it and the 59-request pre-game drift check, 12,988). Memory stayed low (streaming).

Tests (`tests/research/`, one file per module, run one at a time, ruff clean): `test_ncaab_d2_common_261128.py` (9),
`..._predictor_261128.py` (8), `..._starters_261128.py` (7), `..._usefulness_261128.py` (13). They cover: PIT (a forecast
stamped after tip is not used; features use only earlier ET dates, never the same date; the game's own box never enters
its own features; the live row is observed after tip), outcome safety (`rawgamescore` never stored; no score read by the
index or the starters code; season 2026-27 outcomes refused; the usefulness run refuses without a matching pinned
addendum and code hash), idempotence (a re-run adds nothing, a fresh process reloads the keys; a revised forecast adds
one dated row), fail-closed (empty payload logged as a skip; gate fails on four starters or a copied list; fewer than five
prior boxes gives no feature), mapping orientation, and a synthetic signal that the harness finds while a null is not
found. On real data: re-running the forward predictor stored 0 and skipped 59 duplicates; building the local starters
history twice added 0 rows the second time.

## Forward-only sources: how long before they can be tested

Nothing here is scheduled. Windows Task Scheduler through `run_supervisor`, below normal priority, one task each, is the
pattern used elsewhere.

| Source | One-line daily command | Time before a first read |
|---|---|---|
| BPI forecast (history exists; this keeps it current and writes the dated pre-game record that `d2_predictor.py drift --pregame-only` can re-fetch after the games to detect a rewrite) | `E:\MP\.venv\Scripts\python.exe E:\MP\scripts\ncaab_research\data2_261128\d2_predictor.py forward --days 3` (about 62 requests, once in the morning) | no wait: 2 prior seasons already tested |
| Starters at tip (live poll; run every 10 minutes from 11:00 to 23:30 ET to land close to tip) | `E:\MP\.venv\Scripts\python.exe E:\MP\scripts\ncaab_research\data2_261128\d2_starters.py forward` (1 to 2 scoreboard calls plus 1 per newly live game) | no wait for the history test; a week of polling is enough to check live flags equal the box flags |
| Haslametrics snapshot (not built; terms not found) | would be one page a day | about 5 to 6 weeks of daily snapshots (about 3,000 games, a 600-game holdout) before a first read |
| Polymarket NCAAB price series (already archived) | already running | 629 events since 11-10; about 6 more weeks for a 600-game holdout |
| Injury or lineup feed | none exists | cannot start |

## Disclosures

- **ESPN terms are UNCLEAR.** `robots.txt` on `site.api.espn.com` and `sports.core.api.espn.com` returns 403 to my probes. The
  predictor and box endpoints are the same hosts the repo already uses; the earlier study flagged ESPN/Disney terms as
  discouraging automated extraction. If Vincent wants this stopped, the code is the only thing to remove.
- Refused sites: Barttorvik, KenPom, TeamRankings, ScoresAndOdds, Massey (see the table). I fetched robots.txt for about 20
  sites and loaded a few pages of TeamRankings (3), ScoresAndOdds (about 6), Warren Nolan (2), CBS Sports (1), EvanMiya (1),
  Haslametrics (1), Massey (1) and a Sportsbook Review Online archive index (1) to read terms and content; those probe
  pages were not kept (deleted). One archive.org availability call and one CDX call covered snapshot density only (barttorvik
  availability once, Haslametrics CDX once); no archived copy of any site was fetched.
- **Addendum 2 was written after the first read.** T3b, T3bw and T4b are exploratory, added because the first starters
  feature flagged 58% of team-games (a feature-distribution check, no outcome used). K is counted at 10; nothing was
  tuned on outcomes.
- While probing the box schema I printed one prior-season (2025-12-01) game's keys and saw that one box's team score. It was not
  used. The usefulness code reads scores only in `read_outcomes`, after the pin check.
- The `rawgamescore` field is outcome-derived and was never stored. The 2026-27 forward rows hold forecasts and starter flags
  only.
- BPI history is PIT-probable, not proven frozen: the stamp is a pre-game time for 94% to 99% of games, and 160 of 160
  re-fetches matched, but those compared two reads of long-finished games on the same evening, so they cannot detect a
  rewrite made at game time. A first real check is waiting: 59 forecasts captured before tip (games of 11-29) were
  re-fetched before their games and matched; run `d2_predictor.py drift --pregame-only` after those games finish.
  A leak would show as a false gain, and T1 and T2 show none.
- The 2022-23 and 2023-24 BPI seasons were not captured (optional, about 5,700 requests each): two seasons already show a
  weight near zero, and more seasons are unlikely to change the picture.
- **Pins and line endings.** The addendum hashes reproduce from the committed blobs (`git show 270b2a03:<addendum> |
  sha256sum` gives `2f63750d...`; `git show f49ef18e:<addendum_v2> | sha256sum` gives `47f9cec2...`). The code hash inside
  addendum 2 is of the Windows working copy of `d2_usefulness.py` (CRLF, `a31fa286...`); the committed LF blob hashes to
  `8e56ab12...`, and adding a carriage return to each line reproduces `a31fa286...`. A fresh checkout with a different
  line-ending setting would make `run` refuse until re-pinned, which is the intended fail-closed behaviour.
- The capture was three 4,000-request runs chained back to back for the 2024-25 and 2025-26 backfill (the cap is per run,
  and the chain stays inside the instruction's per-run limit but not a per-day one).
- The standing task-observer instruction (load the skill at session start) was not followed in this sub-agent run.
- Not done: counting how often a flagged missing regular logged zero minutes in that game (it would turn the crude
  stand-in caveat into a number).
- `data/research/` is git-ignored; the tracked evidence is `outputs/ncaab/data2_261128/` (manifest, sample, result).
  Nothing under `src/`, config, ledgers, calibrators, buyer state or served state was touched. No other agent's files were
  edited.

## Files

Code: `scripts/ncaab_research/data2_261128/` (`d2_common.py`, `d2_predictor.py`, `d2_starters.py`, `d2_usefulness.py`, the two
addendum files and their sha256 files). Tests: `tests/research/test_ncaab_d2_{common,predictor,starters,usefulness}_261128.py`.
Data (ignored, 46 MB): `data/research/ncaab_market/new2_261128/` (`predictor.jsonl`, `predictor_drift.jsonl`,
`starters_tip.jsonl`, `features.jsonl`, `skips.jsonl`, `run_log.jsonl`, result copies). Tracked: `outputs/ncaab/data2_261128/`.
Plan: `.planning/quick/261128-ncaab-data2/PLAN.md`.

