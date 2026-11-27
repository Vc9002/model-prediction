# NCAAF external source register (quick-261127-3kq Task 1)

Probed 2026-11-27 with one public GET per endpoint (User-Agent `Mozilla/5.0`, paced 0.6 s, no project or user detail in
any header, parameter or URL). Raw probe bodies and statuses: `data/research/ncaaf_lab_261127/baseline/probes.json`
and `probes/` (gitignored). CFBD calls went through `src/model_prediction/data_sources/cfbd.py` (generic User-Agent,
call ledger) with a lab cache root, floor 2,300 and a 40-call cap: 19 calls made, quota 2,731 before (account info) and
**2,713 after**. No current-season CFBD season was requested.

Cost, limits and terms are written only where this task read them from the source's own page; everything else is
**UNVERIFIED**. Point-in-time status: **PIT-BACKFILL** (historical, usable walk-forward), **FORWARD-ONLY** (capture going
forward), **CURRENT-ONLY** (current-season snapshot; leaky and unusable for walk-forward).

Verdicts: USE, CAPTURE-PROPOSAL, DATA-GAP, EXCLUDED-TERMS, EXCLUDED-PRIOR-VERDICT, EXCLUDED-OPERATOR-RULE.

## CollegeFootballData (CFBD), `https://api.collegefootballdata.com`

Key: `CFBD_API_KEY` (free key by email). Terms read (`collegefootballdata.com/terms`, effective 2026-08-12): commercial
use permitted; tiers set the shared CFBD + CBBD monthly call quota, not usage rights; historical analysis,
backtesting, feature engineering and model training are expressly permitted. Tier prices: UNVERIFIED (the key page
names free, Starter Pack and Patreon tiers without prices in the fetched HTML). Every CFBD value is current-revised
(`as_published_verified: false`).

| Endpoint | Data | Status | Probe | Verdict |
|---|---|---|---|---|
| `/games` (2016-2025, seasonType both) | venue id, neutral site, conference game, CFBD pregame Elo, scores | PIT-BACKFILL for schedule and venue fields (scores are prior-season outcomes, read only through the guarded loader and only for venue fields) | 10 calls ok, 1,125-3,831 games per season | USE (venue ids, neutral flags) |
| `/venues` | lat/lon (806 of 854), elevation (379), timezone (364), dome | static (current venue table; relocations not dated) | 1 call ok | USE (N7 travel, time zone, altitude) |
| `/coaches` | hire date, per-season records (1,816 coaches) | PIT-BACKFILL (hire dates) | 1 call ok | USE (N10 coach tenure) |
| `/rankings` (held) | weekly AP / Coaches polls | PIT-BACKFILL (weekly polls dated by week) | held | USE (N9 preseason rank, N11 ranked-opponent flags as of the prior week) |
| `/ratings/sp` (held) | SP+ by season | season-final only; restatement possible | held | USE (N9, previous season's final only) |
| `/ratings/elo`, `/ratings/fpi` | season-level Elo, FPI | season-final, current-revised; no in-season history | 1 call each ok (136 teams) | DATA-GAP (no in-season PIT; FPI is ESPN's end-state rating) |
| `/plays`, `/ppa/games` | play-by-play, CFBD PPA (EPA-like) per game | CFBD model output, current-revised | 1 call each ok | DATA-GAP (current-revised model output; N6 fits its own EP model on train-window ESPN plays) |
| `/stats/game/advanced` | havoc, line yards, success by down | derived from CFBD pbp, current-revised | 1 call ok (382 team-games, week 1 2025) | DATA-GAP for this plan (N2 derives havoc and line proxies from the held ESPN pbp; a full backfill would cost about 160 calls) |
| `/roster` | season roster (no dates) | CURRENT-ONLY for starters (no as-of date) | 1 call ok | DATA-GAP (no point-in-time starters) |
| recruiting, talent, returning, portal (held) | priors | season-level, current-revised; portal-in is as-of-fetch | held | USE (portal-out, returning, talent, recruiting as in v7.1); portal-in EXCLUDED (leaks post-kickoff commitments) |
| `/lines` (held) | multi-book close, opener 2021 on, ML no-vig close; 2014-2015 closes | closes with no timestamp | held | USE (consensus arm; 2014-2015 never-read backcast window) |

## Other sources

| Source | URL / API | Key | Cost | Rate limit and terms | Status | Data | Probe | Verdict |
|---|---|---|---|---|---|---|---|---|
| cfbfastR / sportsdataverse cfbfastR-data | `api.github.com/repos/sportsdataverse/cfbfastR-data/releases` | no | free | UNVERIFIED (repo licence not read) | current-revised CFBD-derived EPA model outputs | nflfastR-style CFB pbp with EPA | 200, empty release list | DATA-GAP (current-revised; N6 builds its own EP on held ESPN pbp) |
| ESPN summary play-by-play | `site.api.espn.com/.../summary` | no | free | UNVERIFIED (undocumented public API) | PIT-BACKFILL (post-game record of plays) | downs, distance, yards to end zone, clock, scores, play types | held (2016-2025; 2026 never opened) | USE |
| ESPN core odds | `sports.core.api.espn.com/.../odds` | no | free | UNVERIFIED | closes, no quote timestamp; single book 2024 on | spread / total close and open | held | USE (the close) |
| ESPN summary predictor / FPI | in the summary payload | no | free | UNVERIFIED | the held post-game summaries carry no `predictor` block; `winprobability` (169 entries in a sampled 2025 game) is in-game | pregame matchup predictor | held file checked offline | DATA-GAP (pregame state not held; in-game win probability leaks) |
| ESPN rosters / depth charts | `site.api.espn.com/.../teams/{id}/roster` | no | free | UNVERIFIED | CURRENT-ONLY (leaky) | current roster | 200, 433 KB | DATA-GAP (no history) |
| Sports-Reference CFB | `sports-reference.com/cfb/` | no | free | UNVERIFIED (schedule, bot-policy and terms pages all returned 403 to a generic client) | historical results, team stats | season and game stats | 403 | DATA-GAP (blocked; nothing it adds over ESPN / CFBD for this plan) |
| Massey ratings archive | `masseyratings.com/cf/compare.htm` | no | free | UNVERIFIED (403) | weekly composite archive, if reachable | computer-rating composite by week | 403 | DATA-GAP (blocked to automated GETs) |
| The Prediction Tracker | `thepredictiontracker.com/ncaa.html` | no | free | UNVERIFIED | historical prediction and line files (if present) | computer predictions and lines by game | 404 at the probed path | CAPTURE-PROPOSAL (find the historical-file URL by hand; one probe already spent) |
| The Odds API historical odds | `api.the-odds-api.com/v4/historical/...` | yes | read from the pricing page: free 500 credits/month (no historical); 20K credits $30/month, 100K $59, 5M $119, 15M $249; historical costs 10 credits per region per market | historical on paid plans only; featured markets from 2020-06-06 at 10-minute snapshots, 5-minute from September 2022 (docs page); terms page UNVERIFIED | PIT-BACKFILL (timestamped multi-book, 2020 on) | decision-time lines, line movement | 200 (docs, pricing) | CAPTURE-PROPOSAL (paid; operator decision on cost before any use) |
| Open-Meteo historical forecast API | `historical-forecast-api.open-meteo.com/v1/forecast` | no | free non-commercial; paid plans for commercial | read from the terms page: free use non-commercial only, under 10,000 calls/day, 5,000/hour, 600/minute, CC-BY 4.0 | PIT-BACKFILL (archived forecasts) | pregame weather forecasts | 200 (a 2023 forecast returned) | EXCLUDED-PRIOR-VERDICT (weather NOT_WORTH_BUILDING, `cfb_totals_sources_rule`) |
| 247Sports / On3 | `247sports.com`, `on3.com` | no | free web | UNVERIFIED (247 returned a 3 KB page; On3 403) | recruiting ratings, no dated archive | recruiting | 200 / 403 | DATA-GAP (redundant with CFBD's 247 class points; no point-in-time archive) |
| stats.ncaa.org | `stats.ncaa.org` | no | free | UNVERIFIED | historical box and team stats incl. FCS | FCS opponent stats (V4) | 200 | CAPTURE-PROPOSAL (would need scraping; terms not read) |
| Action Network / Covers betting splits | `actionnetwork.com/ncaaf/public-betting`, `contests.covers.com/consensus` | no (Pro tiers exist; prices UNVERIFIED) | UNVERIFIED | UNVERIFIED | CURRENT-ONLY (no historical public archive held) | public bet / money splits | 200 / 200 | DATA-GAP (no historical point-in-time splits) |
| Polymarket US fees | `docs.polymarket.us/fees` | no | n/a | read: API taker fee 0.0695 x contracts x price x (1 - price); a 70% API taker rebate runs through 2026-12-31; tiered maker rebates | CURRENT-ONLY (fee schedule) | fee curve | 200 | USE (the plan pins 0.07 x p x (1 - p), from `taker_fee_per_share`: slightly conservative vs 0.0695; no rebate assumed) |

## Notes
- The CFBD `/games` payload carries prior-season scores and CFBD's own pregame Elo. Later tasks read it only through
  the guarded loader and only for venue fields; CFBD pregame Elo is not a planned feature (current-revised model
  output).
- Nothing here is a running capture job. Every CAPTURE-PROPOSAL is a written proposal for the operator.
