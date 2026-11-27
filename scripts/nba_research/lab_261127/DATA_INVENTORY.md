# NBA lab 261127 - data inventory (quick-261127-3kr T1)

Re-measured 2026-11-27 by `inventory.py` (counts in `outputs/nba/lab_261127/inventory.json`, `held_data`) and
`build_base.py` (`outputs/nba/lab_261127/base_manifest.json`). Counts only: no score, result or settlement field
was read into any number here. Current-season (2026-27) sources are used for outcome-free counts, coverage and
price-only descriptives only (operator hard rule 2026-11-27).

PIT status key: **PIT** = point-in-time timestamped; **POST-GAME** = a post-game fact, usable for later dates
only; **BENCHMARK** = no capture time, benchmark only; **LEAKY** = fetch-time payload keys, never read;
**CURRENT-ONLY** = 2026-27 only, unusable for walk-forward. Streams: B = feature lab (Task 2), S = structure
(Task 3), T1 = this task.

## Held research data (`data/research/nba_v10/`, gitignored, read-only)

| source | path | rows / files | coverage | PIT status | stream | vs planning |
|---|---|---|---|---|---|---|
| ESPN scoreboard index | `games/scoreboard_index.jsonl` | 26,461 events | 2007-08 .. 2026-27 (regular season 1,231 a season; 2026-27 226 so far) | POST-GAME (scores); schedule fields PIT | T1, B, S | match |
| Cohort (derived) | `data/research/nba_lab_261127/base/cohort.parquet` | 10,749 games | 2017-18 .. 2025-26 regular season, both ids <= 30, archive spread + total | schedule + BENCHMARK lines | T1, B, S | planning 10,752: 3 archive rows have no spread (2019-20 1, 2021-22 2) |
| Kaggle closing lines | `closing_lines/nba_closing_lines_2007_2026.jsonl` | 24,440 | 2007-08 .. 2025-26; ML devig through 2021-22 full, 2022-23 664, none 2023-24 .. 2025-26 | BENCHMARK (no capture time) | T1, B, S | match |
| 2025-26 open/close | `closing_lines/nba_open_close_2025_26.jsonl` | 1,315 | 2025-26 | BENCHMARK | S | match |
| ESPN line archive | `espn_odds/espn_lines.jsonl` | 13,081 events | book-median close every season 2016-17 .. 2026-27; per-book opens 2023-24 on; ML devig close every season | close BENCHMARK; teamrankings movement PIT (`line_date_utc`) 2016-17 .. 2022-23 only (zero after); spread movement line AWAY-signed | T1 (ML close 2023-24 on), S | match |
| Research box scores | `games/espn_boxscores/` | 10,212 files | 2016-17 .. 2023-24 | POST-GAME; payload also holds `pickcenter`, `injuries` (LEAKY, never read: allowlist boxscore / plays / header / gameInfo) | T1 -> B | match; 173 files have an empty team-statistics block (player-box sum used) |
| Research play-by-play | `games/espn_plays/` | 10,212 gz | 2016-17 .. 2023-24 | POST-GAME | T1 -> B | match |
| Team / player box | `games/team_box.jsonl`, `player_box.jsonl` | 20,424 / 262,939 | 2016-17 .. 2023-24 | POST-GAME | T1 (fallback sums) | match |
| Injury report rows | `injury_reports/rows/` | 52 monthly files | 2021-10 .. 2026-11 | PIT (`observed_at_utc`); 2026-27 rows CURRENT-ONLY | B (N11, 2021-22 on) | match |
| Player-v10 files | `player/injury_index.jsonl`, `player/features.jsonl` | 1,033 / 11,077 | stop 2026-02-22 | PIT (player-v10 cutoff); not extended | B (charged, ALREADY-TESTED) | match |
| Harness cache | `harness/v9.jsonl` + 14 v9.1 variants | 2,811 rows each (15 files) | 2024-01-29 .. 2026-02-22, first history_n 204 | model numbers; rows embed scores (treated outcome-bearing; scores never read) | T1 parity, B fallback | match |
| Polymarket intl | `polymarket_intl/` | 151 event files, 10,864 history files | 2026-27 | CURRENT-ONLY | S descriptives | match |

## Repo data (read-only)

| source | path | rows / files | coverage | PIT status | stream | vs planning |
|---|---|---|---|---|---|---|
| Live summary captures | `data/availability/nba/espn_boxscores/` | 3,490 files | 2023-24 751, 2024-25 1,234, 2025-26 1,235, 2026-27 226, unmatched 44 | POST-GAME; LEAKY keys (standings, seasonseries, injuries, pickcenter, odds, againstTheSpread, winprobability, leaders, news, article) never read; 2026-27 files never opened (event-id filter) | T1 -> B | match |
| Production games | `data/processed/nba/games.jsonl` | 3,959 | 2023-24 .. 2026-27 | POST-GAME | T1 prod root (filtered copy, season_year <= 2026: 3,633) | match |

## Current season, runtime root (read-only; outcome-free use only)

| source | path | rows | coverage | PIT status | stream | vs planning |
|---|---|---|---|---|---|---|
| Polymarket snapshots | `odds/nba/<date>/polymarket_snapshots.jsonl` | 107,757 rows, 315 events, 12,434 contracts; pre-start ML 2,850 / spread 50,617 / total 47,641 | 47 dates, 2026-10-04 .. 2026-11-27 | PIT (`observed_at_utc`), CURRENT-ONLY | S descriptives, T1 ask recovery | events 312 -> 315, contracts 11,746 -> 12,434 (+5.9%: today's file grew after planning) |
| ESPN DraftKings pre-tip capture | `odds/nba/<date>/espn_odds.jsonl` | 1,719 | 2026-11-21 .. 11-25 (5 files) | PIT, CURRENT-ONLY | S | match |
| market_quotes.db (polymarket_us, NBA) | `market_quotes.db` | ML 3,941 / spread 51,398 / total 48,080 | 2026-10-04 .. 2026-11-26 | PIT, CURRENT-ONLY | S | match |
| Ledger (flat tier, NBA) | `ledgers/ledgers.db` | 4,399 rows (all NBA models) | 2026-11-08 on | PIT quotes; outcome fields never selected | T1 inventory | match (see inventory.json) |
| Paper auto-buyer ledger | `paper_auto_buyer/auto_buyer_ledger.jsonl` | 18 rows, 2 NBA | 2026-27 | CURRENT-ONLY | S (maker premise check) | match |
| Root auto-buyer ledger | `auto_buyer_ledger.jsonl` | 25 rows, 0 NBA | 2026-27 | CURRENT-ONLY | - | match |
| Official injury reports (runtime) | `injury_reports/nba/` | 7 dates | 2026-11-21 .. 11-27 | PIT, CURRENT-ONLY | S capture design note | match |

## Ledger inventory headline (flat tier; full table in baseline_card.md)

| model | market | rows | keys | qualifying first sightings | rows per key |
|---|---|---|---|---|---|
| nba-spread-margin-v9 | spread | 931 | 167 | 167 | 5.57 |
| nba-total-margin-v9 | total | 728 | 142 | 142 | 5.13 |
| nba-total-margin-v9.2 | total | 193 | 36 | 36 | 5.36 |
| nba-elo-trend-lr-v5 | moneyline | 751 | 107 | 107 | 7.02 |
| nba-anchor-v10 | spread / total | 321 / 321 | 75 / 75 | 75 / 75 | 4.28 |

- Zero NBA rows carry `archived_two_sided_bbo`; the qualifying class is `decision_time_executable_quote` with
  `market_quote_source = polymarket_us`, timestamp valid and not reconstructed (flags stored as the strings
  'True' / 'False'). Blank provenance: lr-v4 84, lr-v5 12, ML v7 121, ML v9 4 (match).
- Stored `market_probability` vs the ask recovered from the archived snapshot row: median absolute gap
  0.02 cents, p95 0.08 cents. Every v9 / v9.2 / anchor-v10 row recovered; lr-v5 12 rows have no snapshot path
  (2%). The legacy round-trip costs under a tenth of a cent.

## Split (recomputed exactly, chronological_split semantics on complete ET dates)

| | date |
|---|---|
| train start | 2017-10-17 |
| validation start | 2023-01-05 (planning estimate 2023-01-11) |
| holdout start | 2024-12-03 (matches) |
| last cohort date | 2026-04-12 |
