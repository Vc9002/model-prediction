# NBA data inventory (overhaul_261221)

Read-only inventory. No model trained, fitted, scored or evaluated. Sealed rule: tips on or after 2026-12-04T00:00Z appear as counts only.

Season = start year (Oct 1 boundary). Scripts: `scripts/nba_research/overhaul_261221/inventory/s_*.py`.

## A. data/historical/nba_games_all.jsonl (s_games.py)

Rows 4114; unique event_ids 4114; duplicates 0. Tip range 2024-01-01T20:00:00+00:00 to 2026-12-21T03:00:00+00:00.

Keys (presence counts): {"away_score": 4114, "away_team": 4114, "away_team_id": 3518, "competition_type": 3518, "event_id": 4114, "event_start_utc": 4114, "home_score": 4114, "home_team": 4114, "home_team_id": 3518, "league": 3518, "season_type": 3518, "season_year": 3518, "status": 3518, "home_winner": 596, "parser_version": 481, "raw_hash": 481, "raw_source": 481}

status: {"completed": 3518, "null": 596}; league: {"NBA": 3518, "null": 596}; competition_type: {"STD": 3345, "CC": 3, "ALLSTAR": 4, "RD16": 86, "QTR": 48, "SEMI": 20, "FINAL": 12, "null": 596}

**season_type by season**

| season | regular-season | play-in-season | post-season | preseason | null |
|---|---|---|---|---|---|
| 2023-24 | 751 | 6 | 82 | - | - |
| 2024-25 | 1234 | 6 | 84 | 73 | - |
| 2025-26 | 730 | - | - | 71 | 596 |
| 2026-27 | 425 | - | - | 56 | - |

## B. Closing-line files (s_games.py)

nba_closing_lines_2007_2026.jsonl: 24440 rows. Keys: event_id, date, date_et, away_team, home_team, spread, total, moneyline_away, moneyline_home, whos_favored, season, regular, playoffs, source_away_code, source_home_code, away_score, home_score, home_spread, total_line, ml_implied_prob_away, ml_implied_prob_home, ml_devig_prob_home, h2_spread, h2_total, match_method, source.

Other B sections: open_close_2025_26

## C. ESPN line archive, espn_lines.jsonl (s_espn.py)

Rows 13081; tip range ['2016-10-25T23:30:00+00:00', '2026-11-20T01:00:00+00:00']; fetched ['2026-11-21T04:50:25+00:00', '2026-11-21T17:38:29+00:00']. Season types {"regular-season": 12211, "post-season": 833, "play-in-season": 37}. Unverified-clock items: 0.

Keys: away_team, event_id, event_start_utc, fetched_at_utc, home_team, http_status, providers, season_type, season_year, selected, tr_spread_movement, tr_spread_movement_status, tr_spread_summary, tr_total_movement, tr_total_movement_status, tr_total_summary

Providers (all records): {"teamrankings": 8889, "Unibet": 8808, "accuscore": 8700, "consensus": 8433, "Caesars Sportsbook": 7489, "Westgate": 7449, "DraftKings": 7365, "numberfire": 6115, "SugarHouse": 5799, "Caesars Sportsbook (New Jersey)": 5061, "MGM": 4917, "Caesars Sportsbook (New Jersey) - Live Odds": 4650, "ESPN BET": 4255, "Titanbets": 3884, "Caesars Sportsbook (Colorado)": 3738, "Caesars": 3624, "BetfairSportsbook": 3616, "PointsBet": 3209, "Wynn": 2643, "Caesars Sportsbook (Pennsylvania)": 2641, "Holland Casino": 2539, "Caesar's": 2538, "ESPN Bet - Live Odds": 2246, "CG Technology": 2014, "Caesars Sportsbook (Tennessee)": 1753, "Opening": 1274, "Sportsbook.com": 1270, "BETONLINE.ag": 1269, "SportsBetting.ag": 1269, "5Dimes.eu": 1267, "BETNOW.eu": 1267, "BetUS.COM": 1264, "SportsInteraction.com": 1264, "BOVADA.lv": 1242, "Caesars (New Jersey) - Live Odds": 1030, "Bet 365": 505, "Betradar": 151, "betegy": 25, "BetStars": 16, "DraftKings - Live Odds": 12}

**per season (unsealed)**

| season | rows | open_spread | open_total | close_spread | close_total | close_moneyline_devig_home | http_200 |
|---|---|---|---|---|---|---|---|
| 2016-17 | 1309 | 0 | 0 | 1274 | 1274 | 1265 | 1309 |
| 2017-18 | 1313 | 0 | 0 | 1312 | 1312 | 1312 | 1313 |
| 2018-19 | 1313 | 0 | 0 | 1312 | 1312 | 1312 | 1313 |
| 2019-20 | 1139 | 0 | 0 | 1138 | 1138 | 1138 | 1139 |
| 2020-21 | 1176 | 0 | 0 | 1176 | 1176 | 1176 | 1176 |
| 2021-22 | 1323 | 0 | 0 | 1323 | 1323 | 1323 | 1323 |
| 2022-23 | 1320 | 0 | 0 | 1320 | 1320 | 1320 | 1320 |
| 2023-24 | 1319 | 1314 | 1318 | 1319 | 1319 | 1319 | 1319 |
| 2024-25 | 1321 | 1320 | 1321 | 1320 | 1321 | 1321 | 1321 |
| 2025-26 | 1322 | 1322 | 1322 | 1322 | 1322 | 1322 | 1322 |
| 2026-27 | 226 | 226 | 226 | 226 | 226 | 226 | 226 |

_sealed rows (count only): no per-season data in part file_

## D. Teamrankings T-60 stamps (s_espn.py)

**spread T-60 stamps**

| season | events | stamped_any | stamped_T60 | stamped_T60_priced |
|---|---|---|---|---|
| 2016-17 | 1309 | 1309 | 1309 | 1309 |
| 2017-18 | 1313 | 1312 | 1312 | 1312 |
| 2018-19 | 1313 | 1312 | 1312 | 1312 |
| 2019-20 | 1139 | 1138 | 1138 | 1138 |
| 2020-21 | 1176 | 1175 | 1175 | 1175 |
| 2021-22 | 1323 | 1323 | 1323 | 1323 |
| 2022-23 | 1320 | 1320 | 1320 | 1320 |
| 2023-24 | 1319 | 0 | 0 | 0 |
| 2024-25 | 1321 | 0 | 0 | 0 |
| 2025-26 | 1322 | 0 | 0 | 0 |
| 2026-27 | 226 | 0 | 0 | 0 |

**total T-60 stamps**

| season | events | stamped_any | stamped_T60 | stamped_T60_priced |
|---|---|---|---|---|
| 2016-17 | 1309 | 1309 | 1309 | 1309 |
| 2017-18 | 1313 | 1312 | 1312 | 1312 |
| 2018-19 | 1313 | 1312 | 1312 | 1312 |
| 2019-20 | 1139 | 1138 | 1138 | 1138 |
| 2020-21 | 1176 | 1174 | 1174 | 1174 |
| 2021-22 | 1323 | 1323 | 1323 | 1323 |
| 2022-23 | 1320 | 1320 | 1320 | 1320 |
| 2023-24 | 1319 | 0 | 0 | 0 |
| 2024-25 | 1321 | 0 | 0 | 0 |
| 2025-26 | 1322 | 0 | 0 | 0 |
| 2026-27 | 226 | 0 | 0 | 0 |

## E. data/research/nba_v10/games (s_games.py)

scoreboard_index keys: away_score, away_team, away_team_id, competition_type, event_id, event_start_utc, home_score, home_team, home_team_id, league, scoreboard_date, season_type, season_year, status; season types: {"preseason": 1768, "regular-season": 23064, "post-season": 1592, "play-in-season": 37}

**scoreboard_index per season**

| season | 2016-17 | 2017-18 | 2018-19 | 2019-20 | 2020-21 | 2021-22 | 2022-23 | 2023-24 | 2024-25 | 2025-26 | 2026-27 | 2007-08 | 2008-09 | 2009-10 | 2010-11 | 2011-12 | 2012-13 | 2013-14 | 2014-15 | 2015-16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sealed_rows | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| unsealed | {'events': 1414, 'events_preseason': 104, 'completed': 1414, 'with_score': 1414, 'events_regular-season': 1231, 'events_post-season': 79} | {'events': 1401, 'events_preseason': 87, 'completed': 1401, 'with_score': 1401, 'events_regular-season': 1232, 'events_post-season': 82} | {'events': 1383, 'events_preseason': 69, 'completed': 1383, 'with_score': 1383, 'events_regular-season': 1232, 'events_post-season': 82} | {'events': 1218, 'events_preseason': 78, 'completed': 1218, 'with_score': 1218, 'events_regular-season': 1061, 'events_play-in-season': 1, 'events_post-season': 78} | {'events': 1226, 'events_post-season': 90, 'completed': 1226, 'with_score': 1226, 'events_preseason': 49, 'events_regular-season': 1081, 'events_play-in-season': 6} | {'events': 1392, 'events_preseason': 68, 'completed': 1392, 'with_score': 1392, 'events_regular-season': 1231, 'events_play-in-season': 6, 'events_post-season': 87} | {'events': 1389, 'events_preseason': 68, 'completed': 1389, 'with_score': 1389, 'events_regular-season': 1231, 'events_play-in-season': 6, 'events_post-season': 84} | {'events': 1393, 'events_preseason': 73, 'completed': 1393, 'with_score': 1393, 'events_regular-season': 1232, 'events_play-in-season': 6, 'events_post-season': 82} | {'events': 1397, 'events_preseason': 73, 'completed': 1397, 'with_score': 1397, 'events_regular-season': 1234, 'events_play-in-season': 6, 'events_post-season': 84} | {'events': 1397, 'events_preseason': 71, 'completed': 1397, 'with_score': 1397, 'events_regular-season': 1235, 'events_play-in-season': 6, 'events_post-season': 85} | {'events': 293, 'events_preseason': 67, 'completed': 293, 'with_score': 293, 'events_regular-season': 226} | {'events': 1437, 'events_preseason': 120, 'completed': 1437, 'with_score': 1437, 'events_regular-season': 1231, 'events_post-season': 86} | {'events': 1431, 'events_preseason': 115, 'completed': 1431, 'with_score': 1431, 'events_regular-season': 1231, 'events_post-season': 85} | {'events': 1432, 'events_preseason': 119, 'completed': 1432, 'with_score': 1432, 'events_regular-season': 1231, 'events_post-season': 82} | {'events': 1431, 'events_preseason': 119, 'completed': 1431, 'with_score': 1431, 'events_regular-season': 1231, 'events_post-season': 81} | {'events': 1105, 'events_preseason': 30, 'completed': 1105, 'with_score': 1105, 'events_regular-season': 991, 'events_post-season': 84} | {'events': 1431, 'events_preseason': 116, 'completed': 1431, 'with_score': 1431, 'events_regular-season': 1230, 'events_post-season': 85} | {'events': 1435, 'events_preseason': 115, 'completed': 1435, 'with_score': 1435, 'events_regular-season': 1231, 'events_post-season': 89} | {'events': 1430, 'events_preseason': 118, 'completed': 1430, 'with_score': 1430, 'events_regular-season': 1231, 'events_post-season': 81} | {'events': 1426, 'events_preseason': 109, 'completed': 1426, 'with_score': 1426, 'events_regular-season': 1231, 'events_post-season': 86} |

**team_box distinct events (unsealed)**

| season | events |
|---|---|
| 2016-17 | 1309 |
| 2017-18 | 1313 |
| 2018-19 | 1313 |
| 2019-20 | 1139 |
| 2020-21 | 1176 |
| 2021-22 | 1323 |
| 2022-23 | 1320 |
| 2023-24 | 1319 |

**player_box distinct events (unsealed)**

| season | events |
|---|---|
| 2016-17 | 1309 |
| 2017-18 | 1313 |
| 2018-19 | 1313 |
| 2019-20 | 1139 |
| 2020-21 | 1176 |
| 2021-22 | 1323 |
| 2022-23 | 1320 |
| 2023-24 | 1319 |

espn_boxscores: {"file_count_listing": 10212, "sample_names": ["400899364.json", "400899365.json", "400899366.json"], "sample_top_level_keys": {"400899364.json": ["event_id", "fetched_at_utc", "payload"], "400899365.json": ["event_id", "fetched_at_utc", "payload"], "400899366.json": ["event_id", "fetched_at_utc", "payload"]}}

espn_plays: {"file_count_listing": 10212, "sample_names": ["400899364.json.gz", "400899365.json.gz", "400899366.json.gz"], "sample_top_level_keys": {"400899364.json.gz": ["event_id", "plays"], "400899365.json.gz": ["event_id", "plays"], "400899366.json.gz": ["event_id", "plays"]}}

## F. data/research/nba_v10/player (s_player.py)

injury_index: {"rows": 1033, "first_game_date": "2021-10-03", "last_game_date": "2026-02-22", "reports_total": 56762, "team_entries_total": 38503}

**injury index season cover**

| season |
|---|
| 2021-22 |
| 2022-23 |
| 2023-24 |
| 2024-25 |
| 2025-26 |

box_games: rows 12386; unsealed 2016-10-25 to 2026-02-22; sources {"research_backfill": 9863, "null": 436, "live_capture": 2087}

**injury PIT coverage (unsealed)**

| season | games | matchup_in_injury_index | report_known_T60 | date_in_index |
|---|---|---|---|---|
| 2016-17 | 1309 | 0 | 0 | 0 |
| 2017-18 | 1312 | 0 | 0 | 0 |
| 2018-19 | 1312 | 0 | 0 | 0 |
| 2019-20 | 1138 | 0 | 0 | 0 |
| 2020-21 | 1176 | 0 | 0 | 0 |
| 2021-22 | 1323 | 1323 | 1323 | 1323 |
| 2022-23 | 1320 | 1320 | 1320 | 1320 |
| 2023-24 | 1319 | 1318 | 1318 | 1319 |
| 2024-25 | 1321 | 1321 | 1321 | 1321 |
| 2025-26 | 856 | 856 | 856 | 856 |

features: rows 11077; variants {"exavail": 11077, "oracle": 10809, "avail": 6139}; meta {"rows": 11077, "through_exclusive": "2026-02-23", "choice": {"margin": {"half_life_days": 730.0, "ridge": "30.0"}, "total": {"half_life_days": 365.0, "ridge": "30.0"}}}

## G. Model caches (s_caches.py)

- ml_v13_dataset: {"name": "ml_v13_dataset", "file": "outputs/nba/ml_v13/dataset_cache.pkl", "container": "dict", "structure": {"dict_len": 2, "keys": {"rows": {"list_len": 10587, "first_element": {"dict_len": 15, "keys": {"event_id": {"type": "str"}, "date": {"type": "str"}, "start_utc": {"type": "str"}, "season_year": {"type": "int"}, "season_type": {"type": "str"}, "is_playoff": {"type": "bool"}, "home_team": {"type": "str"}, "away_team": {"type": "str"}, "home_score": {"type": "int"}, "away_score": {"type": "int"}, "margin": {"type": "float"}, "y": {"type": "int"}, "pure": {"dict_len": 83, "keys": {"adj_mar ...

- ml_v13_stage3: {"name": "ml_v13_stage3", "file": "outputs/nba/ml_v13/stage3_rows_cache.pkl", "container": "list", "structure": {"list_len": 10587, "first_element": {"dict_len": 13, "keys": {"event_id": {"type": "str"}, "date": {"type": "str"}, "start_utc": {"type": "str"}, "season_year": {"type": "int"}, "season_type": {"type": "str"}, "is_playoff": {"type": "bool"}, "home_team": {"type": "str"}, "away_team": {"type": "str"}, "home_score": {"type": "int"}, "away_score": {"type": "int"}, "margin": {"type": "float"}, "y": {"type": "int"}, "pure": {"dict_len": 83, "keys": {"adj_margin_f": {"type": "float"}, "ad ...

- spread_v13_dataset: {"name": "spread_v13_dataset", "file": "outputs/nba/spread_v13/dataset_cache.pkl", "container": "dict", "structure": {"dict_len": 2, "keys": {"rows": {"list_len": 10587, "first_element": {"dict_len": 17, "keys": {"event_id": {"type": "str"}, "date": {"type": "str"}, "start_utc": {"type": "str"}, "season_year": {"type": "int"}, "season_type": {"type": "str"}, "is_playoff": {"type": "bool"}, "home_team": {"type": "str"}, "away_team": {"type": "str"}, "home_score": {"type": "int"}, "away_score": {"type": "int"}, "margin": {"type": "float"}, "y": {"type": "int"}, "pure": {"dict_len": 83, "keys": { ...

- total_v14_dataset: {"name": "total_v14_dataset", "file": "outputs/nba/total_v14/dataset_cache.json", "container": "dict", "structure": {"dict_len": 4, "keys": {"feat_names": {"list_len": 63, "first_element": {"type": "str"}}, "tr_rows": {"list_len": 5149, "first_element": {"dict_len": 15, "keys": {"event_id": {"type": "str"}, "date": {"type": "str"}, "actual": {"type": "float"}, "v9_1": {"type": "float"}, "v9_1_hl_blend": {"type": "float"}, "v10_avail": {"type": "float"}, "iso180_avail": {"type": "float"}, "iso90_avail": {"type": "float"}, "matchup_ridge": {"type": "float"}, "base_anchor": {"type": "float"}, "lg ...

- pure_v14_unified: {"name": "pure_v14_unified", "file": "outputs/nba/pure_v14/unified_deep_ref_cache.pkl", "container": "dict", "structure": {"dict_len": 1, "keys": {"rows": {"list_len": 10601, "first_element": {"dict_len": 26, "keys": {"event_id": {"type": "str"}, "date": {"type": "str"}, "start_utc": {"type": "str"}, "season_year": {"type": "int"}, "season_type": {"type": "str"}, "is_playoff": {"type": "bool"}, "home_team": {"type": "str"}, "away_team": {"type": "str"}, "home_score": {"type": "int"}, "away_score": {"type": "int"}, "margin": {"type": "float"}, "y": {"type": "int"}, "pure": {"dict_len": 99, "key ...

## H. market_quotes.db, read-only (s_market.py)

Columns: quote_id, event_id, sport, market_type, selection, source, observed_at_utc, best_bid, best_ask, last_price, american_odds, decimal_odds, raw_implied_probability, no_vig_probability, depth_liquidity_usd, line, is_executable, created_at_utc

| month | market | rows | distinct event_ids | min observed | max observed |
|---|---|---|---|---|---|
| 2026-10 | moneyline | 568 | 99 | 2026-10-04T20:21:29.878977Z | 2026-10-24T20:51:45.244246Z |
| 2026-10 | spread | 3416 | 76 | 2026-10-04T20:21:29.942159Z | 2026-10-24T20:56:26.116665Z |
| 2026-10 | total | 3724 | 76 | 2026-10-04T20:21:29.908603Z | 2026-10-24T20:56:26.105031Z |
| 2026-11 | moneyline | 3392 | 106 | 2026-11-10T05:31:24.677721Z | 2026-11-30T05:37:36.932186Z |
| 2026-11 | spread | 48393 | 107 | 2026-11-10T05:31:24.643808Z | 2026-11-30T05:40:29.991007Z |
| 2026-11 | total | 44736 | 107 | 2026-11-10T05:31:24.656675Z | 2026-11-30T05:40:19.761415Z |
| 2026-12 | moneyline | 2547 | 104 | 2026-12-01T05:36:36.314123Z | 2026-12-21T12:02:57.552516Z |
| 2026-12 | spread | 46043 | 102 | 2026-12-01T05:36:36.314123Z | 2026-12-21T12:02:57.631451Z |
| 2026-12 | total | 42730 | 102 | 2026-12-01T05:36:36.314123Z | 2026-12-21T12:02:57.632569Z |

Distinct NBA market event_ids: 313; matching ESPN archive ids: 0

ESPN tip games in archive: 13081 (2026-27: 226)

Captures 60-90 min pre-tip by tip month: {"2026-11": {"games_spread": 2, "games_total": 2, "games_moneyline": 2, "games_all_three": 2, "games_tip_sealed_count_only": 0}, "2026-12": {"games_spread": 2, "games_total": 2, "games_moneyline": 2, "games_all_three": 2, "games_tip_sealed_count_only": 1}}

Consensus capture folders: {"model-prediction-runtime/odds/nba": {"exists": true, "day_folders": 70, "first_day_folder": "2026-10-04", "last_day_folder": "2026-12-21", "files": 118, "sample_file": "E:\\model-prediction-runtime\\odds\\nba\\2026-10-04\\polymarket_snapshots.jsonl", "sample_top_keys": ["event_id", "event_slug", "event_start_utc", "event_title", "league", "line", "long", "market_id", "market_slug", "market_state", "market_type", "observed_at_utc", "provider", "reconstructed", "reconstruction_status_source", "short", "team", "timestamp_valid", "transact_time_utc", "usage"]}, "E:/MP/data/odds/nba": {"exists": true, "day_folders": 26, "first_day_folder": "2026-10-04", "last_day_folder": "historical_closing_lines", "files": 27, "sample_file": "E:\\MP\\data\\odds\\nba\\2026-10-04\\polymarket_snapshots.jsonl", "sample_top_keys": ["event_id", "event_slug", "event_start_utc", "event_title", "league", "line", "long", "market_id", "market_slug", "market_state", "market_type", "observed_at_utc", "provider", "reconstructed", "reconstruction_status_source", "short", "team", "timestamp_valid", "transact_time_utc", "usage"]}}

## Not read / limits

- outputs/nba/ML_VS_LADDER_FORWARD.md and research/nba_dec26_accuracy*: not opened (excluded).
- espn_boxscores and espn_plays: sampled by name only, not walked.
- injury_reports/pdfs and injury_reports/reports: not inspected.
- boxscore_progress.json, scoreboard_progress.json, data/research/nba_v10/player/fits: not opened.
