# NCAAF data inventory (outcome-free), quick-261127-3kq Task 1

As of 2026-11-27T08:41:28Z. Prior-season data are counted through guarded copies (season <= 2025, kickoff before 2026-08-01). Current-season data are counted only; no result, pnl, score, closing or CLV field was read, and these keys are never graded in this plan.

## Prior-season research data

| Season | v5 replay games | team-game pbp rows | pbp usable share | raw pbp files | ESPN events | ESPN spread | ESPN total | CFBD rows | CFBD spread open | CFBD ML no-vig | qb_starters |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2016 | 888 | 2868 | 98.1% | 1550 | 873 | 867 | 864 | 2347 | 0 | 0 | 0 |
| 2017 | 888 | 2972 | 99.4% | 1552 | 874 | 874 | 785 | 2400 | 0 | 0 | 0 |
| 2018 | 898 | 2912 | 99.4% | 1559 | 884 | 870 | 852 | 3034 | 0 | 0 | 0 |
| 2019 | 899 | 3106 | 99.9% | 1622 | 888 | 884 | 884 | 3506 | 0 | 0 | 0 |
| 2020 | 568 | 1172 | 99.1% | 592 | 568 | 567 | 567 | 2752 | 0 | 0 | 0 |
| 2021 | 903 | 2808 | 94.7% | 1568 | 887 | 882 | 882 | 3541 | 878 | 738 | 0 |
| 2022 | 906 | 2836 | 95.6% | 1597 | 896 | 894 | 894 | 4310 | 852 | 718 | 896 |
| 2023 | 927 | 3032 | 99.1% | 1597 | 910 | 910 | 910 | 3072 | 1605 | 1484 | 910 |
| 2024 | 928 | 3182 | 98.1% | 1665 | 919 | 875 | 877 | 3172 | 2334 | 2339 | 919 |
| 2025 | 941 | 3348 | 99.8% | 1686 | 934 | 924 | 931 | 3289 | 2495 | 2373 | 934 |

CFBD lines 2014: 2303 rows; 2015: 2320 rows. Weather archive: 1266 venue-season files, 1266 with home-venue coordinates (observed, not forecasts). CFBD venues: {'n': 854, 'with_lat_lon': 806, 'with_elevation': 379, 'with_timezone': 364}.

## Guarded copies (per-file audit)

| Copy | rows read | kept | dropped as current-season | refused | max season kept | max kickoff kept |
|---|---|---|---|---|---|---|
| cfbd_lines | 38350 | 36046 | 2304 | 0 | 2025 | 2026-01-20T00:30:00Z |
| cfbd_priors | 3067 | 2846 | 221 | 0 | 2025 | 2025-08-23T16:00:00Z |
| espn_lines | 9364 | 8633 | 731 | 0 | 2025 | 2026-01-20T00:30:00Z |
| history_snapshot | 16378 | 14994 | 1384 | 0 | 2025 | 2026-01-20T00:30:00Z |
| team_game_pbp | 31066 | 28236 | 2830 | 0 | 2025 | 2026-01-20T00:30:00Z |
| v5_replay_rows | 9511 | 8746 | 765 | 0 | 2025 | 2026-01-20T00:30:00Z |
| v5_repro_per_event | 1949 | 1184 | 765 | 0 | 2025 | 2026-01-20T00:30:00Z |
| v71_walk | 7562 | 7562 | 0 | 0 | 2024 | 2024-11-14T00:00:00Z |
| v71_walk_holdout | 1948 | 1184 | 764 | 0 | 2025 | 2026-01-20T00:30:00Z |

## Season labelling (January-2026 bowl, event 401769076)

- v5_replay_rows.season: 2025
- walk_holdout.season: 2025
- team_game_pbp.season: 2025
- espn_lines.season_year: 2025
- cfbd_lines.season: 2025
- all label the football season 2025: True; guard: season field used directly.
- history_snapshot season_of vs v5 season mismatches on shared ids: 0.

## 2014-2015 never-read check

0 mention(s) of 2014/2015 in 0 rule/report file(s): none found. Verdict: NEVER-READ CONFIRMED: no committed rule/report under outputs/ncaaf has a window covering 2014 or 2015, and every market-relative read joins on ESPN event ids from 2016 on (scripts/cfbd_backfill.py: 2014-2015 CFBD games are unmatched to ESPN by design). The 2014-2015 CFBD lines (2,303 + 2,320 rows) are a never-read backcast window; ESPN play-by-play for 2013-2015 is not held, so the backcast is a proposed next step, not used here.

## Current season: live ledger (counts only)

Columns selected: pick_id, model_id, market_type, selection, line, edge, market_probability, status, created_at_utc, event_id, ledger_tier, sport, market_quote_provenance, market_quote_source, market_quote_timestamp_valid, market_quote_reconstructed, event_start_utc, market_quote_observed_at_utc, market_snapshot_record_id.

Rows by tier: {'main': 2052, 'flat': 6468}. Flat rows by provenance: {'(blank)': 3719, 'decision_time_executable_quote': 2444, 'espn_consensus_indicative': 21, 'indicative_slate': 284}. **archived_two_sided_bbo: 0 rows.** Analog provenance: flat tier, market_quote_provenance decision_time_executable_quote, source polymarket_us, timestamp_valid 'True', reconstructed not 'True' (2444 rows; stored timestamp_valid {'str:True': 2787}, reconstructed {'str:False': 2787}; event dates ['2026-10-20', '2026-11-28']).

| Model | ML keys | Spread keys | Total keys | first-sighting edge buckets |
|---|---|---|---|---|
| cfb-structural-v2 | 10 | 10 | 8 | {'below 0%': 10, '<5%': 7, '5-8%': 4, '12%+': 4, '8-12%': 3} |
| cfb-structural-v3 | 46 | 55 | 52 | {'below 0%': 31, '12%+': 40, '<5%': 43, '5-8%': 23, '8-12%': 16} |
| cfb-structural-v4 | 8 | 14 | 12 | {'12%+': 12, 'below 0%': 11, '8-12%': 2, '<5%': 6, '5-8%': 3} |
| cfb-structural-v5 | 96 | 102 | 104 | {'12%+': 66, '8-12%': 41, '<5%': 84, 'below 0%': 70, '5-8%': 41} |
| cfb-structural-v5.1 | 16 | 16 | 16 | {'<5%': 23, '5-8%': 11, '8-12%': 10, '12%+': 4} |
| cfb-structural-v5.2 | 16 | 18 | 17 | {'<5%': 21, 'below 0%': 22, '8-12%': 4, '12%+': 2, '5-8%': 2} |
| cfb-structural-v6.2 | 73 | 78 | 69 | {'<5%': 216, 'below 0%': 3, '12%+': 1} |
| cfb-structural-v7 | 16 | 16 | 16 | {'<5%': 32, '8-12%': 4, '12%+': 3, '5-8%': 9} |
| cfb-structural-v7.1 | 16 | 17 | 15 | {'<5%': 36, '8-12%': 6, '12%+': 2, '5-8%': 4} |

Rows per key: {'keys': 932, 'mean': 2.62, 'median': 2.0, 'max': 10}. These current-season keys are never graded in this plan (operator hard rule). A future NCAAF first-sighting report must use the analog provenance, and only once the operator lifts the current-season rule or the season has ended.

## Current season: Polymarket snapshots and DraftKings pregame capture (counts only)

51 dates ['2026-09-04', '2026-11-28'], 173195 rows, 1354 events; by market type {'spread': 94999, 'total': 74273, 'moneyline': 3923}.

| Market | markets | ask median (cents) | ask p75 | width median | width p75 | both asks median | both asks p75 |
|---|---|---|---|---|---|---|---|
| moneyline | 979 | 50.5 | 76.0 | 0.5 | 0.5 | 100.5 | 100.5 |
| spread | 1052 | 51.0 | 64.5 | 5.0 | 24.0 | 105.0 | 124.0 |
| total | 1026 | 51.0 | 58.0 | 4.0 | 16.0 | 104.0 | 116.0 |

Two-sided check on 20 sampled analog first-sighting rows: 20 matched by record id, 20 with both asks present.

DraftKings pregame capture: {'rows': 7779, 'events': 144, 'observed_range': ['2026-11-15', '2026-11-27'], 'providers': {'DraftKings': 6767, 'Draft Kings': 66}, 'qb_depth': {'endpoint_unavailable': 7779}}.

CFBD quota: {'remaining_before': 2731, 'remaining_after': 2713, 'calls_made': 19, 'floor': 2300}.
