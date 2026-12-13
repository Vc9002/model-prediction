# Quick task 261212-dpm: dashboard picks cache CPU

Operator ask 2026-12-12: "optimize it" after the dashboard process was found at ~8 h CPU / 1 GB.

## Finding
Profiling the warmer builders (warm caches): `dashboard_picks` (rebuilt every 300 s) cost ~24 CPU-s,
of which `_resolve_pick_quote` name-matches each of ~115 unpinned picks against every stored
snapshot of its day (~14k). The same (team, event title) pairs and slugs repeat across those
snapshots, so pure functions ran millions of times (3.3M `_event_participant_indexes`, 1.7M
`_is_partial_game_slug`).

## Change (dashboard-local; polymarket_matching.py and the execution gate untouched)
`src/model_prediction/dashboard/backtests.py`: lru_cache on the pure helpers
`_participant_matches` (via `_participant_matches_cached`), the both-teams-on-distinct-title-sides
check split out of `_row_matches_snapshot_event`, and `_is_partial_game_slug`.

## Verify
- dashboard_picks output equals HEAD's (ignoring wall-clock `age_seconds`) on live data, 10,652 rows.
- tests/test_recorded_market_pin.py, tests/test_dashboard_server.py -k "quote or pick or snapshot or spread or total", ruff.
