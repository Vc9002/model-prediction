# NCAAB data expansion, 2026-12-05 ET

This adds captured evidence, not a new model feature or a performance claim. Data captured after an event
is retrospective even if the underlying box score describes that event. No sealed outcome test was read.

## Theory and test

More complete player history and first-seen pregame rosters can support future point-in-time availability
research. A wider quote archive makes the market subset and executable price coverage measurable. The test
here is record coverage, field completeness, and capture time before the relevant tip; predictive gain still
requires a separate dated walk-forward ablation. The failure modes are missing ESPN rosters, revised
historical payloads, and markets absent from Polymarket. Rollback of automatic roster capture is the
`ncaab_pregame_rosters.py`/`cli/daily.py` change; captured files remain as auditable evidence.

## Captured

| Source | Inclusion rule | Result |
|---|---|---:|
| ESPN final summaries, 2025-11-03 through 2025-11-05 | Completed board events; first-seen player file only | 240 player boxes |
| ESPN final summaries, 2025-11-06 through 2026-04-15 | Same rule; idempotent backfill, no file rewrite | 6,060 player boxes, 0 player-box gaps, 0 date errors over 161 dates |
| ESPN final summaries, 2026-11-01 | Same rule | 2 player boxes |
| ESPN rosters for 2026-12-06 | Both teams on a pre-tip board event; roster fetched and stored before earliest listed tip | 81 of 82 teams; team 309 returned HTTP 404 |
| ESPN rosters for 2026-12-07 | Same rule | 40 of 40 teams |
| Polymarket NCAAB slate for 2026-12-06 | Listed events and captured BBOs, 24-hour horizon | 34 listed events; 1,814 quote rows (64 moneyline, 841 spread, 909 total) |

The quote batch has 1,814/1,814 observations before tip, timestamp-valid rows, and two-sided asks. Its
archive SHA-256 at this read was `37ba4041e811c84b260b5ad97fa23743b096795cd3066b4dfbc23f9ebebaa0c1`.
The market has 34 listed events while ESPN's December 6 board returned 41; those are provider counts,
not an identity-verified paired coverage rate. The historical backfill's per-date counts and any team-box
parse gaps are in `outputs/ncaab/player_box_backfill_2026-12-05.json`.

## Field and provenance census

- All 121 roster files are first-seen records with `team_id`, `game_date`, `season`, `observed_at_utc`,
  `earliest_event_start_utc`, source, raw payload hash, and the unmodified ESPN payload. A sampled payload
  has `athletes`, `season`, `status`, `team`, and `timestamp`; the capture rejects empty athlete lists and
  team-ID mismatches. These are observed on December 5 ET for December 6–7 games, not for prior games.
- The player archive now has 8,239 parseable files from 2025-11-03 through 2026-12-05. All 8,239 have both
  teams' player blocks and non-null `d1_vs_d1` and `neutral` flags. Against the normalized team-box tree,
  zero team files lack a player file; two player files lack a normalized team box
  (`2025-11-10/401823003`, `2026-11-30/401928625`). These differences are retained rather than filled
  with invented possession statistics.
- A sampled team-box record has event ID/start, observed time, source/hash, status, and home/away possession
  components. A sampled player-box record also has game date, season year, neutral and D1 flags, summary
  URL/hash, and per-team players. A sampled quote record has event and market IDs, line, both sides,
  observation/start times, timestamp validity, provenance and quote cache age.

The historical player boxes were fetched in this run and are **retrospective**. Their observation timestamps
must be respected by any prospective replay. The live champions, calibration artifacts, pick gates, and
order path were not changed.
