# Quick 261128-s2c: live buyer fresh open picks and 5-minute cadence

status: complete

## Problem

2026-11-28 PHI@HOU (tip 01:30Z): the v10 picks were appended to ledgers.db at 01:15:53Z (one
transaction per append, committed at once). The scheduled buyer run that started 01:15:03Z had taken its
16k-row candidate snapshot (one SELECT, 12-60 s, snapshot at statement start) before that and began its
live pass at 01:15:55Z on it. The next scheduled run was 01:30:03Z, the tip. The 23:31Z picks of the same
game had saved edge -0.98%, under the live floor (0 until about 01:28Z, -0.25 after), so they never matched.

## Change

- `auto_executor._refresh_open_cohort_picks`: after the cash check, right before the live pass, the
  snapshot's open rows are replaced by a current `status='open'` read (219 rows, about 0.2 s warm). A row
  open in the snapshot but no longer open is dropped. A refresh failure blocks the live pass
  (`live_picks_unreadable`, LIVE_BLOCKED); the paper book keeps the snapshot. Paper twins see the same rows.
- `run_summary["phase_seconds"]`: pre_picks, picks_read, open_refresh, live_pass, global_pass, paper_pass.
- Retired statuses are filtered in SQL (`status` is NOT NULL): the full read goes from 48,938 to 16,014
  decoded rows (about 11 s to about 4.4 s idle), which offsets the 3x cadence.
- `register_windows_tasks.ps1`: AutoBuyer interval 15 to 5 minutes.
- No gate, cap, cohort rule, sizing or lookahead changed.

## Not done (recommendations)

- The worker's tail (ncaab paper trial, nba ml v6 paper trial, pretip close capture) and the paper pass
  routinely run 200-800 s after the live pass. `MultipleInstances IgnoreNew` drops every trigger while a
  run is alive, so those tails, not the interval, set the real look cadence on busy nights. Splitting the
  live pass into its own worker/lock would fix that; it is a locking change and was not made here.
- The live Windows task is not re-registered by this change.

## Tests

`tests/test_auto_buyer_fresh_picks.py` (new). Red (wiring disabled): 3 failed; green: 709 passed across the
auto-buyer, live-safety, cancel-worker, prekickoff and system-health files.
