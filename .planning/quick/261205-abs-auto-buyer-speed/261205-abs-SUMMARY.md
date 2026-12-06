---
status: complete
---

# Auto-buyer speed-up and task split (2026-12-05)

Operator asked: buyer every 5 minutes, finish within 4, split slow work onto its own schedule
(cadences approved in chat). Applied to the working tree 18:58 ET, after the BOS@DET live buys.
**Not committed:** `auto_executor.py` also carries another session's uncommitted edits.

Deviation from the quick workflow: no planner or executor subagent and no PLAN file. Work was done in a
scratch copy on C: because scheduled jobs run the working tree.

## Cause

Slow paper runs (42 of 584 over 4 min since 12-03, worst 25 min) re-captured whole slates with no time
cap; in three capture windows 73-90% of paced order-book requests were for started games.

## Changes

- Buyer captures skip order books for started games.
- Paper role: 60 s per capture, no capture or quote refresh after 200 s, a cut capture is left unfinished,
  one attempt per slate per cycle, twins before plain cohorts, legacy pass skipped when the whitelist is empty.
- Paper-ledger settle every 30 min after the buys, shared with the paper trials.
- New worker `auto-buyer-chores` (live-book settle under `auto_buyer_live.lock`, NCAAB close capture).
  The buyer does both itself unless chores completed within 420 s.

## Not bounded

Live settle while chores is unregistered, paper settle, slate fetch, requests in flight, paper trials.

## Verification

ruff clean; 1403 related tests passed in the repository after apply. First scheduled runs (19:00 ET):
buyer exit 0 in 40 s, live worker exit 0. Three reviews: two asked for changes, the third passed with two
nits, both fixed afterwards without a further review.

## Open

- Register the task (administrator shell): `scripts\register_auto_buyer_chores_task.ps1`.
- Restart the dashboard so it loads the new modules.
- Re-measure run times after a few busy days.
