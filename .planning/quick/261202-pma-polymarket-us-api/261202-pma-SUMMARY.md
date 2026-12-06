# 261202-pma: better use of the Polymarket US API

Operator, 2026-12-02: "imporve how we use the api" (after the 70% API taker rebate email), then "go ofr it"
on five recommendations, and "u have my ok" for the authenticated read-only WebSocket checks.
Started from `/gsd-quick-batch`; its per-item planner machinery was not used. Four executors worked in
separate worktrees, then code-simplifier once and critical-reviewer three times (changes required, pass with
nits, pass).

## Merged
- Capture saves rows as they arrive; file mtime still advances only on completion; torn lines tolerated by
  the daily read-back and the new store appends.
- `PolymarketUSClient.top_of_book` bulk read, used only by the dashboard portfolio view (149 of 150 live
  markets returned).
- `portfolio/polymarket_ws.py` (international socket) removed.
- New `data_sources/polymarket_us_ws.py` and `scripts/polymarket_ws_compare.py`; `websockets` 15.0.1
  installed in `.venv`. Nothing scheduled imports it.
- ROLLED BACK at 00:12:39Z on 12-03 (`10525d5d`): pooled authenticated GETs and `Retry-After` handling.
- Rebate credits recorded in `<runtime>/polymarket_rebates.jsonl`; exchange commission recorded per open row
  (`exchange_commission_usd`); position cost still sets the cost basis. `TAKER_FEE_COEFFICIENT` unchanged.

## Verification
- Merge rehearsal with the other session's uncommitted edits: 3,443 passed, 44 failed; the same 44 fail
  without these commits (111 affected files, network blocked). Live tree matched the rehearsal; ruff clean.
  The full suite was not run.
- WebSocket: 200/200 books; top of book equal to REST on 14/14 sampled; quiet-market `transactTime` equal on
  6/6 (it is the last book change); forced drop recovered 200/200 in 0.14 s; in game 64 msg/s (peak 254),
  171 KB/s, worst gap 0.30 s for 200 NBA markets.
- After the merge: live and cancel passes completed; first live settle wrote 11 rebate credits ($44.21) and
  commission on 6 rows.

## Incident
At 22:34Z a manual read of the whole activity history (0.25 s a page) drew a Cloudflare 429. The 22:34:02Z
live buyer pass failed closed (`BoughtIndexUnavailableError`); the 22:36 and 22:38 passes completed.

A second live pass (00:10:02Z on 12-03) failed the same way about 15 minutes after the pooled client went
live; the client change was rolled back (cause suspected, not proven; see `docs/DEBUG.md`).

First full daily capture on the new code (00:30Z, 12-03): exit 0, 1,750 captured in 614 s, no unreadable lines.
23 live, 25 cancel and 5 paper buyer runs after the rollback (to 01:03Z) had no failures.

## WebSocket wired into the daily capture (operator: "Wire the WebSocket into captures.")
Primary tier only, daily call site only, REST `/book` for everything it omits. critical-reviewer: pass with
nits. Live proof into a temp root: 9 of 9 requested books in 1.3 s; rows matched the event-detail rows of the
same markets on identity fields and top of book. code-simplifier skipped (about 150 source lines).
Not yet run in production. Daily run and manual `cli polymarket-slate` use it. The secondary tier now gets up
to 120 s of REST per run (merged without a separate operator decision; see HANDOFF).

## Deferred
Dashboard order subprocess timeout (30 s) left alone; per-call `PolymarketUSClient()` construction left
alone; Orders v2 and batch endpoints not assessed; unguarded torn-line readers remain in
`_manual_position_rows` and some `scripts/`; `auto_buyer_report` `pnl_net_usd` appears to subtract fees
twice (reported by an executor, not verified). Open items: `docs/handoffs/HANDOFF.md`.
