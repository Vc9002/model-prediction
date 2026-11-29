# Quick 261128-lpw: live pass in its own worker and lock (`live_pass_split`)

status: complete (code committed; nothing registered, nothing flipped, nothing restarted)

## Problem

The scheduled `ModelPrediction-AutoBuyer` run does reconcile/settle (~40 s), a 16k-row pick read (10-19 s),
the cash check, the live pass (31-38 s in 2026-11-29 history rows), the global and paper passes, two paper
trials and the pretip capture. Runs take 76-140 s idle and 400-973 s busy; `IgnoreNew` drops every trigger
meanwhile, so live buys waited behind paper work (2026-11-28 PHI@HOU).

## Design

- `live_pass_split` (state key, strict boolean true) plus a `cohorts` key = split ACTIVE
  (`auto_buyer_split.py`, one predicate, imports nothing so `system_health` can use it). A string, a
  number or a typo reads as off. Without `cohorts` the key is inert (the ungoverned `mode: live` global pass
  is a second live buyer this split does not cover).
- `run_auto_buyer_cycle(role=None)` decides ONE role from one state read:
  - `full` (split off): exactly today's cycle. It now holds `auto_buyer_live.lock` for the whole cycle
    (even with the flag off, so a cycle that began before a flip excludes the first live worker run); a
    busy lock returns `{"status": "skipped", "reason": "live_book_lock_busy"}`.
  - `paper` (split active; the 5-minute worker, daily step 12, dashboard "run"): no live pass, no live
    reconcile, no cash check, no ledger-flag claim. It still settles the live book, but only while holding
    the live lock (skipped when busy). Paper cohorts, twins, the global paper pass and trials run as before.
  - `live` (only the live worker, which already holds the lock): reconcile (same call, same
    `cancel_all_resting=not live_on` kill-switch semantics), open-rows-only read (no 16k read), cash check,
    the live cohort pass, `cohort_live` history rows, ledger-flag claim, state key `last_live_run`. No settle,
    no global pass, no paper pass, no twins, no trials, no pretip capture, no xlsx.
- Same functions, not copies: `enabled`, `live_enabled`, dollar caps, daily loss stop, drawdown report,
  quote freshness, 429 breaker and bought-index are the code the full cycle runs.
- Locks. Order: supervisor lease -> daily.lock -> auto_buyer.lock -> auto_buyer_live.lock -> state-file lock.
  The live worker takes ONLY `auto_buyer_live.lock` (never auto_buyer.lock, which a paper cycle holds for
  minutes). Live-ledger writers now taking the live lock: the cycle (full: whole run; paper: settle only),
  daily 11b and 12b, `cli settle` books step, dashboard `/api/auto-buyer/settle` (live book), and
  `scripts/auto_polymarket_buyer.py --execute`. Cancel-only paths (cancel worker, Telegram, dashboard
  toggles) never write the ledger and take no new lock. Dashboard manual BUY/SELL (`/api/order/submit*`)
  writes the audit log and orders file, not the buyer ledger, takes no buyer lock (unchanged); both workers'
  bought-index reads the audit logs and the exchange positions, so a manual buy is seen at the next look.
- Slate capture inside the live pass keeps its current trigger (missing, or stale > 300 s within 12 h)
  but the live role bounds it with `capture_max_seconds=40` (`capture_slate_snapshots` already accepted it).
  Snapshot files are append-only, so two processes capturing the same file cannot corrupt it.
- Shared writes checked: state file (`_update_auto_buyer_state` writes only owned keys onto a fresh read under
  a leaf lock, retried once on a version conflict; the live worker owns `last_live_run`, the full worker
  `last_run`/`last_daily_date`); cycle history and skip logs (append-only JSONL, live pass only in the live
  worker's rows; the `global` row stays with the full worker); live fills log (written inside the live pass,
  under the live lock); live ledger (whole-file replace, now behind the live lock everywhere);
  rate-limit breaker (per process, not shared: worst case both processes hit a throttled gateway once each).
- Supervisor: worker `auto-buyer-live` (timeout 1200 s: lock wait 75 s + capture cap 40 s + up to ten orders at
  ~47 s each; the pass has no order-count cap, only dollar caps; a kill mid-submit leaves a `submit_unknown`). Health: a never-run live worker is NOT a finding
  while the split is off and is DOWN while the split is on; skip escalation (15 rows / 1 h); with the split on, a live worker whose latest run trails the 5-minute
  worker's by more than 15 minutes is DOWN (stopped or unregistered task).
- Surfaces: `auto_buyer_status()` (`/api/auto-buyer/status` JSON: `live_pass_split`, `live_pass_split_active`,
  `live_pass_split_problem`), Telegram `/status` line (and `live_pass_split_active` in its payload). NOT shown:
  `dashboard.html` has no split indicator (it reads `live_trading_active`, which stays correct), and nothing
  in the repo reads `last_run`/`last_live_run` besides the cycle itself. `preview=True` with no role in split
  mode previews the paper role; use `python -m model_prediction.auto_buyer_live_worker --preview` for the live pass.
   run summary fields
  `cycle_role` and `live_pass_split_active`. The daily report reads cycle-history files that keep their
  paths (live rows still go to the live history).

## Measured / not measured

- Live-book `settle_auto_buyer_ledger` on a copy of the live ledger with the real exchange snapshot: 32.4 s
  (so it stays in the full worker). 2026-11-29 history rows: pre_picks 39-44 s, picks_read 10-19 s,
  live_pass 31-38 s.
- Live-role preview against the runtime state: 0.8-1.6 s (all candidates already started, so no capture,
  no cash check, no positions read).
- Exchange calls per non-preview live run (from code, not measured live): cash check 1 GET; bought-index
  `portfolio_snapshot` 3+ GETs (paginated positions, paginated activities, balances); reconcile only when a
  resting order exists; plus per-order calls. About 4 authenticated GETs per run, so ~2/min against ~0.8/min
  today. A due slate capture adds up to 40 s and its contract GETs (as today, but bounded).

## Tests

`tests/test_auto_buyer_live_split.py` (46 tests): predicate strictness, role selection, full worker skips
the live pass while paper cohorts still run, live role runs only the live pass (no full read, no settle, no
paper pass, own state key, only `cohort_live` history), flag off refusal, kill switches / caps / loss stop,
preview, held live lock stops a second live run, no double buy across a flip, worker idle/lock/exit codes,
`cli settle` and daily steps skip while the lock is held, supervisor/health/registration scripts.
Red/green: nine mutations (split ignored, lock removed, paper pass in live role, settle in live role, full
read in live role, no flag refusal, worker ignores flag, flag claim in paper role, wrong state key) each made
a test fail; restored.
Existing files rerun green: cohorts, fresh_picks, live_fixes, ops_locks, ops_live_guards, cancel_worker,
worker_pair, run_supervisor, system_health, telegram_control, auto_buyer_report, drawdown, resting_lifecycle,
daily_lock, prekickoff capture, dual dashboard, polymarket_buyer, live_order_safety, dashboard_html,
daily smoke/integrity/export. One unrelated failure:
`tests/test_audit_fixes_regression.py::test_nba_total_margin_v2_model_and_forecast` (needs `nba-anchor-v10`
in the registry; caused by another session's uncommitted `config/production.yaml`).

## Residual risks and open items

See the hand-off message. Dashboard process keeps old code until restarted (its manual run/settle would not
take the live lock before then). Daily 11b/12b and the full worker's settle can hold the live lock ~30-60 s,
delaying a live look by that much (not skipping it: the live worker waits up to 75 s).
