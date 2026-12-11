---
status: complete
---

# Daily run time (2026-12-07 evening)

Operator: "find why and optimize further". Run inline. Not committed. Extends PLAN.md with items 3 to 5.

| Change | Measured |
|---|---|
| NFL week-ahead books over the WebSocket (`cli/commands.py`) | 225-237 s over throttled REST; 13.9 s in a live check into a scratch folder (75 of 75 books) |
| Restore looks up its candidates by id, not the sport's whole history (`ledger.py`) | phase 26.6 s at 19:02, 6.1 s at 20:02 |
| Clear and capture read `open_rows()` (`cli/commands.py`) | live data: identical rows and order; one warm pass 1.9 s to 0.11 s; first scheduled run 21:02 |
| Health monitor counts models in one query (`scripts/health_and_data_gap_monitor.py`) | step 86 s at 19:02, 31 s at 20:02; query part 20.2 s to 0.2 s; report identical |
| Report-only `timing.forecast_phase_seconds` (`cli/daily.py`) | |

The WebSocket scope pin in `tests/test_polymarket_us_ws.py` moved from one call site to two (NCAAF day-ahead
stays REST).

Reviews: three critical-reviewer passes (capture, restore, clear); no functional defect, two docstrings fixed.
Tests: lint and import preflight clean; targeted files pass. A 2,426-test CLI and ledger set had 9 failures:
4 known darts and Euroleague ones, and 5 (3 NBA re-price thread tests, 2 NCAAB guardrail tests) that also fail
without the change and pass when their files run alone.

21:02, first run with every change (no games left to price, so the forecast is not comparable): clear 0.1 s,
restore 6.5 s, open rows unchanged, no tracebacks. Health step 138 s, the day's worst: 128 s of it in the audits
before the first network call, which take 9 s warm. Likely a cold read of the 2.4 GB ledger (not proven). The
new query reads about the same pages as the old first query (status needs an overflow page in 1.4% of rows).

Not established: why the 16:02 run was slow in every step.

## 12-08 01:00 ET ("fix and optimize")

- Indexes built live at 01:02 with nothing writing: `idx_ledger_records_model_status` (write lock 0.2 s) and
  `idx_market_quotes_with_depth` (1.8 s). Counts equal with and without; `integrity_check` ok on both tables.
- The ledger index leads with `CAST(model_id AS TEXT)` so queries filtering on `model_id` (sealed scorers
  included) keep their plans and row order. A first design without the trailing `model_id` still read every row
  and was rejected on a copy.
- Live audits, warm: 9 s to 0.8 s. The report now carries `audit_seconds`.
- Not changed: ANALYZE and archive (own approval); calibration step (operator's call); the NCAAF auto-heal
  warning (the slate is empty today, but silencing it could hide a feed returning nothing); the edge scan (its
  13-100 s is the dashboard cache rebuild after picks change: 3 s when nothing changed).
