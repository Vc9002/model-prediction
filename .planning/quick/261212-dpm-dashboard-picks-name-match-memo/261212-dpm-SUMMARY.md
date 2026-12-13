---
status: complete
---
# Summary 261212-dpm

Memoized three pure matching helpers in `dashboard/backtests.py`.

- `dashboard_picks` CPU per rebuild: 24.0 s -> ~9 s (-63%), warm caches, same machine.
- Output identical to HEAD on live data (10,652 rows; only wall-clock `age_seconds` differs).
- Caches hit 99%+ (≈5M hits vs 5-25k misses per helper) and are bounded (65,536 / 16,384 entries).
- Tests: test_recorded_market_pin.py 108 passed; test_dashboard_server.py (-k quote/pick/snapshot/spread/total) 25 passed; ruff clean.
- Not committed by this task (operator did not ask; nightly git sync picks it up).
- Dashboard restarted 2026-12-12 ~18:00 ET to load it (old process had run since 12-09 on pre-12-11 code).

## Left alone
- The 300 s age rebuild of picks / flat-picks / status still runs whether or not anyone is viewing.
  Skipping it while idle would show stale `buy_ready` / `quote.fresh` on first view, so it is an
  operator decision, not made here.
- `status()` cold costs ~57 CPU-s (parses 47 xlsx via production_evidence); warm it is ~3 s.
