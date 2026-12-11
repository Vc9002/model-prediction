# Daily run time: NFL week-ahead books and the untimed forecast gap (2026-12-07)

Operator: "find why and optimize further". Run inline.

Found: the 07:02 and 15:02 runs spend about 230 s in `capture_nfl_polymarket_week_ahead`, which reads books
over REST while the gateway throttles it; the main slate gets its books over the WebSocket in about 1 s.
The forecast phase also holds 26-136 s that no timer covers.

1. Pass the existing WebSocket fetcher to the NFL week-ahead capture (REST stays the fallback,
   `POLYMARKET_CAPTURE_WS=off` still turns it off). Report its WebSocket counts per date.
2. Report-only timers around the ledger clear, flat re-log and restore (`timing.forecast_phase_seconds`).

Not changed: NCAAF day-ahead, auto-buyer, pre-tip workers, dashboard, request pacing, capture cadence.
