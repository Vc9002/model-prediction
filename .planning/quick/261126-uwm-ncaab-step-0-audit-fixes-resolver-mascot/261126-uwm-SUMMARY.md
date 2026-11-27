# 261126-uwm SUMMARY: NCAAB step-0 audit fixes

Date: 2026-11-27. Four tasks, four commits, sequential. No ledger, state, config or served-model change.

| Task | Commit | What |
|---|---|---|
| T1 | 6a089478 | Resolver rejects prefix/token-subset matches whose mascot contradicts (Chicago/Maroons -> Chicago State class); six D1 aliases added |
| T2 | 5d99fd88 | Buyer CLV close bounded by actual send time (+300 s); `clv_exclusions.is_pre_fix_ncaab_close` filters 415 stale NCAAB flat closes from every CLV pool (filter only, no mutation) |
| T3 | 7dcb4d51 | Buyer refuses `ncaab-spread-v7` / `ncaab-moneyline-v7m` rows unless every ledger copy has `margin_engine == v7` (`rejected_margin_engine`); report parity; v7->v6 fallback summary on `result["margin_engine"]` + ERROR log; season-rollover guard in `ncaab_v7_serving` |
| T4 | 11c5fcbf | `python -m model_prediction.ncaab_first_sighting_report`: read-only, first-sighting, taker-fee-netted bucket report, BBO provenance only |

## Verification
- T1+T2: 526 tests passed, ruff clean. T3: 29 affected files 1165 passed; the 2 failures in `test_ncaab_tier1_guardrails` were load-related quote staleness (module-level `NOW`); re-run with the neighbouring files: 80 passed. Committed T3 tree passed 532 in a clean detached worktree. T4: 14 passed.
- Every fix proven by reverting it (new tests failed) and restoring it.
- Independent critical review of the full diff: PASS WITH NITS, no blocker.
- code-simplifier skipped: targeted fixes on a real-money path, no refactor wanted.
- Trailers: T2, T3, T4 signed Opus 5.5 (T1 Sonnet 5.5); not amended.

## T4 first-sighting result (real ledger, 5,386 flat rows, regrade 440/440)
| Model | all W-L | hit | z | ROI net |
|---|---|---|---|---|
| spread v7 | 98-93 | 51.3% | -0.07 | -3.9% |
| total v6 | 95-88 | 51.9% | 0.28 | -1.3% |
| moneyline v7m | 63-51 | 55.3% | -1.57 | -13.1% |

Spread v7 5-12% (live band): 42-31, ROI net about +8%, z about 1.0, not significant. Total v6 8-12%: 16-28 (z -1.92). Total v6: 414 of 637 first sightings have no real two-sided quote. Raw rows are 4-6x the distinct keys (re-price inflation). Full report is generated on demand (not stored in the repo).

## Review nits, not fixed
1. `rejected_margin_engine` is not in the global `run_summary` dict (visible through `cohort_skips` and the warning log).
2. Settled buyer rows whose CLV used the old bound are not repaired; the report's own 300 s window covers it.
3. T4 `json_extract` over `decision_payload_json` would fail the whole read-only report on one malformed payload.

## Known data issues
5 BBO rows have `edge != model_prob - market_prob` (counted, not investigated). 6 spread-v7 events where the model switched sides count twice (spread 95-90 if only the earliest key per event is kept).
