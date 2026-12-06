# quick 261128-ncaab-data2: new data sources for NCAAB result prediction (research only)

Goal: more accurate predictions of margin, total and winner. Not betting. Nothing in src, config, ledgers, calibrators,
buyer state or served state changes. Nothing is scheduled.

## Steps
1. Probe sources (robots.txt, terms, a few requests each); write outputs/ncaab/ncaab_data_sources_261128.md (plain words
   first, ranked shortlist, then the table). Commit the draft before capture.
2. Capture code in scripts/ncaab_research/data2_261128/ (d2_* modules, unique names):
   - d2_predictor.py: ESPN pre-game predictor (BPI win probability and predicted margin); sample, backfill, forward, drift.
   - d2_starters.py: same-game starters at tip (history from local player boxes, 0 requests; forward poll after tip).
3. Tests under tests/research/ (one file per module): PIT safety, ESPN id mapping, idempotent re-run, fail closed.
4. Pre-register (addendum + sha, committed) BEFORE any prior-season outcome is read, then one usefulness read on
   prior seasons only (chronological 60/20/20, line-anchored baseline, date-cluster bootstrap, Holm over K).
5. HANDOFF.md: three-line dated paragraph (targeted Edit). Hand-back in the final message (no SUMMARY.md).

## Guards
- Request cap 4,000 per source per run, one request in flight, delay >= 0.3 s, Retry-After honoured, resumable.
- rawgamescore (outcome-derived) is never stored. No 2026-27 outcome is read or joined.
- Do not touch other sessions' files (total_261128/, data_261128/, missing_factors_261128/, atlas, src, config).
