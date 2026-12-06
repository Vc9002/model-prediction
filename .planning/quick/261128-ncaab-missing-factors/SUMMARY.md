# Quick 261128-ncaab-missing-factors: why the big misses of total v6 and spread v7 were wrong

status: complete (research only; no serving, config, ledger or calibrator change)

## Result

Reasons, not numbers: for the worst 15% of settled 2026-27 misses, the pre-game factors the model did not know were ranked by
how many misses each explains and how fixable it is. Real player availability is the top gap (DATA GAP: no public dated
injury feed), then early-season ratings, roster turnover, rest/travel; altitude and team-specific repeat misses are untested
leads. Most big misses are ordinary swings (1.2x and 1.5x the stated SD), not model failures.

## Files

Doc outputs/ncaab/ncaab_missing_factors_261128.md, json outputs/ncaab/missing_factors_261128.json, code
scripts/ncaab_research/missing_factors_261128/, tests tests/research/test_ncaab_missing_factors_261128.py, read log
outputs/ncaab/missing_factors_261128/read_log.jsonl (one logged read). Addendum sha256
04e99524be98e6baadfaf24c9f9f6571c06aa51c3fc0dc1d434d8e82d49576e2.

## Follow-ups

Follow-up data work ran in 261128-ncaab-newdata and 261128-ncaab-data2; neither found a gain beyond the line.
