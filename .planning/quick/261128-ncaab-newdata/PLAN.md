# 261128-ncaab-newdata: research-only NCAAB pre-game data capture (operator approved fetch, 2026-11-28)

Goal: accurate result prediction. Nothing here fits, scores or joins outcomes; no src/config/ledger/calibrator change.

Tasks
1. Probe ESPN public endpoints (small calls) and classify each missing item (a/b/c/d) with PIT rule.
2. Build scripts/ncaab_research/data_261128/ (common, pit, capture CLI, coverage): append-only keyed JSONL under
   data/research/ncaab_market/new_261128/, <=2 concurrent (sequential here), delay, backoff, Retry-After, hard request cap
   per run (6,000), resume by key, fail closed (odd payload -> skips.jsonl).
3. Run: injury+roster snapshot for D1 teams playing in next 3 days, 2026-27 rosters, 2017-18..2025-26 coach/roster rows,
   AP/Coaches poll history, previous-game starters (local first) and officials (summaries, 2026-27).
4. Validate: coverage tables, PIT tests (offline fixtures, one test file), idempotency test, ruff.
5. No scheduling. Daily command + scheduling note in the doc.
6. Doc outputs/ncaab/ncaab_new_data_261128.md; targeted HANDOFF.md paragraph; commit by pathspec.
