# Quick 261128-ncaab-missing-factors: why were the big misses of NCAAB total v6 and spread v7 wrong, in reasons

Scope (operator, 2026-11-28, final): REASONS, NOT NUMBERS. For the served total v6 and spread v7 predictions on all
settled 2026-27 games, find the worst 15% by error and list the pre-game factors the model did not know, ranked by how
many big misses each explains and how fixable it is. No PnL, win rate, ROI, loss accounting, market comparison or MAE
tables. Earlier scope versions (loss accounting, box-score post-mortem, accuracy tables) were withdrawn before any
outcome read; their code was deleted and the directory renamed. The only 2026-27 outcomes seen before the pin were two
orientation queries (ledger `sum(pnl_units)` by model and tier, one settled total-v6 row) plus earlier phase documents,
disclosed in the addendum.

Research only. Nothing served, promoted, configured, calibrated, ledgered or bought is changed. Read-only on ledgers and
runtime DBs. No new scraping. No comparison to ncaab-atlas; `total_261128` / `full_261128` paths untouched.

Code: `scripts/ncaab_research/missing_factors_261128/` (build, factors, pin, read). Tests:
`tests/research/test_ncaab_missing_factors_261128.py`. Outputs: `outputs/ncaab/missing_factors_261128/`. Operator doc
`outputs/ncaab/ncaab_missing_factors_261128.md`; machine list `outputs/ncaab/missing_factors_261128.json`.

## Tasks

1. build (outcome-free): last pre-tip flat row per game for total v6 and spread v7, PIT library, flags inputs.
2. pin: big-miss rule (85th percentile of |actual - served mean| per market) and 12 pre-game factor flags,
   K = 24, game-date cluster bootstrap + Holm, verdict rules, case-note rules. Commit with sha BEFORE the read.
3. plumbing: 20 symmetric null worlds + positive control (flagged-game noise x2.5).
4. read: ONE logged read (`outputs/ncaab/missing_factors_261128/read_log.jsonl`).
5. docs: reasons-first report, factor JSON, tests, ruff, commit by pathspec.
