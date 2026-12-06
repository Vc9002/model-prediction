# T2 progress note (not committed)

Commit: 5d99fd88 fix(auto-buyer): bound CLV close by real submit time; exclude pre-9adde04e NCAAB closes from CLV pools (quick-261126-uwm T2)
Files (9): src/model_prediction/portfolio/auto_buyer_ledger.py, src/model_prediction/clv_exclusions.py (new),
src/model_prediction/dashboard/status.py, dashboard/evidence.py, dashboard/picks.py, src/model_prediction/ledger.py,
src/model_prediction/model_ledger.py (conditional site), tests/test_auto_buyer_clv.py, tests/test_clv_exclusions.py (new).
Precondition: runs.db had no 'started' rows before the first src/ edit or at commit time. Every T2 file was clean at HEAD.
The `git status --short` diff before and after the commit shows only T2 files leaving; the other sessions' edits are intact.

## (a) Buyer close bound
- `CLV_CLOSE_MIN_SECONDS_AFTER_SEND = 300.0` and `_clv_close_bound_utc(row)`: `submitted_at_utc` floored at
  `quote_observed_at_utc`, plus 300 s. Returns None when the send time is missing or unparseable. It never falls back
  to the pass start.
- Grep gates: 0 sites with `decided_at_utc=r.get("executed_at_utc")`, 3 with `decided_at_utc=_clv_close_bound_utc(r)`.
  No other caller of `_resolve_closing_probability_for_auto_buyer` exists in src/ or scripts/.
- Guard conditions, PnL, result and fee code are untouched. Nothing was backfilled or rewritten.
- Revert-to-prove: the fresh-settle site was put back to `executed_at_utc`.
  - With the fix reverted, `test_buyer_close_before_send_window_is_never_the_close` FAILED, 2 failed (NCAAB and NCAAF).
    The error was `AssertionError: assert 'closing_price' not in {... 'closing_price': '0.520000' ...}`, so the 18:42
    in-window quote leaked through as the close.
  - Restored: 2 passed.

## (b) CLV pool exclusion
- `is_pre_fix_ncaab_close`:
  - The sport counts as NCAAB if sport or league casefolds to "ncaab", or model_id / model_version starts with "ncaab-".
  - It needs `settled_at_utc` to parse to a time before 2026-11-21T21:52:00Z, and a stored `probability_clv` or
  `closing_implied_probability`.
- Required sites, all applied:
  - status.py `_clv_summary`, skipped before both branches;
  - evidence.py `_version_ledger_evidence`;
  - picks.py stats clv;
  - ledger.py `report`, both `clv` and `research_clv`;
  - ledger.py `_evaluation_metrics`.
- Conditional sites:
  - evidence.py `_model_evidence_from_rows`: APPLIED. It is fed by data/model_ledgers/*.xlsx. Pre-cutoff NCAAB
    settled rows with a close there (read-only openpyxl count): ncaab-spread-v6 862, ncaab-tempo-v2 368, ncaab-total-v6 327.
    These are separate from the 415 and larger. They include ncaab-tempo-v2, which is not in the SQLite 415 breakdown.
    Recorded, not tuned. No NCAAB model ledger exists under a non-`ncaab-` name, and there is no ncaab-spread-v7 model ledger.
  - model_ledger.py `compute_model_evidence`: APPLIED. It reads the same model-ledger source. Only tests call it at HEAD.
  - cli/commands.py `_summary`: NOT applied. It reads the main ledger (`cmd_summary` and daily `step5_summary` both pass
    the main `ledger`). SQLite has 933 main-tier NCAAB rows settled before the cutoff, and 0 of them carry a close.
    The 415 are all flat.
- Real-data baseline (sqlite mode=ro, E:/model-prediction-runtime/ledgers/ledgers.db):
  - The predicate as approved matches 415 rows: flat ncaab-spread-v6 272, ncaab-spread-v7 16, ncaab-total-v6 127.
    All are status settled, with 0 main.
  - Settled range: 2026-11-15T20:55Z to 2026-11-21T21:05Z.
  - Adding `closing_implied_probability` as an alternative trigger still gives 415.
  - Gap to the audit's 344 is 71. The 344 is the subset the current rule would reject. No stored close carries an
    observed-at time, so that subset cannot be separated without re-deriving closes. The predicate was kept literally,
    not tuned.
- The finished predicate was also run over real row shapes (read-only scratch script):
  - SQLite payload shape: 415 hits out of 32,886 rows scanned.
  - Dashboard `read_flat_picks()`: 415 hits out of 15,073 rows, with the same 272/127/16 split.
  - Dashboard `read_picks()` (main): 0 hits out of 9,979 rows.
  - So the field names match at the dashboard and the ledger sites.
  - Side effect: the dashboard reader calls `dc.refresh()` on the dashboard SQLite cache, a derived parse cache that
    every dashboard request refreshes too.
    - Repo `data/dashboard_cache.db` (ignored) has mtime 2026-11-26 23:48:57 ET, inside the window of this run. It was
      probably refreshed by my script; the running dashboard may also have done it.
    - Runtime `E:/model-prediction-runtime/dashboard_cache.db` has mtime 21:42 ET, so it was untouched.
    - No ledger, JSONL or state file was written.
- Version evidence (`_ledger_evidence_for_source` -> `_version_ledger_evidence`): its rows come from
  `_read_evidence_ledger(data/flat/<sport>.xlsx)`, which keeps every header and returns settled_at_utc as a str.
  Real check on data/flat/ncaab.xlsx (2,436 rows): 415 hits, split 272 / 127 / 16, so the site is not a no-op.
- Ledger sites (`report`, `_evaluation_metrics`): the real `ledger.rows()` was never run. The evidence is
  `FIELDNAMES` (league, model_version, probability_clv, closing_implied_probability, settled_at_utc) plus the SQLite
  payload-shape scan above.
- Visible number change:
  - The dashboard CLV summary, and the system_health "Rolling 30-day CLV negative" check that reads it, lose 415 values.
  - The flat NCAAB version evidence loses the same 415.
  - Model-ledger `clv_coverage` and `mean_clv` drop for ncaab-spread-v6, ncaab-tempo-v2 and ncaab-total-v6, losing
    862 / 368 / 327 values.
- Other CLV readers in src/ that were not edited (not flat-ledger pools):
  - market_eval and market_health use their own `closing_fair_prob`; market_health has no closing column.
  - economic_gate takes `mean_clv` from callers; only config, experiment_design and verification_checklist import it.
  - xlsx_ledger and dashboard_cache are projection writers.
  - manual_bet_ledger and polymarket_ledger are separate books.
  - cli/settle.py is the writer.
- Revert-to-prove: the predicate was forced to False.
  - `test_clv_summary_skips_pre_fix_ncaab_closes` FAILED with `assert 2 == 1`.
  - Restored: tests/test_clv_exclusions.py 16 passed.

## Tests (MODEL_PREDICTION_* unset, -o addopts= -q -p no:cacheprovider)
- Plan list plus every clean file that asserts CLV fields or drives the buyer settle path. 408 passed.
  - Plan list: test_auto_buyer_clv, test_clv_exclusions, test_dashboard_clv_and_capture, test_auto_buyer_report,
    test_ncaab_settlement_clv, test_auto_buyer_ncaab_settle.
  - Affected files added: test_ncaaf_settlement_clv_bound, test_model_ledger, test_production_evidence_api,
    test_market_eval, test_economic_gate, test_ledger_hardening, test_fix_regressions, test_audit_ledger_pnl,
    test_dashboard_cache_integrity, test_system_health, unit/test_auto_buyer_paths_and_fair_settle,
    test_auto_buyer_audit_1126.
- test_ledger.py, test_cli.py, and the other session's dirty test_ncaab_auto_buyer_paper_trial.py (run, not edited):
  118 passed.
- ruff check on all 9 touched files: All checks passed (one PLR1730 fixed before commit). The pre-commit ruff and
  ruff-format hooks passed.

## Deviations
1. Commit trailer: the launch prompt asked for `Co-Authored-By: Claude Sonnet 5.5`. The plan and the harness
   attribution rule both say `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, and only the user can override
   the harness rule, so the Opus line was used.
2. Subject line: the launch prompt's subject was used, not the plan's `fix(clv): ...`.
3. An extra test was added: `test_close_bound_is_send_plus_window_floored_at_the_pricing_quote`, a direct unit test of
   the helper.
4. test_clv_exclusions has an extra test, `_model_evidence_from_rows`, and a model_id-only predicate case.
5. model_ledger.py was added to the commit as a conditional site, with the evidence above.

## Residual risk (not fixed)
- Existing JSONL closes are untouched by design. That includes the 12 live 11-25 closes observed before the fill, which
  the WP4 report says to blank. Dashboard and Telegram still read those 12 as real. Blanking them needs a governed
  mutation decided by the operator.
- A top-up merge keeps the EARLIEST `submitted_at_utc`, so a top-up leg's own cycle capture can land more than 300 s
  after the first send and pass the bound.
- A resting fallback that fills long after the send is still anchored on the send time, so a quote before the real
  fill can pass the bound. The report's module doc flags the same case.
- Boundary mismatch: the report counts a close at exactly +300 s as independent. Here `closing_snapshot` uses a strict
  `>`, so that close is rejected. Negligible.
- The void/zero-share and re-verify-settled sites are covered by the grep gate only. Only the fresh-settle site has a
  behavioural test.
- Settled NCAAB/NCAAF rows with a blank CLV and no send time (all live rows before db1a29e5, including the 1 open live
  row) will never get a close.
- The predicate fails open: a row that lacks every sport/model field, or has a naive or unparseable settled time, stays
  in the pools.
- `cli/commands.py::_summary` is unguarded. If a future Main writer stores pre-cutoff NCAAB closes, re-check it (there
  are 0 today).
