# Forward read of the phase-1 pinned rules on settled 2026-27 games (shared brief)

Date: 2026-11-27. Operator correction: the operator's message "NO TEST ON SETTLED 26-27 GAMES" was
misread in phase 1 as a BAN. The operator has now said, verbatim: "NO IM TELLING U TO TEST ON 26-27
SETTLED GAMES". So the settled 2026-27 games ARE the intended forward test. Phase 1 (quick
261127-2zu NCAAB, 261127-3kq NCAAF, 261127-3kr NBA) fenced them off in code; the rule JSONs, sha256
stamps and guard code stay UNEDITED (verify-pin must still pass; guard self-tests must still pass).

Standing constraints: change nothing served/promoted/config/calibrator/ledger/buyer-state. Open runtime
DBs read-only (scheduled jobs are writing). No new scraping where local ingested scores exist. Pricing
output as percentages/cents, never American odds. Commit by explicit pathspec (`git commit --only`),
never `git add .planning` wholesale; other sessions have dirty files (do not touch them, notably
outputs/ncaab/research_261120/read_log.jsonl which has someone else's uncommitted line, and
src/model_prediction/portfolio/*). Commit trailer: `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.
Subagents do not spawn code-simplifier or critical-reviewer. Python: `.venv\Scripts\python`; pytest
for research tests: `pytest <file> -o addopts='' -q`; `ruff check` on touched files.

## Protocol (blocking order)
1. Add a SEPARATE forward module per sport (e.g. scripts/<sport>_research/forward_261127/forward.py)
   with an explicit opt-in flag for 2026-27 outcomes. Do not edit phase-1 pinned artifacts or guards.
   Reuse phase-1 modules by import where possible.
2. Write an ADDENDUM rule JSON (+ sha256 stamp, `verify-pin` command) citing the original rule sha it
   extends, that FIXES BEFORE ANY 2026-27 OUTCOME IS JOINED and COMMIT it:
   - Frozen fits: every coefficient, intercept (incl. NCAAB amendment A1 baseline), calibrator, threshold
     comes from seasons through 2025-26 (the phase-1 train/validation/holdout fits). No refit, no
     threshold choice on 2026-27. If a phase-1 fit was not persisted, refit on <=2025-26 only, with the
     identical code, and record the fit hash.
   - Confirmation family K: ONLY the phase-1 provisional passers (NCAAB: a:spread V10, a:total V10,
     J1 joint margin, N3 total; NCAAF: a_spread V6; NBA: a|cover|V10 and the S2 stale-total rule),
     K stated up front, Holm/Bonferroni across K. Everything else is DESCRIPTIVE only (labelled).
   - Same fee-netted bars as phase 1 (taker 0.07*p*(1-p), ~52.25-52.75c all-in break-even; lower 95%
     bound > 0 net ROI / improvement CI excluding 0). One logged read (read_log.jsonl in the new output dir).
   - Baseline = what was actually SERVED: first-sighting ledger rows with verified two-sided quotes
     (NCAAB `archived_two_sided_bbo`; NCAAF/NBA `decision_time_executable_quote`, flags are strings
     'True'/'False'); one row per distinct key, earliest sighting; apply `clv_exclusions` stale-close
     filter; NCAAB spread: `ncaab-spread-v7` rows from 2026-11-21 only (never pool v6-id rows); NBA:
     recover the real ask from the snapshot (stored ledger price is not the ask).
   - Point-in-time features for 2026-27 games built from locally ingested data with observed_at <= decision
     time; fail closed (NO_CALL) on missing.
3. BEFORE the outcome join, run and commit an OUTCOME-FREE coverage + minimum-detectable-effect
   report for each family member: n games available, date range, MDE at that n. If n is far below MDE
   the verdict is INSUFFICIENT-N and you say so; still run the join once and report descriptively.
4. Shuffled-outcome plumbing check on the forward set (stop if >10% of candidates pass shuffled).
5. One logged read of 2026-27 outcomes. Report per family member with CI and the verdict
   (CONFIRMED-FORWARD / NOT-CONFIRMED / INSUFFICIENT-N); label everything PROVISIONAL where phase-1
   holdouts were already read. Also report the descriptive items listed in your sport section.
6. Tests under tests/research/ (addendum pin, guard still refuses without opt-in, join works with it).
   Prove new guard-opt-in test fails when the opt-in is removed. ruff clean.
7. Write outputs/<sport>/<...>/forward_261127.md (verdict doc), a SUMMARY.md in your quick dir, and
   commit each step. Do not update STATE.md/HANDOFF (the orchestrator does).
