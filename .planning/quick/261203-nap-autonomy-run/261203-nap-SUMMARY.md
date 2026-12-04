---
quick_id: 261203-nap
slug: autonomy-run
date: 2026-12-03
status: complete
---

# Unattended optimize run, 2026-12-03

Operator bounds, given before a nap: fix real buyer bugs but keep stake, limits, buying models and live
switches; test and recommend models only; delete only safe junk; review, test and commit the other
session's uncommitted edits. No push, no paid services, no manual orders. Traces: `docs/DEBUG.md`
2026-12-03 entries. Open decisions: `docs/ROADMAP.md` section 2.

## Done

- Scheduled-job reliability: daily no longer waits on a lock it does not need, keeps its logs, backfills
  missed finals, dumps stacks when hung; the run supervisor no longer loses runs when its database is locked.
- Capture and buyer open-row reads use the open-contract index; rate limits and lost account snapshots are
  logged.
- NBA ML v6 paper trial committed after review, isolated from the other books.
- Daily capture keeps the lines of open NFL and college picks (only NBA's were protected).
- Dashboard: model evidence shows MLB, WNBA, NFL and NCAAF rows; capture health reads the live folder;
  the edge scanner re-reads picks and looks them up by index.
- About 5,100 lines of unused code removed; stale tests re-pinned.
- `docs/ROADMAP.md` and the handoff rewritten around what is open.
- Read-only accuracy scorecard for the serving champions (`scripts/accuracy_scorecard.py`,
  `outputs/accuracy_scorecard/261203.md`).
- Restore of the 08:00Z ledger backup checked end to end on C: (integrity ok).

## Verified live

- 16:30 and 18:00 ET daily runs: every step exit 0.
- Edge-scan lookup, benchmarked on 504 market lines: 5 s to under 0.1 s with identical results. The whole
  scan step was 100 s in the 16:30 run and 62 s in the 18:00 run (one run each, not attributed).
- 18:56 ET live pass: both `nba-anchor-v10` orders submitted and filled, recorded in the live ledger, no
  alarms; the following passes did not buy them again.
- 19:26 ET live pass: both orders for the next game filled the same way, and the pass after it bought
  nothing again. 284 runs since the 16:08 ET landing had finished by 19:28 ET, all completed.
- NBA ML v6 paper trial: saw its first candidate after the landing (23:55Z) and rejected it on its own
  rules. No trial order since, so its separation from the other books has only test coverage.
- Not run: the full test suite.

## Not done, on purpose

No promotion, no stake, limit, cohort or switch change. The calibration fallback that leaves NCAAB spread
probabilities unshrunk, the dashboard edge scanner's frozen folder (matcher first) and the other items in
roadmap section 2 wait for the operator.
