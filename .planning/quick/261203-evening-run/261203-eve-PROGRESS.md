---
quick_id: 261203-eve
slug: evening-run
date: 2026-12-03
status: complete
---

# Evening run, 2026-12-03, until midnight ET (05:00Z on 12-04)

Operator after the afternoon report: "OK NOW WORK TILL 12 PM", then "YES TONIGHT", then "BRAINSTORM A
INDEPTH ROADMAP TO WORK ON CALL FABLE". Same bounds as 261203-nap: fix bugs, keep stake, limits, buying
models and live switches; no promotion; safe junk only; no push. None of the five decisions in the
afternoon report is approved.

Rules for this stretch: no buyer, order or NBA v10 pricing code is landed; nothing that changes a served
number lands without a replay comparison. Worktree C:\Users\Vince\AppData\Local\Temp\mpwt2, branch
auto-night-261203, landed by `git merge --ff-only` in E: with no run in progress.

## Log (ET)

- 19:42 worktree created; Fable roadmap brainstorm started (output
  `docs/research/roadmap_brainstorm_261203.md`); review of `904d8995` and the `e3fd1244` corrections started.
- 19:45 operator, leaving: "I preapprove Fable's roadmap" and "try to do some model improvements". Reading
  told to them: build, test, and put into service changes that only affect paper picks after walk-forward
  testing; real-money behaviour (live NBA pricing, stakes, limits, cohorts, switches) prepared, not landed.
- 19:45-19:50 7:30 PM daily clean (WS 103/103, no 429 in buyer logs). Review of 904d8995/e3fd1244: pass with
  nits; fixed: ahead captures keep open-pick lines, capture health needs a write within 36 h.
- Edge scanner: review found more wrong-match paths and a disabled tab; route repoint dropped, cheap
  refusals kept, rest recorded in the roadmap. Combined diff in review.
- ~20:05 combined diff passed review with nits and landed (`fda0ffe8`); Fable roadmap landed (`06b35797`).
- Calibration repair will not land: the NCAAB forward reads of 11-27 compare cumulatively against the
  served probability, and the afternoon-tip test picks its games by saved edge. Branch
  `auto-calibration-261203` holds the read-only audit (roadmap T2).
- Freezing the NBA log-odds Elo moneyline forward test (roadmap T6) before the first 12-04 tip.
- ~20:39 forward test reviewed (pass with nits, fixed) and landed (`ae4da78f`); a count-only run on live
  data: 0 of 820, nothing missing.
- ~20:40 calibration audit (T2), three review rounds, landed (`795eb0f9`). No change to `calibration.py`.
- 21:00 ET daily exit 0; ahead captures nothing skipped; WebSocket 42/42, no failure; the two NBA events
  without quotes were already in progress.
- ~21:16 NFL moneyline replay (F2/F3), reviewed (pass with nits, noted in the report), landed with the
  docs (`ad1dedc9`, `655def6f`). Nothing promoted: no blind window, and the line model has no serving path.
- ~21:20 sealed-test registry (T7, document only) started. ~21:25 operator returned: finish up.
- ~21:30 operator: "clean up documentation, one central documented state". Registry landed with the new
  `docs/PROJECT_STATUS.md` (`de0f589f`); temp ledger copy and the spare C: worktree removed.
- 21:26 ET live pass bought UTA@POR total and spread; buyer runs through the window all exit 0, no
  alarms, no 429.
