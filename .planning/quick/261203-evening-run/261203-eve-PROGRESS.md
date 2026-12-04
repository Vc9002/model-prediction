---
quick_id: 261203-eve
slug: evening-run
date: 2026-12-03
status: incomplete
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

