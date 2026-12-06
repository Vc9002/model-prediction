# T4 execution notes (quick-261127-3kr Task 4) - uncommitted

Operator asleep; conservative defaults, each logged here. Executor: subagent in E:\MP (shared tree).

## Preconditions (checked 2026-11-27, before writing)

- Task commits are ancestors of HEAD: 0fea3294, 70aeaaac (T1); faa59819, 78dc3521, d50353d5, d6f3eaa5,
  39d54ff8 (T2); 349939c1, 71164ece (T3).
- Rule stamps match the result JSONs: feature lab 9b248c3c8e9a (holdout.json rule_sha256), structure
  a46f84a644ab (structure_card.json rule_sha256), baseline 6ff34210f65a.
- read_log.jsonl has exactly one holdout read (2026-11-27T09:52:37Z).

## Decisions

- F1 No analysis rerun, no DB opened, no outcome read. Inputs: the committed cards / JSON and the T1-T3 notes.
  The only arithmetic is the Holm adjustment over the pinned p-values (plus quoting pinned numbers).
- F2 Holm over m = 18 as the plan fixes it: 15 holdout slots (1 scored: a|cover|V10; 14 empty at p = 1 by
  convention, as the NCAAF synthesis did) + 3 structure tests. p sources are mixed: V10 is the bootstrap p
  (1/4001, the floor); S1 / S2 p's are the normal approximations T3 added after the run (E14, reporting only).
  Result: S2_total 0.0008, a|cover|V10 0.0042, S2_spread 1, S1 1. Sensitivity m = 4 shown in prose only.
- F3 Card label "IMPROVES-MODEL (PROVISIONAL)" written as IMPROVES-MODEL-PROVISIONAL (orchestrator wording).
- F4 Next-step rule 1 fires mechanically (a|spread IMPROVES-MODEL) and is DECLINED as a recorded deviation:
  V10 is a logit-slope shrink to a near-constant 50% (Brier 0.2501 vs coin flip 0.2500), no margin change, no
  edge. Rule 2 empty. Rule 3 applies (S2_total VALUE-CONFIRMED): the Task 3 synchronized 5-min pre-tip
  DraftKings + Polymarket capture, PROPOSAL only. First operator action = the line-source / terms decision.
- F5 The Odds API historical backfill (a possible S2 replication on 2023-24..2025-26) is listed under "not
  chosen" only, to keep one step; NBA coverage and terms UNVERIFIED.
- F6 Fact (6) (fee page 0.0695 and a 70% API taker rebate through 2026-12-31) appears in no NBA artifact; it is
  in the NCAAF synthesis. Attributed to the orchestrator's report and listed under could-not-verify.
- F7 The B0-increment tally (6 validation increments with plain lower bound above 0) quoted verbatim from
  validation_screen.json as validation-only, never claimable; no claim built on it.
- F8 Commit trailer: the brief demands `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`; the harness
  reminder says Opus 5.5. Followed the brief verbatim (as T1 D8, T2 D11); flagged in the handback.
- F9 STATE.md / ROADMAP.md / requirements / gsd final commit skipped: the orchestrator owns them (brief).
- F10 commits count in SUMMARY = this plan's commits by hash, not a branch rev-list (other sessions' NCAAB /
  NCAAF commits interleave on the branch).
- F11 task-observer skill not invoked (subagent; logged instead).
- F12 Review fix-ups (advisor): dropped the planning-time status counts (they contradicted "no settled-status field
  selected"); S2 total's limit re-attributed to its untested Polymarket premise (the holdout prior-read charge
  applies to a|cover|V10 only); moneyline stale gap added; "neither persisting" corrected to "not observed"; v9.2
  bet-count explanation labelled inference. Trailers checked on all 10 commits: all Claude Sonnet 5.5.

## Final status: COMPLETE

Commits: 6737aa98 (synthesis + SUMMARY), 255bccbe (fix-ups). Both list only the two owned files. Verify: all three
commands pass (headers / no signed three-digit token / SUMMARY present; three audits held; guard-selftest ok).
