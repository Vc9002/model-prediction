# T4 notes (quick-261127-3kq Task 4, synthesis) — uncommitted decision log

Started 2026-11-27 ~10:00Z. Operator asleep. Task 4 reads committed cards and JSON only: no analysis rerun, no
outcome read, no DB opened, no external call.

## Precondition check
- Task 2 result commit b9c3ec03 and Task 3 result commit 23bf8e7f exist (Task 1 card 70f98534).
- Statuses: baseline_card.json OK, holdout.json OK, structural_card.json OK. Each rule_sha256 equals its committed
  stamp (b7b84bb9a994..., ab1c496a81b9..., cded4f8ec9c9...). read_log.jsonl: feature lab 1 line, structural 1 line.
- No stream is NOT-RUN, so the Holm table carries all 31 tests.

## Decisions
- D1 Holm over 31 = 15 holdout slots + 16 Stream C rules, from the pinned p_one_sided values. The 11 holdout slots
  with no shortlisted candidate enter at p = 1. That is the card's own convention: it reproduces holm_p_kh15 (V6
  spread 15 x 0.0009998 = 0.0150; V6 total 14 x 0.02174 = 0.3044). Arithmetic only, done in a one-off python -c on
  the committed JSON; nothing recomputed from outcomes.
- D2 Screen K (71) and the prior reads stay as stated context, not as a second adjusted number: the screen is a
  different sample (validation), and rule_feature_lab_261127.json declines to restate the prior reads' K
  ("see its rule file"), so no pinned number exists to charge. A Bonferroni line that also charges the 71 screen
  tests (102 x 0.0009998 = 0.102) is shown for scale only, labelled as such. The V6 p-value is bootstrap-limited
  (4/4001 resolution).
- D3 Next step DEVIATES from the plan's mechanical order. Rule 1 fires (a_spread IMPROVES-MODEL-PROVISIONAL) and
  would output "shadow challenger = v7.1 + V6 beta cover calibration". Not recommended: V6 moves v7.1's cover
  probability from 8.1 to 0.7 points from 50% (a near-constant 50% at the close), changes no margin MAE, and creates
  no edge; recommending it as an improvement would misstate the evidence (orchestrator facts 2 and 8). Fell through
  to rule 3 (everything that could make money is NO-GO): "none on the prediction side", plus the single most
  promising untested source from the register.
- D4 Chosen source: The Odds API historical odds (register: PIT-BACKFILL, timestamped multi-book, featured markets
  from 2020-06-06 at 10-minute snapshots, 5-minute from September 2022; paid; tier prices read from its pricing page;
  terms UNVERIFIED). It meets the three constraints: runs on 2020-2025 prior seasons (no 2026 outcome), has a register
  cost and PIT status, and is untested (line movement was INSUFFICIENT_DATA, not failed). Expected value stated as
  low (v7.1 trails even the CFBD opener in both windows). The maker cohort is forward-only and stays a 2027 proposal.
  First operator action is read-and-decide on the terms page, not a spend. Any credit total is labelled my estimate.
- D5 Commit trailer: the harness attribution reminder gives `Claude Opus 5.5`; the orchestrator asked for
  `Claude Sonnet 5.5`. The reminder yields only to the user's own instructions (CLAUDE.md / memory set none);
  T1-T3 used Opus 5.5. Used Opus 5.5; reported as a deviation.
- D6 task-observer skill not invoked (subagent run), as T1-T3.
- D7 No GSD state/roadmap/gsd_run commit steps (orchestrator does STATE.md and ROADMAP.md).
- D8 Open item, not investigated (orchestrator instruction): Polymarket market_type pools full-game with
  half/quarter/team-total families; the plan's planning-section counts and T1's near-line ask pool them; whether live
  serving-side quote matching separates the families is unchecked.

## Resume point
Task 4 COMPLETE. Plan T4 verify printed `ok ['OK', 'OK', 'OK']`; American-odds grep clean. Commit c55bcc76
(`git commit --only` with the two paths; `git show --stat` lists only those; pre-commit stashed and restored other
sessions' unstaged files cleanly; porcelain status before vs after differs only by the two committed files; stash
list empty).
- D9 Fix-up commit 6bd95ab7 after the final advisor review:
  - dropped my Odds API credit estimate, because per-game offsets over staggered kickoffs scale with kickoff slots;
    the credits are now sized in a pinned rule before any spend;
  - CFBD wording: Task 2 made none (D26), Task 3 reused the Task 1 cache (D3);
  - p-value resolution wording;
  - the served-edge sentence is labelled as inference;
  - the SUMMARY now carries the literal verify output.
  The verify was re-run (`ok ['OK', 'OK', 'OK']`) and the grep is clean. Between my two commits, other sessions
  committed 83ae2e69 and 14c645d2 (NCAAB) and wrote NBA outputs. They are not mine and were not touched.
