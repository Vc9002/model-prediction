# Scorer note for the forward rule of the NBA moneyline study, section 8.5 (2026-12-04)

Roadmap item NBA-6. The rule itself is unchanged and is pinned in
`docs/research/nba-moneyline-accuracy-2026-11-29.md` section 8.5 and in
`scripts/research/nba_moneyline_accuracy/challengers_spec_261129.json`
(sha256 `6a9bbdfb5a36858d44776943fc81fcc5e94725a80e30e3c5f4fc24546355baa9`). This note records the
scorer, `scripts/nba_research/ml_rule85/report.py`, and the choices made where the rule is silent.
No probability had been set against a result for any game after 2026-11-28 by this scorer when it was
written. Research only: it changes nothing that serves and never triggers a promotion. A look from
outside this scorer, inside the sample: the 12-04 line-moneyline study (`outputs/nba/ml_line_261204/`)
scored the champion v5, not these challengers, on 11-29 to 12-02.

Scorer constants, sha256 as canonical JSON:
`ddcc3d1462a36ad1849ff269663daf09773140469dd57b14592da73db16c8422`

Amended 2026-12-04, before this scorer was merged and before any read, after an independent review:
unexplained parity mismatches now block (choice 7), and choices 12 and 13 were added. The hash above
replaces `f109cb5f566fbfc9db0b6cec57462f44618688efe84097c2e000b80c802cd2f2`.

## From the rule and the study

- Compared: `nba-elo-logit-v11` and `nba-elo-topband-v5.1`, each against `nba-elo-trend-lr-v5`, the
  three frozen artifacts by hash. The comparison stays against v5 if the champion changes.
- Replay: `validation.build_walk_forward_rows` (a date sees earlier ET dates only) with each
  artifact's own Elo settings, then `LearnedMarketArtifact.probability`. History starts 2024-01-01.
- Support: the 95% interval of the Brier difference (challenger minus v5) lies below zero and the
  log-loss difference is negative. Interval: the study's `paired_block_bootstrap`, whole ET dates,
  4,000 draws, seed 261129.

## Choices where the rule is silent

1. **After 2026-11-28** means a game date (ET) of 2026-11-29 or later. **Settled** means a stored
   final, not a settled ledger row; a 0 or level score is not a final.
2. **Season phases:** 2026-27 regular season only (as labelled by the feed, so the NBA Cup
   championship counts). Play-in, playoff, all-star, exhibition and other seasons are excluded and
   counted by reason. All stored finals still feed the ratings.
3. **Triggers:** at least 400 population games with a final, and the log-odds test read. That read
   counts when `outputs/nba/ml_logodds_fwd/result.json` is committed in the checkout, unchanged, with
   status READ (an INSUFFICIENT verdict is still a read). Only its status and time are used.
4. **Sample at the read:** every population game on the ET dates from 2026-11-29 to the later of the
   day before the log-odds read and the date of the 400th game. The two triggers fix it, so waiting
   to run the command changes nothing. Today's games are never a partial date.
5. **One read.** The read log is written before any figure; a crash while scoring spends the read.
6. **Output:** the verdict is FORWARD_SUPPORT or NO_FORWARD_SUPPORT per challenger, with no
   correction for there being two. Winner-correct, Brier, log loss, calibration and favourite bands
   are descriptive. No slice, no other candidate, no market price.
7. **Cross-check:** per model, the latest Flat row written before tip, converted to a home-win
   probability, tolerance 1e-6. The replay gives the listed home team home advantage, serving uses a
   venue-neutral Elo on neutral-site games, so games a stored scoreboard flags neutral-site are
   expected to differ and are only listed. **Any other mismatch refuses the read** before anything is
   spent. `read --accept-parity-mismatches` reads anyway and records each one in the read log and the
   result. This is a conservative choice pending the operator. Serving can also treat a game as neutral
   from its venue or country alone; such a game without the flag counts as unexplained. Rows from
   another artifact, unreadable rows and games without a row are counted and do not block. The read
   also refuses if the ledger cannot be read or a model has no row to compare.
8. **Missing rows:** a game without a Flat row is still scored from the replay.
9. **Missing games and finals:** from 2026-10-20 to the sample's last date every ET date needs a
   readable raw scoreboard file, every listed game that feeds the ratings needs a stored final
   (postponed and canceled apart), and every game with a Flat row must be known to the store or a
   scoreboard. There is no tolerance and no waiting period: the read refuses and spends nothing. A
   scoreboard file that lists no games is taken at its word and reported.
10. **History floor:** 3,767 stored finals dated 2024-01-01 to 2026-11-28. Fewer refuses. Whether the
    study's 752-game holdout still reproduces is recorded at the read and does not block.
11. **Code drift:** canary values on synthetic games must reproduce, or the read refuses.
12. **Rehearsal:** before the read log exists, the same statistics and JSON writing run on the study's
    holdout games (nothing after 2026-11-28 is passed in) and a throwaway file is written beside the
    result by the same write-once path. A failure there spends nothing. If the real result still
    cannot be written, it is printed instead; save that output as `result.json`.
13. **One read across checkouts:** the read creates, exclusively and together with the read log, the
    marker `nba-ml-rule85-261204.read-marker` in the directory `git rev-parse --git-common-dir` names,
    which every checkout and branch of this repository shares. The read refuses if it exists. It does
    not travel to another clone; the committed log covers that. Do not delete it.

## Running it

From the live checkout (it holds `data/`), after this branch is merged into it and with the log-odds
test's `result.json` committed there, with no `MODEL_PREDICTION_*` variables:

    .venv/Scripts/python.exe scripts/nba_research/ml_rule85/report.py        # counts and parity
    .venv/Scripts/python.exe scripts/nba_research/ml_rule85/report.py read   # once

Commit `read_log.jsonl` and `result.json` right after the read: until then only the shared marker
shows other checkouts that it was taken. Once merged, a change to any pinned constant or to this scorer needs a
dated amendment here, before the read.

## Verified when written

On games to 2026-11-28 only:

- Replay against the study's recorded predictions: v5 on 3,712 rows, v11 on 2,960 train and
  validation rows and 752 holdout rows, top band on 752 holdout rows, largest gap 4.4e-16.
- `statistics` on the 752-game study holdout reproduces both artifacts' recorded Brier and log-loss
  differences and 95% intervals (to 1e-12), and its verdicts follow from those recorded intervals.
  The rehearsal (choice 12) runs on the stored history and the study holdout reproduces in it.
- Replay against served v5 Flat rows, 2026-11-01 to 11-28: 112 of 112 within 4.9e-7.

Without any result:

- Replay against `build_learned_moneyline_slate` on synthetic games for all three artifacts (test).
- Default command on 2026-11-29 to 12-03 (39 games, run 2026-12-04): served rows matched within 5e-7
  for v5 on 39 of 39 and for each challenger on 29 of 29; the other 10 games have no challenger row.

## Open questions for the operator

Each has the choice above in force until answered; a change must be dated here before the read.

1. Sample (choice 4): keep it, or use the first 400 games in tip order, or everything settled on the
   day the command is run?
2. Season phases (choice 2): the rule says "every settled NBA game". Should play-in and playoff games
   be in the sample?
3. Cross-check (choice 7): is blocking on unexplained mismatches, with the accept flag, the wanted
   rule?
4. If the log-odds test stays blocked and is never read, this rule stays held. Is that intended?
5. History floor (choice 10): it equals the count on the day of writing, with no slack, so one
   relabelled or de-duplicated old game refuses the read until a dated amendment. Keep it that strict?
6. Neutral-site games (choice 7): the read scores the replayed home-advantage probability, not the
   served venue-neutral one. Is the replay figure the one wanted?
7. Study holdout (choice 10): if it no longer reproduces at the read, that is recorded and does not
   block, and `status` does not show it. Should it refuse the read instead?
