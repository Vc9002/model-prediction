# Forward test: NBA moneyline priced from the anchor spread line (ROADMAP 4A NBA-2, row 23)

**PENDING OPERATOR APPROVAL. NEVER TO BE READ WITHOUT IT.** Drafted 2026-12-04. Not registered. No approval
file exists. Research only: nothing here serves, promotes, schedules or changes a running test.

Scorer: `scripts/nba_research/ml_line_fwd/report.py`. Spec hash of the scorer's frozen constants:
`790283d4ba6b33ea15f76c8c158e19917856b107e0d90fab1c731c42460d6c54`

## 1. Question

On 2026-27 regular-season games, is `P(home wins)` read off the anchor spread line more accurate against
results than `nba-elo-trend-lr-v5` on the same games? Accuracy only.

## 2. Candidate (frozen)

`P(home wins) = Phi(m / 12.475780760081138)`, `Phi` the standard normal distribution function.

- `m = line - 13.792 x inverse-normal(p_low)`: the served anchor mean (`anchor_mean`) with the spread width of
  `nba-anchor-v10` pinned at 13.792. `line` is the ESPN consensus home-margin line (ESPN's `home_line`
  negated), `p_low` the devigged probability that the away side covers. A later change to the served width
  does not move the candidate.
- Capture used: the latest `espn_odds.jsonl` record under `<runtime root>/odds/nba/<ET date>/` that has a usable
  spread consensus for the game (line present, `0 < p_low < 1`) and was observed from `tip - 150 min` to
  `tip - 60 min`, both ends included (at or before tip - 60, at most 90 min old then). Files are
  ingest-ordered, so this is a maximum over observed times. A newer record without a usable spread is passed
  over. No minimum book count.
- `observed_at_utc` is trusted: the one writer of these files is the pre-tip capture
  (`data_sources/nba_pretip_capture.py`), which stamps its own wall clock after the ESPN response returns, and no
  backfill writes to them (code read 2026-12-04).
- A record whose own stated start differs from the game's tip by more than 12 hours describes another night and
  is ignored.
- Tip: the stored final's start (before the read, `counts` uses the stored scoreboard listing's start).
- No such record: the game has no decision capture. It stays in the population and leaves the scored sample.
- No Polymarket quote is used. Nothing is refit.

## 3. Reference

`nba-elo-trend-lr-v5` (artifact hash `4f4ad2d7dce2b4413a6956432457139a0c9ee122e361d45badb0549ab2723340`).

- Its latest Flat moneyline ledger row stamped strictly before tip, converted to the home side. This row may be
  newer than `tip - 60 min`, which favours the reference.
- The replay stands in, counted by reason, where there is no such row or the latest one is unusable. No earlier
  row is taken instead. Unusable, in this order:
  - **backfill** (`ROW_FROM_BACKFILL`): the payload marks it (`is_backfill` true, or `record_source` containing
    "backfill"), or it is stamped within the last second before the row's own event start. The second is the
    `forecast --force` stamp (start minus one second, however late the row is written); the NBA moneyline path
    sets neither payload field on such rows;
  - **withdrawn** (`ROW_WITHDRAWN`): status other than `open`, `settled` or `superseded`, that is `removed`,
    `archived` or anything else. Superseded rows were real decisions later replaced and count. The ledger has no
    void status: a void is a settled result, which is never read, so such a row counts;
  - another artifact, or no usable side and probability.
- Limit: a writer that stamps some other earlier time and sets no flag is not detected. The store keeps no
  wall-clock write time; `ledger_events.sequence` keeps insertion order, from which a check could be built, and
  none is.
- The replay is the log-odds scorer's v5 (features from earlier ET dates only, listed home team given home
  advantage; the served model uses a venue-neutral Elo on neutral-site games).
- Replayed games are in the primary sample and are counted apart. Served-only and replayed-only figures are
  shown as description, with no verdict. Served against replayed agreement is reported and does not block.

## 4. Population

- Every NBA game with `season_type` `regular-season`, `season_year` 2027, tipping before 2027-04-13T00:00Z, whose
  ET date is on or after the cohort's first date.
- First date: the later of **2026-12-05** and the day after `approved_on`, the ET date written in
  `APPROVAL.json`. It must equal the ET commit date of the **earliest** commit reachable from any ref that holds
  the committed approval's exact content (`git log --all --find-object`, merges included), else the read refuses.
  So a cherry-pick, rebase, squash or merge carrying the same bytes later does not move the start, and if the
  original commit becomes unreachable the test fails closed (restore it). A re-approval after any change to the
  rules carries new hashes and a new `approved_on`, is new content, and moves the start. An approval written in a
  merge resolution is dated by that merge. No game that could have been played before the final rules were
  approved is counted.
- Excluded and counted by reason: all-star and exhibition games, play-in and playoff games, another season year,
  an unknown season label, postponed or canceled games with no final. A postponed game played later in the
  window counts on its new date. The NBA Cup championship (labelled regular-season) and neutral-site games count.
- Scored sample: population games with a decision capture. Every population game needs a stored final.

## 5. Read trigger

One read, on or after **2027-05-02T04:00Z** (00:00 ET), and only when all of these hold:

1. `APPROVAL.json` is committed and clean and pins this file and the spec hash (section 11).
2. The log-odds moneyline test (`outputs/nba/ml_logodds_fwd/result.json`) and the injury side test
   (`outputs/nba/v10_injury_side/result.json`) are each committed in the live checkout, unchanged, with status
   `READ`. Nothing else in those files is used.
3. Complete inputs, with no tolerance: a readable scoreboard file for every ET date from 2026-10-20 to
   2027-04-12; a stored final for every game those files list that feeds the ratings; no v5 row for a cohort
   game that neither the store nor a scoreboard knows; at least 3,750 stored games dated 2024-01-01 to
   2026-12-02; at least one capture file under the runtime root.
   A v5 row for a population game with an unusable `created_at_utc`, a latest pre-tip row with an unusable
   `event_start_utc`, or a v5 row for an unknown game with an unusable start refuses with the row's id.
   **A readable scoreboard file that lists no game is taken at its word**: it passes this check, and a feed gap
   written that way drops its games unnoticed unless v5 logged them. Both `counts` and the result list such dates
   under `warnings`; check each against the schedule by hand, before the trigger.
4. The anchor, candidate and v5 replay code reproduce their canary values.
5. The read runs from the repository's main checkout with the scorer, this file, the approval, the helper
   scripts and `src/model_prediction` committed and clean, and has not been taken before: no read log or result
   in the tree or committed on any ref, and no marker `<git common dir>/sealed_reads/nba_ml_line_fwd.json`.

## 6. Gates (judged at the read)

All three, else the verdict is **INSUFFICIENT**:

- at least 600 games with a decision capture (and a final);
- on at least 80 distinct ET dates;
- games with a decision capture are at least 90% of population games.

INSUFFICIENT spends the read. No outcome is used and no accuracy figure is computed for the cohort.

## 7. Statistics and verdict

Per game, candidate minus reference, Brier and log loss, probabilities clamped at 1e-6. Interval: percentile 95%
bootstrap resampling whole ET dates, 4,000 draws, seed 261129 (the NBA-2 study's function).

- **FAIL**: either mean difference is zero or above.
- **PASS**: both 95% intervals lie entirely below zero.
- **NOT_CONFIRMED**: otherwise (both means below zero, at least one interval reaching zero).

Descriptive only: winner-correct rate and its difference, calibration slope and intercept of both, the
served-reference and replayed-reference parts.

## 8. What may be seen before the read

`counts` only: population and capture counts, dates, reasons, whether a usable served v5 row exists, scoreboard
gaps, capture file counts, the other two tests' read status. It loads no game history, selects no model
probability, result or return from the ledger (of status and payload only the withdrawn and backfill yes/no),
and prices nothing. It therefore does not show missing finals: use `scripts/nba_research/capture_health.py` or
the log-odds report for those. It refuses, as the read does, on a v5 row whose times it needs and cannot parse
(section 5). `--since` is a capture-coverage dry check on other dates and is labelled as not the cohort.

Any computation of this candidate against a result on a cohort game before the read must be logged in this file.

## 9. Rehearsal

Inside the read, after every refusal and before the marker, the scoring path (figures, reference split with one
game on one side, digest, verdict) runs on 2026-11-21 to 2026-12-02, the live-capture window the NBA-2 study
already read (no game tipping from 2026-12-04T00:00Z is passed to it), and is serialised through the result's
write path on a throwaway file. A failure there spends nothing. Whether it reproduces the study's 86 games and Brier 0.2510
(line) and 0.2461 (v5) is recorded and does not block. **It has never been run on real data**: doing so now
would score 2026-27 games. It is tested on synthetic inputs only.

## 10. After the read

- The result is written once to `result.json` with `read_log.jsonl`; commit both. No second read, extension or
  re-cut.
- PASS is a reason to propose an NBA moneyline change. It promotes nothing: serving would need an artifact, the
  validation contract in `docs/ARCHITECTURE.md` and the operator's approval through `model_promotion promote`.
- FAIL, NOT_CONFIRMED, INSUFFICIENT: v5 stays.

## 11. Approval and running

Approval is the operator's yes, recorded by committing `outputs/nba/ml_line_fwd/APPROVAL.json` in the live
checkout:

    {"status": "APPROVED", "approved_by": "<operator>", "approved_on": "<YYYY-MM-DD, the ET date of the commit>",
     "spec_hash": "<from counts>", "spec_sha256": "<spec_sha256 from counts>"}

Commit it on the day it names, then check that `counts` reports `approved`. Changing any rule means editing this
file (and the constants), so that both hashes are new, and approving again with that day's `approved_on`; the
cohort then starts after the new approval (section 4). Restoring an earlier approval byte for byte (for example
by reverting an amendment) also restores its earlier start; do that only knowingly, and say so here. Tag the
approval commit: if a rebase or squash strands it and git later prunes it, it cannot be restored, and approving
again starts the cohort late, where INSUFFICIENT would spend the read. On registration, add the test to
`docs/research/sealed_tests.md` and ROADMAP section 3. Before approving, run `counts --since` as a dry check and
look at `reference_needs_replay`.

    .venv/Scripts/python.exe scripts/nba_research/ml_line_fwd/report.py                        # counts
    .venv/Scripts/python.exe scripts/nba_research/ml_line_fwd/report.py read --allow-outcomes  # the single read

Nothing schedules either.

## 12. Contamination and dependencies

- The same games are seen elsewhere: the accuracy scorecard and daily reports (served v5 and the anchor line),
  the log-odds read (v5 on up to the first 820 games), the injury side read (line error), study rule 8.5. The
  candidate is frozen, so these must not move it, its population, gates or verdict.
- The read stays held for as long as either prerequisite test has no committed `READ` result.
- Captures come from `ModelPrediction-NbaPretipCapture` alone. A capture outage cannot be repaired and counts
  against the 90% gate.
- Rough power, from the NBA-2 intervals scaled by game count (date clustering not re-estimated): at about 800
  games the Brier interval half-width is near 0.0074, against past gains of 0.0135 (stamped lines, 2021-23) and
  0.0084 (untimed open, 2025-26). PASS is far from assured if the gain is the smaller one. The only
  live-captured window so far (86 games) did not favour the line.

## 13. Open questions (settle before approving; the draft takes the first option)

1. Cohort start: the later of 12-05 and the day after the latest approval, or 12-05 whatever the approval date
   (more games, but rules fixed after some were played).
2. Tip: the stored final's start with a 12-hour same-night filter, or the earlier of that and the capture's
   stated start (the injury test's convention).
3. The 600 games and 80 dates count games with a decision capture, with the 90% measured against all population
   games; or 600 and 80 count the population.
4. INSUFFICIENT spends the read; or the read is simply refused.
5. Replayed-reference games are in the primary sample; or the verdict uses served rows only.
6. If v5's latest pre-tip row is unusable the replay stands in; or the latest usable earlier row is taken.
7. "2027-05-02" is 00:00 ET; or another zone.
8. Both intervals required, 4,000 draws, seed 261129, no multiplicity adjustment; the middle verdict is named
   NOT_CONFIRMED.
9. NBA Cup championship and neutral-site games count; or are excluded.
10. `counts` shows nothing about finals; or it may show how many games have one (presence only).
11. If a prerequisite test is blocked for good, this one stays held; or a fallback date is pinned now.
12. The anchor width stays pinned at 13.792; or follows whatever `nba-anchor-v10` (or a successor) serves.
13. `m` is rebuilt from the raw capture's line and probability; or the mean serving logged is taken.
14. A newer capture without a usable spread is passed over for an older one in the window, and no minimum book
    count applies; or the game has no decision capture.
15. The season cut is 2027-04-13T00:00Z (the log-odds test's), with scoreboards required through ET 04-12.
16. No tolerance for a missing final or scoreboard file; or a small number is allowed (the injury test allows 10
    overdue scores).
17. Approval is `APPROVAL.json` (a device of this draft) and pins this file and the constants' hash, not the
    scorer file's bytes (the scorer need only be committed and clean); or it also pins the scorer.
18. The reference may be newer than `tip - 60 min` while the candidate may not, so v5 can use later information;
    or v5's latest row at or before `tip - 60 min` is taken, matching the candidate's decision time.
19. Archived rows count as withdrawn (if v5 were retired and its rows archived, the replay would stand in for all
    of them); or they count as served decisions.
20. `approved_on` must match git's earliest reachable commit of the approval's bytes: if that commit is rebased or
    squashed away on a later day, the test is blocked until it is restored, and approving again instead moves the
    start. Commit dates are trusted as git records them. Or the date is pinned some other way (a signed tag, a
    remote's record).

## 14. Counts at drafting (2026-12-04, no result used)

- Cohort (from 12-05): 0 games.
- Dry check, 11-21 to 12-03, not the cohort: 90 listed games on 12 dates; 89 with a decision capture (98.9%),
  1 with captures but none in the window (11-21); all 89 have a usable served v5 row; 12 capture files, 4,425
  records, none unparseable; no missing scoreboard date (11-26 lists no game).
- The same check cut at 12-02: 87 listed games on 11 dates, 86 with a decision capture, all 86 with a served v5
  row. 86 is the NBA-2 study's live-capture game count (a count match only; no figure was recomputed).
