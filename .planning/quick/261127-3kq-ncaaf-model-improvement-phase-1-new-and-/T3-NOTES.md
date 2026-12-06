# T3 notes (quick-261127-3kq Task 3) — uncommitted decision log

Started 2026-11-27 (after T1 commits 8e9221de, d937edd8, 70f98534; T1 card status OK). Operator asleep:
conservative defaults, each logged here. Task 2 runs in parallel on disjoint files; never touched.

## Decisions
- D1 Commit trailer: same as T1 D1 (harness attribution reminder `Claude Opus 5.5`; the orchestrator asked for
  `Claude Sonnet 5.5`). Kept consistent with T1; reported as a deviation.
- D2 task-observer / code-simplifier / critical-reviewer not invoked (subagent run; CLAUDE.md says subagents do not).
- D3 Conference membership (G5 segment) and postseason flag come from the CFBD games cache fetched in T1
  (`data/research/ncaaf_lab_261127/baseline/cfbd/games/`), read through `nc.iter_prior_season` (season, startDate,
  id) and keeping ONLY id, seasonType, home/awayConference. Scores in that payload are never kept.
  G5 = {American Athletic, Conference USA, Mid-American, Mountain West, Sun Belt}, both teams, as-of-season (the
  game's own season payload). Pac-12 2024-25 (2 teams) and FBS Independents are not G5.
- D4 Postseason = CFBD seasonType 'postseason'. Weeks 0-4 = parquet week <= 4 and not postseason.
- D5 Low liquidity: dispersion = max - min over distinct non-'consensus' CFBD providers of the per-provider
  median spread_home_close (rows with NO_CALL match status skipped). Train 66.7th percentile is 0.5 points with
  heavy ties; segment pre-registered as dispersion strictly > the train cut (train share ~23%, the nearest
  tie-free top tercile). Provider mix shifts across seasons (2016-19 aggregators, 2024-25 Bovada/DK/ESPN Bet):
  caveat.
- D6 C1 uses the CFBD multi-book median close spread (`cfbd_close_margin`) with the CFBD no-vig ML close (same
  source family), not the ESPN close. Consensus keyed pmf refit on train (cfb_v7_fit.fit_margin_pmf,
  balanced=True) on cohort train rows with CFBD close spread + total; early flag = min(v7.1 games) < EARLY_GAMES,
  NaN (no rating history) -> early. Bought-side fair + 1 cent must be below 99 cents, else not bettable (counted).
  (The cap can never bind with a 3-point gap and valid probabilities; kept as a fail-closed guard.)
- D7 R1 spread side is favourite/underdog toward the ESPN closing favourite; pick'em closes excluded; tie default
  underdog/under. Pushes excluded (residual exactly 0). R2 bets v7.1 side at |v7.1 mu - ESPN close| >= 3.
- D8 Verdict statistics pinned in the rule: K_3-adjusted lower bound = bootstrap quantile 0.05/16 of the mean
  fee-netted return (date-clustered, 4000, seed 17); p one-sided = max(share of bootstrap means <= 0, 1/4001)
  (for Task 4's Holm table); MDE ROI = (z(1-0.05/16) + z(0.8)) x bootstrap SE; iid hit-rate MDE shown, labelled.
- D9 SURPRISE (current-season counts): the snapshot market_type 'spread'/'total' mixes full-game markets with
  halves (1h), quarters (1q..4q) and team totals (tt-<team>, tt1h-<team>). A first pass that pooled them showed
  ~300k fake "ladder violations" (first-half lines read as full-game rungs). Fixed before the pin: every count is by
  family parsed from market_slug; ladders never span two families. T1's inventory near-line ask (nearest 50 cents
  among all 'spread'/'total' rows) pooled these families too: flag for Task 4 (minor; inventory only).
- D10 Ladder persistence is in consecutive observation snapshots of the event (cadence median ~5.5 h), not minutes.
- D11 Pin commit 7c94421d (rule sha cded4f8ec9c9...). Pre-commit stashed and restored other sessions' unstaged
  files during the commit (its own behaviour; restored cleanly). Commit used `git commit --only` with explicit paths.
- D12 Rehearsal (advisor): `rehearse` scores sides-from-train on validation as a pseudo-holdout, output to the
  scratchpad, never touching read_log.jsonl. Run after the pin, before the one real holdout read.

- D13 Rehearsal ran clean (pmf fit 717 s, converged, train n 4,974; cached by rule sha, reused by `run`).
  No code change after the pin.
- D14 Holdout read once 2026-11-27T09:21:32Z; card commit 23bf8e7f. 0 GO-PROVISIONAL, 10 NO-GO, 6 INSUFFICIENT-N
  (postseason x3, R2 FBS-vs-FCS 89 bets, C1 65 bets). Protected hashes (lopsided prereg, v7.1 2027 gate doc,
  v7.2 artifact, 64 walk-cache files) unchanged before/after.
  ERRATUM: the correct count is 0 GO-PROVISIONAL, 11 NO-GO, 5 INSUFFICIENT-N (3 postseason, R2 FBS-vs-FCS 89 bets,
  C1 65 bets). The 23bf8e7f commit message says 10/6; not amended (Task 2 commits to the same branch).
- D15 Observation: C1 triggered 233 times on validation (2022-24) but only 65 on the holdout (2024-25). Cause NOT
  checked (fewer CFBD books in 2024-25 is a guess).
- D16 Baseline side-rule rows (holdout, descriptive) carry no CI in the card; iid ROI MDE at K_3 alpha computed for
  the report: 10.8-32.0 points (unadjusted 7.5-22.2). They are untested first holdout looks; do not over-read the
  +1.56% / +1.99% total rows.
- D17 Pre-commit (ruff hooks) stashed and restored other sessions' unstaged tracked files during both commits (its
  own patch mechanism, not `git stash`); clean restore reported; `git stash list` is empty.
- D18 test_side_selection_uses_train_validation_only is weak (it re-runs select_sides on the same frame); the
  guarantee is structural (`run` passes only train + validation rows to select_sides before the read-log claim).

## Resume point
Task 3 COMPLETE (pin 7c94421d, card 23bf8e7f). Task 4 may read structural_card.json (status OK, 16 verdicts,
p_one_sided per verdict for the Holm table).
