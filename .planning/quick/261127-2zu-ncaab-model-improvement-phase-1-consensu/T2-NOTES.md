# T2 executor notes (quick 261127-2zu, Task 2 only)

Started 2026-11-27 (~04:30 ET). Operator asleep; conservative defaults, logged here. UNCOMMITTED by instruction.

## Preconditions (checked before any outcome join)

- `build_library.py verify-pin` exit 0: recomputed = stamp = manifest =
  f03973e4968c3c291bb83f7e593ceb0303f1919d3d90602c53d559aa0d1d0faf (amended rule, commit a1be8c98; 42e32a7d
  superseded). `git diff --quiet HEAD -- rule json` exit 0; a1be8c98 is an ancestor of HEAD.
- Library sha checked inside evaluate.py (bbca9a5d...).

## Binding operator rules

- NO testing on settled 2026-27 games. The library excludes season 2027; evaluate.py refuses (exit 2) if any
  library row has season >= 2027 or Eastern date >= 2026-07-01, BEFORE any score is read. The outcome loader
  drops locked scoreboard records on their date/season fields before any score field is touched. Every output
  JSON carries `rows_2027_reaching_outcome_join: 0` (asserted).
- ESPN play-by-play / predictor: EXCLUDED, not fetched. No external fetch at all in Task 2.
- 2026-27 first-sighting ROI (step 6): not run (operator rule + 261120 seal).

## Interpretation decisions (logged BEFORE the first real outcome join)

1. Stage separation (holdout unreachable until logged): subcommands `plumbing`, `screen`, `holdout`, `card`.
   `plumbing` and `screen` drop every row with game_date >= 2025-02-09 before the outcome join, and the outcome
   loader is also given that date cap, so no holdout score is ever in memory before the read-log line.
   `holdout` reads the shortlist and chosen settings from validation_screen.json (never recomputes the
   screen), appends the read_log line (rule sha, shortlist, sha256 of evaluate.py and validation_screen.json),
   and only then joins holdout outcomes. `card` renders from the JSONs only.
2. Shuffled plumbing: the RESIDUAL targets (actual - served, actual - line) are permuted within game date
   (and within the rows where that target exists), one rng per seed (seeds 1-5). Cover / over / win labels are
   derived from baseline + permuted residual. Permuting raw scores would let any feature correlated with the
   baseline "improve" by learning minus-baseline (precedent: ncaab_residual.load_joined shuffles residual y).
   Run once; if any seed has > 10% of candidates with plain 95% LB > 0: LEAK_SUSPECT, stop, no redefinition.
3. Target (a) intercept attribution: the ridge carries an intercept (train mean residual) while the (a)
   baseline is the served number with none. Verdict rule unchanged; an INTERCEPT-ONLY reference (train mean
   residual added to served) is scored on identical rows in screen and holdout (descriptive, not a test), and
   each candidate's excess over it is reported. The card says so when a pass is not attributable to features.
4. group_transform vs design_columns: the pinned design_columns name the library columns to READ; the pinned
   group_transform is applied to them: each (_h, _a) pair becomes home - away (spread) or home + away (total);
   game-level columns and miss_<group> as-is. Same for V8 (its family transform says the same).
   V1/V2/V3/V4/V6/V9 columns are "prediction minus baseline" (served for (a), closing line for (b)).
   V5/V7 adjustments as-is.
5. Bootstrap: own implementation (ncaab_residual helpers bind rule-1 constants and 0.025/k). One seed-17 count
   matrix (4000 x n_dates) per window shared by every candidate; per-row loss differences aggregated per day;
   statistic = sum(cnt @ diff_d) / sum(cnt @ n_d). Plain 95% CI = 2.5/97.5% quantiles; one-sided p =
   (1 + #boot <= 0)/(1 + 4000); holdout LB = quantile at 0.05/(15 + prior K of the cell market). At 4000
   resamples the adjusted bound rests on about 13 (0.05/15) down to about 4 (0.05/45) tail draws (card note).
6. Bet side (target b): literal rule: adjusted prediction = line + train mean residual + feature term; bet
   when |adjusted - line| >= threshold, side = sign. The intercept is INCLUDED (rule wording); the card reports
   the share of bets on the over/home side.
7. Target (b) cover Brier (descriptive): normal with sd = the candidate's train RMSE (baseline: train SD of
   the residual); pushes (residual 0) excluded.
8. Outcome loader order mirrors build_library.load_events: main scoreboard.jsonl first, then backfill_261120,
   first seen wins; http_status 200 records only; completed with both scores; home team id must equal the
   library's home_team_id (mismatches dropped and counted).
9. V10 beta calibration: LogisticRegression(penalty=None) on [ln p, -ln(1-p)], p clipped to [1e-6, 1-1e-6]
   (standard unregularised beta calibration; the rule leaves C open). Isotonic: out_of_bounds='clip'.
   V10 probabilities computed with the grader's t8 / normal CDFs (copied: df 8; integer-line push mass removed).
10. Moneyline baseline probability = p_home_from_margin(served_mu, served_scale, t8) (the rule's V10
    definition), for baseline and candidate alike.
11. Grid value and ridge alpha are chosen jointly on the validation primary metric point estimate; the bet
    threshold afterwards on validation ROI (rule betting.threshold_selection).
12. (a, moneyline) cell: V10-moneyline plus every a:spread candidate re-scored on moneyline Brier with its
    spread fit (rule). Prior K for the cell = the moneyline entry of the candidate's prior_k_by_market.
13. Constant train columns: sd 0 -> 1 (column becomes all-zero after centring, no effect).

## Stage log

- [x] evaluate.py + tests written: 16 synthetic tests pass (~2.3 s), ruff check + format --check clean.
  Mutation checks: removing the loader date cap and the read-log refusal each make a test fail; the stamp
  check is now pinned by its own test (the manifest check otherwise masked it).
- 14. Moneyline-cell pass criterion: moneyline Brier ONLY (conservative reading of a_pass "(moneyline cell:
  moneyline Brier)"; MAE is not counted for that cell).
- [x] plumbing run (09:25-09:35 UTC; log data/research/ncaab_market/feature_lab_261127/t2/plumbing.log):
  **LEAK_SUSPECT**, share of candidates with plain 95% LB > 0 per seed 24.7 / 21.6 / 24.7 / 26.8 / 24.7%
  (stop line 10%). joined 31,934 train + validation games; 0 rows of 2027; holdout never loaded.
  Per cell: a:total 21-22 of 24 in EVERY seed; everything else 12 of 365 candidate-seeds (3.3%).
- STOP (plan: "stop with LEAK_SUSPECT, report it and do not proceed"; logged rule 2 above). Screen NOT run,
  holdout NOT read, NO read_log.jsonl line, NO holdout.json, NO validation_screen.*. Verdicts NOT-SCORED.
- Post-hoc diagnostic (no rule change, shuffled data only, seed 1, all 24 a:total candidates;
  data/research/ncaab_market/feature_lab_261127/t2/leak_diagnostic_atotal_seed1.json): train mean residual
  of served totals -1.79 points (served total ran HIGH); intercept-only reference gains 0.101 [0.060, 0.144]
  validation MAE; 0 of 23 ridge candidates have an excess-over-intercept-only LB > 0. Cause = the pinned ridge
  intercept vs the intercept-free (a) baseline plus a served-total bias that the mean-preserving shuffle
  keeps; not feature leakage. (Advisor: raw-score permutation would trip too: it also keeps the mean.)
  Real aggregates now SEEN: train mean residuals (totals -1.79, spreads +0.07) and, via the shuffle, the sign
  and rough size of the validation-window served-total bias.
- Bug fixed before commit: shortlist ranking keyed on `"SE" in ranking` also matched "MSE delta" (b cells
  would have ranked by point/SE). Now keyed on "divided by"; test uses the pinned rule strings. (Never
  exercised on real data: the screen did not run.)
- [x] stop card rendered (`evaluate.py card` renders a stop card when plumbing is LEAK_SUSPECT).
- [x] committed fdcdbeb4 (exactly 4 files: evaluate.py, test file, shuffled_plumbing.json,
  feature_lab_card.md; hooks ruff + ruff format passed). verify-pin still exit 0 afterwards.
  Plan verify 3 (holdout.json + one read_log line) NOT RUN by design: holdout unread.

- Diagnostic reproducibility: script data/research/ncaab_market/feature_lab_261127/t2/diag_all.py, output
  t2/leak_diagnostic_atotal_seed1.json (both gitignored; the card embeds the numbers).
- Outcome-free context: on the a:total train rows (7,449) served_mu_total - line_total averages +3.03 points,
  so the -1.79 residual is largely a model-vs-line offset of the v7_served_export total reproduction on its
  train rows (2022-23 + early 2023-24), not a serving finding.
- Seed-4 b:spread spike (5 of 24): V1, V2, V3, N10 (V1 interaction), N12: correlated rating-minus-line
  families moving together on one permutation.
- Card wording fixed (advisor): option 1 is a POST-OUTCOME edit for train/validation, clean only for the unread
  holdout; recommitted with evaluate.py.

## RESUME POINT (PARTIAL)

Operator decision needed before anything else runs:
1. Amend the rule (new sha; a POST-OUTCOME edit for train/validation, clean only for the unread holdout;
   the operator decides whether its holdout result can count): target (a) baseline = served + train mean
   residual, or (a) candidates fit without an intercept; then `evaluate.py plumbing`, `screen`, `holdout`,
   `card`. RULE_COMMIT in evaluate.py must be updated to the amendment commit. The holdout is still UNREAD.
2. Or an explicit go-ahead under sha f03973e4: run `screen` (the guard requires plumbing NO_LEAK, so that
   needs an explicit override flag added and logged), a:total reported only via excess-over-intercept-only.
Do NOT rerun plumbing under the same sha hoping for a different answer (deterministic anyway).
- [x] card fix committed 5b4c2758 (evaluate.py + feature_lab_card.md only).

## RESUME (operator option 1, delegated) - amendment A1

- [x] code + tests first (21 synthetic tests; mutations: removing the baseline intercept from (a) MAE fails
  test_target_a_baseline_carries_the_train_intercept; train_const -> 0 fails 5 tests).
- [x] commit A 83ae2e69: rule amendment A1 (rule json + stamp + manifest only). New rule sha256
  58833750c854d0de6f119c406e231c2bcf945ec1479431bfa9d1469cc4a3c615; verify-pin ok; supersedes f03973e4.
- [x] commit B 14c645d2: evaluate.py (RULE_COMMIT 83ae2e69) + tests. evaluate.py frozen from here.
- [ ] plumbing (5 seeds) under A1 -> log data/research/ncaab_market/feature_lab_261127/t2/plumbing_A1.log.
  If LEAK_SUSPECT again: STOP, stop card, PARTIAL, no second amendment.
- [x] plumbing under A1: NO_LEAK, 2/2/2/7/5 of 97 per seed (max 7.2% < 10%).
- [ ] screen -> t2/screen_A1.log
- [x] screen under A1 (t2/screen_A1.log): 97 tests, 201 validation dates; shortlist 12: a:moneyline J1/J2/N7
  @spread-fit, a:spread V10/J1/J2, a:total V10/N4/N3, b:spread J1/N1/V5; b:total empty.
- [ ] holdout (ONE read) -> t2/holdout_A1.log. If it dies after the read_log line: do NOT delete or rerun; PARTIAL.
- [x] holdout ONE read 09:55:49 UTC (read_log 1 line; evaluate.py sha c4bdaf89 = 14c645d2); 7,412 rows; 0 of 2027.
  a:spread IMPROVES-MODEL (V10 beta, J1), a:total IMPROVES-MODEL (V10 beta; N3 over-Brier adj LB 0.00016
  only, raw-served plain CI includes 0), a:moneyline NO-IMPROVEMENT, b NO-GO. All PROVISIONAL.
- [x] card + per-candidate table (render-only change after the read) committed 5f7bd9b1. Task 4 precondition met.
- DONE (Task 2 complete). Not committed: this notes file (by instruction).
