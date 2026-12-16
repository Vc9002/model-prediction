# NBA December accuracy research

**Freeze status: blocked on point-in-time input coverage.** This document pins the procedure and read criteria. There is currently no fitted challenger spec or prospective start authorization.

## Comparator reproduction and coverage

| Published replay | Games | Reproduced |
| --- | ---: | --- |
| NBA v13 winner validation | 762 | 67.06% correct, Brier 0.215861 |
| Research v14 HGBR totals, Oct 20–Dec 2 | 292 | 14.7782-point MAE, +1.8547-point bias |

The v13 cache contains 10,587 rows. ESPN observed captures with matching event tip and observation at least 60 minutes before tip exist for **0 of 762** v13 validation games, **0 of 466** earlier reported holdout games, and **121 of 356** current-season v13 replay games, for each market. These are upper bounds before publication, identity, age, and complete-slate verification. Older published line movement describes market changes. An archived movement timestamp alone does not establish contemporaneous observation. The total point cache carries dates and realized totals, with no final-observed timestamp. The processed NBA game store has start timestamps and completion status, with no final-observed timestamp. The history contract needs a timestamped final feed and an unchanged pregame HGBR point forecast. The surviving replay features also need source-time and equivalent prospective generation evidence. Team orientation, neutral-site handling, and playoff parity remain unverified for the prospective packets.

No challenger holdout was read. No candidate performance or newest-86 result is available. The earlier 86-game spread-derived winner study used a different comparator and cannot supply these results. Existing published replay figures are retrospective. v13 is a probability model, so its predeclared margin comparator is its unchanged m_v10 basketball feature, measured as home minus away points. The totals comparator is the research HGBR point model. Exact-line over chances for both totals arms use the same train-only residual SD and Normal mapping.

Reproduction inputs at the time of the check:

| Input | SHA-256 |
| --- | --- |
| config/models/nba-ml-v13.json | fc2bc1616403e9933f6f2d442534b4ca7b41267f1580664641ac0ca1235fc8e0 |
| outputs/nba/ml_v13/dataset_cache.pkl | 54af5c0a78149260e23c113ca29bd1313de02c49644edfd9f5872f36ab2629e3 |
| outputs/nba/total_v14/dataset_cache.json | a5d883ff35b83f269df3b37fd0b44a94d5bcf1f359ce0ed894a082b35e7b993b |

## Candidate definitions and fitting

- Winner and margin. The anchor is the latest verified home-margin spread, ordered by publication time and then observation time, and observed no more than six hours before T−60. An older unchanged line that was re-observed inside those six hours counts as fresh. Blend the base margin toward it with weights 0%, 25%, 50%, 75%, or 100%. Fit a fixed-strength L2 logistic model of the adjusted margin and the v13 log odds on Train, separately for each weight. Select using paired Validation Brier with complete slate coverage. Missing base or spread yields NO_CALL.
- Totals. Subtract 0%, 25%, 50%, 75%, or 100% of recent mean base overprediction, testing 14 or 28 ET days (7 is excluded because the All-Star break would empty it). Require at least 20 previously forecast games with observed finals strictly before the cutoff. Exclude the current game and all same-day games. Choose by paired Validation MAE with full coverage. Missing base or insufficient residuals yields NO_CALL. Without a verified exact total line the point estimate can still be issued and the line-specific probability is absent.

Prepare complete chronological 60/20/20 splits by ET game date, with no date crossing the split, and a custodian-held SHA-256 for the holdout. The frozen bases must have been fitted before any challenger observation used for selection, or the historical output must use a separately approved walk-forward replay with matching feature semantics. Do not use rows from a pending sealed test. Verify base forecasts and quote publication/capture evidence, exact event and team IDs, slate completeness, postseason and neutral status, and replay parity before assigning packet timestamps. Freeze by noon ET December 31, 2026. The fit CLI creates a write-once spec with the input, code and base hashes and all selected parameters. Pin its emitted SHA-256 outside the spec. Holdout results get one write, to the path given as --holdout-out at fit time and pinned in the spec. The read is claimed per model and holdout event list in holdout_reads/ beside the script, so a refit cannot read the same games again; keep those claim files. Holdout output contains all-slate denominators, paired and exact-line counts, and, for winner, up to 86 newest holdout games in scheduled-tip/ID order. A shorter holdout does not establish an 86-game result.

## Input and commands

JSON arrays contain one game per event. Required fields are string id, offset-aware tip, home and away IDs. Use the same canonical timestamp string on each quote as on the slate. Base packets are under winner or total and carry version, artifact_sha256, published, observed and point. Winner also requires probability strictly between 0 and 1. The version is nba-ml-v13 or v14_hgbr respectively. Base-artifact must be a pinned manifest or model file that uniquely identifies the exact base implementation and parameters. spread and total_line are arrays of quotes with tip, home, away, line, published and observed. A completion packet named final has observed and margin or total. Its observed stamp is the first authoritative observation of the final, with scores matching that observation. Preserve the raw producer evidence for all timestamps and verify the packet with that evidence before running. Files are supplied by the researcher. This patch does not include a producer for them.

From the project root in PowerShell:

```powershell
$study = "scripts/nba_research/dec26_accuracy/study.py"
python $study fit --model winner --train train.json --validation validation.json --base-artifact config/models/nba-ml-v13.json --holdout-sha256 <digest> --holdout-count <count> --holdout-out winner.holdout.json --out winner.spec.json
python $study fit --model total --train train.json --validation validation.json --base-artifact hgbr-base.manifest.json --holdout-sha256 <digest> --holdout-count <count> --holdout-out total.holdout.json --out total.spec.json
python $study read-holdout --train train.json --validation validation.json --holdout locked.json --spec winner.spec.json --spec-sha256 <winner-digest>
python $study predict-date --date 2027-01-04 --slate slate.json --spec winner.spec.json --spec-sha256 <winner-digest> --runtime-root $env:MODEL_PREDICTION_RUNTIME_ROOT
python $study predict-date --date 2027-01-04 --slate slate.json --history prior-finals.json --spec total.spec.json --spec-sha256 <total-digest> --runtime-root $env:MODEL_PREDICTION_RUNTIME_ROOT
```

Run with the verified as-of packets immediately before each game’s T−60 cutoff. Supply that day’s full schedule every time. A game is forecast only on a run inside the 15 minutes before its T−60 cutoff; earlier runs write nothing for it. The first record written for an event is its only record, including after a postponement, whether it contains a prediction or a NO_CALL. A NO_CALL is a coverage gap. Files are exclusive-create JSON under runtime research/nba_dec26_accuracy and include issue times and the spec digest. Use a separate named file for each model’s historical read.

## One prospective read

Count every standard NBA regular-season and playoff completed game whose scheduled tip and decision cutoff both follow the freeze and whose outcome falls within the approved test scope. Include overtime and neutral courts. Omit canceled games and treat rescheduled events once at their actual played schedule. Finish the ET slate containing the 500th completed game. Respect all sealed research scopes, including the unresolved April NBA seal, before starting or reading. Retain schedule denominators and one paired immutable pre-tip forecast per event; no backfill. Missing any pair fails the all-games coverage requirement. Publish the count and causes even when coverage fails. Score push-free binary totals only against identical, timestamped exact lines, with push and no-line counts separate.

Resample complete ET date clusters with replacement, keeping base and candidate paired. Run 20,000 bootstrap draws with seed 20261216. Compute the game-weighted mean candidate-minus-base per-game squared winner probability error for model 1, and absolute point error for model 2. Use a two-sided percentile interval with endpoints 1.25% and 98.75% for each. Each model passes only with complete paired all-game coverage and its upper bound strictly below zero. Otherwise it fails to establish improvement. Report the paired metrics, counts, and interval even when the uncertainty spans zero. Do not retune during the 500-game read. There is no prospective scoring command in this patch.
