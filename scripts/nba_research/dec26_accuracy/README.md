# NBA December accuracy research

**Freeze status: both specs are fitted on labelled walk-forward replay packets** (see "Replay packets"). The coverage section below describes why contemporaneous packets could not be used; it is kept as written before the replay was approved. Forward logging runs from the existing pre-tip capture task (see "Forward logging").

## Comparator reproduction and coverage

| Published replay | Games | Reproduced |
| --- | ---: | --- |
| NBA v13 winner validation | 762 | 67.06% correct, Brier 0.215861 |
| Research v14 HGBR totals, Oct 20–Dec 2 | 292 | 14.7782-point MAE, +1.8547-point bias |

The v13 cache contains 10,587 rows. ESPN observed captures with matching event tip and observation at least 60 minutes before tip exist for **0 of 762** v13 validation games, **0 of 466** earlier reported holdout games, and **121 of 356** current-season v13 replay games, for each market. These are upper bounds before publication, identity, age, and complete-slate verification. Older published line movement describes market changes. An archived movement timestamp alone does not establish contemporaneous observation. The total point cache carries dates and realized totals, with no final-observed timestamp. The processed NBA game store has start timestamps and completion status, with no final-observed timestamp. The history contract needs a timestamped final feed and an unchanged pregame HGBR point forecast. The surviving replay features also need source-time and equivalent prospective generation evidence. Team orientation, neutral-site handling, and playoff parity remain unverified for the prospective packets.

At the time of that check no challenger holdout had been read and no candidate performance or newest-86 result was available. The earlier 86-game spread-derived winner study used a different comparator and cannot supply these results. Existing published replay figures are retrospective. v13 is a probability model, so its predeclared margin comparator is its unchanged m_v10 basketball feature, measured as home minus away points. The totals comparator is the research HGBR point model. Exact-line over chances for both totals arms use the same train-only residual SD and Normal mapping.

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

## Replay packets

The train, validation and holdout packets are a walk-forward replay, approved for this freeze on Dec 16, 2026. Every row is marked `provenance: walk_forward_replay`. They are not contemporaneous captures: base forecasts were recomputed afterwards and stamped at T-60 by construction, and an archived final is stamped as known at noon ET on the day after the game's ET date. No game tipping at or after 2026-12-04T00:00Z (the sealed NBA injury-side scope) is in any split or lookback.

- **Winner base.** nba-ml-v13 unchanged, scored from its cached point-in-time features. Its coefficients were fitted on games before 2025-11-03. The margin comparator is `m_v10`.
- **Totals base.** The v14 HGBR leg, refitted from `base_v14_hgbr.json` on the cache's own train rows (all before 2025-11-03). The refit reproduces the stored validation MAE and bias exactly.
- **Winner spread.** Polymarket US captures, selected by the rule frozen in the winner spec as `spread_rule` (`produce_packets.main_spread`). The daily forward capture must apply the same rule. Games with no usable spread are excluded before the split and listed by id in the packet manifest.
- **Winner split.** 60/20/20 by count on 2026-27 games through Dec 2, each boundary at the nearest whole ET date: train Oct 21–Nov 17 (161), validation Nov 18–25 (56), holdout Nov 27–Dec 2 (50). 55 games had no usable spread: 46 in the train dates, 4 in validation, 2 in holdout, the rest before or between those dates.
- **Totals split.** Every validation game needs 20 prior misses, so opening week stays in train. The rest of 2026-27 through Dec 2 is halved by date: validation Oct 25–Nov 12 (134), holdout Nov 13–Dec 2 (131). Train (398) is opening week plus the newest dates of 2025-26 that have a v14 row, back to Dec 30, 2025; there are no v14 rows from late February to the end of 2025-26. Games with no v14 row: 4 in the validation dates, 17 in the holdout dates.

Known limits of the replay:

- The v9-1 component inside the v14 blend and features has a rolling-window length tuned on Nov 2025–Feb 2026, the dates that supply most totals train rows. Those rows set the totals residual SD. Validation and holdout dates are later.
- v13 and v14 model selection (features, variants, promotion) looked at 2025-26 validation and at 2026-27 games that overlap these holdouts. The +1.85-point bias that motivated the totals challenger was measured on these same 2026-27 games. The holdouts are therefore not independent evidence; the 500-game prospective read is the test.
- The winner holdout is about 50 games. It is a sanity check and is not evidence either way.
- From Dec 31 the totals correction needs finals from the previous 28 days, which are inside the injury-side test's sealed scope. Decided Dec 16: finals from games tipping on or after Dec 4 are allowed as that lookback at forecast time, machine-only, with no error, correction value or outcome figure printed or reported for them before the 500-game read. Fitting and the frozen splits stay pre-seal.

## Input and commands

JSON arrays contain one game per event. Required fields are string id, offset-aware tip, home and away IDs. Use the same canonical timestamp string on each quote as on the slate. Base packets are under winner or total and carry version, artifact_sha256, published, observed and point. Winner also requires probability strictly between 0 and 1. The version is nba-ml-v13 or v14_hgbr respectively. Base-artifact must be a pinned manifest or model file that uniquely identifies the exact base implementation and parameters. spread and total_line are arrays of quotes with tip, home, away, line, published and observed. A completion packet named final has observed and margin or total. Its observed stamp is the first authoritative observation of the final, with scores matching that observation. Preserve the raw producer evidence for all timestamps and verify the packet with that evidence before running. The replay packets for the freeze are built by produce_packets.py. `fit` requires the producer's `<model>-manifest.json` beside the train file, and checks the producer hash and all three split hashes against it.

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

Count every standard NBA regular-season and playoff completed game whose scheduled tip and decision cutoff both follow the freeze and whose outcome falls within the approved test scope. Include overtime and neutral courts. Omit canceled games and treat rescheduled events once at their actual played schedule. Finish the ET slate containing the 500th completed game. Respect all sealed research scopes, including the unresolved April NBA seal, before starting or reading. Retain schedule denominators and one paired immutable pre-tip forecast per event; no backfill. Coverage rule, as amended Dec 16, 2026 before the cohort started (first cutoff Dec 31; the frozen specs are unchanged): at least 90% of cohort games must have a paired record, and both models are scored on the paired games. It replaced "missing any pair fails". Publish every miss with its cause, whether or not coverage is met. Score push-free binary totals only against identical, timestamped exact lines, with push and no-line counts separate.

Resample complete ET date clusters with replacement, keeping base and candidate paired. Run 20,000 bootstrap draws with seed 20261216. Compute the game-weighted mean candidate-minus-base per-game squared winner probability error for model 1, and absolute point error for model 2. Use a two-sided percentile interval with endpoints 1.25% and 98.75% for each. Each model passes only with paired records on at least 90% of cohort games and its upper bound, computed on the paired games, strictly below zero. Otherwise it fails to establish improvement. Report the paired metrics, counts, and interval even when the uncertainty spans zero. Do not retune during the 500-game read. The scoring command is `score.py` (see "Forward logging"); the registered test is docs/research/sealed_tests.md, A9.

## Frozen specs and the one holdout read

Frozen Dec 16, 2026 in commit d69b87ca, before the read. Packets and their manifests (with the excluded game ids) are in the runtime root under research/nba_dec26_accuracy_packets/, not in git.

| Model | Spec | Spec SHA-256 | Selected on validation |
| --- | --- | --- | --- |
| Winner and margin | winner.spec.json | c80bf491482d7c6e6f10f06347eb1f8b3bd1d3502837a78862680f0877a4cd2a | weight 100% (margin is the spread) |
| Totals | total.spec.json | 1a5716bf1872c1dfc1feb35fd647e7ce3f3d27b74b63e6948ec6926b071d8f66 | 28-day lookback, 25% of the recent mean miss |

Holdout, read once per model on Dec 16 (claims in holdout_reads/, full output in the `.holdout.json` files). Bias is forecast minus result.

| Winner, Nov 27–Dec 2, n = 50 | v13 base | Challenger |
| --- | ---: | ---: |
| Winner correct | 54.0% | 58.0% |
| Brier | 0.2519 | 0.2598 |
| Log loss | 0.6936 | 0.7165 |
| Margin MAE (base is m_v10) | 9.86 | 10.38 |

| Totals, Nov 13–Dec 2, n = 131 | v14 HGBR base | Challenger |
| --- | ---: | ---: |
| MAE | 14.62 | 14.63 |
| Bias | +1.06 | +0.77 |

Neither result is evidence either way (see "Known limits of the replay"). No retuning follows from them.

The same comparison on validation, where the parameters were selected. The winner challenger was already behind its base on Brier there; `fit` takes the best of the five weights and has no gate against the base.

| Validation | Base | Challenger |
| --- | ---: | ---: |
| Winner correct, n = 56 | 62.5% | 62.5% |
| Winner Brier | 0.2228 | 0.2257 |
| Margin MAE | 9.34 | 9.34 |
| Totals MAE, n = 134 | 14.86 | 14.82 |
| Totals bias | +2.48 | +1.54 |

Denominators: the winner holdout dates held 52 games (2 without a usable spread) and the totals holdout dates held 148 (17 without a v14 row, 9 of them on Nov 20). Copies of the packet manifests, with the excluded ids, are committed here as `*-manifest.json`.

All SHA-256 values above and inside the specs are of the Windows working-copy bytes (CRLF, `core.autocrlf=true`). `.gitattributes` here pins those line endings, so a fresh checkout reproduces them under `core.autocrlf` true or false (checked Dec 16 on both). The base artifact config/models/nba-ml-v13.json is outside this directory, so `forward.py` accepts its pinned hash with either line ending.

## Forward logging

`ModelPrediction-NbaPretipCapture` (every 5 minutes, 11:00-02:00 ET) starts `forward.py tick` as a separate below-normal-priority process after its own capture and re-price, and does not wait for it. No task was added. The switch is one file: the logger runs while `<runtime>/research/nba_dec26_accuracy_forward/enabled` exists, and deleting it stops the logger. `--no-forward` on the worker also skips it, and so does the worker's 00:15-01:20 memory window.

A tick with no game near its cutoff does nothing. In the three hours before a cutoff it builds the day's player states. From 10 minutes before a game's cutoff it builds that game's base packet (and, for the winner, the spread under the frozen `spread_rule`) and calls the frozen `study.py predict-date`. A totals game is recorded as soon as its packet exists; a winner game waits for the last tick before the cutoff, so `spread_rule` sees the newest book. If something is missing it retries on the next tick, and with 5.5 minutes or less left it sends the game as it is, which records a NO_CALL with its reason. A game played on a different ET date from the one it was recorded for is scored as unpaired (`rescheduled_after_record`).

| What | Where, under the runtime root |
| --- | --- |
| One permanent record per game and model (sealed) | research/nba_dec26_accuracy/ |
| Totals base packets and finals for the lookback (sealed) | research/nba_dec26_accuracy_forward/packets/, finals.json |
| Ticks that did something: counts and error names, no values | research/nba_dec26_accuracy_forward/tick.log |
| Failures | research/nba_dec26_accuracy_forward/errors.log, stderr.log |

From the project root, with `MODEL_PREDICTION_RUNTIME_ROOT` set:

```powershell
.venv/Scripts/python.exe scripts/nba_research/dec26_accuracy/forward.py counts   # records by status and NO_CALL reason
.venv/Scripts/python.exe scripts/nba_research/dec26_accuracy/score.py --model winner   # counts until n=500, then the one read
.venv/Scripts/python.exe scripts/nba_research/dec26_accuracy/score.py --model total
```

`counts` reports records before the cohort (dry running) separately from the cohort, which starts with cutoffs at or after Dec 31 12:00 ET. `score.py` loads no score until 500 cohort games have a record and the ET date of the 500th is over. Then it claims the read in `forward_reads/`, writes the result there, and refuses a second run; keep those files.

Parity, checked Dec 16 before switching it on:

- nba-ml-v13: the 13 games on Dec 16, built through `forward.py` and through production's `build_nba_ml_v13_slate` at the same observation time, gave identical probabilities and `m_v10` (largest difference 0). A packet is refused when v13 reports a team or player-rating fallback.
- v14 HGBR: the leg is fitted once from the pinned cache and persisted; its predictions equal the frozen refit exactly. Daily features come from the production v14 engine; for the 11 games on Dec 2, computed at T-60, every component matched the replay packets and the point forecast was identical. A game where the engine falls back gets no packet.

Before live logging began there are no contemporaneous v14 packets, so `forward.py backfill` recomputed them from Dec 3 at each game's cutoff. They are marked `replay`, feed the totals lookback only, and are never records or scored.
