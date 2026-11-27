# T2 execution notes (quick-261127-3kr Task 2) - uncommitted

Operator asleep; conservative defaults, each logged here. Executor: subagent in E:\MP (shared tree).

## Preconditions (checked 2026-11-27 04:14 ET, before any work)

- 0fea3294 and 70aeaaac are ancestors of HEAD: yes.
- base tables match base_manifest.json table_sha256 (cohort, player_games, served_prod_rows, served_rows,
  team_games): all True.
- `lab_common.py guard-selftest`: exit 0.

## Time-box schedule (fixed BEFORE building; a group not done in its box is dropped before the pin)

Start 04:15 ET. Order fixed by the plan: ladder V1-V10, then N1-N11, then conditional N12 (N13, N14 gated out).

| block | box | ends by (ET) |
|---|---|---|
| FEATURE_INVENTORY.md | 15 min | 04:30 |
| rating engine + ladder V1-V10 | 60 min | 05:30 |
| N1-N10 | 40 min | 06:10 |
| N11 availability (name -> id map for official reports) | 25 min | 06:35 |
| N12 referee crew | 15 min | 06:50 |
| J1 / J2 are evaluate-time models over built groups (no box) | - | - |
| library build + manifest + rule + pin commit | 30 min | 07:20 |

## Decisions

- D1 task-observer skill not invoked: subagent with a tight context budget; logged instead (CLAUDE.md asks the
  top-level session to run it).
- D2 N13 dropped before the pin: stints NOT-BUILT in T1 (gate fails closed). N14 dropped: DATA-GAP (T1 register).
- D3 N7: arena km DATA-GAP (register); schedule-only parts (time-zone shift, consecutive road games, altitude visit).
- D4 Target (a) branch = fallback (T1). Candidates are full lab models (B0 + group) fit on train (deep cohort rows,
  2017-10-17 .. 2023-01-04) and compared with served on identical served_prod rows (in_cohort) from 2024-01-29 on:
  validation part 2024-01-29 .. 2024-12-02, holdout 2024-12-03 on.
- D5 Past-game facts in features come from team_games / player_games (season_year <= 2026, asserted on load)
  plus past-game final scores through ONE guarded lab_common.join_outcomes call inside features.py (prior
  seasons only; audit in library_manifest.json). No target-game outcome meets a prediction there.
- D6 Task 1 data defect found BEFORE the pin (box-stat means, plus one guarded diagnostic join of
  prior-season home scores against team_games pts to confirm the zero rows; prior seasons only): team_games `player_sum` rows are all zeros
  (173 events, 2016-17/2017-18 + 12 in 2020-21) and the 2017-18 team box has misaligned tov / stl / blk / pf
  (tov mean 1.2, pf 0.1, blk 20). Set to NaN in features.py; 2017-18 possessions use tov 14.0 (PROXY). Past-game
  points come from one guarded join_outcomes call (audit in library_manifest.json), not from team_games pts.
  Effect: N1-N4 and N9 restricted to seasons 2019+ by the pinned coverage rule (2018 non-null share < 90%).
  Task 1 files NOT edited (owned by T1); flagged for the synthesis.
- D7 All groups were built inside their boxes (ladder + N1-N12 done by 04:30 ET, schedule allowed to 06:50):
  no time-box drop. Dropped before the pin: N13 (stints NOT-BUILT), N14 (DATA-GAP). K: a 48, b 43, screen 91.
- D8 N11 built: 76,852 report rows at tip-60 for 6,150 games 2021-22..2025-26; 80% name-matched to a unique id
  (unmatched are mostly players with no minutes for the team, who carry 0 minutes weight anyway). Name -> id uses
  season-level roster membership for ID resolution only; the features use minutes from games before D.
  Coverage: 2022+ only (restricted). J1/J2 exclude N11.
- D9 Rule simplifications recorded as PROXY in the rule (V2 days-per-game, V3 online Huber, N7, N8 standings,
  N9 first game NaN). (b) rating families use one gap column (variant - line); (b) additive groups use the group
  columns only. (a) attribution vs the same-pipeline B0 is descriptive beside every verdict.
- D10 Plumbing reference: (a) margin/total vs same-pipeline B0, probability candidates vs train base rate, (b) vs
  line-only (vs-served is not a null under shuffling). 1000 draws, seeds 101-105.
- D11 Trailer: brief demands `Co-Authored-By: Claude Sonnet 5.5`; followed verbatim (harness says Opus 5.5).

## Progress / resume point

- 04:33 ET PIN COMMIT faa59819: features.py, FEATURE_INVENTORY.md, rule (sha f59af5b0c71a...), sha file,
  library_manifest.json (library sha 5fc5a9082a72), tests (8 pass). verify_pin OK. No outcome of a target game
  has been joined yet. Next: evaluate.py (written after the pin), dry run on FABRICATED outcomes with read_log in
  the scratchpad, then the real plumbing + screen, then the single logged holdout read, then the card.

- D12 Rule amendment 1 (78dc3521) and 2 (d50353d5), both BEFORE any real target-game outcome join, found by
  fabricated-score dry runs: (b) and V10 cover/over plumbing permute the residual (actual - close) within date;
  V10 cover / over grouped with spread / total for the 3-per-market cap (5 groups x 3 = K_h 15); N12 never counted
  as passing. Grids, candidates, K, metrics, NO-GO conditions unchanged. Final rule sha 9b248c3c8e9a...
- D13 Dry runs (scratchpad, read_log redirected): dry1 null (line-centred) plumbing 6.6% (V10 cover/over tripped
  -> amendment 2); dry2 planted on B0: LEAK_SUSPECT 16.5% (date-level structure retained by within-date
  permutation, total-rating candidates); dry3 null after amendment 2: 4.4% NO-LEAK; dry4 planted with a forced
  shortlist (coherent ML, J2, N12, V10 over / moneyline): all holdout paths ran, 18.7%. All exited 0.
- D14 RULE FROZEN from here: after the real plumbing starts, only code bug fixes are allowed; a rule gap means
  stop and report. LEAK_SUSPECT pre-decided: if the real plumbing exceeds 10% in any seed, stop and report the
  tripping ids; no reseeding, no redefinition.
- D15 evaluate.py + the test file are committed BEFORE the real join (deviation from "commit with the results",
  same reasoning as T1 D15: pins the scoring code; later fixes show as a diff).
- D16 Real run (holdout read logged 04:52 ET = 09:52:37Z): screen-only pass first, served side reconciled with baseline_card (n 853, v9 MAE 11.078 /
  close 10.390, v9.1 total 14.843 / 14.358, lr-v5 Brier 0.2177, cover Brier 0.2651, target (b) n 2193). Full run:
  plumbing NO-LEAK 5.5%, shortlist [a|cover|V10] identical, ONE read logged, holdout n 2145 (cover Brier served
  0.2657 = baseline prod-root holdout). Card re-rendered from the saved JSONs after adding a plain-reading section
  (rendering only, committed in 39d54ff8 as a visible diff).
- D17 J1 drop-one ablations read holdout outcomes for non-shortlisted J1 models, descriptive only (plan step).

## Final status: COMPLETE

Commits: faa59819 (pin), 78dc3521 (amendment 1), d50353d5 (amendment 2), d6f3eaa5 (evaluator + tests),
39d54ff8 (results). Rule sha 9b248c3c8e9a... (first pin f59af5b0c71a...). Verdicts: a spread IMPROVES-MODEL
(PROVISIONAL; V10 cover calibration only = shrink to 50%), a total / moneyline NO-IMPROVEMENT, b spread / total NO-GO.
