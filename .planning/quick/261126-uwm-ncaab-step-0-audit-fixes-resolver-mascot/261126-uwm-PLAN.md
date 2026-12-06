---
phase: quick-261126-uwm
plan: 01
type: execute
wave: 1
depends_on: []
files_modified:
  - src/model_prediction/college_basketball_forward.py
  - tests/test_college_basketball_forward.py
  - src/model_prediction/portfolio/auto_buyer_ledger.py
  - tests/test_auto_buyer_clv.py
  - src/model_prediction/clv_exclusions.py
  - src/model_prediction/dashboard/status.py
  - src/model_prediction/dashboard/evidence.py
  - src/model_prediction/dashboard/picks.py
  - src/model_prediction/ledger.py
  - tests/test_clv_exclusions.py
  - src/model_prediction/portfolio/cohort_engine_guard.py
  - src/model_prediction/portfolio/auto_executor.py
  - src/model_prediction/portfolio/auto_buyer_report.py
  - src/model_prediction/models/ncaab_spread_v6.py
  - src/model_prediction/models/ncaab_v7_serving.py
  - tests/test_auto_buyer_cohorts.py
  - tests/test_auto_buyer_report.py
  - tests/test_ncaab_v7_serving.py
  - src/model_prediction/ncaab_first_sighting_report.py
  - tests/test_ncaab_first_sighting_report.py
autonomous: true
requirements:
  - UWM-T1   # resolver: mascot-contradiction guard on prefix / st-saint / token-subset rules + six D1 aliases (WP2 HIGH, MED)
  - UWM-T2a  # live/paper buyer CLV close bounded by the send time + 300 s, not the pass start (WP4 MED-1)
  - UWM-T2b  # NCAAB closes stored before 9adde04e excluded from CLV pools by predicate, no ledger mutation (WP4 MED-2)
  - UWM-T3a  # cohort gate: ncaab-spread-v7 / ncaab-moneyline-v7m rows need margin_engine 'v7', fail closed, named reason (WP7 MED-1)
  - UWM-T3b  # v7 -> v6 fallback counted in the forecast result and logged at ERROR (WP7 MED-1)
  - UWM-T3c  # v7 season-rollover guard, conditional on tiny + safe (WP7 MED-2)
  - UWM-T4   # first-sighting, fee-netted NCAAB edge-bucket report, read-only

estimate:
  tokens: 170000
  raw_tokens: 170000
  tasks: 4
  confidence: low

must_haves:
  truths:
    - "A non-D1 school whose known mascot shares no token with the only prefix / st-saint / token-subset candidate (Chicago Maroons, Point Skyhawks, Morris Hornets, Greensboro Pride) is left unresolved and declines as non-D1 instead of being priced as Chicago State / High Point / Robert Morris / UNC Greensboro"
    - "Appalachian State, NM State, Delaware (Fightin' Blue Hens), Grambling State, Southeastern Louisiana and IU Indy resolve to their D1 map names; Delaware State still resolves to Delaware State Hornets"
    - "Every ESPN (location, mascot) pair that resolves to its ESPN displayName at HEAD still does after T1 (before/after diff: 0 regressions)"
    - "A newly settled NCAAB/NCAAF buyer row never records a closing_price observed before its order was sent plus 300 s; a row with no submitted_at_utc gets no close; existing JSONL rows are not rewritten"
    - "NCAAB rows settled before 2026-11-21T21:52:00Z that carry a stored close no longer enter the dashboard CLV summary, version evidence, dashboard pick stats or MultiSportPickLedger report CLV means"
    - "A cohort row of ncaab-spread-v7 or ncaab-moneyline-v7m whose ledger copy is not tagged features.margin_engine == 'v7' (missing, 'v6', or ledger unreadable) is never bought and its skip record names rejected_margin_engine"
    - "When the v7 engine is configured and v6 serves a D1-vs-D1 game (exception, unknown engine, or game absent from v7), the NCAAB forecast result carries a margin_engine summary with the count (the result is printed into data/logs/daily_<date>.log with the daily report), and college_basketball_forward logs it at ERROR"
    - "The operator can run a read-only first-sighting, fee-netted edge-bucket report for ncaab-spread-v7 (spread, from 2026-11-21), ncaab-total-v6 and ncaab-moneyline-v7m with prices shown only as % or cents"
  artifacts:
    - path: src/model_prediction/college_basketball_forward.py
      provides: "_mascot_contradicts helper used by _resolve_ncaab_team; six new _NCAAB_ALIASES keys; margin_engine summary on the forecast result"
    - path: src/model_prediction/portfolio/auto_buyer_ledger.py
      provides: "CLV_CLOSE_MIN_SECONDS_AFTER_SEND and _clv_close_bound_utc used at the three close-resolution sites"
    - path: src/model_prediction/clv_exclusions.py
      provides: "NCAAB_PRE_CLOSE_FIX_CUTOFF_UTC and is_pre_fix_ncaab_close predicate"
    - path: src/model_prediction/portfolio/cohort_engine_guard.py
      provides: "ENGINE_TAGGED_COHORT_MODELS, required_margin_engine, load_pick_margin_engines, margin_engine_refusal"
    - path: src/model_prediction/ncaab_first_sighting_report.py
      provides: "pure bucket_report over ledger rows + read-only loader + python -m entry"
  key_links:
    - from: src/model_prediction/portfolio/auto_executor.py
      to: src/model_prediction/portfolio/cohort_engine_guard.py
      via: "evaluate_and_execute loads engines once per pass and refuses cohort rows via margin_engine_refusal -> result.rejected_margin_engine"
    - from: src/model_prediction/portfolio/auto_buyer_report.py
      to: src/model_prediction/portfolio/cohort_engine_guard.py
      via: "_match_cohort parity: required_margin_engine(model_id) vs the pick context's margin_engine"
    - from: src/model_prediction/models/ncaab_spread_v6.py
      to: src/model_prediction/college_basketball_forward.py
      via: "last_margin_engine_summary instance attribute read after spread_model.predict_games (~:810)"
    - from: src/model_prediction/dashboard/status.py
      to: src/model_prediction/clv_exclusions.py
      via: "_clv_summary skips rows where is_pre_fix_ncaab_close(row)"
    - from: src/model_prediction/portfolio/auto_buyer_ledger.py
      to: src/model_prediction/portfolio/auto_buyer_report.py
      via: "CLV_CLOSE_MIN_SECONDS_AFTER_SEND pinned equal to INDEPENDENT_CLOSE_SECONDS by test"
---

<objective>
NCAAB step-0 audit fixes (operator-approved scope, docs/handoffs/HANDOFF.md "Next action"): four independent, separately committable fixes in risk order, each with its own regression tests.

- T1: the team resolver stops pricing a non-D1 school as a lookalike D1 school when the mascot contradicts the match, and six D1 teams stop declining as non-D1.
- T2: CLV bookkeeping only. The buyer close is bounded by the real send time, and pre-9adde04e NCAAB closes leave the CLV pools. No ledger mutation and no settlement PnL change.
- T3: engine safety on the real-money cohort path. v7-id cohort rows must be priced by the v7 engine, and a v7 to v6 fallback becomes visible.
- T4: a read-only first-sighting, fee-netted bucket report.

Purpose: the audit (`.planning/quick/261126-uwm-ncaab-step-0-audit-fixes-resolver-mascot/audit-evidence/wp2_report.md`, `wp4_report.md`, `wp6_report.md`, `wp7_report.md`) found no defect explaining the live 7-17, but found these four correctness gaps. Each would corrupt either a price, the CLV evidence or a live buy if left in place, and the report in T4 is the honest yardstick for the model work that follows.

Output: code + tests per task, four commits, a SUMMARY.

Out of scope (never touch): the v7m beta calibrator, any serving/config/promotion change, `config/*.yaml`, `auto_buyer_state.json`, rewriting ledger rows or closes, settlement PnL formulas, live orders, anything under `data/`.
</objective>

<execution_context>
@~/.claude/gsd-core/workflows/execute-plan.md
@~/.claude/gsd-core/templates/summary.md
</execution_context>

<context>
@.planning/STATE.md
@CLAUDE.md
@.claude/CLAUDE.md
@docs/handoffs/HANDOFF.md
@.planning/quick/261126-uwm-ncaab-step-0-audit-fixes-resolver-mascot/audit-evidence/wp2_report.md
@.planning/quick/261126-uwm-ncaab-step-0-audit-fixes-resolver-mascot/audit-evidence/wp4_report.md
@.planning/quick/261126-uwm-ncaab-step-0-audit-fixes-resolver-mascot/audit-evidence/wp7_report.md

## Binding rules for every task (read once, apply to all four)

**Execution order**
- Run the tasks sequentially on the main working tree: T1, T2, T3, T4. The only hard order is T1 before T3, since both edit college_basketball_forward.py.
- The four tasks together are about 170k tokens. Prefer one fresh executor run per task, each reading this plan plus its own `<read_first>`.

**Paths and shell**
- cwd is the checkout root `E:/MP`. Every repo path below is repo-root-relative.
- `$SCRATCH` means your session scratchpad directory. Put every temp file there, never in the repo.
- Runtime files live outside the repo and are named absolutely: the real ledger is `E:/model-prediction-runtime/ledgers/ledgers.db` (1.7 GB). NEVER use `E:/model-prediction-runtime/ledgers.db`: that is a 4 KB decoy at the runtime root.
- Open every SQLite read with `mode=ro`.

**Tests**
- The shell has `MODEL_PREDICTION_RUNTIME_ROOT` set, and tests must run without it. Define the prefix once: `PYT="env -u MODEL_PREDICTION_RUNTIME_ROOT -u MODEL_PREDICTION_LEDGER_AUTHORITY python -m pytest -o addopts= -q -p no:cacheprovider"`.
- Run only the single test files named in each task. NEVER run the whole suite.
- Run `ruff check` on every touched file.

**Precondition before editing `src/`**
- The scheduled tasks run this working tree, and the 15-minute auto-buyer imports it. Before the first `src/` edit of each task, run `python -I -c "import sqlite3; c=sqlite3.connect('file:E:/model-prediction-runtime/runs.db?mode=ro', uri=True); print(c.execute(\"select worker, started_at_utc from runs where status='started'\").fetchall())"`.
- If it prints anything but `[]`, wait for that run to finish before editing (HANDOFF.md lines 5-6).

**Other session's uncommitted edits**
- Another session has uncommitted edits in `src/model_prediction/portfolio/auto_executor.py` (hunks near @@ -913 for the NCAAF disabled-sports list and @@ -3528 for the NBA spread 3.5% floor), `src/model_prediction/auto_buyer_worker.py`, `src/model_prediction/portfolio/ncaab_paper_trial.py`, `src/model_prediction/display_names.py`, `tests/test_auto_polymarket_buyer.py`, `tests/test_auto_buyer_worker_pair.py`, `tests/test_display_names.py` and `tests/test_ncaab_auto_buyer_paper_trial.py`. Several files under `data/` and `outputs/` are dirty too.
- NEVER `git add -A`, `git add .`, `git commit -a`, `git stash`, `git checkout -- <file>` or `git restore`. Those would sweep in or wipe the other session's work, and a stash or checkout would also revert the served calibrators under `data/calibration/models/`.
- Stage only your own files by explicit path. Stage `auto_executor.py` by blob (T3 gives the exact steps).
- Do not edit any of the other session's test files listed above. If one of them fails after your change, STOP and report it rather than editing it.

**Revert-to-prove**
- For each new regression test, prove it catches the bug: undo the fix with Edit (or `git apply -R` of your own task patch), run the test and see it FAIL, then redo the fix and see it PASS.
- Record both outputs in the SUMMARY.
- Never use stash, checkout or restore for this.

**Commits**
- One commit per task. Message format: `fix(<area>): <what>` or `feat(<area>): <what>`. End the body with the line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Verify each commit with `git show --stat HEAD`. It must list only that task's files.

**Domain rules**
- Prices are % or cents only. NEVER American odds in any output, docstring or report.
- Comments explain why (a hidden constraint, the real bug that prompted the code), never what.
- Point-in-time correctness: nothing here may let a decision read information observed after it.

## Planning-time evidence (verified 2026-11-26 against the working tree and the real ledger)

**T1, resolver**
- Simulated guard + aliases through `.planning/quick/261126-uwm-ncaab-step-0-audit-fixes-resolver-mascot/resolver_before_after.py`. It covers 11,749 resolutions: 825 ESPN pairs at 5 history as-of dates, plus Polymarket moneyline pairs from `E:/model-prediction-runtime/odds/ncaab/*/polymarket_snapshots.jsonl`, each with and without the mascot.
- Result: 0 regressions. The only D1-review item is the intended `poly|2026-11-08|Chicago|Maroons` (Chicago State Cougars -> unresolved). The guard also fixes early-season D1 mis-resolutions, for example at as-of 2025-11-05: Indiana Hoosiers -> Indiana State, LSU -> LSU New Orleans, Oregon Ducks -> Oregon State.
- Current history (as of 2026-11-27) already contains Chicago Maroons, Point Skyhawks, Morris Hornets and Greensboro Pride, so the repros need a fixture name set (or history as of 2026-11-08 for Chicago).
- All six alias targets exist in `data/entities/ncaab_conferences.json` (365 D1 teams) and in history: `App State Mountaineers`, `New Mexico State Aggies`, `Delaware Blue Hens`, `Grambling Tigers`, `SE Louisiana Lions`, `IU Indianapolis Jaguars`. `Delaware State Hornets` is separate.

**T2a, buyer close bound**
- `auto_buyer_ledger.py:531` stamps `exec_utc` from `order_payload.timestamp_utc`, which is the pass start (`auto_executor.py:4312`).
- The close is bounded by `decided_at_utc` at three sites: the void/zero-share block (~:2381-2395), the re-verify-settled block (~:2597-2611) and the fresh-settle block (~:3036-3051). All three currently pass the row's executed time. HEAD count of the exact literal `decided_at_utc=r.get("executed_at_utc")` is 3.
- The live branch stamps `order_payload["submitted_at_utc"]` at `auto_executor.py:4450` and paper at :4377; `_EXECUTION_PASSTHROUGH_FIELDS` (auto_buyer_ledger.py:110-125) carries it to the row.
- The stamp landed in db1a29e5 (2026-11-25T23:25-05:00), after the 11-25 live buys. That is why none of them carries it.
- Among the tests that call `settle_auto_buyer_ledger`, only tests/test_auto_buyer_clv.py asserts `closing_price` / `probability_clv`. tests/test_auto_buyer_ncaab_settle.py settles NCAAB rows, so it runs as a regression check.
- Live JSONL: 25 rows, 0 with `submitted_at_utc` (all predate the stamp; 1 open). Paper JSONL: 18 rows, 13 with it, 0 open without it.
- `auto_buyer_report.py:139-157` (`_buy_anchor`) and `:53` (`INDEPENDENT_CLOSE_SECONDS = 300.0`) define the report's buy anchor and independence window.

**T2b, CLV predicate**
- The predicate "NCAAB, `settled_at_utc < '2026-11-21T21:52'`, stored close" matches 415 rows at HEAD (272 ncaab-spread-v6, 16 ncaab-spread-v7, 127 ncaab-total-v6), all flat tier, 0 main.
- The audit's 344 is the subset the current rule would reject. There is no stored close observed-at, so the predicate cannot be narrowed without re-deriving closes. Keep the approved predicate literally and do NOT tune it toward 344.

**T3a, engine tag**
- `margin_engine` lives in BOTH `feature_payload_json` `$.features.margin_engine` and `decision_payload_json` `$.model_input_snapshot_json` (a JSON string) `.features.margin_engine`.
- HEAD counts: ncaab-moneyline-v7m moneyline 764 rows 'v7'; ncaab-spread-v7 spread 1,853 'v7' and moneyline 64 'v7'; ncaab-total-v6 untagged.
- The buyer's dashboard rows carry no feature payload (see `_load_pick_input_flags`, auto_executor.py:631-673).
- `CohortSkipRecorder` derives reasons generically from every `rejected_*` attribute (auto_buyer_tracking.py:333-334), and `_merge_results` (auto_executor.py:2224-2236) sums every int dataclass field.

**T3b, fallback labelling**
- The per-game tag is already truthful: `ncaab_spread_v6.py:617` writes `"v7" if v7 is not None else "v6"`.
- `data/logs/daily_2026-11-26.log` contains the printed daily report (`step2_3_forecast_and_log` present) and WARNING lines, so a result key and a logger line both reach that file.
</context>

<tasks>

<task type="auto" tdd="true">
  <name>T1: Resolver rejects mascot-contradicting prefix/token-subset matches; six D1 aliases</name>
  <files>src/model_prediction/college_basketball_forward.py, tests/test_college_basketball_forward.py</files>
  <precondition>runs.db shows no 'started' row (command in Binding rules) before the first src/ edit.</precondition>
  <read_first>
    - src/model_prediction/college_basketball_forward.py lines 147-345 (`_normalize_name`, `_NCAAB_ALIASES` :153-212, `_event_team_names`, `_resolve_ncaab_team` :276-344)
    - tests/test_college_basketball_forward.py lines 1-170 (existing resolver tests and the fixture-name-set pattern)
    - .planning/quick/261126-uwm-ncaab-step-0-audit-fixes-resolver-mascot/resolver_before_after.py (the before/after tool; read its docstring)
    - .planning/quick/261126-uwm-ncaab-step-0-audit-fixes-resolver-mascot/audit-evidence/wp2_report.md (HIGH and MED items)
  </read_first>
  <behavior>
    - With names {Chicago State Cougars, High Point Panthers, Robert Morris Colonials, UNC Greensboro Spartans, Harvard Crimson}: ('Chicago','Maroons') returns 'Chicago Maroons', ('Point','Skyhawks') returns 'Point Skyhawks', ('Morris','Hornets') returns 'Morris Hornets', ('Greensboro','Pride') returns 'Greensboro Pride'. None of the four is a member of the name set.
    - Legit prefix with a consistent mascot still resolves: names {Hawaii Rainbow Warriors, Arizona Wildcats}, ('Hawaii','Warriors') returns 'Hawaii Rainbow Warriors'.
    - School-only behaviour is unchanged (the guard needs a mascot): with the first name set, ('Greensboro','') still returns 'UNC Greensboro Spartans'.
    - Aliases: ('Appalachian State','Mountaineers') -> 'App State Mountaineers'; ('NM State','Aggies') -> 'New Mexico State Aggies'; ('Delaware',"Fightin' Blue Hens") -> 'Delaware Blue Hens'; ('Grambling State','Tigers') -> 'Grambling Tigers'; ('Southeastern Louisiana','Lions') -> 'SE Louisiana Lions'; ('IU Indy','Jaguars') -> 'IU Indianapolis Jaguars'. Also ('Delaware State','Hornets') -> 'Delaware State Hornets'. The name set holds the six targets plus the decoys New Mexico Lobos and Delaware State Hornets. It has no 'Southeastern Louisiana Lions' entry, so only the alias can resolve that school.
    - Existing tests in the file (Cornell, UCA/UNCW/NAU, UConn, UMass/Rutgers) still pass.
  </behavior>
  <action>
**Step 1, snapshot before editing.** Run `python -I .planning/quick/261126-uwm-ncaab-step-0-audit-fixes-resolver-mascot/resolver_before_after.py snapshot --out $SCRATCH/resolver_before.json` (takes about 15 s).

**Step 2, add the guard helper.** Add a module-private `_mascot_contradicts(candidate_key: str, school_tokens: set[str], mascot_tokens: set[str]) -> bool` next to `_resolve_ncaab_team`.
- It returns True only when `mascot_tokens` is non-empty and the candidate's tokens minus `school_tokens` share no token with `mascot_tokens`.
- The candidate tokens minus the school tokens are its mascot plus any leftover school words, for example "state cougars" for Chicago State.
- Comment why: 229923 "Harvard vs. Chicago" on 2026-11-08 priced the D3 UChicago Maroons as Chicago State Cougars (Harvard 65.4%) through the unique-prefix rule. Point Skyhawks, Morris Hornets and Greensboro Pride fell into the token-subset rule the same way (audit 261126-uwm WP2).

**Step 3, apply the guard in `_resolve_ncaab_team`** (per UWM-T1).
- Hoist `school_tokens = set(norm_school.split())` and `mascot_tokens = set(norm_mascot.split())` to the top. `mascot_tokens` is empty when `norm_mascot` is empty, so school-only calls are unchanged.
- Apply the guard to three fallback rules:
  - The unique whole-word-prefix rule (~:305-307). Keep the (key, value) pairs, so the candidate's normalized key is available.
  - Both branches of the saint/st variant rule (~:316-325). Pass that variant's own tokens as `school_tokens`.
  - The token-subset rule (~:327-336). Keep the key in the ranked tuples.
- Uniqueness and ranking stay computed on the UNFILTERED candidate lists exactly as today. Only the single winning candidate is then rejected when it contradicts the mascot. Do not filter candidates by mascot before the uniqueness test: that would create new resolutions for pairs that are ambiguous today.
- A rejected match falls through to the next rule and finally to the unresolved `combined_raw` return. That return is not in the D1 map, so the game declines as non-D1 (fail closed, NO_CALL_NON_D1).
- Leave three paths untouched: the alias path (:285-295), the exact school+mascot match (:297-303) and the mascot-suffix rule (:309-314). Those already agree with the mascot or are explicit operator aliases.

**Step 4, add the six aliases** (per UWM-T1) to `_NCAAB_ALIASES` (:153-212), with one comment above them: Polymarket spellings that declined as non-D1 every slate through 2026-11-25 (0 ledger games since 11-15 vs 4 ESPN games each), with targets verified against the history names and the D1 map on 2026-11-26.
- Keys are the normalized school strings: "appalachian state", "nm state", "delaware", "grambling state", "southeastern louisiana", "iu indy".
- Targets are the normalized names: "app state mountaineers", "new mexico state aggies", "delaware blue hens", "grambling tigers", "se louisiana lions", "iu indianapolis jaguars".
- "delaware state" needs no entry: its normalized school is a different key, so it keeps resolving to Delaware State Hornets.

**Step 5, tests.** Add the tests from `<behavior>` to tests/test_college_basketball_forward.py:
- `test_mascot_contradiction_rejects_lookalike_d1_school`
- `test_consistent_mascot_prefix_and_school_only_resolution_unchanged`
- `test_polymarket_spellings_of_six_d1_teams_resolve`
Each one builds its own fixture name set, following the file's pattern.

**Step 6, compare after editing.** Run `python -I .planning/quick/261126-uwm-ncaab-step-0-audit-fixes-resolver-mascot/resolver_before_after.py compare --before $SCRATCH/resolver_before.json --allow 'poly|2026-11-08|Chicago|Maroons'`.
- It must exit 0 and print `regressions 0` and `blocking 0`. At planning time a simulation of exactly this change printed `pairs 11749 changed 104 regressions 0 d1_review 1 blocking 0`, and the one review line was the allowed Chicago pair.
- A new non-allowed D1-REVIEW line can come from a newer snapshot. Inspect it by hand.
  - If it is an intended fix (a non-D1 school that used to land on a D1 team), add its key with another `--allow` and justify it in the SUMMARY.
  - If a real D1 team left the D1 map, that is a regression: adjust the guard, never the check.
- Record the summary line and every D1-REVIEW line in the SUMMARY.

**Step 7, revert-to-prove.** Make `_mascot_contradicts` return False by Edit. Run the new tests: `test_mascot_contradiction_rejects_lookalike_d1_school` must FAIL. Restore, and it must PASS.

**Step 8, residuals for the SUMMARY.** Do not fix these:
- A spread-only event with no moneyline mascot still resolves school-only "Chicago" to Chicago State. The buyer's title check refuses "Chicago" through its 'state' suffix guard.
- Singular/plural mascot spellings ("Mariner" vs "Mariners") are treated as contradictions. Only non-D1 pairs were seen at planning time.

**Step 9, commit.** `git add src/model_prediction/college_basketball_forward.py tests/test_college_basketball_forward.py`, then `git commit -m "fix(ncaab): resolver rejects prefix/token-subset matches whose mascot contradicts; six D1 aliases"` (body ends with the Co-Authored-By line).
  </action>
  <verify>
    <automated>ruff check src/model_prediction/college_basketball_forward.py tests/test_college_basketball_forward.py && env -u MODEL_PREDICTION_RUNTIME_ROOT -u MODEL_PREDICTION_LEDGER_AUTHORITY python -m pytest tests/test_college_basketball_forward.py -o addopts= -q -p no:cacheprovider</automated>
    <automated>grep -c '"appalachian state"\|"nm state"\|"grambling state"\|"southeastern louisiana"\|"iu indy"' src/model_prediction/college_basketball_forward.py   [HEAD=0 EXPECT==5]</automated>
    <automated>grep -c 'def _mascot_contradicts' src/model_prediction/college_basketball_forward.py   [HEAD=0 EXPECT==1]</automated>
    <automated>python -I .planning/quick/261126-uwm-ncaab-step-0-audit-fixes-resolver-mascot/resolver_before_after.py compare --before $SCRATCH/resolver_before.json --allow 'poly|2026-11-08|Chicago|Maroons'   (exit 0; prints "regressions 0" and "blocking 0")</automated>
  </verify>
  <done>
    - The four lookalike repros stay unresolved and the six aliases resolve.
    - Existing resolver tests pass, and the before/after diff shows 0 regressions.
    - Revert-to-prove FAIL and PASS outputs are recorded.
    - The commit holds exactly the two files.
  </done>
</task>

<task type="auto" tdd="true">
  <name>T2: CLV bookkeeping, buyer close bounded by send time + 300 s; pre-9adde04e NCAAB closes out of CLV pools</name>
  <files>src/model_prediction/portfolio/auto_buyer_ledger.py, tests/test_auto_buyer_clv.py, src/model_prediction/clv_exclusions.py, src/model_prediction/dashboard/status.py, src/model_prediction/dashboard/evidence.py, src/model_prediction/dashboard/picks.py, src/model_prediction/ledger.py, tests/test_clv_exclusions.py</files>
  <precondition>runs.db shows no 'started' row before the first src/ edit. None of these files carries another session's edits (check with `git status --short` on each; if one became dirty, stage by blob as in T3).</precondition>
  <read_first>
    - src/model_prediction/portfolio/auto_buyer_ledger.py lines 106-165 (passthrough fields, fee helpers), 525-535 (exec_utc), 2131-2230 (`_resolve_closing_probability_for_auto_buyer`), 2360-2400, 2590-2615, 3028-3052
    - src/model_prediction/portfolio/auto_buyer_report.py lines 1-22 and 139-157 (`_buy_anchor`), :53
    - tests/test_auto_buyer_clv.py (whole file: `_write_quotes`, `_settle_one_buy`, the 9adde04e tests)
    - src/model_prediction/dashboard/status.py lines 360-430 (`_clv_summary`), src/model_prediction/dashboard/picks.py lines 175-215 (projected columns incl. league, model_version, settled_at_utc, probability_clv) and 540-590, src/model_prediction/dashboard/evidence.py lines 534-560 and 640-672 and 805-866, src/model_prediction/ledger.py lines 2047-2062 and 2276-2305
  </read_first>
  <behavior>
    - (a) A buy has pass start 18:30 (`executed_at_utc`), `submitted_at_utc` 18:40:00 and tip 19:00, with quotes at 18:34 (after pass start, before the send) and 18:42 (under 300 s after the send). It settles with no `closing_price` and `probability_clv` "".
    - (a) The same buy plus a quote at 18:50 settles with `closing_price` equal to the 18:50 quote.
    - (a) An NCAAB buy with no `submitted_at_utc` and a quote at 18:55 settles with no close (fail closed). The same NBA buy keeps today's behaviour (close resolved, no bound).
    - (a) `auto_buyer_ledger.CLV_CLOSE_MIN_SECONDS_AFTER_SEND == auto_buyer_report.INDEPENDENT_CLOSE_SECONDS`.
    - (a) The existing tests keep their meaning: `_settle_one_buy` now also stamps `submitted_at_utc` equal to the fill time 18:40, and the 18:55 close stays 0.56.
    - (b) `is_pre_fix_ncaab_close` cases:
      - True: league 'NCAAB', settled 2026-11-20T12:00Z, `probability_clv` '+0.010000'.
      - False: the same row settled 2026-11-21T21:53Z; league NBA; NCAAB with no stored close; `settled_at_utc` missing or unparseable.
      - True: no league but `model_version` 'ncaab-total-v6'.
    - (b) `_clv_summary`: `model_prediction.dashboard.picks.read_flat_picks` is monkeypatched to return two rows in the dashboard reader's shape (league, model_version, settled_at_utc, probability_clv, market_implied_probability, event_start_utc), one pre-cutoff NCAAB and one post-cutoff NCAAB. The summary must report count 1.
  </behavior>
  <action>
**(a) Buyer close bound** (per UWM-T2a), in src/model_prediction/portfolio/auto_buyer_ledger.py.

1. Constant. Next to `TAKER_FEE_COEFFICIENT`, add `CLV_CLOSE_MIN_SECONDS_AFTER_SEND = 300.0`. Comment why:
   - The buy cycle refreshes snapshots after its pass-start stamp and before posting. On 2026-11-25, 12 of 24 live closes were observed 66-306 s before the fill, for example 975491ee89d246ee: pass 15:53:03, close 15:53:07, fill 15:54:13.
   - A close inside 300 s of the send is the cycle's own capture. This is the same window as auto_buyer_report's `INDEPENDENT_CLOSE_SECONDS`, which a test pins.
   - Define it here rather than importing the report. The ledger must not import the report module.

2. Helper. Add `_clv_close_bound_utc(row: dict[str, Any]) -> str | None` that mirrors `auto_buyer_report._buy_anchor`'s first source:
   - Parse `row["submitted_at_utc"]` with `parse_utc`. Return None when it is missing or unparseable: no send time means no close, the same fail-closed rule the resolver already applies to a missing decision time.
   - Floor the anchor at a parseable `quote_observed_at_utc` that is later than it.
   - Return `iso_utc(anchor + timedelta(seconds=CLV_CLOSE_MIN_SECONDS_AFTER_SEND))`.
   - Do not fall back to `executed_at_utc` (the pass start). auto_buyer_report never counts the pass start as independent either. Every live and paper order since the stamp carries `submitted_at_utc` (auto_executor.py:4377, :4450).

3. Call sites. At the three close-resolution sites (void/zero-share block ~:2391, re-verify-settled block ~:2607, fresh-settle block ~:3045), pass `decided_at_utc=_clv_close_bound_utc(r)` in place of the row's executed time.
   - Update the `_resolve_closing_probability_for_auto_buyer` docstring: `decided_at_utc` is the send-time bound, and the reason is the pass-start finding above.
   - The bound applies only to `CLOSE_AFTER_DECISION_SPORTS` (NCAAB/NCAAF). Other sports ignore it, as today.
   - Do not change the guard conditions around the sites (`if not probability_clv or == "0.0"`). Do not add any backfill, migration or rewrite of existing rows (no ledger mutation). PnL, result and fee code stay byte-identical.

4. Tests in tests/test_auto_buyer_clv.py:
   - Extend `_settle_one_buy` with keyword params `executed_at_utc` (default the current value) and `submitted_at_utc` (default "2026-11-08T18:40:00Z").
   - Add the `<behavior>` (a) tests:
     - `test_buyer_close_before_send_window_is_never_the_close`
     - `test_buyer_close_after_send_window_is_the_last_pre_tip_quote`
     - `test_ncaab_buyer_close_without_send_time_fails_closed`
     - `test_nba_buyer_close_unbounded_without_send_time`
     - `test_close_window_matches_report_independence_window`

5. Revert-to-prove. Temporarily make the fresh-settle site pass the row's executed time again (Edit). `test_buyer_close_before_send_window_is_never_the_close` must FAIL. Restore, and it must PASS.

**(b) CLV pool exclusion** (per UWM-T2b). No ledger mutation. Pools skip rows by predicate.

1. Module. Create src/model_prediction/clv_exclusions.py with:
   - `NCAAB_PRE_CLOSE_FIX_CUTOFF_UTC = "2026-11-21T21:52:00Z"`. Comment why: commit 9adde04e, 2026-11-21T21:52:38Z, made NCAAB/NCAAF closes observe strictly after the decision. Closes stored before it are mostly the decision's own price (302 of 344 audited flat rows had close == entry, WP4 MED-2). The rows are never rewritten; the pools skip them.
   - `is_pre_fix_ncaab_close(row: Mapping[str, Any]) -> bool`:
     - Sport is NCAAB if `sport` or `league` casefolds to "ncaab", else if `model_id` or `model_version` starts with "ncaab-".
     - `settled_at_utc` must parse via `domain.parse_utc` to a time before the cutoff. Missing or unparseable means False.
     - The row must carry a stored close: `probability_clv` or `closing_implied_probability` not in (None, "").
   - Tier-agnostic: at HEAD all 415 matching rows are flat, and the dashboard rows carry no tier column.

2. Required sites. Apply the predicate at each of these, so a matching row contributes no CLV value (all other metrics for the row unchanged):
   - `dashboard/status.py::_clv_summary`: skip the row before both CLV branches (~:372).
   - `dashboard/evidence.py::_version_ledger_evidence`: the `clv_values` comprehension (~:554).
   - The `dashboard/picks.py` clv comprehension at ~:581, inside the per-group stats function that starts ~:451.
   - `ledger.py::MultiSportPickLedger.report`: both `clv` and `research_clv` (~:2059-2060).
   - `ledger.py` `_evaluation_metrics`: the clv list (~:2302).

3. Conditional sites. Trace where each one's rows come from: `dashboard/evidence.py::_model_evidence_from_rows` (~:826, fed by the model-ledger xlsx at ~:860), `model_ledger.py::compute_model_evidence` (~:964) and `cli/commands.py::_summary` (~:774).
   - Apply the predicate only where the source can hold NCAAB rows settled before the cutoff with a close. For the model ledger, check its directory for an NCAAB ledger file.
   - Record the decision and the evidence per site in the SUMMARY.
   - If you apply it at a conditional site, add that file to this task's commit.

4. Real-data baseline (read-only). Count with `sqlite3` `mode=ro` on `E:/model-prediction-runtime/ledgers/ledgers.db`: NCAAB rows with `settled_at_utc < '2026-11-21T21:52'` and a non-empty `json_extract(decision_payload_json,'$.probability_clv')`, grouped by `ledger_tier` and `model_id`.
   - Expect about 415 (272 / 16 / 127, flat only).
   - Record the numbers and state the gap to the audit's 344 (the subset the current rule would reject; not separable without re-deriving closes). Do not tune the predicate.

5. Tests. tests/test_clv_exclusions.py holds the `<behavior>` (b) predicate cases and the `_clv_summary` reader-shape test. Revert-to-prove: make the predicate return False by Edit; the `_clv_summary` test must FAIL. Restore, and it must PASS.

**Commit.** `git add` exactly the T2 files (plus any conditional-site file you changed), then `git commit -m "fix(clv): buyer close bounded by send time + 300 s; pre-9adde04e NCAAB closes out of CLV pools"`.
  </action>
  <verify>
    <automated>ruff check src/model_prediction/portfolio/auto_buyer_ledger.py src/model_prediction/clv_exclusions.py src/model_prediction/dashboard/status.py src/model_prediction/dashboard/evidence.py src/model_prediction/dashboard/picks.py src/model_prediction/ledger.py tests/test_auto_buyer_clv.py tests/test_clv_exclusions.py</automated>
    <automated>env -u MODEL_PREDICTION_RUNTIME_ROOT -u MODEL_PREDICTION_LEDGER_AUTHORITY python -m pytest tests/test_auto_buyer_clv.py tests/test_clv_exclusions.py tests/test_dashboard_clv_and_capture.py tests/test_auto_buyer_report.py tests/test_ncaab_settlement_clv.py tests/test_auto_buyer_ncaab_settle.py -o addopts= -q -p no:cacheprovider</automated>
    <automated>grep -c 'decided_at_utc=r.get("executed_at_utc")' src/model_prediction/portfolio/auto_buyer_ledger.py   [HEAD=3 EXPECT==0]</automated>
    <automated>grep -c 'decided_at_utc=_clv_close_bound_utc(r)' src/model_prediction/portfolio/auto_buyer_ledger.py   [HEAD=0 EXPECT==3]</automated>
    <automated>grep -rl 'is_pre_fix_ncaab_close' src/model_prediction/dashboard/status.py src/model_prediction/dashboard/evidence.py src/model_prediction/dashboard/picks.py src/model_prediction/ledger.py | wc -l   [HEAD=0 EXPECT==4]</automated>
  </verify>
  <done>
    - Buyer closes inside the 300 s send window or before the send are never recorded for NCAAB/NCAAF, and a row with no send time gets no close.
    - Other sports and PnL are unchanged, and no existing row is rewritten.
    - Pre-cutoff NCAAB closes are skipped by the five required pools.
    - The conditional sites are decided with evidence, and the real-data count is recorded next to the 344.
    - Revert-to-prove is recorded for both halves, and one commit holds only T2 files.
  </done>
</task>

<task type="auto" tdd="true">
  <name>T3: Cohort engine gate for v7 ids (fail closed, named reason) + visible v7 to v6 fallback count</name>
  <files>src/model_prediction/portfolio/cohort_engine_guard.py, src/model_prediction/portfolio/auto_executor.py, src/model_prediction/portfolio/auto_buyer_report.py, src/model_prediction/models/ncaab_spread_v6.py, src/model_prediction/models/ncaab_v7_serving.py, src/model_prediction/college_basketball_forward.py, tests/test_auto_buyer_cohorts.py, tests/test_auto_buyer_report.py, tests/test_ncaab_v7_serving.py, tests/test_college_basketball_forward.py</files>
  <precondition>runs.db shows no 'started' row before the first src/ edit; T1 is committed (both tasks edit college_basketball_forward.py).</precondition>
  <read_first>
    - src/model_prediction/portfolio/auto_executor.py lines 580-675 (result dataclass counters, `_load_pick_input_flags`), 837-898 (`_row_in_cohort`, `_match_cohort`), 2224-2312 (`_merge_results`, paper/twin split), 3566-3720 (`evaluate_and_execute` up to the status filter and `cohort_matched`)
    - src/model_prediction/portfolio/auto_buyer_tracking.py lines 330-410 (`_rejection_counters`, `CohortSkipRecorder`)
    - src/model_prediction/portfolio/auto_buyer_report.py lines 179-242 (`_match_cohort`, `_pick_context`) and 329-350 (`_base_rows`)
    - src/model_prediction/models/ncaab_spread_v6.py lines 426-480 and 575-620; src/model_prediction/models/ncaab_v7_serving.py lines 200-256; src/model_prediction/models/ncaab_v7_multiseason.py lines 257-290
    - src/model_prediction/college_basketball_forward.py lines 580-660 and 805-860; src/model_prediction/calibration_pipeline.py lines 43-83 (`_row_margin_engine`, the existing reader of this tag)
    - tests/test_auto_buyer_cohorts.py lines 1-140 (fixtures, the `_load_pick_input_flags` stub at ~:137), tests/test_ncaab_v7_serving.py lines 160-220
  </read_first>
  <behavior>
    - `margin_engine_refusal('ncaab-spread-v7', 'p1', {'p1': ['v7']})` is None, and so is `{'p1': ['v7', 'v7']}`. It refuses in these cases, returning the reason shown:
      - `{'p1': ['v6']}` -> "margin_engine_v6";
      - `{'p1': ['v7', 'v6']}` -> "margin_engine_v6" (any copy disagreeing wins);
      - `{'p1': ['v7', '']}` -> "margin_engine_missing" (an untagged copy refuses too);
      - `{}` -> "margin_engine_missing";
      - `None` -> "margin_engine_unreadable".
    - For 'ncaab-total-v6' and 'nba-anchor-v10' it is always None, whatever the engines.
    - At HEAD every v7/v7m row is flat-only, so a dual-tier copy has never been observed. If a future Main writer drops the tag, the row refuses (fail closed). Name this as a watch item in the SUMMARY.
    - `load_pick_margin_engines` on a temp SQLite with `ledger_records(pick_id, feature_payload_json)`:
      - A row tagged v7 gives ['v7'].
      - An untagged row gives [''].
      - A bad-JSON row gives [''].
      - A missing DB file gives None.
    - In `evaluate_and_execute` with a paper cohort for ncaab-spread-v7 spread [0.05, 0.12), an open in-window row whose stubbed engines are ['v6'] (or which has no entry) is not bought, `result.rejected_margin_engine == 1`, and `result.cohort_skips` names rejected_margin_engine. The same row with ['v7'] is bought.
    - `auto_buyer_report._match_cohort` returns None for a ncaab-spread-v7 row whose `margin_engine` is 'v6' or None, and returns the cohort when it is 'v7'.
    - A v7-configured `NCAABSpreadModelV6` whose `v7_serving.margins` raises:
      - serves every prediction with `feature_basis["margin_engine"] == "v6"`;
      - sets `last_margin_engine_summary` with configured_engine 'v7', v7_served 0, v6_served_d1_vs_d1 equal to the D1-vs-D1 count by `team_priors`, and a non-empty `slate_fallback`.
    - With v7 serving all games, `slate_fallback` is None and v6_served_d1_vs_d1 is 0.
    - The existing pins `test_missing_archive_falls_back_to_v6_with_warning` and `test_unknown_engine_value_serves_v6` still pass unchanged.
  </behavior>
  <action>
**(a) Cohort engine gate** (per UWM-T3a).

1. Module. Create src/model_prediction/portfolio/cohort_engine_guard.py to keep auto_executor hunks minimal:
   - `ENGINE_TAGGED_COHORT_MODELS: dict[str, str] = {"ncaab-spread-v7": "v7", "ncaab-moneyline-v7m": "v7"}`. Comment why: `models/ncaab_spread_v6.py::_v7_margins` serves v6 numbers under the v7 id when v7 raises or skips a game, and the per-game `features.margin_engine` tag is the only trace (audit WP7 MED-1).
   - `required_margin_engine(model_id: str) -> str | None`.
   - `load_pick_margin_engines(pick_ids: list[str], ledgers_db: Path) -> dict[str, list[str]] | None`:
     - Read-only `mode=ro` SQLite, chunks of 500 like `_load_pick_input_flags`.
     - Read `feature_payload_json`. Parse with `json.loads` in Python, not SQL `json_extract`, so one malformed row cannot fail the query.
     - Return `$.features.margin_engine` stripped and lowercased, with '' for untagged or bad JSON, one entry per ledger copy (Main and Flat share a pick_id).
     - Return None when the file is missing or sqlite3.Error is raised. Fail closed: the caller refuses.
   - `margin_engine_refusal(model_id: str, pick_id: str, engines: dict[str, list[str]] | None) -> str | None`. Return None for models outside the map. Otherwise return, in order:
     - "margin_engine_unreadable" when `engines` is None;
     - "margin_engine_missing" when there is no entry or every tag is '';
     - "margin_engine_missing" when any copy's tag is '' (checked before mismatches);
     - f"margin_engine_{tag}" for the first non-empty copy tag that differs from the required one;
     - else None.

2. auto_executor.py. It carries the other session's hunks, so follow this order:
   - FIRST save `git diff HEAD -- src/model_prediction/portfolio/auto_executor.py > $SCRATCH/ae_other.patch` and `cp src/model_prediction/portfolio/auto_executor.py $SCRATCH/ae_pre.py`.
   - Then make exactly four small edits, all far from the other session's hunks:
     - An import line: `from .cohort_engine_guard import ENGINE_TAGGED_COHORT_MODELS, load_pick_margin_engines as _load_pick_margin_engines, margin_engine_refusal`. The alias makes tests monkeypatch `auto_executor._load_pick_margin_engines`.
     - A counter `rejected_margin_engine: int = 0` on the result dataclass (next to `rejected_live_calibration`, ~:596), with a one-line comment.
     - In `evaluate_and_execute`, next to `input_flags = _load_pick_input_flags(open_pick_ids)` (~:3692), the load: `margin_engines = _load_pick_margin_engines(open_pick_ids, _paths.ledgers_db)` only when some `self.config.cohorts` entry has a model in `ENGINE_TAGGED_COHORT_MODELS`, else `{}`. The condition keeps passes without such cohorts (and their tests) off SQLite.
     - The gate right after `if cohort is not None: result.cohort_matched += 1` (~:3717-3718): when `cohort is not None` and `margin_engine_refusal(cohort.model_id, pick_id, margin_engines)` returns a reason, increment `result.rejected_margin_engine`, log it at warning with pick id and reason, and `continue`.
   - Put the gate in the buy loop, NOT in `_row_in_cohort`. The skip recorder only names reasons for rows that matched a cohort, and a row dropped from membership would silently fall through to the legacy NCAAB-disabled gate with no named reason. The CohortSkipRecorder picks up the new `rejected_*` counter automatically, and `_merge_results` sums it.

3. Report parity in auto_buyer_report.py:
   - In `_pick_context`, add `"margin_engine": features.get("margin_engine")` to each found entry. `features` is already parsed there from the decision payload snapshot.
   - Give `_match_cohort` a keyword `margin_engine: str | None = None`. It returns None when `required_margin_engine(model_id)` is set and differs from a stripped, lowercased `margin_engine`.
   - `_base_rows` passes `pick.get("margin_engine")`.
   - Leave the stored-label override in `_base_rows` alone: an order placed under a cohort keeps its label.

4. Tests:
   - tests/test_auto_buyer_cohorts.py: unit tests for the guard functions and the `evaluate_and_execute` refusal and acceptance, using its existing fixtures and monkeypatching `auto_executor._load_pick_margin_engines`.
   - tests/test_auto_buyer_report.py: the parity tests.
   - Then run every clean test file that drives v7-id cohorts through `evaluate_and_execute`: tests/test_auto_buyer_cohorts.py, tests/test_auto_buyer_report.py, tests/test_auto_buyer_drawdown.py, tests/test_auto_buyer_live_fixes.py, tests/test_auto_buyer_resting_lifecycle.py, tests/test_live_order_safety.py and tests/test_auto_buyer_input_gate.py.
   - Where one fails only because its tmp setup has no tagged ledger, add a monkeypatch of `auto_executor._load_pick_margin_engines` to a stub returning ['v7'] for every requested id. Put it next to that file's existing `_load_pick_input_flags` / `_load_pick_calibration_fields` stub. That supplies the input the new gate needs; it does not weaken a test. Add any such file to the commit.
   - tests/test_auto_buyer_report.py builds its own `ledgers.db` fixture through `_pick_context`. If its v7 rows lose their cohort label there, add the `features.margin_engine` 'v7' tag to that fixture's `model_input_snapshot_json` rather than stubbing anything.
   - Test-scope note (a named deviation from "touched tests only"): the gate changes behaviour for every file that drives a v7-id cohort through `evaluate_and_execute`. So this task runs those files even where it does not edit them. It still never runs the full suite.
   - Run the other session's dirty test files (tests/test_ncaab_auto_buyer_paper_trial.py, tests/test_auto_polymarket_buyer.py, tests/test_auto_buyer_worker_pair.py) to confirm they still pass. The NCAAB paper trial uses the whitelist path (`paper_ncaab_spread_v6_trial`), not cohorts, so it should be unaffected. If any fails, STOP and report it; do not edit it.

5. Real-ledger smoke (read-only):
   - Call `load_pick_margin_engines` on 5 recent open or settled `ncaab-spread-v7` pick ids and 5 `ncaab-moneyline-v7m` ids from `E:/model-prediction-runtime/ledgers/ledgers.db`.
   - Every entry must be ['v7'] (or two v7 copies), and the refusal must be None for each.
   - Record the output.

**(b) Visible fallback** (per UWM-T3b). The serving engine and the fallback behaviour are unchanged; only labelling and visibility change.

1. In models/ncaab_spread_v6.py `_v7_margins`:
   - Record why v7 did not serve on the instance, `self._last_v7_fallback`:
     - None when engine is v6;
     - None when v7 returned normally;
     - "unrecognised_engine:<value>" on the unknown-engine branch;
     - "v7_error:<ExceptionClassName>: <message>" in the except branch.
   - Reset it at the top of each call.
   - Keep the existing warnings, return values and docstring promise, and append one sentence to the docstring: the reason and per-game counts are exposed as `last_margin_engine_summary`.

2. In `predict_spreads`:
   - After the per-game loop, set `self.last_margin_engine_summary` to a plain dict with these keys:
     - `configured_engine`: the lowercased `margin_engine`, default "v6";
     - `games`;
     - `v7_served`;
     - `v6_served`;
     - `v6_served_d1_vs_d1`: games where both teams are in `self.team_priors`, the v6 D1 map the forecast's non-D1 decline uses (college_basketball_forward.py:665), and v7 did not serve;
     - `slate_fallback`: the recorded reason.
   - Do NOT add any key to `feature_basis` or change any prediction value. `tests/test_ncaab_v7_serving.py::_run` compares whole outputs against plain v6, and the per-game tag at :617 is already truthful.
   - Check how `predict_games` calls `predict_spreads`. If it is called more than once per slate, the last call's summary must still describe the full slate; say which in the SUMMARY.

3. In college_basketball_forward.py `forecast_ncaab_sport`:
   - Right after `predictions = spread_model.predict_games(...)` (~:810), read `getattr(spread_model, "last_margin_engine_summary", None)` into `result["margin_engine"]`.
   - When `configured_engine == "v7"` and (`v6_served_d1_vs_d1 > 0` or `slate_fallback`), log at ERROR via `_logger` with the count, the reason and the spread model id.
   - Do not append to `result["errors"]`: that flips the sport status and could change the daily exit path, which is beyond visibility.
   - Put the alarm condition in a small pure helper `_v7_fallback_count(summary) -> int`, so it is unit-testable. Add a test for it in tests/test_college_basketball_forward.py, and add that file to the commit.
   - The visible sink is `data/logs/daily_<date>.log`: it already carries the printed daily report (`step2_3_forecast_and_log`, 33 hits on 2026-11-26) and WARNING lines.
   - Confirm with `grep -c step2_3_forecast_and_log` on the newest one.
   - Also check whether that log carries ERROR lines from `model_prediction.*` loggers: grep it for an existing logger name together with ERROR or WARNING, and note the format.
   - Name the sink and the log-line format in the SUMMARY.

4. Tests in tests/test_ncaab_v7_serving.py, per `<behavior>`: a raising fake `v7_serving` gives all-'v6' tags plus the summary counts, and a full-serving fake gives no fallback. Revert-to-prove for (b): drop the summary assignment by Edit; the new summary test must FAIL. Restore, and it must PASS.

**(c) Season-rollover guard** (per UWM-T3c), only if tiny and safe.
- In models/ncaab_v7_serving.py `NCAABV7Serving.margins`, after `history = self.merged_history(...)`, compute `season_now = self._model.current_season(history, parse_utc(clean[0].event_start_utc))`. This is the same input `components()` uses (ncaab_v7_multiseason.py: `start = parse_utc(upcoming[0].event_start_utc)`).
- When `self._model.asof_map` is true and `season_now` is not in `self._model.tier_by_season`, raise ValueError naming the season and the map's range.
- The raise is caught by `_v7_margins`, so the slate falls back to v6, now counted by (b).
- Do NOT put the guard in `ncaab_v7_multiseason._install_maps`: research replays call it for seasons outside the map.
- Implement it only if the test needs no real archive load. Build the instance via `object.__new__(NCAABV7Serving)` with a SimpleNamespace `archive` (games=[]) and `_model` (asof_map=True, tier_by_season={2027: {}}, current_season returning 2028). Otherwise skip (c) and list it as deferred in the SUMMARY with the reason.

**Revert-to-prove for (a).** Make `margin_engine_refusal` return None by Edit. The `evaluate_and_execute` refusal test must FAIL. Restore, and it must PASS.

**Staging auto_executor.py by blob** (the other session's hunks stay unstaged). The index holds LF and the working copy CRLF (`core.autocrlf=true`, `git ls-files --eol` shows `i/lf w/crlf`), and `git diff` emits LF. So strip the CRs before patching and hash with `--path` so the clean filter applies.

This exact method was dry-run at planning time: an LF copy of the working file minus the other session's patch hashed to the HEAD blob f5986a64.

1. Sanity check before your edits (optional if already done): `tr -d '\r' < src/model_prediction/portfolio/auto_executor.py > $SCRATCH/ae_check.py && patch -R $SCRATCH/ae_check.py $SCRATCH/ae_other.patch && git hash-object --path=src/model_prediction/portfolio/auto_executor.py $SCRATCH/ae_check.py` must equal `git rev-parse HEAD:src/model_prediction/portfolio/auto_executor.py`.
2. After your edits: `tr -d '\r' < src/model_prediction/portfolio/auto_executor.py > $SCRATCH/ae_staged.py`, then `patch -R $SCRATCH/ae_staged.py $SCRATCH/ae_other.patch`. It must apply cleanly. If it does not, STOP: the other session changed the file meanwhile. Re-diff against `$SCRATCH/ae_pre.py` and report.
3. `BLOB=$(git hash-object -w --path=src/model_prediction/portfolio/auto_executor.py $SCRATCH/ae_staged.py)`, then `git update-index --cacheinfo 100644,$BLOB,src/model_prediction/portfolio/auto_executor.py`.
4. Confirm two things:
   - `git diff --cached -- src/model_prediction/portfolio/auto_executor.py` shows only your four edits. If every line differs, the line endings went wrong; restage from step 2.
   - `git diff -- src/model_prediction/portfolio/auto_executor.py` shows only the other session's hunks.

**Stage the rest and commit.** `git add` the other T3 files by explicit path (including any clean test file you stubbed), then `git commit -m "fix(auto-buyer): v7-id cohorts require margin_engine v7 (fail closed); count v7 to v6 fallbacks"`.

**Verify the commit standalone in a detached worktree:**
- `git worktree add --detach $SCRATCH/wt HEAD`
- From `$SCRATCH/wt`: `env -u MODEL_PREDICTION_RUNTIME_ROOT -u MODEL_PREDICTION_LEDGER_AUTHORITY PYTHONPATH=$SCRATCH/wt/src python -m pytest tests/test_auto_buyer_cohorts.py tests/test_auto_buyer_report.py tests/test_ncaab_v7_serving.py -o addopts= -q -p no:cacheprovider`
- `git worktree remove --force $SCRATCH/wt`

Record the result. If a test there fails only because it needs untracked files under `data/` that a worktree lacks (`data/` is ignored operational output), note which test and why. In that case rely on the main-tree run plus the `git diff --cached` check above, rather than copying data into the worktree.
  </action>
  <verify>
    <automated>ruff check src/model_prediction/portfolio/cohort_engine_guard.py src/model_prediction/portfolio/auto_executor.py src/model_prediction/portfolio/auto_buyer_report.py src/model_prediction/models/ncaab_spread_v6.py src/model_prediction/models/ncaab_v7_serving.py src/model_prediction/college_basketball_forward.py tests/test_auto_buyer_cohorts.py tests/test_auto_buyer_report.py tests/test_ncaab_v7_serving.py tests/test_college_basketball_forward.py</automated>
    <automated>env -u MODEL_PREDICTION_RUNTIME_ROOT -u MODEL_PREDICTION_LEDGER_AUTHORITY python -m pytest tests/test_auto_buyer_cohorts.py tests/test_auto_buyer_report.py tests/test_ncaab_v7_serving.py tests/test_college_basketball_forward.py tests/test_auto_buyer_drawdown.py tests/test_auto_buyer_live_fixes.py tests/test_auto_buyer_resting_lifecycle.py tests/test_live_order_safety.py tests/test_auto_buyer_input_gate.py tests/test_ncaab_auto_buyer_paper_trial.py tests/test_auto_polymarket_buyer.py tests/test_auto_buyer_worker_pair.py -o addopts= -q -p no:cacheprovider</automated>
    <automated>grep -c 'rejected_margin_engine' src/model_prediction/portfolio/auto_executor.py   [HEAD=0 EXPECT>=2]</automated>
    <automated>grep -c 'last_margin_engine_summary' src/model_prediction/models/ncaab_spread_v6.py   [HEAD=0 EXPECT>=1]</automated>
    <automated>git show HEAD -- src/model_prediction/portfolio/auto_executor.py > $SCRATCH/t3_commit.diff && grep -c '^+        "ncaaf",' $SCRATCH/t3_commit.diff   (after the T3 commit; prints 0, grep exits 1) [EXPECT==0: the other session's hunk was not committed]</automated>
    <automated>git diff -- src/model_prediction/portfolio/auto_executor.py > $SCRATCH/t3_unstaged.diff && grep -c '^+        "ncaaf",' $SCRATCH/t3_unstaged.diff   [HEAD=1 EXPECT==1: it is still an unstaged working-tree edit]</automated>
  </verify>
  <done>
    - v7-id cohort rows without a v7 engine tag are refused with `rejected_margin_engine` in the skip record. Real ledger rows pass the gate.
    - Report labelling matches the gate.
    - A v7 to v6 fallback is counted on the forecast result and logged at ERROR into the daily log.
    - The rollover guard is implemented with a test, or deferred with a reason.
    - All listed test files pass, including the other session's three.
    - The commit holds only T3 hunks, verified in a detached worktree, and the other session's auto_executor hunks remain unstaged in the working tree.
  </done>
</task>

<task type="auto" tdd="true">
  <name>T4: Read-only first-sighting, fee-netted NCAAB edge-bucket report</name>
  <files>src/model_prediction/ncaab_first_sighting_report.py, tests/test_ncaab_first_sighting_report.py</files>
  <read_first>
    - src/model_prediction/nba_v10_forward_report.py lines 1-50 and 208-236 (read-only report module and `mode=ro` connection pattern)
    - src/model_prediction/portfolio/auto_buyer_report.py lines 950-972 (`RuntimePaths.resolve()` + ledgers_db pattern)
    - src/model_prediction/pricing.py lines 1-80 (`grade_pick` signature) and src/model_prediction/domain.py `MarketType` (~:99) / `PickResult` (~:121)
    - src/model_prediction/portfolio/auto_buyer_ledger.py lines 144-165 (`taker_fee_per_share`, TAKER_FEE_COEFFICIENT 0.07)
  </read_first>
  <behavior>
    Pure `bucket_report(rows)` over dict rows with these keys: model_id, market_type, selection, line, edge, ask, status, created_at_utc, event_id, provenance, pick_id, away_score, home_score. Scores are present only on settled rows.
    - First sighting: a key (model, event, market, selection) is seen as a superseded BBO row at 10:00 (edge 0.06, ask 0.50, line -3.5) and re-priced as a settled BBO row at 12:00 (edge 0.13, line -4.5). It is counted once, in the 5-8% bucket, graded at line -3.5 from the event's scores.
    - Bucket edges are [0, 0.05), [0.05, 0.08), [0.08, 0.12), [0.12, inf). Edge 0.05 lands in 5-8%, and edge 0.12 in 12%+.
    - A key whose rows are all provenance '' or 'indicative_slate' is not bucketed. It is counted under `unbucketed_first_sightings` by that provenance, per model.
    - Every key on an event that has any archived NCAAB row, of any model id, is excluded and counted in `excluded_collision_keys`.
    - ncaab-spread-v7 rows with market_type 'moneyline', or created before 2026-11-21, are out of scope.
    - Stats per (model, bucket) over graded win/loss first sightings:
      - n, wins, losses;
      - pushes and pending (no scores, or conflicting scores across the event's settled rows), counted separately;
      - hit_rate, mean_ask;
      - z = (wins - sum(ask)) / sqrt(sum(ask * (1 - ask))), None when the denominator is 0;
      - roi_net = mean of (win / (ask + fee) - 1), with fee = 0.07 * ask * (1 - ask), a flat $1 stake;
      - roi_gross, the same with fee 0.
    - Worked check: two wins at ask 0.50 and one loss at ask 0.60 give z = (2 - 1.6) / sqrt(0.25 + 0.25 + 0.24), and roi_net = ((1/0.5175 - 1) * 2 - 1) / 3.
    - `render_markdown(report)` shows prices as percent with one decimal (or cents) and never American odds. A test asserts the rendered text contains "%" and does not contain the word "odds" (case-insensitive).
  </behavior>
  <action>
**Module.** Create src/model_prediction/ncaab_first_sighting_report.py (per UWM-T4), following nba_v10_forward_report's style: module docstring, `from __future__ import annotations`, type hints, `_logger`.

**Constants:**
- `SCOPES = (("ncaab-spread-v7", "spread", "2026-11-21T00:00:00Z"), ("ncaab-total-v6", "total", None), ("ncaab-moneyline-v7m", "moneyline", None))`. Comment: spread v7 is judged only on its own id from 2026-11-21 on (operator decision, memory `feedback_spread-v7-scope-v7-id-only`).
- `BUCKETS` with labels "<5%", "5-8%", "8-12%", "12%+".
- `BBO_PROVENANCE = "archived_two_sided_bbo"`.
- Import `taker_fee_per_share` from `.portfolio.auto_buyer_ledger`. Do not re-implement the 0.07 fee.

**`load_rows(ledgers_db: Path) -> list[dict]`** (read-only `mode=ro` URI connection only, never a write):
- Select flat-tier rows of the three model ids: pick_id, model_id, market_type, selection, line, edge, market_probability AS ask, status, created_at_utc, event_id, and `json_extract(decision_payload_json, '$.market_quote_provenance')` AS provenance.
- Use flat only. Main copies share pick_ids and are a gated subset, so counting both would double-count; state this in the docstring.
- Also select the event scores: `json_extract(decision_payload_json, '$.away_score')` / `'$.home_score'` from status 'settled' NCAAB rows of any model and tier.
- Also select the set of event_ids that have any status 'archived' NCAAB row (the collision archive, e.g. the 30 UConn/UMass/Rutgers rows of 2026-11-18).
- Attach scores to rows by event_id.
- Mark an event conflicting when its settled rows disagree on scores: those keys go to `pending`, with a separate `conflicting_score_events` count.

**`bucket_report(rows, archived_event_ids) -> dict`** is pure:
- Apply the scope filters.
- Exclude archived events.
- Per key, pick the earliest BBO row by (parse_utc(created_at_utc), pick_id), counting all statuses, superseded included.
- Grade it with `pricing.grade_pick(MarketType(market_type), selection, line, away, home, league="ncaab")` at its own line. Check the MarketType values and grade_pick's league argument by reading pricing.py, and adapt the call to the real signature.
- Compute the per-bucket stats from `<behavior>`.
- Count non-BBO first sightings by provenance ('' shown as "(blank)").
- Also compute a self-check: regrade every settled BBO row at its own line and compare with its stored result. Report `regrade_agreement: {checked, agree}`, so a grading-convention mistake is visible in the output.

**`render_markdown(report) -> str`:** one table per model, with columns bucket, W-L, hit rate, mean ask, z, ROI net, ROI gross. Below the tables, list the counts: unbucketed by provenance, excluded collision keys, pending, conflicting events and regrade agreement. Use % with one decimal for hit rate, ask and ROI, and two decimals for z.

**`main(argv=None) -> int`** with argparse:
- `--ledgers-db`, default `RuntimePaths.resolve(require_external_runtime=True).ledgers_db`. That fails closed without MODEL_PREDICTION_RUNTIME_ROOT, so the repo `data/` copy or the 4 KB decoy is never read by accident.
- `--out` optional markdown path. Without it, the markdown goes to stdout.
- Always print the resolved DB path and the row count first.
- Add `if __name__ == "__main__": raise SystemExit(main())`, so `python -m model_prediction.ncaab_first_sighting_report` works. That is the same convention as `python -m model_prediction.model_promotion`.
- No CLI parser or main.py change.

**Tests.** tests/test_ncaab_first_sighting_report.py holds a fixture of about 12 rows covering every `<behavior>` line, plus the worked z/ROI numbers (`pytest.approx`) and the rendering check.

**Revert-to-prove.** Make the first-sighting pick take the LATEST row by Edit; the first-sighting test must FAIL. Restore, and it must PASS.

**Real run (read-only):** `python -m model_prediction.ncaab_first_sighting_report --ledgers-db E:/model-prediction-runtime/ledgers/ledgers.db --out $SCRATCH/first_sighting_report.md`.
- Paste the tables into the SUMMARY.
- Confirm `regrade_agreement` is near 100%. Any disagreement must be explained by the known rows (WP4: 53c03c58cbaa4a05 wrong game; a807e0fd33d1421a synthetic score), never hidden.
- Do not write the report into the repo.

**Commit.** `git add src/model_prediction/ncaab_first_sighting_report.py tests/test_ncaab_first_sighting_report.py`, then `git commit -m "feat(ncaab): read-only first-sighting fee-netted edge-bucket report"`.
  </action>
  <verify>
    <automated>ruff check src/model_prediction/ncaab_first_sighting_report.py tests/test_ncaab_first_sighting_report.py && env -u MODEL_PREDICTION_RUNTIME_ROOT -u MODEL_PREDICTION_LEDGER_AUTHORITY python -m pytest tests/test_ncaab_first_sighting_report.py -o addopts= -q -p no:cacheprovider</automated>
    <automated>python -m model_prediction.ncaab_first_sighting_report --ledgers-db E:/model-prediction-runtime/ledgers/ledgers.db --out $SCRATCH/first_sighting_report.md   (exit 0; prints the DB path, row count and regrade agreement)</automated>
  </verify>
  <done>
    - The pure report is tested on a fixture, including first-sighting selection, bucket edges, fee-netted ROI, z, the provenance split and the collision exclusion.
    - The real read-only run produced tables in % only, with regrade agreement reported.
    - The commit holds exactly the two new files.
  </done>
</task>

</tasks>

<threat_model>
## Trust Boundaries

| Boundary | Description |
|----------|-------------|
| Polymarket/ESPN names -> resolver | External school and mascot strings decide which team's history prices a game |
| forecast -> ledger -> buyer | Saved pick rows (edge, engine tag) decide live and paper buys |
| settlement -> CLV records | Snapshot timing decides whether a stored close measures anything |
| report -> operator decision | The bucket report informs model and cohort decisions |

## STRIDE Threat Register

| Threat ID | Category | Component | Severity | Disposition | Mitigation Plan |
|-----------|----------|-----------|----------|-------------|-----------------|
| T-uwm-01 | Spoofing | `_resolve_ncaab_team` | high | mitigate | Mascot-contradiction guard on the three fallback rules, uniqueness on unfiltered lists. Regression tests and a before/after diff over 825 ESPN pairs x 5 dates plus stored Polymarket pairs (T1). |
| T-uwm-02 | Tampering | buyer CLV close (`auto_buyer_ledger`) | medium | mitigate | Close bounded by `submitted_at_utc` + 300 s; no send time means no close; constant pinned to the report window (T2a). |
| T-uwm-03 | Repudiation | CLV pools over pre-fix NCAAB closes | medium | mitigate | `is_pre_fix_ncaab_close` predicate at every flat-fed pool; no ledger mutation; count recorded (T2b). |
| T-uwm-04 | Elevation of Privilege | cohort buy path (real money) | high | mitigate | `margin_engine_refusal` gate in `evaluate_and_execute`; fail closed on a missing tag, a v6 tag or an unreadable ledger; named `rejected_margin_engine`; report parity (T3a). |
| T-uwm-05 | Information Disclosure | silent v7 -> v6 fallback | medium | mitigate | `last_margin_engine_summary` on the forecast result plus an ERROR log line into `data/logs/daily_<date>.log` (T3b). |
| T-uwm-06 | Denial of Service | fail-closed gate when ledgers.db is unreadable | low | accept | Intended: no v7-id cohort buys without proof of the engine; the other cohorts are unaffected. |
| T-uwm-07 | Tampering | report reading the wrong DB (4 KB decoy, repo `data/`) | low | mitigate | `require_external_runtime=True` default; the DB path and row count are printed; `mode=ro` (T4). |
| T-uwm-08 | Tampering | staging another session's hunks / wiping them | high | mitigate | Explicit-path `git add`; blob staging for auto_executor.py; no stash/checkout/restore; detached-worktree verification (T3). |
| T-uwm-SC | Tampering | npm/pip/cargo installs | low | accept | No package installs in this plan; no new dependencies. |
</threat_model>

<verification>
- Every task: ruff clean on touched files; its single-file pytest list passes with MODEL_PREDICTION_* unset; revert-to-prove FAIL and PASS outputs recorded.
- T1: before/after compare shows `regressions 0`.
- T2: grep gates show 0 old-bound call sites and 3 new ones; the real-data pre-fix count is recorded (about 415) beside the audit's 344.
- T3: the cohort refusal is named in `cohort_skips`; the real-ledger smoke shows v7 tags pass; the detached-worktree test run passes; the other session's auto_executor hunks remain unstaged.
- T4: the real read-only run prints tables in % with regrade agreement.
- `git log --oneline -4` shows four commits, each holding only its task's files (`git show --stat` per commit).
</verification>

<success_criteria>
- Lookalike non-D1 schools with a contradicting mascot decline instead of pricing as a D1 school; six D1 teams resolve; no currently-correct ESPN resolution changes.
- New NCAAB/NCAAF buyer closes are independent of the buy (send + 300 s); pre-9adde04e NCAAB closes are out of the CLV pools; no ledger row is rewritten and no PnL changes.
- No ncaab-spread-v7 / ncaab-moneyline-v7m cohort row can be bought unless its ledger copy says v7; a fallback to v6 is counted and logged.
- The operator has a read-only first-sighting, fee-netted bucket report.
</success_criteria>

<output>
Create `.planning/quick/261126-uwm-ncaab-step-0-audit-fixes-resolver-mascot/261126-uwm-SUMMARY.md` when done. It must contain:
- per task: commit hash, files, test output, revert-to-prove FAIL and PASS lines;
- the T1 compare summary and D1-REVIEW lines;
- the T2 pre-fix count (415 vs 344 gap) and the per-site decisions for the conditional sites;
- the T3 real-ledger smoke, the named daily-log sink and the T3c implemented-or-deferred decision;
- the T4 tables;
- the residuals: school-only Chicago with no mascot; plural mascots; calibration_pipeline still routes v6-engine rows labelled ncaab-spread-v7 into the v7 calibrator (out of scope, WP7); top-up close window (DEBUG open item).
</output>
