# Documentation map

**Start at [PROJECT_STATUS.md](PROJECT_STATUS.md): it is the one statement of the current state.** This
page only says where everything else is.

## Current

| Document | Holds |
|---|---|
| [PROJECT_STATUS.md](PROJECT_STATUS.md) | What serves, what buys, what runs, tests collecting, known weaknesses |
| [handoffs/HANDOFF.md](handoffs/HANDOFF.md) | Next actions and operating notes for open work; deleted when done |
| [ROADMAP.md](ROADMAP.md) | Open decisions (section 2), dated waits, engineering still open |
| [research/sealed_tests.md](research/sealed_tests.md) | Every forward or pre-registered test not yet read |

## Rules

| Document | Holds |
|---|---|
| [../CLAUDE.md](../CLAUDE.md) | Working rules and operator directives |
| [AGENTS.md](AGENTS.md) | Short execution rules (parts predate later directives) |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Data flow, validation contract, invariants |
| [PROMOTION_POLICY.md](PROMOTION_POLICY.md) | How a model comes to serve |

## Reference

| Document | Holds |
|---|---|
| [../README.md](../README.md) | Overview and command list |
| [LEDGER_ROUTING.md](LEDGER_ROUTING.md) | Which sport and market goes to which ledger |
| [PRODUCTION.md](PRODUCTION.md) | Production canary and run supervisor |
| [CHAMPION_CHALLENGER.md](CHAMPION_CHALLENGER.md) | Champion and challenger lifecycle |
| [FEATURE_REGISTRY.md](FEATURE_REGISTRY.md) | Features tested and their point-in-time contracts |
| [CFB_PREDICTION_SYSTEM.md](CFB_PREDICTION_SYSTEM.md) | NCAAF system |
| [CFB_V7_2027_GATE.md](CFB_V7_2027_GATE.md) | Pre-registered NCAAF 2027 gate |
| [MLB_OFFSEASON_ROADMAP_2027.md](MLB_OFFSEASON_ROADMAP_2027.md) | MLB offseason plan |
| [POLYMARKET_US_API.md](POLYMARKET_US_API.md) | Exchange API surface |
| [operations/cfbd_snapshots.md](operations/cfbd_snapshots.md) | CFBD snapshot runbook |
| [TESTING_AND_PERFORMANCE.md](TESTING_AND_PERFORMANCE.md) | Test layout and speed |
| [FORECAST_RUNTIME_INTEGRITY.md](FORECAST_RUNTIME_INTEGRITY.md) | Forecast runtime and existing picks |
| [BURN_IN.md](BURN_IN.md), [CHECKLIST.md](CHECKLIST.md) | Older verification checklists |
| [rebuild/](rebuild/) | Shadow rebuild contract (frozen tree) |

## Research (dated; findings of their day)

- [research/](research/): NBA moneyline, shooting swings, star news (2026-11-29); NCAAB afternoon-tip
  pre-registration; [roadmap brainstorm 2026-12-03](research/roadmap_brainstorm_261203.md).
- 12-03 evening: [calibration audit](../outputs/calibration_audit/261203.md),
  [NFL moneyline replay](../outputs/nfl_research/ml_accuracy_261203/REPORT.md),
  [accuracy scorecard](../outputs/accuracy_scorecard/261203.md).
- 12-04 accuracy plan studies (results summarised in [ROADMAP](ROADMAP.md) section 4A; each folder holds its
  pin, numbers and, where a review corrected how to quote it, a `NOTE.md`). NBA:
  [line moneyline](../outputs/nba/ml_line_261204/), [distributions](../outputs/nba/dist_261204/),
  [playoffs and injuries](../outputs/nba/playoffs_261204/), [shadow scorer](../outputs/nba/ml_rule85/),
  [line moneyline forward draft](../outputs/nba/ml_line_fwd/). NCAAB:
  [total level and moneyline](../outputs/ncaab/level_ml_261204/),
  [set-aside candidates and J1 draft](../outputs/ncaab/candidates_261204/),
  [early season](../outputs/ncaab/early_261204/),
  [spread re-read registration](research/ncaab_spread_v7_clean_reread_261204.md). NCAAF:
  [cover chance and margins](../outputs/ncaaf/spread_261204/),
  [total term and ceilings](../outputs/ncaaf/total_261204/),
  [champion comparison and 2027 gate draft](../outputs/ncaaf/champions_261204/).
- 12-21: [NBA joint model study](../outputs/nba/overhaul_261221/) (`nba-joint-v1`; [results](../outputs/nba/overhaul_261221/RESULTS.md), plan, final tables,
  deviation, proposed forward check; main forecast equal to the anchor).
- Reviews: [NBA and others 11-11](MODEL_REVIEW_2026-11-11.md), [NBA v10 plan](NBA_REVIEW_AND_V10_PLAN_2026-11-20.md),
  [NBA v5 refit](NBA_LR_V5_REFIT_2026-11-12.md), [NFL losses](NFL_LOSS_INVESTIGATION_2026-11-12.md),
  [NCAAB losses](NCAAB_LOSS_AUDIT_2026-11-10.md), [NCAAB v6 fixes](NCAAB_V6_REVIEW_FIXES_2026-11-12.md),
  [NCAAB 11-20 review](archive/reports/ncaab_review_2026-11-20/).

## History (not current; kept because code or other documents cite them)

[DEBUG.md](DEBUG.md) (the audit trail, newest first; trust it over older documents),
[MASTER.md](MASTER.md), [HISTORY.md](HISTORY.md), [CHANGELOG.md](CHANGELOG.md),
[CONSOLIDATION.md](CONSOLIDATION.md), [REBUILD_SPRINT_2026-09.md](REBUILD_SPRINT_2026-09.md),
[ESPORTS_OVERHAUL_2026-10.md](ESPORTS_OVERHAUL_2026-10.md),
[PROJECT_OPTIMIZATION_2026-09-08.md](PROJECT_OPTIMIZATION_2026-09-08.md),
[SYSTEM_DEFECTS_AND_GAPS_AUDIT.md](SYSTEM_DEFECTS_AND_GAPS_AUDIT.md),
[FEATURE_MODEL_AUDIT.md](FEATURE_MODEL_AUDIT.md), [PRODUCTION_MODEL_AUDIT.md](PRODUCTION_MODEL_AUDIT.md),
[DISTRIBUTION_MIGRATION_PLAN.md](DISTRIBUTION_MIGRATION_PLAN.md),
[PHASE_F_EXECUTION_PROTOCOL.md](PHASE_F_EXECUTION_PROTOCOL.md),
[BEST_PICKS_AUDIT_FRAMEWORK.md](BEST_PICKS_AUDIT_FRAMEWORK.md),
[RESEARCH_LITERATURE_DIVE_2026-08.md](RESEARCH_LITERATURE_DIVE_2026-08.md),
[PREDICTION_PLAYBOOKS.md](PREDICTION_PLAYBOOKS.md), [V8_REPRODUCTION.md](V8_REPRODUCTION.md),
[V8_PARITY_BASELINE_2026-08-17.md](V8_PARITY_BASELINE_2026-08-17.md), [PROMPT.md](PROMPT.md),
[POST_BURNIN_PROMPT.md](POST_BURNIN_PROMPT.md), [PURGE_REQUEST_TEMPLATE.md](PURGE_REQUEST_TEMPLATE.md),
[superpowers/](superpowers/), [archive/](archive/).
