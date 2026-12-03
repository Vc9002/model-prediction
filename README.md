# model-prediction

Multi-sport quantitative prediction, ledger, and portfolio research engine with Polymarket US CLOB integration.

> [!IMPORTANT]
> **Paper trading first, real money only through the gates**
> - **Money**: Paper is the operating mode. Real orders also exist and are gated: on an explicit per-request operator instruction, or from the scheduled auto-buyer for cohorts the operator set to `mode: live` in the runtime `auto_buyer_state.json`. Root `CLAUDE.md` ("What this project is") is the single statement of that boundary; `docs/ROADMAP.md` section 1 records what is live now.
> - **Full Financial Fidelity**: the paper ledgers run with strict realism, as if real capital were deployed:
>   - **Realistic Sizing**: Kelly-criterion and edge-scaled unit stakes (1.0U–2.0U per pick).
>   - **Live CLOB Pricing**: Quotes evaluated against real-time Polymarket US executable orderbook asks and bid-ask spreads.
>   - **Mark-to-Market Accounting**: PnL tracking, daily bankroll drawdown circuit breakers, and post-match CLV (Closing Line Value) benchmarking.
> - **Direct Model Wiring (No "Shadow-Qualified" Bureaucracy)**: Bureaucratic promotion gates (such as 50-call holdout quotas, artificial qualification barriers, and "shadow-qualified" quarantine tiers) are removed. **All sports and leagues are directly wired up to their most updated models** across Moneyline, Spread, and Total markets.

The repository also contains an isolated clean-slate shadow rebuild under
`src/model_prediction/rebuild`. Use `rebuild-shadow --help` for its separate
CLI and read [`docs/rebuild/README.md`](docs/rebuild/README.md) before operating
it.

**Last updated**: 2026-10-16

The current operational verdict and audit evidence live in
[`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) and [`docs/MASTER.md`](docs/MASTER.md).
Complete documentation index lives in **[`docs/INDEX.md`](docs/INDEX.md)**.
Promotion policy: **[`docs/PROMOTION_POLICY.md`](docs/PROMOTION_POLICY.md)**.

## Current State

| Metric | Value |
|--------|-------|
| Tests | **2,205+ passed, 3 skipped, 0 failed** |
| Ruff | **0 findings** (clean across `src/`, `tests/`, and `scripts/`) |
| Execution Mode | Paper by default; gated real-money cohorts set by the operator |
| Promotion Policy | **Direct Model Wiring** — latest models wired directly across all leagues |
| Type safety | `src/model_prediction/py.typed` marker + library overrides |
| Git | `main` (clean branch topology) |
| CI | `.github/workflows/ci.yml` — ruff + pytest on push/PR |
| Documentation | Consolidated under [`docs/`](docs/) (master index: [`docs/INDEX.md`](docs/INDEX.md)) |

## What's Wired (Active Serving Champions)

The operating principle is **direct wiring**: every sport, league, and market is directly hooked to its latest, most updated model.

| Sport / League | Markets Wired | Active Serving Model | Operational Ledger |
|---|---|---|---|
| **MLB** | Moneyline, Spread, Total, NRFI | `mlb-elo-trend-lr-v8`, `measured-edge-margin-v3`, `mlb-structural-v10-frozen`, `mlb-nrfi-v4` | Main + Flat |
| **NBA** | Moneyline, Spread, Total | `nba-elo-trend-lr-v4`, normal margin/total approximation | Main + Flat |
| **WNBA** | Moneyline, Spread, Total | `wnba-elo-trend-lr-v4`, `wnba-spread-margin-v2`, `wnba-total-margin-v2` | Main + Flat |
| **NCAAB / WNCAAB / EuroLeague** | Moneyline, Spread, Total | Dedicated tempo & normal margin models (`ncaab_model`, `wncaab_model`, `euroleague_model`) | Main + Flat |
| **NFL** | Moneyline, Spread, Total | `nfl-elo-trend-lr-v4`, `nfl-spread-structural-v5`, `nfl-total-structural-v5` | Main + Flat |
| **NCAAF (CFB)** | Moneyline, Spread, Total | `cfb-structural-v2` joint bivariate Poisson/normal engine | Main + Flat |
| **Soccer (32 Leagues)** | 1X2, Spread, Total, BTTS | Hierarchical Dixon-Coles Poisson v2 (`soccer-poisson-dc-v2` + dedicated league parameters) | Main + Flat |
| **Hockey (NHL, AHL, KHL, etc.)** | Moneyline, Spread, Total | Bivariate Poisson Dixon-Coles (`hockey-poisson-dc-v1`) with OT/SO resolution | Main + Flat |
| **Darts (PDC, MODUS)** | Match Winner, Leg Spread, Total | Exact Markov leg-progression model (`darts-markov-v1`) | Main + Flat |
| **Tennis (WTA, ATP)** | Moneyline, Game Spread, Total Games | Surface-weighted Elo v4 (`tennis-surface-elo-v4`) + Markov score chain | Main + Flat |
| **Esports (CS2, LoL, Dota 2, Valorant, R6)** | Match Winner, Spread, Total | Tier-weighted series Elo v6 with inactivity decay (`*-tiered-elo-v6`) | Research + Gated Research |
| **KBO & NPB** | Moneyline, Spread, Total | Tie-aware multinomial Elo v2 (`*-tie-aware-elo-v2`) | Research + Gated Research |

## Key Design & Operational Decisions

- **Paper first**: every scheduled run writes simulated ledgers; real orders only through the gated paths.
- **Realistic Sizing & Kelly Discipline**: 1.0U–2.0U range, with `model_uncertainty` haircutting the edge and hard edge gating ($0.02 \le \text{Edge} \le 0.08$).
- **Direct Model Wiring**: When an updated model is ready, it is directly wired into the active serving pipeline; no bureaucratic "shadow-qualified" gating.
- **Main Ledger**: Comprehensive operator review ("show everything, operator decides") across all primary sports.
- **Flat Ledger**: Complete slate 1U baseline for unbiased benchmark tracking.
  something" — curated tier is deliberately tightened. Soccer and tennis moved to
  Main+Flat only per operator directive 2026-08-03.
- **Unit sizing**: 1.0U–2.0U range, with `model_uncertainty` now actually
  haircutting the edge (was a dead parameter for months; fixed 2026-07-31).
- **New Model Ledger** (`model_ledger.py`): additive architecture — one `.xlsx`
  per model identity, no classification field, operator-decision block separate
  from model output. Existing `PickLedger` unchanged; migration not yet cut over.
- **Dashboard auth**: per-session token on the real-money order-execution endpoint
  (added 2026-08-02; was previously unauthenticated).

## Pipelines & Workflows

Everything in this repo ultimately feeds one of four ledgers. The diagram below
is the full path from raw data to a settled, reviewed pick; the sections after
it walk through each distinct workflow (scheduled daily run, manual forecast,
settlement, backfill, dashboard, and the separate real-money surface).

```mermaid
flowchart TD
    subgraph Sources["Data Sources"]
        ESPN["ESPN scoreboards\n(MLB/NBA/WNBA/NFL)"]
        POLY["Polymarket\n(US market prices + resolution)"]
        SCRAPE["KBO/NPB scrapers,\nesports series feeds, WTA/ATP results"]
        ODDS["The Odds API\n(sportsbook lines, soccer scores)"]
    end

    subgraph Ingest["Ingestion & Backfill"]
        INGESTC["cli ingest --sport --date\n(historical/*_games_all.jsonl)"]
        BOOTC["cli bootstrap --sport --from --to\n(idempotent historical backfill)"]
        ENTC["cli bootstrap-entities\n(CanonicalTeam registry merge)"]
    end

    subgraph FeatComp["Feature Computation"]
        FS["FeatureStore.games_before()\nElo, trend, park, pitcher ERA gap"]
        SNAP["cli features\npoint-in-time snapshot + hash, no lookahead"]
    end

    subgraph ModelStep["Per-Sport Models"]
        MLB["learned_forward.py\nElo + trend logistic regression (v7)"]
        MLBTOT["models/mlb.py MeasuredEdgeTotalsModel\nGamma-Poisson Monte Carlo totals/spread"]
        SOCCER["Poisson-Dixon-Coles v1\nmoneyline / totals / BTTS"]
        ESPORTS["Platt-scaled neutral series Elo v5\nLOL / CS2 / Dota2 / Valorant / R6"]
        TIEAWARE["Tie-aware Elo v2\nKBO / NPB"]
        TENNIS["WTA + ATP surface Elo v1"]
    end

    subgraph GateStep["Confidence & Edge Gates"]
        CONF["candidate.call threshold\nmodel's own confidence floor"]
        ASK["ask-edge gate (cli.py)\nmodel_prob - executable_ask >= min_edge\n(vig-inclusive, e.g. 5% for MLB)"]
    end

    subgraph EligStep["Eligibility (eligibility.py)"]
        ELIG["evaluate_eligibility /\nevaluate_esports_eligibility\ntrust-boundary checks only:\nbanned team, stale data, model validation/provenance\n(disagreement/exposure/low-edge no longer gate CALL, 2026-07-26)"]
        GATED["evaluate_gated_research_eligibility\nmodel_inputs_valid + min edge + min confidence"]
    end

    subgraph LedgerStep["Ledger Routing"]
        MAIN["Main: picks.xlsx\nMLB / WNBA / Soccer -- show everything, operator decides"]
        FLAT["Flat: flat_picks.xlsx\nall learned sports, complete-slate baseline"]
        RESEARCH["Research: data/research/{sport}.xlsx\none workbook per sport"]
        GATEDR["Gated Research: data/gated_research/{sport}.xlsx\ncurated subset"]
        MODELL["Model Ledger: data/model_ledgers/{model-id}.xlsx\nadditive, per-model-identity (new, not yet cut over)"]
    end

    subgraph SettleStep["Settlement & Review"]
        SETTLE["cli settle --all-unsettled\nESPN scores / Polymarket resolution"]
        VOID["void picks on expired,\nnon-binary Polymarket settlement"]
        REVIEW["review-loss, update-closing\nprobability_clv, calibration"]
    end

    subgraph DashStep["Dashboard (dashboard_server.py)"]
        DASHUI["localhost:8765\nRun Tests / Daily / Forecast /\nRefresh Prices / Settle / Bootstrap"]
    end

    ESPN --> INGESTC
    ODDS --> INGESTC
    SCRAPE --> INGESTC
    POLY --> EligStep
    INGESTC --> FS
    BOOTC --> ENTC --> FS
    FS --> SNAP --> ModelStep
    ModelStep --> CONF --> ASK --> ELIG
    ELIG --> MAIN
    ELIG --> FLAT
    ELIG --> RESEARCH
    RESEARCH --> GATED --> GATEDR
    MAIN --> MODELL
    FLAT --> MODELL
    RESEARCH --> MODELL
    MAIN --> SETTLE
    FLAT --> SETTLE
    RESEARCH --> SETTLE
    GATEDR --> SETTLE
    SETTLE --> VOID
    SETTLE --> REVIEW
    DASHUI -.triggers.-> INGESTC
    DASHUI -.triggers.-> ModelStep
    DASHUI -.triggers.-> SETTLE
    DASHUI -.triggers.-> BOOTC
    DASHUI -.reads.-> LedgerStep
```

### 1. Scheduled daily pipeline (`scripts/run_daily.sh`, launchd twice daily)

`~/Library/LaunchAgents/com.modelprediction.daily.plist` fires this script
at 08:30 and 12:00 local time, with a `TimeOut=1800` (30min) watchdog. The checked-in
source is `ops/launchd/com.modelprediction.daily.plist`. It has no `RunAtLoad`,
so login or service reloads do not launch an extra full pipeline. The
script wraps its entire body in a single OS-level lock so an overlapping
scheduled run and a manual invocation can never interleave and corrupt a
ledger write:

```mermaid
sequenceDiagram
    participant L as launchd (08:30 & 12:00 daily)
    participant Lock as daily_lock.py (fcntl.flock, non-blocking)
    participant S as Step 1: settle --all-unsettled
    participant I as Step 1b: ingest (mlb/nba/wnba/nfl, yesterday+today)
    participant D as Step 2: cli daily --date --skip-settlement
    participant Log as data/logs/daily_<date>.log

    L->>Lock: run_daily.sh
    alt lock already held by another run
        Lock-->>L: exit 75 (LOCK_BUSY_EXIT), no-op
    else lock acquired
        Lock->>S: settle both ledgers (idempotent)
        S->>Log: exit code
        Lock->>I: backfill historical/*_games_all.jsonl
        I->>Log: exit code
        Lock->>D: unified slate + forecast + log\n(Main/Flat/Research/Gated in one pass)
        D->>Log: exit code
        Lock-->>L: exit 1 if any step failed, else 0
    end
```

- **Step 1 — Settlement**: grades every open pick that has started, across
  both Main and Flat, from ESPN scoreboards (US sports) or Polymarket
  resolution (esports/soccer). Idempotent — safe to re-run.
- **Step 1b — Historical ingestion**: feeds completed games into
  `data/historical/*_games_all.jsonl`, the dataset every rolling feature
  (Elo, trend, park, pitcher ERA gap) reads via `FeatureStore.games_before()`.
  This is separate from settlement — settlement grades ledger picks, ingestion
  advances the model's own historical record. Runs for yesterday and today so
  a single missed run self-heals on the next one.
- **Step 2 — Unified daily forecast**: one `cli daily --date ... --skip-settlement`
  call computes the day's slate once and fans it out to every ledger (Main,
  Flat, Research, Gated Research) in a single pass, replacing the older
  two-step forecast/flat-forecast approach.

### 2. Per-pick evaluation (forecast / flat-forecast / esports-forecast / international-forecast)

For every candidate game, in order:

1. A per-sport model produces `model_probability` and `model_uncertainty`.
2. **`candidate.call`** — the model's own confidence threshold (e.g. v7's
   MLB threshold) must clear first, or the game never reaches the gates below.
3. **Ask-edge gate** — `model_probability - executable_ask >= min_edge`
   (e.g. 5% for MLB), using the real vig-inclusive tradeable price. This is
   stricter than the no-vig "Decision edge" shown on the dashboard.
4. **`eligibility.py`** — `evaluate_eligibility`/`evaluate_esports_eligibility`
   run only trust-boundary checks (banned team, stale data, model
   validation/provenance). Per the 2026-07-26 operator directive, market
   disagreement, exposure caps, and low edge no longer block a CALL — they
   only affect sizing (`edge_scaled_units()`), never the decision itself.
5. **`evaluate_gated_research_eligibility`** — a second, additive filter that
   only applies to the Research → Gated Research promotion (esports/soccer/
   tennis/KBO/NPB), requiring `model_inputs_valid`, a minimum edge, and a
   minimum confidence.

### 3. Ledger routing

See [`docs/LEDGER_ROUTING.md`](docs/LEDGER_ROUTING.md) for the authoritative
per-sport rules. In short:

- **Main** (`picks.xlsx`) — MLB, WNBA, Soccer. "Show everything, operator
  decides." No gate hides a real candidate from Main.
- **Flat** (`flat_picks.xlsx`) — every learned sport, complete slate,
  zero-exposure-aware diagnostic baseline for comparing against Main.
- **Research** (`data/research/{sport}.xlsx`) — one workbook per sport for
  esports/soccer/tennis/KBO/NPB; always logs every candidate, including
  zero-unit `NO_CALL_*` rows.
- **Gated Research** (`data/gated_research/{sport}.xlsx`) — the curated
  subset of Research that clears `evaluate_gated_research_eligibility`.
- **Model Ledger** (`data/model_ledgers/{model-id}.xlsx`) — new, additive,
  one workbook per model identity (e.g. `mlb-moneyline-elo-trend-lr.xlsx`),
  written alongside the existing `PickLedger` on every `append_evaluated`
  call. Not yet the primary source of truth — a parallel structure, not a
  replacement.

### 4. Settlement & review

`cli settle --all-unsettled` grades every open pick across all ledgers.
Esports picks whose Polymarket market expired with a non-binary settlement
price (e.g. 0.09/0.91, never resolved to 0/1) are voided rather than left
open forever. Settled losses get flagged `review_required` until
`cli review-loss` records a cause and disposition; `cli update-closing`
attaches verified closing lines/odds after the fact for CLV calculation
without mutating the original decision.

### 5. Manual / one-off commands

| Command | Purpose |
|---|---|
| `bootstrap` / `bootstrap-entities` | idempotent historical backfill from ESPN; merge team lists into the entity registry |
| `esports-backfill` / `international-backfill` | historical backfill for esports and KBO/NPB |
| `features` | compute a point-in-time feature snapshot on demand |
| `backtest` / `validate` / `total-validate` | walk-forward chronological backtests and model validation |
| `call` | freeze one pre-game prediction manually, bypassing the automated slate |
| `void` / `review-loss` / `update-closing` | manual ledger corrections and settlement follow-up |
| `ban-team [add\|remove\|list]` | manage the team ban list used by the trust-boundary check |
| `verify-chain` | replay the audit log and confirm no ledger row was mutated out-of-band |
| `polymarket-ledger-prices` / `polymarket-clv` | refresh live quotes for open picks; compute probability CLV |
| `collect-scores` | pull recent soccer scores from The Odds API |
| `score-research` | compute reason/edge for a research candidate without logging it |

### 6. Dashboard (`dashboard_server.py`, `localhost:8765`)

The dashboard is a thin trigger + read layer over the same CLI — its buttons
shell out to the identical commands used by the scheduled pipeline, so there
is only one forecast/settlement code path regardless of how it's invoked:

| Dashboard button | Command it runs |
|---|---|
| Run Tests | `pytest tests/ -q --no-header` |
| Daily | `run_supervisor run daily` → `scripts/run_daily.sh` (full locked settle → ingest → daily pipeline) |
| Ledger / Research / Gated tabs → Forecast | `cli forecast --all --date ... --log --replace-today --model learned` |
| Flat tab → Forecast | `cli flat-forecast --all --date ... --log` |
| Refresh Prices | `cli polymarket-ledger-prices --date ...` (one `--contract` per open, unarchived pick) |
| Settle | `cli settle --all-unsettled` |
| Bootstrap | `cli bootstrap --sport ... --from ... [--to ...]` |

### 7. Real-money execution surface (separate, heavily gated)

`execute` and `sell-position` place and close real Polymarket orders. The path is separate from every
shadow ledger above. Paper is the operating mode. Real orders also exist and are gated: on an explicit per-request operator instruction, or from the scheduled auto-buyer for cohorts the operator set to `mode: live` in the runtime `auto_buyer_state.json`. Root `CLAUDE.md` ("What this project is") is the single statement of that boundary; `docs/ROADMAP.md` section 1 records what is live now.
See [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) for the current state.

### 8. Polymarket US API and combo support

The live integration in this repository targets **Polymarket US**. The
official US SDK currently documents individual market order operations only
(create, preview, modify, cancel, and close position). It does not document a
combo, bundle, RFQ, or atomic multi-leg order endpoint. See
[`docs/POLYMARKET_US_API.md`](docs/POLYMARKET_US_API.md) for the verified API
boundary and credential guidance.

The international Polymarket product has a separate Combo RFQ workflow, which
this project does not use (its unused adapter was removed 2026-12-03; it is in
git history). The Auto-Buyer does not
place synthetic multi-leg orders: submitting separate US legs is not an
atomic combo and creates partial-fill and legging risk.

## Quick start

```bash
# Run tests
env PYTHONPATH=src:. .venv/bin/python -m pytest tests/ -q

# Lint
.venv/bin/ruff check src/ tests/

# See daily forecast
env PYTHONPATH=src:. .venv/bin/python -m model_prediction.cli daily --date $(TZ=America/New_York date +%Y-%m-%d)

# Verify audit chain
env PYTHONPATH=src:. .venv/bin/python -m model_prediction.cli verify-chain

# Dashboard
python3 dashboard_server.py  # then open http://127.0.0.1:8765/
```

## Documentation index

- [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) — operational status and release verdict
- [`docs/BURN_IN.md`](docs/BURN_IN.md) — burn-in window checks + results (through 08-18)
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — consolidated roadmap: promotion rules, verdict taxonomy, open research items (MLB v9 first)
- [`docs/V8_REPRODUCTION.md`](docs/V8_REPRODUCTION.md) — v8 reproduction contract + parity findings (on the `research/mlb-v8-reproduction` branch)
- [`docs/archive/`](docs/archive/) — one-shot investigation records and dated artifacts
- [`docs/HISTORY.md`](docs/HISTORY.md) — chronological project history, all phases
- [`DEBUG.md`](DEBUG.md) — full audit history, every bug found/fixed with trace
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — durable architecture contract
- [`docs/LEDGER_ROUTING.md`](docs/LEDGER_ROUTING.md) — which sport goes into which ledger
- [`docs/MODEL_IMPROVEMENTS.md`](docs/MODEL_IMPROVEMENTS.md) — per-sport feature roadmap
- [`docs/ENGINEERING_ROADMAP.md`](docs/ENGINEERING_ROADMAP.md) — code quality, tests, dashboard gaps
- [`docs/AGENTS.md`](docs/AGENTS.md) — execution rules (walk-forward only, protected files, etc.)
- [`docs/FEATURE_REGISTRY.md`](docs/FEATURE_REGISTRY.md) — what's been tested, what must not be re-tested
- [`CLAUDE.md`](CLAUDE.md) — working guidelines auto-loaded into every session
- [`CHECKLIST.md`](CHECKLIST.md) — maintenance checklist (daily/weekly/monthly)
