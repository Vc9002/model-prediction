# Testing Architecture & Performance Optimization Guide

**Authoritative Reference**: `CLAUDE.md`, `AGENTS.md`  
**Last Updated**: December 19, 2026

---

## 1. Executive Summary

This document establishes the architecture for rapid developer and agent iteration, addressing the historical **3,200-Test Monolith** that was causing 6-minute iteration cycles. It defines the tiered test hierarchy, execution rules, and codebase performance optimizations.

---

## 2. Deconstruction of the 3,200-Test Monolith

An audit of all test files across `tests/` revealed four distinct categories that inflated test volume to approximately 3,200 tests (the file count below is as of the original audit; `tests/` has grown since — check `find tests -name 'test_*.py' | wc -l` for the current count rather than trusting this number):

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          3,199-TEST INVENTORY                               │
├──────────────────────────┬─────────────────┬────────────────────────────────┤
│ Category                 │ Test Volume     │ Execution Impact               │
├──────────────────────────┼─────────────────┼────────────────────────────────┤
│ 1. Core Unit & Contracts │ ~200 tests      │ 2.5 – 3.5s (Critical Invariants)│
│ 2. Rebuild Sandbox       │ 58 files (~650) │ 45 – 60s (Experimental shadow)│
│ 3. Archived Research     │ 8 files (~200)  │ 25s + 53,000 joblib warnings   │
│ 4. Parametric Duplication│ ~2,100 tests    │ 200+ seconds (Exhaustive grids)│
└──────────────────────────┴─────────────────┴────────────────────────────────┘
```

### Key Drivers of Test Suite Drag:
1. **xdist Process Spawn Overhead**: `pyproject.toml` historically forced `addopts = ["-n", "auto"]`. On 12-core systems, running even a single test file spawned 12 heavy Python workers, turning a 0.5s check into a 5-second process stall.
2. **53,000+ Deprecation Warnings**: Legacy joblib numpy pickle files in `test_archived_research_pairs.py`, `test_research_forward.py`, etc., generated over 53,000 NumPy 2.5 shape warnings on every run.
3. **Rebuild Sandbox Recursion**: The experimental clean-slate rebuild sandbox (`tests/rebuild/`) is fully isolated from production models (`src/model_prediction/rebuild/`), yet was crawled on every standard `pytest` run.

---

## 3. How the Test Count & Runtime Are Lowered

### Tier 1: Core Production & Contract Suite (Default: ~200 Tests, <3 Seconds)
Tests critical runtime invariants, CI contracts, 31 production champion registries, and financial ledger safety:
- `tests/test_ci_contracts.py` (Production registry, SQLite migration, shadow isolation)
- `tests/test_production_registry.py` (Order parity, allowed models, lifecycle)
- `tests/test_nba_nfl_v5.py` (NFL structural v5, key-number mean conservation)
- `tests/test_wnba_structural_v3.py` (Defensive PPP monotonicity, player impact)
- `tests/test_cfb_structural_v2.py` (Total SD bounding, negative binomial simulation)
- `tests/test_hockey.py` (Poisson Dixon-Coles OT normalization)
- `tests/test_tennis_v2.py` & `test_tennis_derivatives.py` (Surface Elo & Markov chains)
- `tests/test_soccer_v2.py` (Dixon-Coles v2, Platt BTTS scaling)
- `tests/test_darts.py` (Markov leg progression dynamic programming)
- `tests/test_international_baseball.py` (Tie-aware KBO/NPB multinomial Elo)
- `tests/test_scalar_artifact_replay.py` (Exact model-to-artifact parameter replay)
- `tests/test_architecture_hardening.py` (Transactional ledger pre-clear rollback)

### Tier 2: Micro-Targeted Testing (<0.5s per test)
When working on a single sport or module, **never run the full suite**. Run only the file being edited:
```powershell
# Example: editing NFL structural model
pytest tests/test_nba_nfl_v5.py -q
# Runtime: 0.40 seconds
```

### Tier 3: Rebuild & Historical Archive Suites (On-Demand Only)
- Rebuild sandbox: `pytest tests/rebuild/ -q`
- Historical research replays: `pytest tests/test_archived_research_pairs.py -q`

---

## 4. Pytest Configuration Hardening (`pyproject.toml`)

The pytest configuration is optimized for fast, quiet, zero-noise execution:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = [".", "src"]
addopts = ["-q", "--disable-warnings", "-m", "not slow"]
norecursedirs = ["rebuild", "archive", "data", "dist", "build", ".venv", ".git"]
filterwarnings = [
  "ignore::DeprecationWarning",
]
markers = [
  "slow: long-running simulation or historical replay",
  "rebuild: clean-slate rebuild sandbox tests",
  "unit: fast unit tests with zero I/O",
  "contracts: schema and hash verification contracts",
]
```

### What Changed:
- **Removed forced `-n auto`**: Individual test files run in **0.4s to 0.7s** without spawning 12 worker processes.
- **Added `--disable-warnings`**: Eliminates 54,000+ line terminal buffer dumps from legacy numpy joblib pickles.
- **`-m "not slow"` is now in `addopts` itself**, not just available as an opt-in flag — slow tests are excluded by default, not merely selectable.
- **`norecursedirs` excludes `rebuild` outright**: `tests/rebuild/` is never collected by a default `pytest tests/` run, not just conventionally skipped.

---

## 5. Agent & Developer Execution Rules

1. **Pure Cleanup / Refactors = ZERO Tests**:
   - For formatting, dead code pruning, variable renames, `.gitignore`, or documentation edits, **do not run pytest**.
   - Run `ruff check` (<0.2s) and commit.
2. **Algorithm Math Changes = 1 Micro-Test Only**:
   - If core mathematical formulas change, run only the single corresponding test file (target < 0.5s).
3. **Batch Modifications Before Verification**:
   - Complete all edits across all files in a single pass before running any test or linter.

---

## 6. Local Affected-Tests Runner (pre-push helper)

For a fast local check before pushing, map changed files to the tests that
import or reference them instead of running the full suite:

```powershell
# Branch changes vs origin/main + staged/unstaged + untracked files
python scripts/fast_tests.py

# Only working-tree changes against HEAD
python scripts/fast_tests.py --base HEAD

# Inspect the selected test files without running pytest
python scripts/fast_tests.py --list

# Optional pytest flags after `--` (e.g. stop on first failure)
python scripts/fast_tests.py -- -x

# Escape hatch: run pytest's default full suite
python scripts/fast_tests.py --full
```

The runner uses `git diff` against `origin/main` (falling back to `HEAD` when
that ref is absent) plus the working tree and untracked files. It matches
changed tests directly, parses test imports for changed
`src/model_prediction/` modules, and checks literal paths/basenames for
scripts, configs, and outputs. `tests/research` and `tests/rebuild` files are
passed explicitly when matched, so they run even though `norecursedirs` keeps
them out of default collection. If a code change maps to no tests, it falls
back to `tests/test_ci_contracts.py`; docs-only changes skip pytest.
Matched tests use the normal pytest configuration, so pytest-xdist can still
be added explicitly with `-- -n 4 --dist loadfile`.

An optional `pre-push` hook lives at `scripts/git-hooks/pre-push`. It is not
installed automatically; enable it manually from the repo root:

```powershell
cp scripts/git-hooks/pre-push .git/hooks/pre-push
# Git Bash: chmod +x .git/hooks/pre-push
# Or track the hooks directory for this checkout:
git config core.hooksPath scripts/git-hooks
```

Use `git push --no-verify` to bypass it for a single push.

---

## 7. Parallel CI with pytest-xdist

CI keeps the default local pytest configuration serial (`pyproject.toml` does
not force `-n auto`, so single-file micro-tests stay at ~0.5s), but the full
suites run in parallel on the CI runner:

```bash
python -m pytest -q -n auto --dist loadfile --junitxml=full-compat.xml
python -m pytest -q -n auto --dist loadfile tests/research --junitxml=research-compat.xml
python -m pytest -q -n auto --dist loadfile tests/rebuild --junitxml=rebuild-py314.xml
```

`pytest-xdist` is already in the `dev` extra. `--dist loadfile` sends every
test file to one worker, preserving module-scoped state and the
`tests/research/conftest.py` script-import isolation while still spreading
files across Python workers. CI also cancels superseded runs on the same
workflow/ref so a newer push gets feedback without waiting on old commits.
