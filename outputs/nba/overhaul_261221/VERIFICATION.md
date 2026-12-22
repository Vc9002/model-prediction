# NBA joint model independent verification

Timestamp: 2026-12-21 21:54:54 -05:00
Ruff: All checks passed! (exit 0)
Pytest literal summary: 149 passed, 1 xfailed, 1 warning in 808.30s (0:13:28)
Test count: 150 (149 passed, 1 xfailed). Pytest exit 0; bytecode and cache disabled to respect file restrictions.
Git HEAD: b1fec13a feat(nba): assemble, choosing and two-step final read code for the joint model study
Git status --short before report creation: clean.

Forbidden final-window scan (rg 'load_games\(final|final_window_counts' scripts/nba_research/overhaul_261221):
- data.py:392: final_window_counts definition.
- data.py:395: load_games(final=True) within final_window_counts.
- run_final.py:173: load_games(final=True) in forecast().
- tests/test_nba_joint_leaks.py:161: load_games(final=True) in test.

No other occurrences of the searched strings. The helper's call at data.py:395 is an additional call outside forecast and tests, within the expected data.py helper.

## Later commits

The 149-passed full-suite run above began at b1fec13a, before the following commits landed:
- d963fa85: Part F fixes to assemble.py, run_choose.py, run_final.py, and tests/test_nba_joint_runs.py.
- 1c2eefae: FORWARD_CHECK_PROPOSAL.md.

@Zeff subsequently reran tests/test_nba_joint_runs.py at d963fa85: 12 passed, 1 warning in 246.96s. Ruff also passed the package after the fixes. These results were reported by @Zeff; the full suite was not rerun for these later commits.
