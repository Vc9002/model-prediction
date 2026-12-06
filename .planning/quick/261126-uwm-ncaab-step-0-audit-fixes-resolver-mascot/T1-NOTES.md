# T1 progress note (not committed)

Commit: 6a089478 (fix(ncaab): resolver rejects prefix/token matches whose mascot contradicts; add six D1 aliases)
Files: src/model_prediction/college_basketball_forward.py, tests/test_college_basketball_forward.py

Tests: tests/test_college_basketball_forward.py 34 passed (31 existing + 3 new). ruff clean.
Revert-to-prove: _mascot_contradicts forced False -> test_mascot_contradiction_rejects_lookalike_d1_school FAILED
(AssertionError ('Chicago', 'Maroons', 'Chicago State Cougars')); restored -> PASS.

Before/after (resolver_before_after.py, allow poly|2026-11-08|Chicago|Maroons), exit 0:
pairs 11749 changed 104 regressions 0 d1_review 1 blocking 0
Only D1-REVIEW: poly|2026-11-08|Chicago|Maroons Chicago State Cougars -> Chicago Maroons (intended).
Improvements: early-season ESPN fixes (2025-11-05: Indiana Hoosiers, LSU Tigers, Oregon Ducks now correct) and the
six alias spellings (IU Indy, Delaware, etc.) resolving.

Deviations: none. Pre-commit stashed/restored other sessions' unstaged files; verified still modified afterwards.
Residuals (not fixed): spread-only event with no mascot still resolves school-only "Chicago" to Chicago State;
singular/plural mascot spellings count as contradictions.
