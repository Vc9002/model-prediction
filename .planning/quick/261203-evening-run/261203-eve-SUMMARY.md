---
quick_id: 261203-eve
slug: evening-run
date: 2026-12-03
status: complete
---

# Evening run, 2026-12-03 (~19:40 to ~22:15 ET)

Asked: work until midnight, brainstorm an in-depth roadmap with Fable, build it under pre-approval, try
model improvements; then "finish up what you're doing" and "clean up documentation, one central
documented state". Running log: `261203-eve-PROGRESS.md`.

## Landed

- Fable roadmap, `docs/research/roadmap_brainstorm_261203.md` (`06b35797`).
- Ahead captures keep open-pick lines; edge scanner refuses ambiguous matches (`fda0ffe8`).
- NBA log-odds Elo moneyline forward test frozen before its first game (`ae4da78f`). 0 of 820.
- Read-only calibration audit (`795eb0f9`). `calibration.py` unchanged.
- NFL moneyline accuracy replay (`ad1dedc9`). Nothing promoted.
- One current-state page, sealed-test registry, docs map (`de0f589f`).

## Findings for the operator

- The stricter calibration repair admits nothing on the 12-03 backup and would drop the applied NCAAB
  moneyline calibrator; the NCAAB spread is two game days short of its 15-day floor.
- A calibration fit with no defined slope passes the acceptance check.
- A line-based NFL moneyline predicts clearly better than the champion on replay; no blind window, and no
  serving path for it.
- Several forward tests have no working read command and nothing health-checks their capture.

## Not done

Roadmap tonight-list items T1, T3, T4, T5 and T8; the calibration repair itself. Instruction files keep
stale lines (listed at the top of `docs/PROJECT_STATUS.md`).

## Checks

Reviews: forward test pass with nits (17 tests), calibration audit pass with nits on the third round (20
tests), NFL study pass with nits (ruff only), scanner and capture fixes pass with nits (122 tests). The
documentation change had no code and was checked by resolving its links. Nothing pushed.
