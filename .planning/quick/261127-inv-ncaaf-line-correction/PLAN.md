# quick-261127-inv-ncaaf-line-correction: NCAAF margin / total as the line plus a correction (task C)

Binding briefs: `.planning/quick/261127-fwd-forward-read-2026-27/BRIEF.md` and `BRIEF-NCAAF-SPREAD.md`.
Code `scripts/ncaaf_research/inv_linecorr_261127/linecorr.py`; outputs `outputs/ncaaf/inv_linecorr_261127/`;
working files `data/research/ncaaf_inv_linecorr_261127/` (gitignored). Research only.

Blocking order (each step committed by explicit pathspec before the next):
1. `discovery-rule` + `build` (outcome-free for 2026): ideas K = 12, grids, selection criterion; feature frames.
2. `discover`: fit on train, choose on validation (prior seasons only). Commit the selection.
3. `prior-check`: one logged read of the phase-1 holdout (PROVISIONAL), Holm over K. Commit.
4. `coverage` (outcome-free 2026 n and MDE) + `rule` (addendum: frozen specs, sha). Commit BEFORE any 2026 outcome.
5. `dryrun` on synthetic outcomes (no claim), then `run --opt-in <token>`: ONE logged read. Commit.
6. Tests under `tests/research/`, the doc `outputs/ncaaf/ncaaf_inv_linecorr_261127.md`, SUMMARY.md.
