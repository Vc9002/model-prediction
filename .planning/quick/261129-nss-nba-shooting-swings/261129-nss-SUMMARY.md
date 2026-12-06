# Quick 261129-nss: NBA shooting-swings predictability study (research only)
status: complete (research docs and scripts committed; nothing served, promoted, registered or flipped)

## Question
Is part of NBA margin and total variance predictable pre-game from shooting skill, shot profile, pace, rest/travel and injury-report availability? Judged on accuracy (MAE, bias, winner-correct, Brier, log loss, calibration), not on any market comparison.

## Result
- Single-game 3P% noise is binomial (observed SD 8.49 pp vs 8.38 pp floor); prior shooting skill explains about 1% of next-game 3P%.
- Shooting, profile and pace groups add nothing to margin or total in either tier or window.
- Availability (report at tip minus 60) gives a small margin gain: -0.15 to -0.21 MAE vs recalibrated v9, but -0.09 [-0.24, +0.07] vs raw v9 on the locked holdout. No total gain from any group.
- Doc: `docs/research/nba-shooting-swings-2026-11-29.md`. Scripts: `scripts/research/nba_shooting_swings/`. Derived data and result JSON: `E:\model-prediction-runtime\research\nba_shooting_swings\`.

## Guards kept
- Registry holdout (2026-02-23 onward) never read; 661 post-cut games unused.
- Splits from `validation.chronological_split`; holdout evaluated once from `frozen.json`.
- No change to serving, `config/`, registry, auto-buyer state or ledgers. STATE.md and ROADMAP.md left untouched (other sessions hold uncommitted hunks).
- No tests added (research scripts only); ruff check and format clean.

## Not verified
v9 replay not rerun; no v10 anchor replay (closing line used as proxy); runtime tip times assumed PM ET.
