---
status: complete
---

# NFL moneyline from the point spread (quick 261203-nfl)

**Switched on 2026-12-04, 01:03 ET** (operator: yes, for paper): `promo-20261204T060238Z-0dd170`, commit
`15d48d17`. The sections below are as written before the switch.

Operator approved building it on 2026-12-03 (about 22:15 ET).

**Built.** One new feature, `home_favouritism_points` (`features/nfl_pregame_line.py`): training reads the
nflverse closing line, serving the stored ESPN consensus at or before the decision, with a no-call when it is
missing or more than 3 hours old. Artifact `nfl-moneyline-line-lr-v5`, registered as a candidate only.

**Holdout** (540 games, 2024-12-09 to 2026-11-30, not blind, closing lines): winner 67.8% against 65.6% for
`nfl-elo-trend-lr-v4`, log loss 0.598 against 0.629, Brier 0.206 against 0.220.

**Replay without outcomes** (44 games from 11-13): same side as v4 in 40; edge inside the 5-8% main window in
1 game against v4's 2. The 12-06 slate priced 12 of 12 from stored lines. The frozen NBA scorer's count-only
report differs only in its timestamp.

**Reviews.** Three passes; the last passed with no defect. Left as noted: restoring a row applies no
cross-market coherence check (older behaviour, rare on Main).

**Not switched on.** The operator was asked to confirm with the numbers in front of them.

**Switch-on steps.** To switch: merge, `model_promotion promote` for NFL moneyline, then set
`models.NFL.active_production_version`, `production_artifact` and `protected_versions` in `config/model.yaml`
and the registry `serving_status` lines, in one window with no daily run between. The buyer whitelists and
cohorts hold no NFL moneyline entry, so it buys nothing.

**Rehearsal of the whole switch** (throwaway worktree, scratch runtime root and ledgers, every host but ESPN
refused; nothing was blocked): v4 forecast, `promote`, the five `model.yaml` and `serving_status` edits, v5
forecast of 12-06. 12 of 12 Flat rows logged, Main 0, 12 joint packets with no gaps, the margin challenger
logged beside it; 231 registry, config, CLI and NFL tests passed on the switched state. `promote` re-wraps two
long registry notes without changing them. The live ledger held no open NFL moneyline row for a later date.
v5 keeps v4's floor of 10 current-season games per team, so it too is silent early in a season.

