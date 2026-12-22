# nba-pure next version, idea 2: overtime out of pace and scores (`regulation.py`)

Written 2026-12-22 before any fold run of this idea. **No grid: one configuration, on against off.**
The Common rules of `RULES_V2.md` apply, v1's filter settings included.

- Possessions of a game with n overtimes are multiplied by 48 / (48 + 5n). Scores are those after four
  periods (margin 0). Games without overtime are untouched, player minutes and box totals are unchanged.
- Used for learning by the player layer, its per-season fits and the C filters. The shot-form table is v1's
  (its pace is already per 48 minutes).
- The shape and every measure use final scores, so overtime enters a forecast once.
- Linescores: `team_box.jsonl` (to 2023-24), then the local ESPN summary capture, then v1's `box_fetch/`
  summaries (the 2024-25 playoffs).
- Without a usable linescore (four or more periods adding to the final, level after four if longer), n comes
  from box minutes; an overtime game then keeps margin 0 and its total is scaled by 48 / (48 + 5n).
- Extra bar: total MAE does not rise (three folds together).
- Pass rule: the one in `RULES_V2.md` (`compare.py`).
