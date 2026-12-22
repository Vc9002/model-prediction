# nba-pure-v1: ranked ideas for the next version (2026-12-22)

Written before any nba-pure-v1 result was seen. Goal: more accurate results. No line or price anywhere. "v1" = the frozen winner of C1–C4.

## Test rule (fixed now, all ideas)

- `fit choose` folds 2022-23, 2023-24, 2024-25, each tuned on 2018-19 to the season before; nothing after 2025-11-02. Paired per game against v1, day-block bootstrap.
- **Pass:** joint log-likelihood gain ≥ 0.0005 (RULES tie margin), 95% lower bound > 0, gain positive in 2 of 3 seasons, and margin MAE, total MAE, Brier no worse than +0.01 pts, +0.01 pts, +0.0002 (my thresholds; they may sit inside noise).
- One run per idea, grid fixed beforehand. Each alone against v1; passers then combined once.
- The paired spread is unknown, so power is too: small gains may not clear. Straddling zero means "not adopted", not "disproved".
- These seasons already chose v1, and several tests raise the chance of a false pass. Confirmation needs unread games, under whatever rule seals 2026-12-04 on.
- All ideas use only earlier completed games unless a 60-minute rule is stated.

Gains (MAE in points, LL = log likelihood per game) and run times are **guesses**.

## Ideas

**1. Better play probability and minutes** (all C, via player strength)
- **Change:** P(play) also conditions on games missed in a row, second night of a back-to-back and the player's own record under Questionable; returning players get reduced minutes, fitted on earlier returns.
- **Why:** now a status × minute-share table only. Availability was the one repeatable margin gain in `docs/research/nba-shooting-swings-2026-11-29.md` (own-baseline validation: MAE −0.20, 1,879 games). Refining it is worth much less than having it.
- **Data:** `data/research/nba_v10/player/injury_index.jsonl` (2021-10 on), `player/box_games.jsonl` (2016 on), `games/player_box.jsonl` (`dnp_reason`, to 2023-24).
- **60 min:** latest report published by tip − 60.
- **Extra bar:** play/no-play Brier on listed players improves in all folds. Fold 2022-23 has one tuning season of reports.
- **Gain:** margin MAE 0.01–0.05 (LL 0.001–0.005). **Cost:** 1–3 h.

**2. Take overtime out of pace and scores** (C1, C2, C4, player layer)
- **Change:** learn from regulation: possessions × 240 / team minutes; margin and total at end of regulation (overtime margin 0). The overtime mixture still adds it to forecasts.
- **Why:** `possessions()` sums the whole game with no minute rescale, so overtime reads as a fast team and a high total. Points per 100 possessions is unaffected.
- **Data:** minutes in `box_games.jsonl`; `linescores` in `games/team_box.jsonl` (to 2023-24). 2024-25: capture headers in `data/availability/nba/espn_boxscores` (1,234 of 1,324 games); else scale by minutes.
- **Extra bar:** total MAE does not rise.
- **Gain:** total MAE 0.01–0.04 (LL 0.001–0.003). **Cost:** 1–3 h.

**3. Home advantage that can move** (C filters)
- **Change:** `home_court` gets day drift like the league total term, plus a step for 2020-21 (restricted crowds, flagged by date). No per-team terms.
- **Why:** `centres.py` gives it no day drift.
- **Data:** `games/scoreboard_index.jsonl` (2007-08 on).
- **Extra bar:** absolute home-margin bias falls.
- **Gain:** LL 0–0.002. **Cost:** under 1 h.

**4. Margin and total depend on each other** (`shape.py`)
- **Change:** total mean and width, and margin width, may move with |expected margin|.
- **Why:** total and margin are linked only through parity and overtime.
- **Data:** nothing new. **60 min:** uses the pre-game centre only.
- **Extra bar:** 80% total interval covers 78–82% in each half split by |expected margin|.
- **Gain:** LL 0.001–0.003. **Cost:** shape refit, under 30 min.

**5. Season carry-over that depends on who came back** (C filters)
- **Change:** over each team's first 15 games, add state variance scaled by the share of last season's minutes not returning, so a rebuilt team's rating moves faster.
- **Why:** one `rho` treats all rosters alike. The player input may already cover this.
- **Data:** `box_games.jsonl` 2016 on.
- **60 min:** "returning" = appeared in an earlier game this season, or listed on that team's report by tip − 60. Opening night is unchanged.
- **Extra bar:** gain on first 15 games.
- **Gain:** LL 0–0.001. **Cost:** 1–3 h.

**6. Discount garbage time** (team observations)
- **Change:** rate teams with decided-game possessions down-weighted; one score-and-clock cut-off fixed in advance.
- **Why:** those minutes say less about strength. Today only player minutes are blowout-adjusted.
- **Data:** `games/espn_plays` (2016-17 to 2023-24), captures for 2024-25 (93%). No plays for a game: use its full score. Read a fixed field list; captures also carry `pickcenter` lines.
- **Extra bar:** margin MAE does not rise.
- **Gain:** margin MAE 0–0.03 (LL 0–0.003). **Cost:** half a day of code, 1–3 h run.

**7. Player-layer settings chosen per season** (baseline correction)
- **Change:** half-lives (730/365 d), ridge 30 and prior minutes 250 chosen on earlier seasons only.
- **Why:** they were picked with all seasons before 2025-11-03 in view, so v1's fold scores carry hindsight.
- **Data:** as `player_refit.py` uses.
- **Test:** adopt unless LL is worse by more than 0.002; report the drop.
- **Gain:** LL ±0.001. **Cost:** several hours.

**Only if C4 wins:** extend the shot-form grid toward less shrinkage and shorter half-life (its setting is on the grid edge, `shot_form_notes.md`), same pass rule.

## Rejected

| Idea | Why not |
|---|---|
| Boosted trees, many more features | `outputs/nba/score_v1`: no gain over the player forecast |
| Shooting skill, shot profile, pace matchup | 11-29 study: nothing added, own-score baseline included |
| Rest days, travel, time zones | Same study: small validation gain did not hold |
| Referee assignments | No publish time, so the 60-minute rule cannot be shown |
| Starting lineups, late status flips | Often known only inside 60 minutes |
| Lineup-stint ratings | Needs substitution reconstruction; not verified |
| Season-phase widths | `early` is already a width fact; NBA-3 found nothing (different model) |
| Anything line-derived | Banned by design |

## Checked and assumed

**Checked:** code behaviour cited above (`nba_player_ratings.py` read in parts); game counts by season for plays and captures (filename match); `team_box` ends 2023-24; sampled officials and plays fields; no `model_fit` cache existed, so no fit could be timed.

**Assumed:** all gains and costs; capture and research play formats match; play files are complete inside; the ~90 uncaptured 2024-25 games do not matter (they may not be random); capture headers carry linescores and player DNP reasons; injury index coverage (study: 97.6% of games from 2021-10-19); overtime and blowouts are frequent enough to matter.

**Exposure:** `docs/ROADMAP.md`, the 11-29 study, `evaluate.py`'s saved baselines and the `score_v1` pre-registration show errors of **earlier** models, some on games from 2025-11-03 on. No idea or gain size was fitted to them. A coverage sample opened a few 2025-26 and 2026-27 capture files for season and field presence only. No forbidden file or folder was opened.

## Note added 2026-12-22 (the text above is unchanged)

Idea 3's reason says home advantage gets no day-by-day drift. That holds for C2 (and so for C4 and the C2
half of C3), not for C1: `C1_margin.drifting` is already `home_court`. For C1, idea 3 is the 2020-21 step
only. Grids and rules for ideas 3 and 4: `outputs/nba/pure_prob_v2/RULES_V2.md`.
