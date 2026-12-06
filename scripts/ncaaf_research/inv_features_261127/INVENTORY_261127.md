# NCAAF new features for 2026: inventory and sources (quick-261127-inv-ncaaf-new-features, step 1)

Written before any 2026 outcome join and before any discovery number. Scope: the features phase 1 tested on prior
seasons but could not build for 2026 (`outputs/ncaaf/ncaaf_forward_pnl_261127.md`, "Not built"), plus the
operator-named data: 2026 play-by-play extras, 2026 CFBD games, returning production / transfer portal, QB status.

## What was missing for 2026 and what fills it

| Item | Phase-1 / forward status | Missing input | Source used here | Status after this task |
|---|---|---|---|---|
| N1-N6 (pass/rush splits, havoc, situational, luck, special teams, EPA) | built 2016-2025 only | 2026 play-by-play extras (never extracted) | ESPN summaries already held locally: research crawl (1,416 games, fetched to 2026-11-21) + runtime live store (127 more games fetched to 2026-11-27T02:30Z), frozen in `outputs/ncaaf/inv_features_261127/raw2026_manifest.json`; parsed by phase-1 `pbp_extra.parse_game`, EPA from the FROZEN phase-1 EP model (train-window plays only) | BUILT (3,086 team-games, 1,543 games). Parity: identical code on held 2025 games reproduces phase-1 rows (max abs diff 3.6e-15) |
| V3, N12 (per-team home edge, form, SOS) | library state machine stopped at 2025 | the walk with 2026 admitted | one LibraryState walk 2016 -> 2026 (state carries across seasons) | BUILT (step 3) |
| V4, N7, N9, N10, N11 (FCS tier, schedule/travel, SP+/polls, coach tenure, rivalry/motivation) | needed 2026 CFBD games, coaches, venue context | CFBD `/games` 2026 (venue id, neutral, conference game, week, advance schedule) | **1 CFBD call** (`/games` year 2026 seasonType both, 3,768 rows; quota 2,713 -> 2,712; key from the project .env, never printed). CFBD ids equal ESPN event ids for 2026 (1,619 of 1,620 schedule events, 0 date mismatches). Venues, coaches (incl. 2026 seasons), 2026 weekly AP polls (weeks 1-12), SP+ 2025 final and the 2026 team-season priors were already held | BUILT |
| V1, V2 (alternate half-lives, transformed points) | needed a v7.1 re-walk through 2026 | walks on the full 2016-2026 inputs | phase-1 walk machinery (`cfb_v71_fit.walk_combo`) re-run into `data/research/ncaaf_inv_261127/walks`; a reproduction walk at v7.1's own setting must equal the v7.1 2026 walk | BUILT if the reproduction passes (step 3 audit `walks2026_audit.json`) |
| N8 QB status | DROPPED in phase 1 ("raw plays carry no athlete ids") | a dated starter record | **the held ESPN summaries carry `boxscore.players` passing lines with athlete ids for every season** (probe: 25 of 25 sampled games per season 2016-2026 had both teams' passers). New group **Q**: the team's primary passer (most attempts) in its last ADMITTED game; QB change vs the game before; career primary starts to date (cap 40); his share of season-to-date attempts; his EB-shrunk career yards per attempt minus the league rate | BUILT 2016-2026 (new; not the phase-1 N8 spec). It is a lagged signal: who started last game, never who starts this game |
| Returning production / transfer portal | v7.1 already uses returning_off_ppa_pct, portal_out_stars_sum, talent, recruiting (ALREADY-IN-v7) | the unused columns of the held CFBD team-season priors | `data/research/ncaaf_v7/cfbd/team_season_priors.jsonl` (2014-2026): new group **P** = portal-in stars / count, portal net, returning passing / rushing / receiving PPA share, returning usage, plus early-week interactions | BUILT. Portal columns exist 2021 on only (train seasons 2016-2020 null, imputed with indicators). Portal-in destination is as-of-fetch (approximate point in time); returning values are current-revised |
| J1 joint | needed all of the above | | ridge over every built group | BUILT as a discovery candidate |

## Sources (this task)

| Source | Endpoint / path | Key | Calls | PIT status | Terms note |
|---|---|---|---|---|---|
| ESPN summary (held) | `site.api.espn.com/.../college-football/summary` raw wrappers, research store + runtime live store (read-only) | no | 0 new | post-game record; admitted at kickoff + 5 h (the rule every prior season uses). The 127 runtime-only files were fetched by the live job after kickoff + 5 h; ESPN may revise a summary after the fact (not checkable) | undocumented public API; automated extraction (flag carried from phase-1 register) |
| ESPN scoreboard schedule (held) | `<runtime>/research/ncaaf_v7/schedule.jsonl`, latest record per event observed <= 2026-11-27T12:00Z, frozen to `data/research/ncaaf_inv_261127/schedule2026.jsonl` | no | 0 | scores used only as admitted feature history | as above |
| CFBD `/games` 2026 | `api.collegefootballdata.com/games?year=2026&seasonType=both` | `CFBD_API_KEY` (present in .env) | 1 (+1 account-info call) | schedule / venue fields; projected to the phase-1 non-score whitelist at parse time (scores never read) | CFBD terms permit modelling / backtesting (phase-1 register) |
| CFBD venues, coaches, rankings 2026, SP+, team-season priors (held) | phase-1 caches | | 0 | current-revised (as_published_verified false) | |
| Phase-1 EP model | `data/research/ncaaf_lab_261127/feature_lab/ep_model.json` (sha `01fa582e5981`) | | | fit on train-window plays only; frozen | |

## Not available / not built

- **Point-in-time starting QB for the target game, injuries, depth charts:** no dated source (ESPN rosters and CFBD
  `/roster` are current-only). Group Q uses the last admitted game's passer instead.
- **As-published returning production and portal-in:** CFBD values are current-revised; portal-in destination is
  as-of-fetch. Labelled approximate.
- **CFBD `/stats/game/advanced`, `/ppa`:** current-revised CFBD model output; N2 / N6 are built from ESPN plays instead.
- **Totals:** this task is the spread / margin question; V7 and total cells are not re-run.
