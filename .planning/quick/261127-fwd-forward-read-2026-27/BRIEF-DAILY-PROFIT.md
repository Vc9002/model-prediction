# Rerun: improve accuracy AND daily profitability (shared brief, all sports)

Operator (2026-11-27): "rerun investigate and model improvement and research, but our goal is to improve accuracy and
profitability, whether on edge-scaled units or 1U flat. I just care about being profitable over every day."
Not interested in beating a closing line/market benchmark per se: judge (1) ACCURACY vs ACTUAL RESULTS (served vs
candidate) and (2) PnL, DAILY. Prior phase conclusions are in outputs/model_research_report_261127.md and the
per-sport docs outputs/{ncaab,ncaaf,nba}/*_261127.md; BRIEF.md in this dir has the protocol/traps (read first).

## What "profitable every day" means here (be honest in the doc)
No rule can guarantee every day positive. Measure and optimise: mean daily PnL, median daily PnL, % of positive days,
worst day, max drawdown, daily Sharpe-like ratio, longest losing streak, with bootstrap CIs resampled BY DAY. State
the probability of a positive day implied by bets/day and hit rate. Day = Eastern game day of the event. Report for
BOTH sizings: (a) 1U flat; (b) edge-scaled units exactly as the live buyer/ledger rule (read the code, read-only;
1.0-2.0U Kelly/edge-scaled; per-game cap shared across markets; daily exposure caps as the buyer has them). Also
explore risk controls that smooth daily PnL: one bet per game (no both-sides logging: dedupe per game and market,
both sides logged earlier made some results mechanical), per-day exposure cap, max bets/day, skipping thin/wide
quotes, diversifying across markets/sports. These are legitimate levers for daily consistency.

## Overfitting guard (the key honesty point)
Real two-sided Polymarket asks exist ONLY for 2026-27 (a few weeks). So:
1. Develop models/probabilities on prior seasons only (frozen <=2025-26 fits) with the accuracy criteria (Brier/MAE),
   plus rule discovery on a prior-season PROXY price (ESPN consensus fair + 1c + fee) where useful.
2. For betting rules/thresholds that need real asks: split the 2026-27 settled days CHRONOLOGICALLY: development days
   (earliest ~60% of days with real quotes) vs TEST days (latest ~40%). Pick rules ONLY on development days (the finite
   grid and K stated and committed BEFORE reading test-day outcomes), pin sha, read test days ONCE. Additionally
   run a day-by-day expanding walk-forward (rule for day d chosen with days < d only). Report both.
3. Then FORWARD: build a read-only daily scoreboard script (no writes to ledger/state) that, each day, scores the pinned
   rules on newly settled games and appends to outputs/<sport>/daily_scoreboard_261127.jsonl so the operator can track
   fresh days without further tuning. Do not schedule it; document how to run.
Never pick a rule by looking at test-day PnL. Report K (rules tried) and Holm/Bonferroni or a deflated Sharpe-style
note. Everything on 2026-27 settled games is PROVISIONAL where earlier phases read those games.

## Candidates to carry (from earlier research; build/choose, do not re-derive)
NCAAB: total-v6 bias correction (shift -1.79 / total-v6-bc ridge), V10-type shrink, line-implied moneyline probability,
spread v7 margin correction; NCAAF: v7.1 (+V6 cover calibration, +V7 total feature, V2 cap-35 optional), v6.2/v5
served; NBA: served v9/v9.2/lr-v5, line-anchored margin fit (margin = a + b*line), V10 shrink, anchor-v10 (one row per
game/market!), availability term. Combine/ensemble, agreement filters (bet only when two models agree on side),
calibrated-probability edge thresholds, price-range filters (avoid longshots/heavy favourites if validation says so),
side filters, market-type filters, favourite/underdog. Fee = 0.07*p*(1-p) (also report the rebated-fee sensitivity
0.0695*30%). First-sighting key at the real two-sided ask; stale-close filter n/a; NCAAB spread = ncaab-spread-v7 rows
from 2026-11-21 only; NBA ask recovered from snapshot; flags 'True'/'False' strings; NCAAF Main rows are priced
off ESPN consensus: use verified Polymarket quotes only.

## Deliverables per sport
Code scripts/<sport>_research/daily_261127/, outputs outputs/<sport>/daily_261127/, quick dir
.planning/quick/261127-daily-<sport>/, doc outputs/<sport>/<sport>_daily_profit_261127.md with, at the top: (1) accuracy
table served vs best candidate; (2) daily PnL table for served-as-served vs pinned rules, both sizings, dev vs test
days; (3) the daily PnL series (date, bets, units staked, PnL) for the best pinned rule; (4) honest verdict (profitable /
not distinguishable from zero / losing), % positive days with CI, and what n of days would be needed to show a given
daily edge. Tests incl. one-read guard failing when removed; ruff clean; commit by explicit pathspec (git add --
paths; git commit --only ... -- paths); trailer Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>. n_jobs=1,
<=2 workers (host memory pressure). No src/config/calibrator/ledger/buyer-state edits; nothing served or promoted.
No American odds. Do not touch outputs/ncaab/research_261120/read_log.jsonl or other sessions' dirty files. No
real-money actions. Write SUMMARY.md if the harness allows; otherwise say so.
