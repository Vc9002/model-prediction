# NFL moneyline: can the winner be predicted more accurately than `nfl-elo-trend-lr-v4`? (2026-12-03)

Replay research for roadmap F2 and F3. Nothing under `src/` or `config/` changed; nothing was promoted.
Plan written before any candidate was scored: `PLAN.md` (one edit before scoring, the neutral-site
rule). Full tables: `tables.md`, `results.json`. Script: `scripts/nfl_research/ml_accuracy_261203/study.py`.

## Short answer

- **Yes on replay, mostly by using the line.** A spread-derived moneyline scores log loss 0.609 to 0.613
  against the champion's 0.642 to 0.644 and picks the winner 3.3 to 3.9 points more often, with lower
  log loss in every season scored. That is at the **closing** line, a kickoff decision, later than
  serving. On opening lines the log-loss gain is about 0.019 to 0.022.
- **The margin-implied model's gain is the line.** The structural margin and efficiency inputs in
  `nfl-moneyline-margin-v1` add nothing measurable over the line alone.
- **Refitting the champion's regression gives a small, fragile gain.** One refit passes the rule
  narrowly; the two log-odds forms miss it. None moves winner-correct measurably.
- **No main window is blind.** "Supported on replay" is not forward confirmation.
- **That the replayed champion is the champion as it served is not established:** one stored packet
  reproduces exactly, 14 older stored rows do not (see the reproduction table).

## Headline table

Differences are candidate minus champion on the same games (negative is better), with a 95% bootstrap
over whole game weeks. Line candidates use the closing line.

**All scoreable games 2019-2026 (`M_V7`: 2021-2026)**

| Model | Games | Winner | Brier | Log loss | Cal. slope | Log-loss diff | Brier diff |
|---|---|---|---|---|---|---|---|
| Champion v4 | 2132 | 63.1% | 0.2255 | 0.6423 | 1.34 | | |
| R_ELO_TREND (champion form, refit) | 2132 | 63.6% | 0.2232 | 0.6372 | 1.08 | -0.0051 [-0.0092, -0.0010] | -0.0023 [-0.0041, -0.0005] |
| R_LOGIT_TREND (log-odds Elo + trend) | 2132 | 64.1% | 0.2226 | 0.6364 | 0.95 | -0.0059 [-0.0117, +0.0001] | -0.0029 [-0.0052, -0.0006] |
| R_LOGIT (log-odds Elo) | 2132 | 64.1% | 0.2224 | 0.6362 | 0.97 | -0.0061 [-0.0123, +0.0003] | -0.0031 [-0.0056, -0.0005] |
| L_FIXED (line only, scale 13.5) | 2132 | 66.5% | 0.2111 | 0.6097 | 0.88 | -0.0326 [-0.0438, -0.0210] | -0.0144 [-0.0190, -0.0097] |
| L_FIT (line only, fitted) | 2132 | 66.5% | 0.2106 | 0.6085 | 0.99 | -0.0337 [-0.0432, -0.0241] | -0.0149 [-0.0189, -0.0108] |
| Champion v4, 2021 on | 1598 | 62.7% | 0.2262 | 0.6438 | 1.28 | | |
| M_V7 (`nfl-moneyline-margin-v1`) | 1598 | 66.6% | 0.2125 | 0.6130 | 0.89 | -0.0308 [-0.0430, -0.0188] | -0.0137 [-0.0189, -0.0088] |
| reference: raw Elo | 2132 | 63.3% | 0.2233 | 0.6374 | 1.06 | -0.0049 [-0.0107, +0.0010] | -0.0022 [-0.0046, +0.0003] |
| reference: home advantage only | 2132 | 53.5% | 0.2498 | 0.6929 | | +0.0506 [+0.0410, +0.0601] | +0.0243 [+0.0198, +0.0289] |

Winner-correct differences in points: R_ELO_TREND +0.5 [-0.7, +1.7]; R_LOGIT_TREND +0.9 [-0.3, +2.2];
R_LOGIT +1.0 [-0.5, +2.4]; L_FIXED and L_FIT +3.3 [+1.8, +4.9]; M_V7 +3.9 [+2.1, +5.7].

**Games after the champion's coefficient fit ended (2025-09-12 on, 445)**

| Model | Winner | Brier | Log loss | Slope | Log-loss diff | Brier diff |
|---|---|---|---|---|---|---|
| Champion v4 | 63.8% | 0.2226 | 0.6353 | 1.43 | | |
| R_ELO_TREND | 63.4% | 0.2195 | 0.6281 | 1.14 | -0.0072 [-0.0167, +0.0023] | -0.0031 [-0.0072, +0.0012] |
| R_LOGIT_TREND | 64.3% | 0.2189 | 0.6258 | 1.07 | -0.0095 [-0.0211, +0.0020] | -0.0037 [-0.0086, +0.0012] |
| R_LOGIT | 64.7% | 0.2191 | 0.6266 | 1.07 | -0.0087 [-0.0215, +0.0037] | -0.0034 [-0.0090, +0.0019] |
| L_FIXED | 66.3% | 0.2132 | 0.6128 | 0.88 | -0.0225 [-0.0436, -0.0018] | -0.0094 [-0.0186, -0.0003] |
| L_FIT | 66.3% | 0.2120 | 0.6103 | 1.00 | -0.0250 [-0.0428, -0.0074] | -0.0106 [-0.0186, -0.0026] |
| M_V7 | 65.6% | 0.2140 | 0.6151 | 0.89 | -0.0202 [-0.0405, -0.0005] | -0.0085 [-0.0173, -0.0000] |

**After 2026-10-08 (113 games; the only slice unused for margin-v1 against v4; decides nothing).**
Log-loss differences: R_ELO_TREND -0.0165, R_LOGIT_TREND -0.0228, R_LOGIT -0.0222, L_FIXED -0.0498,
L_FIT -0.0483, M_V7 -0.0543. Winner-correct: champion 66.4%, line models 71.7%.

## Verdicts (rule fixed in `PLAN.md`)

| Candidate | Holm p | Seasons with lower log loss | Verdict |
|---|---|---|---|
| R_ELO_TREND | 0.042 | 7 of 8 | Supported on replay, narrowly |
| R_LOGIT_TREND | 0.101 | 6 of 8 | Inconclusive (interval includes zero) |
| R_LOGIT | 0.101 | 6 of 8 | Inconclusive (interval includes zero) |
| M_V7 | below 0.001 | 6 of 6 | Supported on replay, at the close |
| L_FIXED | below 0.001 | 8 of 8 | Supported on replay, at the close |
| L_FIT | below 0.001 | 8 of 8 | Supported on replay, at the close |

- **R_ELO_TREND is a weak pass.** Its gain (0.0051) is below what the design detects at 80% power
  (0.0058), the Holm p is near the line, the post-fit window includes zero and 2019 was slightly worse.
  It is level with raw Elo on point estimates (log loss 0.6372 against 0.6374; the two were not
  compared pairwise), so the gain amounts to undoing the champion's compression of Elo. The 2026-season
  refit puts 4.22 on `elo_probability` and 0.020 on `trend_gap`, against 2.62 and 0.050 in v4.
- The two log-odds refits have better slopes and slightly lower log loss than R_ELO_TREND but noisier
  differences. The three refits were not compared with each other.
- **M_V7** gives a large stable gain and is a little over-confident. Nothing is fitted here, but its
  engine constants were hand-set in 2026 by people who had seen these seasons.
- The comparisons of M_V7 with L_FIT, of the structural margin alone, and of openers on the 332 games
  after the champion's fit were added after the plan was written. None decides a verdict.
- **Decomposition** (log loss, first minus second): M_V7 minus L_FIXED +0.0018 [-0.0014, +0.0050];
  M_V7 minus L_FIT +0.0033 [-0.0008, +0.0073]; L_FIT minus L_FIXED -0.0011 [-0.0035, +0.0012]. The
  structural margin with line weight zero is worse than the champion (+0.0174 [+0.0003, +0.0344]).
- **L_FIT** has the lowest log loss and best calibration (slope 0.99, calibration error 2.7 points) but
  cannot be separated from M_V7 or L_FIXED. Its 2026 fit is -0.035 + 0.151 per point of home
  favouritism in log-odds; the engine's base-10 scale 13.5 equals 0.171 per point.

## Decision time

The stored schedule line is a close with no capture time, so closing results describe a kickoff
decision. Opening lines (825 games, 2023-10-19 to 2026-10-08; time unknown but before kickoff) bracket
serving from the other side.

| Model (same 825 games) | Winner open / close | Brier open / close | Log loss open / close | Log-loss diff vs champion, open | At close |
|---|---|---|---|---|---|
| Champion v4 | 64.5% | 0.2243 | 0.6396 | | |
| M_V7 | 66.4% / 67.0% | 0.2155 / 0.2125 | 0.6206 / 0.6130 | -0.0190 [-0.0347, -0.0022] | -0.0266 [-0.0419, -0.0102] |
| L_FIXED | 66.7% / 67.8% | 0.2144 / 0.2112 | 0.6181 / 0.6097 | -0.0215 [-0.0378, -0.0039] | -0.0299 [-0.0454, -0.0126] |
| L_FIT | 66.7% / 67.8% | 0.2144 / 0.2111 | 0.6179 / 0.6095 | -0.0217 [-0.0348, -0.0075] | -0.0301 [-0.0428, -0.0161] |

The same model loses about 0.008 log loss from close to open, intervals touching zero. On the 332
opener games after the champion's fit ended, opener versions are ahead in point estimate (-0.0065 to
-0.0143) but every interval includes zero.

## Favoured-side reliability (1,598 shared games, 2021-2026: games, mean predicted %, share won %)

| Model | 50-60 | 60-70 | 70-80 | 80+ |
|---|---|---|---|---|
| Champion | 828, 54.8, 54.7 | 563, 64.2, 68.4 | 197, 73.5, 78.7 | 10, 81.2, 90.0 |
| R_ELO_TREND | 646, 54.9, 54.0 | 554, 64.7, 65.5 | 337, 74.4, 73.9 | 61, 82.4, 85.2 |
| R_LOGIT | 653, 55.0, 55.1 | 506, 64.5, 64.4 | 321, 74.3, 73.5 | 118, 84.6, 82.2 |
| M_V7 | 382, 56.1, 54.2 | 541, 64.5, 62.5 | 407, 74.8, 72.0 | 268, 86.3, 84.3 |
| L_FIT | 369, 56.9, 54.5 | 629, 63.3, 62.8 | 391, 74.0, 73.9 | 209, 85.3, 86.6 |

## Holdouts already read

- 2025-11-20 to 2026-02-08: v4's own locked holdout.
- 2024-09-22 to 2026-10-08: margin-v1 against v4 (commit `3c6c6aca`), so the margin model's gain was known.
- 2021-2026 and 2016-2020: spread and total replays and searches on the v7 engine.
- 2026 to about 12-01: the 12-03 scorecard and ledger reviews of v4.
- Before `PLAN.md` was written, this study also printed v4 alone on its three windows.

## Point in time and data checks

- Elo and trend use `build_walk_forward_rows` (earlier Eastern dates only). At neutral sites (64 in the joined data, 2016 on) scoring
  uses venue-neutral Elo, as serving does.
- Refits are fitted on earlier seasons only.
- Efficiency inputs use game days strictly before the game's own date. Store start times mix Eastern
  clock labelled `Z` with true UTC; passing an ESPN-stamped night game to the efficiency engine as a
  timestamp would admit its own statistics.
- 2,867 of 2,867 walk-forward rows joined the schedule file with matching outcomes and dates. The line's
  sign agrees with the moneyline favourite on 2,846 of 2,862 games. Ties and 2016 warm-up games are not
  scored.

## Reproduction of earlier numbers

Some entries were checked by hand outside the script and are not in `results.json`: the history count,
the stored rows' date and workbook, the artifact-window scores and the with-neutral-rule figure.

| Check | Result |
|---|---|
| Serving-path packet of 2026-10-29 | Reproduced: Elo 0.654576, home probability 52.5141%, 2,868 history games |
| 14 champion rows stored 2026-10-04 in the Flat workbook | **Not reproduced**: mean gap 4.9 probability points, largest 11.9 |
| v4 artifact fit (366 / 146 / 122 games, holdout Brier 0.2047) | **Not reproduced**: 302 / 146 / 121, Brier 0.2179 |
| `3c6c6aca` champion Brier 0.2198, 66.0% winner (594 games) | Reproduced as 0.2199, 66.0% without the neutral-site rule; 0.2201, 65.7% with it |
| Same, margin-v1 0.2071, 67.3% | Close: 0.2068, 67.5% |
| Same, "line alone" 0.2068, structural only 0.2277 | **Not reproduced**: 0.2051 and 0.2320; exact definitions not found in the repo |

Possible causes, neither tested: the 10-04 rows predate commits that changed loader, trend and Elo code
(`338742cd`, `d0efb3bd`, `611fdd78`); v4's fit window starts 2024-08-18 and today's loader drops July and
August games, and the 64 missing fit rows look like preseason games. If v4 was fitted on a different
rating history from the one it now serves on, that could explain its under-confidence. This is an
inference, not a finding.

## What could not be established

1. Accuracy of a line-based moneyline at the real serving time: no timestamped pregame line history
   covers past seasons.
2. Anything blind or forward. Margin-v1's Flat rows since 11-15 are in the runtime ledger and were not
   opened.
3. Parity of champion rows served after 10-29 (one packet checked).
4. Why the figures marked "not reproduced" differ.
5. Exact repeatability of the efficiency engine: two runs moved `M_V7` log loss and Brier by up to
   0.00005 (structural only by up to 0.0002). No verdict changed.
6. Efficiency inputs are current-vintage weekly statistics; pre-2026 quarterbacks come from earlier-game
   attempts, not actual starters; injury penalties exist only from 10-16 (15 games).
7. The replay passes the Rams' schedule code `LA` to the injury check, which may not match, so a Rams
   quarterback penalty could be missing from `M_V7` (no affected game was found). The two run-to-run
   drift figures in item 5 come from a first run whose output was overwritten.
8. Early-season serving: all games are scored here; the serving slate has a team-history gate.

## If the operator wants a change

Nothing was run or edited. On the measurements the best is a line-based moneyline: `L_FIT` has the
lowest log loss, and `nfl-moneyline-margin-v1` is the only line form that exists as an artifact and is
statistically indistinguishable from it. The promotion command that would apply to margin-v1 (the
evidence id is a placeholder; no such record exists):

    python -m model_prediction.model_promotion promote --new nfl-moneyline-margin-v1 --sport NFL --market moneyline --approved-by operator --evidence ml-accuracy-261203 --market-evidence-unavailable-reason "judged on prediction accuracy (operator directive 2026-11-28); no market-relative study"

**It would not work today, and would not be enough if it ran:** margin-v1 is not registered in
`config/production.yaml`; its method is not `logistic_regression`, so loading it as the moneyline
artifact raises; NFL moneyline serving reads `config/model.yaml` `models.NFL.production_artifact`, which
`promote` does not edit; and the artifact is marked `qualified: false` and hash-bound to spread v7 while
v7.2 serves spread. It needs a serving path, a registry entry and a `model.yaml` change first. `L_FIT`
would also need a home-line feature in `validation.py` and `learned_forward.py` kept in literal step,
with a decision-time quote and a fail-closed `NO_CALL_*` path.

**Smallest change that fits the current serving path:** `R_ELO_TREND` (also a natural fallback when no
line is captured). No artifact exists; the 2026 coefficients are intercept -2.2077, `elo_probability`
4.2175, `trend_gap` 0.0201, fitted on 2,689 earlier-season games.

**Check first:** the auto-buyer blacklists `nfl-elo-trend-lr-v4` by model id
(`portfolio/auto_executor.py`), so a new id would not inherit that; and a line-based moneyline will sit
close to quoted prices, changing what the paper ledgers pick.

## Reproduce

From a checkout with `PYTHONPATH=src`:
`python scripts/nfl_research/ml_accuracy_261203/study.py --data-root <data folder>`. It runs
single-threaded at below-normal priority and writes only `results.json` and `tables.md`.
