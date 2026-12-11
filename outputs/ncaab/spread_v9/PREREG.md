# NCAAB spread v9 same-game read on 2026-27 (quick 261208-nsv9)

Operator, 2026-12-08: "call fable on creating ncaab spread v9, improved and overrhaueld from v8 learn from mistakes. plan it and then execute it and then run the same game comaprsion on this seasons game".
Label on the result: dev gate FAILED (G1: no candidate survived diag, so the out-of-fold RMSE gain is 0.000). G2 to G5 passed.

v9 equals v8R by construction (no candidate survived diag), so differences against v8R/v8RL are zero and any gain over served v8 measures only the refit through 2025-26 and the line layer.

artifact hash          9d3bdc7951f76b938ab5e39ee6c3ece137fefe75af82dadc8fd9274275b02187
eval_spread_v9.py      8fa75be1eec4b4fb420c06c727af0d48fa580668f20475ea970897ba73691d72
ncaab_spread_v9.py     d626e33b3de1ebe3864fd0ba7efd2104ae5133746247e7c03efa43cd03902bf8
v8 artifact file       fa6a40bb3a20a9534a0981b5c7e74fd23fd904cd6cd07a08727663ef44e8b69d
ncaab_spread_v8.py     68d665b354a2a89800b95ebeb92cb9dd1e22abaed323a2e64b74231d972cedce
ncaab_v7_serving.py    bcf003632b4952e18fbea25c9136337be5e7e788c0de96ecfe406bc2faad9de8
eval_spread_v8.py      27d6bdb7bf124913b1b289533ad9fcaf18f82713c8ae47a3e1e6dbad3c1551eb
evaluate.py            b3dedf8ea325dba00c6dbac85af24e597bba430ab1294f49d162cfb49460d35a
lab_common.py          f2da1a98c1c8b46529a9768848ece17f7b9c7c63f9ed274ba3f857b7749e8e5f
line_resolutions.json  370dc7d52a74b65612ac9cce6094e7fe39901471fe4a388d8023dcaade176e1f

Games through 2026-12-07 ET inclusive.
Populations: R (n=1621), all D1-vs-D1 finals, replayed; primary. RL (n=1420), R with a pre-tip Flat spread line. S (n=48), stored served v8 rows: levels only, no intervals, no reading.
Pre-tip means created before both the row's stored start and the scoreboard start; rows stamped within one second of tip are excluded. Superseded rows are kept; removed, archived and voided rows are excluded, as are rows older than a void of their game and market.
Line: the most balanced row of the latest pre-tip run, oriented by team name; games whose ask is more than 10 points from 50% are dropped. One sign mismatch (401911230) confirmed real from market data.
Replay inputs: serving's FeatureStore history before the game day and serving's box folders. v8 reproduction on 95 stored rows: margin median 0.0002, p95 0.0005; margin scale max difference 0.00005.

Tables, never merged:
(a) market-free on R (primary): v9 raw against v8 and against v8R.
(b) line-aware on RL: v9L against v8L and against v8RL.
(c) line-aware on RL: v9L against v8 as served; includes deference to the line.
Metrics: margin MAE, RMSE and bias; winner-correct; win Brier and log loss; cover Brier and log loss at the stored line (b and c); calibration bins; paired differences with 2,000 date-cluster resamples, seed 20261208.
Splits: early or mature (n_min < 8, counted from history), neutral, favourite size by the line (under 6, 6 to 12, 12 to 18, 18 or more, no line), month (counts and paired differences only).

Reading rule, per comparison, on paired RMSE and MAE gain: SUPPORTED if both 95% lower bounds are > 0; CONTRADICTED if either 95% upper bound is < 0; else NOT DISTINGUISHABLE. Known in advance: v9 against v8R and v9L against v8RL are zero and read NOT DISTINGUISHABLE.

Withheld: spread v7, v6, v7m and the focus ridge are not scored; no error of v7_mean, no mean(v8 - v7), no mean predicted margin of any model; no tip-time split, edge-band subset or pick record.
Read once: marker ncaab_spread_v9_same_game_261208. A crashed run may resume only with the same hashes, PREREG.md, addendum and prediction frame, from the finals saved before claiming.
