# NCAAB total v9 same-game read on 2026-27 (quick 261208-ncv9)

Operator approval 2026-12-08, despite the failed dev gate: "total v9 comparison on this season's games / yes".
Label on the result: dev gate FAILED: line-aware 2023 bias -1.07, limit 1.0

v9_artifact_hash     0fa27dbfde8273f3869d441d9b9fa9ac8c28901d838fb79c88ead9617c9ee814
v8_artifact_hash     ab481d20ad0f297e3d64d9939e7b444dadb751bbcf22f2c422604153f493c398
v7_artifact_hash     68b3b928e668f7f51ad8b057c0b66c9afefb860685f0a20672607cfd93b9fc24
v71_artifact_hash    e360f067e6693c9a6e62a892070be0d16bd52f154179abdae07a754d8f3cb49f
v6_artifact_hash     fe0155c5db84600a42cfc1077e2c7d3377d3888a637c80a02e3350a57b2cca61
eval_script_sha256   0e239b3decda725e9f0d1839e0ac5c4b676638047c8c0ab7d29bbee0b32c64b8
model_module_sha256  91e44ef57e0d44ccc21079c2c4070421b699d6673a5bb74517ddcf17f7082e8b

Reading rule: v9 over v6, paired RMSE and MAE gain, 2,000 date-cluster resamples: SUPPORTED if both 95% lower bounds are > 0; NOT CONTRADICTED if both point gains are >= -0.05; else CONTRADICTED. Population A is primary.
The reading is taken from the line-aware table only.

Games through 2026-12-07 ET inclusive.
Population A (n=855): games with a final and a final pre-tip served ncaab-total-v6 Flat row. Pre-tip means created before both the ledger's stored start and ESPN's start; rows stamped one second before tip are excluded. Superseded rows are kept (they were served before a later run); archived, removed and void rows are excluded. Chosen rows in A: 729 settled, 126 superseded. v6 is the stored row; v8, v9, v7, v7.1 get the same line and history strictly before the game day.
Line-aware table (primary): v6, v8 and v9 means use the line; v7 and v7.1 means are line-free (line used only for their over/under probabilities).
Line-free table (descriptive, no reading attached): same games; v9 raw, v8 stage 1, v7, v7.1; MAE, RMSE and paired date-cluster gains of v9 raw over each, with an early (n_min < 8) / mature split. Stored v6 raw_model_total appears as one all-games row on the 824 games that have it, with every model rescored on those games.
Population B: not scored, replay gate failed (MAD 0.530 > 0.25).
Comparators: v6, v7, v7.1, v8, v9.
Withheld: v6 signed bias and every v6 split or calibration table; each model's mean predicted total; any mean difference between model predictions. Not scored: v6.1 and W3.
Read once: marker ncaab_total_v9_same_game_261208. A crashed run may resume only with the same hashes and PREREG.md, from the inputs it saved before claiming.
