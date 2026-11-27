# NCAAF feature lab: validation screen (quick-261127-3kq T2)

Rule sha256 `ab1c496a81b95c50a8174b9f418f85bf3db12e296ad3db6cb56d25a35a01f39c`. K screen = 71. Validation window only; plain 95% date-clustered CIs (4000 resamples, seed 17). Improvement = comparator loss minus candidate loss, so positive is better. Selection and scoring both use validation, so these intervals are optimistic.

No v7.1 number in the train or validation windows is out-of-sample: the train window lies inside v7.1's own stage-2 fit window (to 2022-11-11), and the validation window is fit sample up to that date and v7.1's grid selection sample after it. Both favour the v7.1 comparator.

| Cell | Candidate | Chosen | Improvement [95% CI] | n | Holm p (screen) |
|---|---|---|---|---|---|
| a_spread | V1 | {"alpha": 1000.0, "model": "ridge", "n_cols": 1, "variant": "hl90"} | -0.0041 [-0.0137, 0.0056] | 1763 | 1.000 |
| a_spread | V2 | {"alpha": 1.0, "model": "ridge", "n_cols": 1, "variant": "cap35"} | 0.0210 [0.0066, 0.0333] | 1763 | 0.207 |
| a_spread | V3 | {"alpha": 1.0, "model": "ridge", "n_cols": 1, "variant": "k25"} | 0.0031 [-0.0053, 0.0123] | 1763 | 1.000 |
| a_spread | V4 | {"alpha": 1000.0, "model": "ridge", "n_cols": 3} | 0.0145 [-0.0256, 0.0560] | 1763 | 1.000 |
| a_spread | V5 | {"alpha": 1.0, "model": "ridge", "n_cols": 4} | 0.0118 [-0.0134, 0.0403] | 1763 | 1.000 |
| a_spread | V6 | {"calibrator": "beta"} | 0.0098 [0.0049, 0.0144] | 1682 | 0.053 |
| a_spread | N1 | {"alpha": 1.0, "model": "ridge", "n_cols": 7} | 0.0020 [-0.0315, 0.0375] | 1763 | 1.000 |
| a_spread | N2 | {"alpha": 1.0, "model": "ridge", "n_cols": 4} | 0.0170 [-0.0143, 0.0522] | 1763 | 1.000 |
| a_spread | N3 | {"alpha": 1000.0, "model": "ridge", "n_cols": 4} | -0.0094 [-0.0337, 0.0168] | 1763 | 1.000 |
| a_spread | N4 | {"alpha": 1.0, "model": "ridge", "n_cols": 4} | 0.0135 [0.0001, 0.0267] | 1763 | 1.000 |
| a_spread | N5 | {"alpha": 1.0, "model": "ridge", "n_cols": 6} | 0.0043 [-0.0144, 0.0243] | 1763 | 1.000 |
| a_spread | N6 | {"alpha": 1000.0, "model": "ridge", "n_cols": 2} | 0.0012 [-0.0020, 0.0045] | 1763 | 1.000 |
| a_spread | N7 | {"alpha": 1000.0, "model": "ridge", "n_cols": 14} | -0.0014 [-0.0365, 0.0296] | 1763 | 1.000 |
| a_spread | N9 | {"alpha": 1000.0, "model": "ridge", "n_cols": 6} | -0.0360 [-0.0939, 0.0259] | 1763 | 1.000 |
| a_spread | N10 | {"alpha": 1000.0, "model": "ridge", "n_cols": 2} | -0.0412 [-0.0826, -0.0017] | 1763 | 1.000 |
| a_spread | N11 | {"alpha": 1000.0, "model": "ridge", "n_cols": 7} | 0.0065 [-0.0245, 0.0406] | 1763 | 1.000 |
| a_spread | N12 | {"alpha": 1000.0, "model": "ridge", "n_cols": 12} | -0.0228 [-0.0557, 0.0095] | 1763 | 1.000 |
| a_spread | J1 | {"alpha": 1000.0, "model": "ridge", "n_cols": 84} | 0.0810 [-0.0183, 0.1859] | 1763 | 1.000 |
| a_spread | J2 | {"alpha": 0.0, "model": "gbm", "n_cols": 84} | 0.0635 [-0.0501, 0.1812] | 1763 | 1.000 |
| a_total | V1 | {"alpha": 1000.0, "model": "ridge", "n_cols": 1, "variant": "hl90"} | -0.0037 [-0.0255, 0.0194] | 1763 | 1.000 |
| a_total | V2 | {"alpha": 1.0, "model": "ridge", "n_cols": 1, "variant": "cap21"} | -0.0055 [-0.0140, 0.0034] | 1763 | 1.000 |
| a_total | V4 | {"alpha": 1.0, "model": "ridge", "n_cols": 3} | 0.0238 [-0.0122, 0.0602] | 1763 | 1.000 |
| a_total | V6 | {"calibrator": "isotonic"} | 0.0078 [0.0027, 0.0128] | 1697 | 0.105 |
| a_total | V7 | {"alpha": 1.0, "model": "ridge", "n_cols": 3} | 0.0266 [-0.0103, 0.0662] | 1763 | 1.000 |
| a_total | N1 | {"alpha": 1000.0, "model": "ridge", "n_cols": 7} | -0.0094 [-0.0357, 0.0206] | 1763 | 1.000 |
| a_total | N2 | {"alpha": 1.0, "model": "ridge", "n_cols": 4} | 0.0007 [-0.0139, 0.0159] | 1763 | 1.000 |
| a_total | N3 | {"alpha": 1000.0, "model": "ridge", "n_cols": 4} | -0.0115 [-0.0377, 0.0140] | 1763 | 1.000 |
| a_total | N4 | {"alpha": 1.0, "model": "ridge", "n_cols": 4} | -0.0039 [-0.0119, 0.0046] | 1763 | 1.000 |
| a_total | N5 | {"alpha": 1000.0, "model": "ridge", "n_cols": 6} | -0.0369 [-0.0804, 0.0078] | 1763 | 1.000 |
| a_total | N6 | {"alpha": 1.0, "model": "ridge", "n_cols": 2} | -0.0006 [-0.0183, 0.0183] | 1763 | 1.000 |
| a_total | N7 | {"alpha": 1000.0, "model": "ridge", "n_cols": 14} | -0.0414 [-0.0702, -0.0117] | 1763 | 1.000 |
| a_total | N9 | {"alpha": 1000.0, "model": "ridge", "n_cols": 4} | 0.0380 [-0.0051, 0.0841] | 1763 | 1.000 |
| a_total | N12 | {"alpha": 1000.0, "model": "ridge", "n_cols": 12} | -0.0156 [-0.0445, 0.0119] | 1763 | 1.000 |
| a_total | J1 | {"alpha": 1000.0, "model": "ridge", "n_cols": 70} | -0.0344 [-0.1293, 0.0593] | 1763 | 1.000 |
| a_total | J2 | {"alpha": 0.0, "model": "gbm", "n_cols": 70} | -0.0794 [-0.2026, 0.0402] | 1763 | 1.000 |
| a_moneyline | V5 | {"alpha": 1.0, "model": "ridge", "n_cols": 4} | 0.0003 [-0.0004, 0.0010] | 1763 | 1.000 |
| a_moneyline | V6 | {"calibrator": "beta"} | 0.0006 [-0.0007, 0.0018] | 1763 | 1.000 |
| a_moneyline | J1 | {"alpha": 1000.0, "model": "ridge", "n_cols": 84} | 0.0030 [-0.0015, 0.0073] | 1763 | 1.000 |
| b_spread | V1 | {"alpha": 1.0, "model": "ridge", "n_cols": 1, "variant": "hl15"} | 0.3736 [-0.3383, 1.1540] | 1715 | 1.000 |
| b_spread | V2 | {"alpha": 1000.0, "model": "ridge", "n_cols": 1, "variant": "cap21"} | 0.0291 [-0.4522, 0.5640] | 1715 | 1.000 |
| b_spread | V3 | {"alpha": 1000.0, "model": "ridge", "n_cols": 1, "variant": "k10"} | -0.0132 [-0.5065, 0.5078] | 1715 | 1.000 |
| b_spread | V4 | {"alpha": 1000.0, "model": "ridge", "n_cols": 3} | -0.0628 [-0.6139, 0.4470] | 1715 | 1.000 |
| b_spread | V5 | {"alpha": 100.0, "model": "ridge", "n_cols": 4} | 0.3722 [-0.4291, 1.3290] | 1715 | 1.000 |
| b_spread | N1 | {"alpha": 1000.0, "model": "ridge", "n_cols": 7} | 0.3311 [-0.6784, 1.3421] | 1715 | 1.000 |
| b_spread | N2 | {"alpha": 1.0, "model": "ridge", "n_cols": 4} | 0.8291 [-0.1279, 1.8623] | 1715 | 1.000 |
| b_spread | N3 | {"alpha": 1000.0, "model": "ridge", "n_cols": 4} | -0.1527 [-1.0293, 0.7484] | 1715 | 1.000 |
| b_spread | N4 | {"alpha": 1000.0, "model": "ridge", "n_cols": 4} | -0.2216 [-0.7755, 0.3704] | 1715 | 1.000 |
| b_spread | N5 | {"alpha": 1000.0, "model": "ridge", "n_cols": 6} | -0.1231 [-0.7059, 0.5203] | 1715 | 1.000 |
| b_spread | N6 | {"alpha": 1000.0, "model": "ridge", "n_cols": 2} | 0.1892 [-0.2886, 0.6762] | 1715 | 1.000 |
| b_spread | N7 | {"alpha": 1.0, "model": "ridge", "n_cols": 14} | 0.4543 [-0.7104, 1.6189] | 1715 | 1.000 |
| b_spread | N9 | {"alpha": 1000.0, "model": "ridge", "n_cols": 6} | -0.3189 [-1.0721, 0.4303] | 1715 | 1.000 |
| b_spread | N10 | {"alpha": 1000.0, "model": "ridge", "n_cols": 2} | -0.4421 [-1.2331, 0.3815] | 1715 | 1.000 |
| b_spread | N11 | {"alpha": 1000.0, "model": "ridge", "n_cols": 7} | 0.0709 [-1.0211, 1.3056] | 1715 | 1.000 |
| b_spread | N12 | {"alpha": 1000.0, "model": "ridge", "n_cols": 12} | 0.2309 [-0.5648, 1.1553] | 1715 | 1.000 |
| b_spread | J1 | {"alpha": 1000.0, "model": "ridge", "n_cols": 84} | 0.5947 [-2.0218, 3.3838] | 1715 | 1.000 |
| b_spread | J2 | {"alpha": 0.0, "model": "gbm", "n_cols": 84} | 0.6883 [-2.3754, 3.7866] | 1715 | 1.000 |
| b_total | V1 | {"alpha": 1000.0, "model": "ridge", "n_cols": 1, "variant": "hl15"} | 0.0225 [-0.4529, 0.4788] | 1715 | 1.000 |
| b_total | V2 | {"alpha": 1000.0, "model": "ridge", "n_cols": 1, "variant": "ng"} | 0.1055 [-0.4181, 0.6317] | 1715 | 1.000 |
| b_total | V4 | {"alpha": 1000.0, "model": "ridge", "n_cols": 3} | 0.1001 [-0.4344, 0.6277] | 1715 | 1.000 |
| b_total | V7 | {"alpha": 1.0, "model": "ridge", "n_cols": 3} | 0.5293 [-0.5252, 1.5475] | 1715 | 1.000 |
| b_total | N1 | {"alpha": 1000.0, "model": "ridge", "n_cols": 7} | -0.1276 [-0.9413, 0.6577] | 1715 | 1.000 |
| b_total | N2 | {"alpha": 1000.0, "model": "ridge", "n_cols": 4} | -0.1306 [-1.0077, 0.7392] | 1715 | 1.000 |
| b_total | N3 | {"alpha": 1000.0, "model": "ridge", "n_cols": 4} | 0.0236 [-0.5371, 0.5966] | 1715 | 1.000 |
| b_total | N4 | {"alpha": 1000.0, "model": "ridge", "n_cols": 4} | 0.0059 [-0.4709, 0.4375] | 1715 | 1.000 |
| b_total | N5 | {"alpha": 1000.0, "model": "ridge", "n_cols": 6} | -0.7358 [-1.6528, 0.1307] | 1715 | 1.000 |
| b_total | N6 | {"alpha": 1.0, "model": "ridge", "n_cols": 2} | 0.3282 [-0.4843, 1.1500] | 1715 | 1.000 |
| b_total | N7 | {"alpha": 1000.0, "model": "ridge", "n_cols": 14} | -0.9436 [-2.4328, 0.5691] | 1715 | 1.000 |
| b_total | N9 | {"alpha": 1000.0, "model": "ridge", "n_cols": 4} | 0.3285 [-0.3965, 1.0445] | 1715 | 1.000 |
| b_total | N12 | {"alpha": 1000.0, "model": "ridge", "n_cols": 12} | -0.1241 [-1.2299, 0.9537] | 1715 | 1.000 |
| b_total | J1 | {"alpha": 1000.0, "model": "ridge", "n_cols": 70} | -1.8210 [-4.1833, 0.5052] | 1715 | 1.000 |
| b_total | J2 | {"alpha": 0.0, "model": "gbm", "n_cols": 70} | -4.5136 [-7.9883, -1.1313] | 1715 | 1.000 |

Shortlist (at most 3 per cell, plain 95% lower bound above 0):

- a_spread: V2, N4, V6
- a_total: V6
- a_moneyline: none
- b_spread: none
- b_total: none
