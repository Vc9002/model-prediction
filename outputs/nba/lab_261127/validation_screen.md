# NBA feature lab - validation screen (quick-261127-3kr T2)

Rule `nba-feature-lab-rule-1` sha256 `9b248c3c8e9ad15f`, mode real. Screen K = 91. Primary: MAE or Brier improvement vs served (target a), MSE improvement vs line-only (target b); positive = candidate better. Plain 95% bounds; Holm over the screen.

| candidate | chosen | n | primary | point [95%] | Holm p | shortlisted |
|---|---|---|---|---|---|---|
| a|spread|V1 | l1, alpha 1 | 853 | mae | 0.0169 [-0.3550, 0.3145] | 1.000 |  |
| a|total|V1 | l1, alpha 1000 | 853 | mae | -0.4904 [-0.7666, -0.2134] | 1.000 |  |
| a|spread|V2 | hflat, alpha 1 | 853 | mae | -0.0939 [-0.5374, 0.2508] | 1.000 |  |
| a|total|V2 | h10, alpha 1000 | 853 | mae | -0.5377 [-0.7921, -0.2753] | 1.000 |  |
| a|spread|V3 | huber10, alpha 1 | 853 | mae | -0.0649 [-0.3899, 0.2193] | 1.000 |  |
| a|spread|V4 | k5, alpha 1 | 853 | mae | -0.0430 [-0.4603, 0.2848] | 1.000 |  |
| a|total|V4 | k5, alpha 1000 | 853 | mae | -0.5763 [-0.8705, -0.2789] | 1.000 |  |
| a|spread|V5 | k41, alpha 1 | 853 | mae | -0.1099 [-0.5400, 0.2287] | 1.000 |  |
| a|total|V6 | served, alpha 1000 | 853 | mae | -0.2029 [-0.4576, 0.0418] | 1.000 |  |
| a|spread|V7 | m3_250_mft_100, alpha 1000 | 853 | mae | -0.1816 [-0.5584, 0.1230] | 1.000 |  |
| a|total|V7 | m3_1500_mft_100, alpha 1000 | 853 | mae | -0.4505 [-0.7369, -0.1647] | 1.000 |  |
| a|spread|V8 | buckets, alpha 1 | 853 | mae | -0.0978 [-0.5044, 0.2379] | 1.000 |  |
| a|total|V8 | buckets, alpha 1000 | 853 | mae | -0.5965 [-0.9124, -0.2879] | 1.000 |  |
| a|spread|V9 | r0.6, alpha 10 | 853 | mae | -0.0859 [-0.5268, 0.2598] | 1.000 |  |
| a|total|V9 | r0.6, alpha 1000 | 853 | mae | -0.6092 [-0.9194, -0.3033] | 1.000 |  |
| a|cover|V10 | logit_slope | 853 | brier | 0.0153 [0.0075, 0.0234] | 0.023 | yes |
| a|over|V10 | isotonic | 853 | brier | 0.0003 [-0.0010, 0.0016] | 1.000 |  |
| a|moneyline|V10 | beta | 853 | brier | -0.0014 [-0.0034, 0.0007] | 1.000 |  |
| a|spread|N1 | group, alpha 1000 | 853 | mae | -0.1843 [-0.5267, 0.0854] | 1.000 |  |
| a|total|N1 | group, alpha 1000 | 853 | mae | -0.9013 [-1.2716, -0.5455] | 1.000 |  |
| a|spread|N2 | group, alpha 100 | 853 | mae | -0.0358 [-0.4166, 0.2806] | 1.000 |  |
| a|total|N2 | group, alpha 1000 | 853 | mae | -0.9111 [-1.2867, -0.5459] | 1.000 |  |
| a|spread|N3 | group, alpha 1 | 853 | mae | -0.1161 [-0.5216, 0.2134] | 1.000 |  |
| a|total|N3 | group, alpha 1000 | 853 | mae | -0.6850 [-1.0067, -0.3670] | 1.000 |  |
| a|spread|N4 | group, alpha 100 | 853 | mae | -0.1025 [-0.5296, 0.2343] | 1.000 |  |
| a|total|N4 | group, alpha 1000 | 853 | mae | -1.0876 [-1.4795, -0.7100] | 1.000 |  |
| a|spread|N5 | group, alpha 100 | 853 | mae | -0.0947 [-0.5293, 0.2480] | 1.000 |  |
| a|total|N5 | group, alpha 1000 | 853 | mae | -0.7314 [-1.0675, -0.3967] | 1.000 |  |
| a|spread|N6 | group, alpha 1000 | 853 | mae | 0.0452 [-0.2321, 0.2955] | 1.000 |  |
| a|total|N6 | group, alpha 1000 | 853 | mae | -0.6373 [-0.9512, -0.3181] | 1.000 |  |
| a|spread|N7 | group, alpha 1 | 853 | mae | -0.1138 [-0.5456, 0.2302] | 1.000 |  |
| a|total|N7 | group, alpha 1000 | 853 | mae | -0.6094 [-0.9206, -0.3048] | 1.000 |  |
| a|spread|N8 | group, alpha 1 | 853 | mae | -0.1460 [-0.5785, 0.2006] | 1.000 |  |
| a|total|N8 | group, alpha 1000 | 853 | mae | -0.8968 [-1.2771, -0.5236] | 1.000 |  |
| a|spread|N9 | group, alpha 1 | 853 | mae | -0.0217 [-0.3068, 0.2497] | 1.000 |  |
| a|total|N9 | group, alpha 1000 | 853 | mae | -0.5956 [-0.8872, -0.3053] | 1.000 |  |
| a|spread|N10 | group, alpha 1000 | 156 | mae | -1.0538 [-1.7659, -0.3917] | 1.000 |  |
| a|total|N10 | group, alpha 1 | 156 | mae | -0.2991 [-0.7284, 0.1781] | 1.000 |  |
| a|spread|N11 | group, alpha 1 | 853 | mae | 0.0871 [-0.2325, 0.3882] | 1.000 |  |
| a|total|N11 | group, alpha 1000 | 853 | mae | -0.5610 [-0.8292, -0.2840] | 1.000 |  |
| a|spread|N12 | group, alpha 100 | 853 | mae | -0.0939 [-0.5270, 0.2429] | 1.000 |  |
| a|total|N12 | group, alpha 1000 | 853 | mae | -0.6395 [-0.9528, -0.3330] | 1.000 |  |
| a|spread|J1 | all, alpha 1000 | 853 | mae | -0.0813 [-0.3499, 0.1652] | 1.000 |  |
| a|spread|J2 | all | 853 | mae | -0.1688 [-0.3997, 0.0548] | 1.000 |  |
| a|total|J1 | all, alpha 1 | 853 | mae | -0.9544 [-1.4492, -0.4907] | 1.000 |  |
| a|total|J2 | all | 853 | mae | -0.8882 [-1.2487, -0.5223] | 1.000 |  |
| b|spread|V1 | l1, alpha 1000 | 2193 | mse | -0.0245 [-0.1197, 0.0712] | 1.000 |  |
| b|total|V1 | l30, alpha 1000 | 2193 | mse | -0.0052 [-0.3778, 0.3573] | 1.000 |  |
| b|spread|V2 | hflat, alpha 1000 | 2193 | mse | -0.0856 [-0.2706, 0.0974] | 1.000 |  |
| b|total|V2 | h10, alpha 1000 | 2193 | mse | 0.0066 [-0.1071, 0.1194] | 1.000 |  |
| b|spread|V3 | gt, alpha 1000 | 2193 | mse | -0.0632 [-0.2084, 0.0795] | 1.000 |  |
| b|spread|V4 | k5, alpha 1000 | 2193 | mse | -0.0659 [-0.2397, 0.1064] | 1.000 |  |
| b|total|V4 | k20, alpha 1000 | 2193 | mse | -0.0185 [-0.4638, 0.4026] | 1.000 |  |
| b|spread|V5 | k164, alpha 1 | 2193 | mse | 0.0704 [-0.0342, 0.1747] | 1.000 |  |
| b|total|V6 | harmonic, alpha 1000 | 2193 | mse | -0.0311 [-0.5739, 0.4898] | 1.000 |  |
| b|spread|V7 | m3_250_mft_100, alpha 1000 | 2193 | mse | -0.4620 [-1.1170, 0.2006] | 1.000 |  |
| b|total|V7 | m3_250_mft_100, alpha 1 | 2193 | mse | 1.1502 [-0.1377, 2.4749] | 1.000 |  |
| b|spread|V8 | buckets, alpha 1000 | 2193 | mse | -0.1867 [-0.5912, 0.2066] | 1.000 |  |
| b|total|V8 | buckets, alpha 1000 | 2193 | mse | -0.3886 [-1.5290, 0.6860] | 1.000 |  |
| b|spread|V9 | r0.6, alpha 1000 | 2193 | mse | -0.0769 [-0.2543, 0.0996] | 1.000 |  |
| b|total|V9 | r0.2, alpha 1000 | 2193 | mse | -0.0127 [-0.5372, 0.4940] | 1.000 |  |
| b|spread|N1 | group, alpha 1000 | 2193 | mse | -0.9830 [-2.1862, 0.2012] | 1.000 |  |
| b|total|N1 | group, alpha 1000 | 2193 | mse | -0.2180 [-1.3502, 0.9939] | 1.000 |  |
| b|spread|N2 | group, alpha 1000 | 2193 | mse | -0.0785 [-0.3954, 0.2441] | 1.000 |  |
| b|total|N2 | group, alpha 1000 | 2193 | mse | -0.3264 [-1.7715, 1.1032] | 1.000 |  |
| b|spread|N3 | group, alpha 1000 | 2193 | mse | 0.2934 [-0.2272, 0.8088] | 1.000 |  |
| b|total|N3 | group, alpha 1000 | 2193 | mse | -0.5992 [-1.2393, 0.0034] | 1.000 |  |
| b|spread|N4 | group, alpha 1000 | 2193 | mse | -0.0487 [-0.3797, 0.2879] | 1.000 |  |
| b|total|N4 | group, alpha 1000 | 2193 | mse | -2.0699 [-3.7976, -0.3334] | 1.000 |  |
| b|spread|N5 | group, alpha 1000 | 2193 | mse | -0.0684 [-0.3754, 0.2231] | 1.000 |  |
| b|total|N5 | group, alpha 1000 | 2193 | mse | 0.0294 [-0.8235, 0.9247] | 1.000 |  |
| b|spread|N6 | group, alpha 1000 | 2193 | mse | -0.1413 [-0.8025, 0.5126] | 1.000 |  |
| b|total|N6 | group, alpha 1 | 2193 | mse | 0.0414 [-0.9322, 0.9933] | 1.000 |  |
| b|spread|N7 | group, alpha 1 | 2193 | mse | 0.1029 [-0.1900, 0.3923] | 1.000 |  |
| b|total|N7 | group, alpha 1 | 2193 | mse | 0.0477 [-0.2541, 0.3386] | 1.000 |  |
| b|spread|N8 | group, alpha 1000 | 2193 | mse | -0.6631 [-1.4160, 0.0526] | 1.000 |  |
| b|total|N8 | group, alpha 1000 | 2193 | mse | -0.3833 [-1.7773, 0.9759] | 1.000 |  |
| b|spread|N9 | group, alpha 1000 | 2193 | mse | -0.0368 [-0.2879, 0.2221] | 1.000 |  |
| b|total|N9 | group, alpha 1000 | 2193 | mse | -0.2504 [-0.9835, 0.4271] | 1.000 |  |
| b|spread|N10 | group, alpha 1 | 303 | mse | 0.1439 [-0.8999, 1.2837] | 1.000 |  |
| b|total|N10 | group, alpha 1000 | 303 | mse | -1.5323 [-3.9874, 0.8635] | 1.000 |  |
| b|spread|N11 | group, alpha 1000 | 2193 | mse | 0.0588 [-0.1285, 0.2516] | 1.000 |  |
| b|total|N11 | group, alpha 1000 | 2193 | mse | 0.1296 [-1.5754, 1.8696] | 1.000 |  |
| b|spread|N12 | group, alpha 1000 | 2193 | mse | -0.2334 [-0.5762, 0.1188] | 1.000 |  |
| b|total|N12 | group, alpha 1000 | 2193 | mse | 0.2012 [-0.6209, 1.0500] | 1.000 |  |
| b|spread|J1 | all, alpha 1000 | 2193 | mse | -1.6242 [-3.4102, 0.1214] | 1.000 |  |
| b|spread|J2 | all | 2193 | mse | -5.0055 [-7.2482, -2.7359] | 1.000 |  |
| b|total|J1 | all, alpha 1000 | 2193 | mse | -2.5060 [-5.8502, 0.6391] | 1.000 |  |
| b|total|J2 | all | 2193 | mse | -3.4273 [-6.8859, 0.1104] | 1.000 |  |
| a|moneyline|J1 | all, alpha 1000 | 853 | brier | -0.0014 [-0.0093, 0.0060] | 1.000 |  |
| a|moneyline|J2 | all | 853 | brier | -0.0033 [-0.0113, 0.0043] | 1.000 |  |
