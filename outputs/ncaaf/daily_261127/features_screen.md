# NCAAF daily rerun: feature screen (prior seasons, validation window)

K_total = 74 (cited prior spread screen 38 + new 36); rows usable {'margin': {'train': 5065, 'validation': 1715}, 'total': {'train': 4956, 'validation': 1715}}. Improvement = control loss minus candidate loss (positive = candidate better), points of MAE; Brier at the close (cover for margin, over for total).

| Target | Arm | Group | Chosen | n | MAE improvement [95% CI] | p one-sided | Holm p (K_total) | Brier improvement [95% CI] | Screen |
|---|---|---|---|---|---|---|---|---|---|
| margin | V | E | alpha 1000.0, variant k2, n_cols 7 | 1715 | 0.0177 [-0.0165, 0.0586] | 0.1775 | 1.0000 | -0.00003 [-0.00075, 0.00090] | fail |
| margin | L | E | alpha 10.0, variant k2, n_cols 7 | 1715 | 0.0057 [-0.0131, 0.0257] | 0.2787 | 1.0000 | 0.00009 [-0.00035, 0.00056] | fail |
| total | V | V1 | alpha 1.0, variant hl90, n_cols 1 | 1715 | 0.0062 [-0.0197, 0.0340] | 0.3142 | 1.0000 | 0.00020 [-0.00036, 0.00087] | fail |
| total | V | V2 | alpha 1.0, variant ng, n_cols 1 | 1715 | 0.0009 [-0.0059, 0.0078] | 0.3892 | 1.0000 | -0.00003 [-0.00020, 0.00014] | fail |
| total | V | V4 | alpha 100.0, n_cols 3 | 1715 | 0.0345 [-0.0058, 0.0767] | 0.0487 | 1.0000 | 0.00086 [0.00005, 0.00179] | fail |
| total | V | V7 | alpha 1.0, n_cols 3 | 1715 | 0.0302 [0.0010, 0.0618] | 0.0232 | 1.0000 | 0.00067 [-0.00004, 0.00138] | fail |
| total | V | N1 | alpha 1000.0, n_cols 7 | 1715 | -0.0036 [-0.0293, 0.0250] | 0.6078 | 1.0000 | -0.00028 [-0.00089, 0.00040] | fail |
| total | V | N2 | alpha 1.0, n_cols 4 | 1715 | 0.0033 [-0.0075, 0.0140] | 0.2784 | 1.0000 | 0.00009 [-0.00020, 0.00037] | fail |
| total | V | N3 | alpha 1000.0, n_cols 4 | 1715 | -0.0073 [-0.0317, 0.0154] | 0.7348 | 1.0000 | -0.00008 [-0.00068, 0.00051] | fail |
| total | V | N4 | alpha 1.0, n_cols 4 | 1715 | 0.0054 [-0.0030, 0.0139] | 0.1025 | 1.0000 | 0.00006 [-0.00016, 0.00029] | fail |
| total | V | N5 | alpha 1000.0, n_cols 6 | 1715 | -0.0255 [-0.0665, 0.0158] | 0.8908 | 1.0000 | -0.00029 [-0.00129, 0.00078] | fail |
| total | V | N6 | alpha 1.0, n_cols 2 | 1715 | 0.0092 [-0.0079, 0.0281] | 0.1535 | 1.0000 | 0.00033 [-0.00013, 0.00080] | fail |
| total | V | N7 | alpha 1000.0, n_cols 14 | 1715 | -0.0576 [-0.0982, -0.0173] | 0.9968 | 1.0000 | -0.00121 [-0.00214, -0.00027] | fail |
| total | V | N9 | alpha 1000.0, n_cols 4 | 1715 | 0.0501 [0.0073, 0.0994] | 0.0115 | 0.8508 | 0.00073 [-0.00034, 0.00193] | fail |
| total | V | N11 | alpha 1000.0, n_cols 6 | 1715 | -0.0201 [-0.0427, 0.0033] | 0.9565 | 1.0000 | -0.00045 [-0.00096, 0.00008] | fail |
| total | V | N12 | alpha 1000.0, n_cols 12 | 1715 | -0.0090 [-0.0424, 0.0218] | 0.7173 | 1.0000 | -0.00037 [-0.00118, 0.00040] | fail |
| total | V | Q | alpha 1000.0, n_cols 6 | 1715 | 0.0051 [-0.0319, 0.0456] | 0.4011 | 1.0000 | 0.00001 [-0.00096, 0.00099] | fail |
| total | V | E | alpha 100.0, variant k2, n_cols 5 | 1715 | 0.0248 [-0.0198, 0.0717] | 0.1495 | 1.0000 | 0.00075 [-0.00037, 0.00201] | fail |
| total | V | J1 | alpha 1000.0, n_cols 77 | 1715 | -0.0585 [-0.1598, 0.0483] | 0.8495 | 1.0000 | -0.00091 [-0.00345, 0.00171] | fail |
| total | L | V1 | alpha 1000.0, variant hl15, n_cols 1 | 1715 | -0.0014 [-0.0092, 0.0059] | 0.6503 | 1.0000 | -0.00002 [-0.00021, 0.00016] | fail |
| total | L | V2 | alpha 1.0, variant cap21, n_cols 1 | 1715 | 0.0000 [-0.0008, 0.0010] | 0.4804 | 1.0000 | 0.00000 [-0.00002, 0.00002] | fail |
| total | L | V4 | alpha 1000.0, n_cols 3 | 1715 | 0.0019 [-0.0041, 0.0081] | 0.2657 | 1.0000 | 0.00005 [-0.00010, 0.00020] | fail |
| total | L | V7 | alpha 1000.0, n_cols 3 | 1715 | 0.0056 [-0.0177, 0.0275] | 0.3209 | 1.0000 | 0.00013 [-0.00044, 0.00069] | fail |
| total | L | N1 | alpha 1000.0, n_cols 7 | 1715 | -0.0117 [-0.0433, 0.0187] | 0.7751 | 1.0000 | -0.00020 [-0.00096, 0.00055] | fail |
| total | L | N2 | alpha 1000.0, n_cols 4 | 1715 | -0.0049 [-0.0269, 0.0170] | 0.6673 | 1.0000 | -0.00005 [-0.00058, 0.00048] | fail |
| total | L | N3 | alpha 1000.0, n_cols 4 | 1715 | -0.0045 [-0.0216, 0.0118] | 0.7136 | 1.0000 | -0.00012 [-0.00054, 0.00029] | fail |
| total | L | N4 | alpha 1.0, n_cols 4 | 1715 | 0.0040 [-0.0095, 0.0177] | 0.2859 | 1.0000 | 0.00009 [-0.00024, 0.00043] | fail |
| total | L | N5 | alpha 1000.0, n_cols 6 | 1715 | -0.0226 [-0.0509, 0.0067] | 0.9385 | 1.0000 | -0.00050 [-0.00118, 0.00022] | fail |
| total | L | N6 | alpha 1.0, n_cols 2 | 1715 | 0.0099 [-0.0044, 0.0236] | 0.0837 | 1.0000 | 0.00023 [-0.00012, 0.00056] | fail |
| total | L | N7 | alpha 1000.0, n_cols 14 | 1715 | -0.0406 [-0.0811, 0.0020] | 0.9688 | 1.0000 | -0.00084 [-0.00181, 0.00017] | fail |
| total | L | N9 | alpha 1000.0, n_cols 4 | 1715 | -0.0030 [-0.0163, 0.0109] | 0.6691 | 1.0000 | -0.00006 [-0.00039, 0.00029] | fail |
| total | L | N11 | alpha 1000.0, n_cols 6 | 1715 | -0.0145 [-0.0402, 0.0113] | 0.8603 | 1.0000 | -0.00037 [-0.00101, 0.00027] | fail |
| total | L | N12 | alpha 1000.0, n_cols 12 | 1715 | 0.0053 [-0.0349, 0.0427] | 0.4089 | 1.0000 | 0.00007 [-0.00094, 0.00103] | fail |
| total | L | Q | alpha 1000.0, n_cols 6 | 1715 | -0.0303 [-0.0529, -0.0054] | 0.9908 | 1.0000 | -0.00076 [-0.00132, -0.00012] | fail |
| total | L | E | alpha 100.0, variant k2, n_cols 5 | 1715 | 0.0072 [-0.0111, 0.0288] | 0.2394 | 1.0000 | 0.00014 [-0.00031, 0.00066] | fail |
| total | L | J1 | alpha 1000.0, n_cols 77 | 1715 | -0.0969 [-0.1826, -0.0100] | 0.9850 | 1.0000 | -0.00218 [-0.00435, 0.00011] | fail |

Pinned family (one per target and arm):

- margin V:E (BEST-OF-SCREEN (FAILED SCREEN))
- margin L:E (BEST-OF-SCREEN (FAILED SCREEN))
- total V:N9 (BEST-OF-SCREEN (FAILED SCREEN))
- total L:N6 (BEST-OF-SCREEN (FAILED SCREEN))

Shuffled plumbing (feature block permuted within date): worst share with plain lower bound > 0 = 0.028 (leak suspect: False); hits [['total:V:N6'], ['total:V:E'], []].
