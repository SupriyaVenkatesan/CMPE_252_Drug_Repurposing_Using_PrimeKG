# Results summary

Metrics measure recovery of withheld documented indications against unlabeled pairs; they do not measure therapeutic efficacy.

## Setting: disease

Test pairs: 1531, evaluable diseases (queries): 205, mean candidate pool: 1801

| model | n seeds | ap | recall@10 | auroc | precision@10 | ndcg@10 | recall@20 | params | train s | peak MB | pairs/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| popularity | 1 | 0.3629 ± 0.0000 | 0.0823 ± 0.0000 | 0.7444 ± 0.0000 | 0.0844 ± 0.0000 | 0.1007 ± 0.0000 | 0.1626 ± 0.0000 | 0 | 0.0 | nan | 3966008 |
| sage | 3 | 0.1814 ± 0.0163 | 0.0685 ± 0.0062 | 0.6010 ± 0.0163 | 0.0663 ± 0.0104 | 0.0821 ± 0.0111 | 0.1005 ± 0.0206 | 6769089 | 15.0 | 1075 | 1740629 |
| hgt | 3 | 0.2083 ± 0.0156 | 0.0520 ± 0.0094 | 0.6235 ± 0.0261 | 0.0610 ± 0.0062 | 0.0719 ± 0.0083 | 0.0973 ± 0.0139 | 7462413 | 222.3 | 6401 | 1287209 |
| uniform | 3 | 0.1794 ± 0.0038 | 0.0616 ± 0.0052 | 0.6106 ± 0.0112 | 0.0659 ± 0.0028 | 0.0770 ± 0.0032 | 0.1039 ± 0.0105 | 7511693 | 246.6 | 6411 | 1329748 |
| param_matched | 3 | 0.1973 ± 0.0056 | 0.0477 ± 0.0071 | 0.6113 ± 0.0063 | 0.0517 ± 0.0063 | 0.0605 ± 0.0061 | 0.0737 ± 0.0122 | 7541249 | 205.2 | 6411 | 1382093 |
| gated | 3 | 0.1657 ± 0.0128 | 0.0471 ± 0.0132 | 0.6035 ± 0.0058 | 0.0545 ± 0.0117 | 0.0690 ± 0.0118 | 0.0868 ± 0.0306 | 7541261 | 203.1 | 6413 | 806309 |

Paired differences. A deterministic model (popularity) has one run, so each seed of the other model is compared against it; otherwise seeds are matched one-to-one. 'ΔAP sign' says whether the difference holds across every seed.

| comparison | n | ΔAP per seed | mean ΔAP | ΔAP sign | mean ΔR@10 | 95% bootstrap CI ΔR@10 (diseases) |
|---|---|---|---|---|---|---|
| gated − hgt | 3 | -0.0459, -0.0378, -0.0442 | -0.0426 | all − | -0.0049 | [-0.0161, +0.0058] |
| gated − uniform | 3 | -0.0010, -0.0229, -0.0174 | -0.0138 | all − | -0.0145 | [-0.0249, -0.0058] |
| gated − param_matched | 3 | -0.0183, -0.0458, -0.0309 | -0.0317 | all − | -0.0006 | [-0.0148, +0.0138] |
| hgt − sage | 3 | +0.0705, +0.0049, +0.0053 | +0.0269 | all + | -0.0165 | [-0.0298, -0.0042] |
| hgt − popularity | 3 | -0.1334, -0.1703, -0.1602 | -0.1546 | all − | -0.0303 | [-0.0464, -0.0148] |
| sage − popularity | 3 | -0.2039, -0.1752, -0.1655 | -0.1815 | all − | -0.0138 | [-0.0338, +0.0050] |
| uniform − popularity | 3 | -0.1783, -0.1851, -0.1871 | -0.1835 | all − | -0.0206 | [-0.0380, -0.0056] |
| param_matched − popularity | 3 | -0.1610, -0.1623, -0.1735 | -0.1656 | all − | -0.0346 | [-0.0595, -0.0136] |
| gated − popularity | 3 | -0.1793, -0.2081, -0.2044 | -0.1973 | all − | -0.0351 | [-0.0529, -0.0196] |

## Setting: drug

Test pairs: 1403, evaluable diseases (queries): 640, mean candidate pool: 270

| model | n seeds | ap | recall@10 | auroc | precision@10 | ndcg@10 | recall@20 | params | train s | peak MB | pairs/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| popularity | 1 | 0.1133 ± 0.0000 | 0.0653 ± 0.0000 | 0.5873 ± 0.0000 | 0.0128 ± 0.0000 | 0.0300 ± 0.0000 | 0.0938 ± 0.0000 | 0 | 0.0 | nan | 1842794 |
| sage | 3 | 0.1130 ± 0.0057 | 0.0315 ± 0.0070 | 0.5706 ± 0.0012 | 0.0071 ± 0.0005 | 0.0167 ± 0.0021 | 0.0682 ± 0.0205 | 6769089 | 20.4 | 1075 | 460963 |
| hgt | 3 | 0.1156 ± 0.0029 | 0.0429 ± 0.0020 | 0.5750 ± 0.0024 | 0.0077 ± 0.0002 | 0.0229 ± 0.0013 | 0.0824 ± 0.0108 | 7462413 | 294.1 | 6405 | 364942 |
| gated | 3 | 0.1054 ± 0.0034 | 0.0277 ± 0.0020 | 0.5581 ± 0.0103 | 0.0060 ± 0.0003 | 0.0157 ± 0.0010 | 0.0611 ± 0.0020 | 7541261 | 194.1 | 6411 | 155753 |

Paired differences. A deterministic model (popularity) has one run, so each seed of the other model is compared against it; otherwise seeds are matched one-to-one. 'ΔAP sign' says whether the difference holds across every seed.

| comparison | n | ΔAP per seed | mean ΔAP | ΔAP sign | mean ΔR@10 | 95% bootstrap CI ΔR@10 (diseases) |
|---|---|---|---|---|---|---|
| gated − hgt | 3 | -0.0107, -0.0096, -0.0101 | -0.0102 | all − | -0.0152 | [-0.0303, -0.0008] |
| hgt − sage | 3 | +0.0032, +0.0113, -0.0068 | +0.0026 | mixed | +0.0114 | [+0.0029, +0.0199] |
| hgt − popularity | 3 | -0.0004, +0.0064, +0.0009 | +0.0023 | mixed | -0.0223 | [-0.0343, -0.0101] |
| sage − popularity | 3 | -0.0036, -0.0049, +0.0077 | -0.0003 | mixed | -0.0337 | [-0.0485, -0.0192] |
| gated − popularity | 3 | -0.0111, -0.0032, -0.0092 | -0.0079 | all − | -0.0375 | [-0.0575, -0.0188] |

## Setting: random

Test pairs: 1408, evaluable diseases (queries): 643, mean candidate pool: 1791

| model | n seeds | ap | recall@10 | auroc | precision@10 | ndcg@10 | recall@20 | params | train s | peak MB | pairs/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| popularity | 1 | 0.3605 ± 0.0000 | 0.1344 ± 0.0000 | 0.7239 ± 0.0000 | 0.0297 ± 0.0000 | 0.1311 ± 0.0000 | 0.2263 ± 0.0000 | 0 | 0.0 | nan | 3808564 |
| sage | 3 | 0.2849 ± 0.0071 | 0.1349 ± 0.0026 | 0.6792 ± 0.0022 | 0.0298 ± 0.0004 | 0.1286 ± 0.0011 | 0.1816 ± 0.0003 | 6769089 | 27.9 | 1072 | 1827334 |
| hgt | 3 | 0.2913 ± 0.0067 | 0.1406 ± 0.0058 | 0.7064 ± 0.0072 | 0.0306 ± 0.0006 | 0.1250 ± 0.0105 | 0.1982 ± 0.0116 | 7462413 | 416.9 | 6402 | 1631951 |
| gated | 3 | 0.5365 ± 0.0254 | 0.2420 ± 0.0242 | 0.7901 ± 0.0131 | 0.0542 ± 0.0065 | 0.1865 ± 0.0138 | 0.3268 ± 0.0125 | 7541261 | 1573.6 | 6413 | 823151 |

Paired differences. A deterministic model (popularity) has one run, so each seed of the other model is compared against it; otherwise seeds are matched one-to-one. 'ΔAP sign' says whether the difference holds across every seed.

| comparison | n | ΔAP per seed | mean ΔAP | ΔAP sign | mean ΔR@10 | 95% bootstrap CI ΔR@10 (diseases) |
|---|---|---|---|---|---|---|
| gated − hgt | 3 | +0.2253, +0.2860, +0.2244 | +0.2452 | all + | +0.1014 | [+0.0812, +0.1230] |
| hgt − sage | 3 | +0.0062, +0.0029, +0.0100 | +0.0064 | all + | +0.0057 | [+0.0024, +0.0102] |
| hgt − popularity | 3 | -0.0598, -0.0749, -0.0729 | -0.0692 | all − | +0.0062 | [+0.0000, +0.0123] |
| sage − popularity | 3 | -0.0661, -0.0778, -0.0829 | -0.0756 | all − | +0.0004 | [-0.0045, +0.0059] |
| gated − popularity | 3 | +0.1655, +0.2111, +0.1515 | +0.1760 | all + | +0.1076 | [+0.0879, +0.1278] |
