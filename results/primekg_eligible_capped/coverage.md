# Coverage and degree analysis

Evaluable = held-out disease with at least one positive in the partition and a non-empty candidate pool. Diseases are bucketed by their degree in the training graph (tertiles) to expose uneven coverage.

## Coverage per split

| setting | test_pairs | test_diseases | evaluable_diseases | test_drugs | candidate_universe | median_pos_per_disease | median_test_disease_degree | median_test_drug_degree | test_diseases_zero_train_labels |
|---|---|---|---|---|---|---|---|---|---|
| random | 1408 | 643 | 643 | 738 | 1801 | 1.0000 | 32.0000 | 54.0000 | 84 |
| drug | 1403 | 640 | 640 | 270 | 270 | 1.0000 | 29.0000 | 44.0000 | 67 |
| disease | 1531 | 205 | 205 | 782 | 1801 | 3.0000 | 17.0000 | 56.0000 | 205 |

## Recall@10 by test-disease degree bucket (mean ± std over seeds)

| setting | model | degree_bucket | n_diseases | recall10_mean | recall10_std | seeds |
|---|---|---|---|---|---|---|
| random | gated | [1, 16] | 203 | 0.2039 | 0.0073 | 3 |
| random | gated | [16, 43] | 225 | 0.2411 | 0.0193 | 3 |
| random | gated | [43, 140] | 215 | 0.2789 | 0.0652 | 3 |
| random | hgt | [1, 16] | 203 | 0.1311 | 0.0145 | 3 |
| random | hgt | [16, 43] | 225 | 0.1619 | 0.0133 | 3 |
| random | hgt | [43, 140] | 215 | 0.1272 | 0.0060 | 3 |
| random | popularity | [1, 16] | 203 | 0.1168 | 0.0000 | 1 |
| random | popularity | [16, 43] | 225 | 0.1575 | 0.0000 | 1 |
| random | popularity | [43, 140] | 215 | 0.1269 | 0.0000 | 1 |
| random | sage | [1, 16] | 203 | 0.1204 | 0.0031 | 3 |
| random | sage | [16, 43] | 225 | 0.1579 | 0.0094 | 3 |
| random | sage | [43, 140] | 215 | 0.1244 | 0.0043 | 3 |
| drug | gated | [1, 15] | 200 | 0.0192 | 0.0038 | 3 |
| drug | gated | [15, 42] | 224 | 0.0334 | 0.0095 | 3 |
| drug | gated | [42, 140] | 216 | 0.0298 | 0.0063 | 3 |
| drug | hgt | [1, 15] | 200 | 0.0200 | 0.0066 | 3 |
| drug | hgt | [15, 42] | 224 | 0.0394 | 0.0013 | 3 |
| drug | hgt | [42, 140] | 216 | 0.0678 | 0.0074 | 3 |
| drug | popularity | [1, 15] | 200 | 0.0556 | 0.0000 | 1 |
| drug | popularity | [15, 42] | 224 | 0.0524 | 0.0000 | 1 |
| drug | popularity | [42, 140] | 216 | 0.0875 | 0.0000 | 1 |
| drug | sage | [1, 15] | 200 | 0.0233 | 0.0029 | 3 |
| drug | sage | [15, 42] | 224 | 0.0231 | 0.0057 | 3 |
| drug | sage | [42, 140] | 216 | 0.0479 | 0.0180 | 3 |
| disease | gated | [1, 8] | 66 | 0.0228 | 0.0070 | 3 |
| disease | gated | [8, 33] | 66 | 0.0545 | 0.0105 | 3 |
| disease | gated | [33, 96] | 73 | 0.0625 | 0.0297 | 3 |
| disease | hgt | [1, 8] | 66 | 0.0253 | 0.0054 | 3 |
| disease | hgt | [8, 33] | 66 | 0.0425 | 0.0215 | 3 |
| disease | hgt | [33, 96] | 73 | 0.0848 | 0.0084 | 3 |
| disease | param_matched | [1, 8] | 66 | 0.0125 | 0.0122 | 3 |
| disease | param_matched | [8, 33] | 66 | 0.0338 | 0.0173 | 3 |
| disease | param_matched | [33, 96] | 73 | 0.0921 | 0.0276 | 3 |
| disease | popularity | [1, 8] | 66 | 0.0707 | 0.0000 | 1 |
| disease | popularity | [8, 33] | 66 | 0.0854 | 0.0000 | 1 |
| disease | popularity | [33, 96] | 73 | 0.0899 | 0.0000 | 1 |
| disease | sage | [1, 8] | 66 | 0.0279 | 0.0100 | 3 |
| disease | sage | [8, 33] | 66 | 0.0564 | 0.0281 | 3 |
| disease | sage | [33, 96] | 73 | 0.1161 | 0.0155 | 3 |
| disease | uniform | [1, 8] | 66 | 0.0352 | 0.0076 | 3 |
| disease | uniform | [8, 33] | 66 | 0.0538 | 0.0157 | 3 |
| disease | uniform | [33, 96] | 73 | 0.0927 | 0.0027 | 3 |
