# Gate analysis - disease-held-out

Evaluation-time controls applied to the trained gated checkpoints (same pools, same metric code).
Δ is control − gated, per seed, then averaged.

| control | AP (mean ± sd) | R@10 (mean ± sd) | ΔAP | ΔR@10 | ΔAP sign across seeds |
|---|---|---|---|---|---|
| gated | 0.1657 ± 0.0128 | 0.0471 ± 0.0132 | +0.0000 | +0.0000 | — |
| shuffled_query | 0.1676 ± 0.0155 | 0.0470 ± 0.0130 | +0.0020 | -0.0002 | mixed |
| mean_query | 0.1675 ± 0.0154 | 0.0480 ± 0.0144 | +0.0018 | +0.0009 | mixed |
| uniform_weights | 0.1677 ± 0.0130 | 0.0423 ± 0.0042 | +0.0020 | -0.0049 | all + |

## Is the gate pair-conditioned?

Within-drug std: how much a drug's relation weights change across the diseases it is scored against (0 = node-only weighting).

| seed | drug entropy | disease entropy | within-drug α std | within-disease α std |
|---|---|---|---|---|
| seed0 | 0.597 | 0.877 | 9.73e-03 | 5.33e-03 |
| seed1 | 0.989 | 0.981 | 4.90e-05 | 2.69e-05 |
| seed2 | 0.999 | 0.996 | 5.89e-05 | 3.54e-05 |

## Mean relation weight (averaged over seeds)

### drug endpoint

| relation | α positives | α unlabeled |
|---|---|---|
| rev_indication | 0.411 | 0.430 |
| drug_drug | 0.247 | 0.261 |
| rev_drug_protein | 0.183 | 0.187 |
| rev_drug_effect | 0.153 | 0.115 |

### disease endpoint

| relation | α positives | α unlabeled |
|---|---|---|
| disease_disease | 0.557 | 0.554 |
| rev_disease_protein | 0.266 | 0.270 |
| rev_disease_phenotype_positive | 0.119 | 0.119 |
| rev_exposure_disease | 0.056 | 0.056 |
| rev_disease_phenotype_negative | 0.002 | 0.002 |
| indication | 0.000 | 0.000 |

Weights describe what the model relies on; they are not biological evidence.