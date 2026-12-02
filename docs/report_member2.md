# Report — Related Work, Architecture, Gate Controls, Explanations, Limitations (Member 2)

Sections of the final report owned by Member 2. They complement `docs/report.md` (dataset, data
engineering, metrics, quantitative results). Every number below is copied from the result files
of the frozen runs in `results/primekg_eligible_capped/` (36 runs: 30 main + 6 controls, three
seeds each, T4 GPU); the executed notebook is `colab/run_hgt_colab_executed.ipynb`.

---

## Related work

**Knowledge graph.** PrimeKG integrates 20 biomedical resources into a heterogeneous graph of diseases,
drugs, genes/proteins, phenotypes, pathways, exposures and anatomy, with indication,
contraindication and off-label edges between drugs and diseases [1–3]. We use one pinned release
and treat its `indication` edges as the only positive labels.

**Heterogeneous graph learning.** R-GCN learns one transformation per relation type [7].
The Heterogeneous Graph Transformer (HGT) [8] goes further: keys, queries, values and messages are
parameterised by source type, target type and relation, so attention over neighbours is
type-aware. GraphSAGE [6] aggregates neighbours without regard to relation type and serves here
as the relation-agnostic baseline.

**Drug repurposing on knowledge graphs.** HGTDR [4] applies HGT to drug repurposing on a
heterogeneous biomedical graph and scores drug–disease pairs from the encoder's embeddings.
TxGNN [9] trains on PrimeKG and stresses zero-shot prediction for diseases with few or no known
treatments — the motivation for our disease-held-out setting. MRDGNN [10] uses relation-aware,
query-conditioned attention for indication prediction; query-conditioned relation weighting is
therefore not new, and we position the gate as an incremental, carefully controlled extension.

**What differs here.** Standard HGT fixes a node's representation before the candidate partner is
known. Our gate re-weights relation-specific neighbourhood summaries *at scoring time, conditioned
on the pair* — the same drug can emphasise its protein targets for one disease and its
drug–drug neighbours for another. The contribution is the leakage-controlled evaluation of that one
change against matched controls, not a new architecture family.

**HGTDR reuse.** Reviewed in week 1. The public HGTDR repository [5] contains a notebook and
utilities targeting torch 1.13 / PyG 2.3 and the authors' own dataset; it ships **no licence file**,
so no reuse permission is granted and no HGTDR code is included. We implemented the published HGT
architecture with PyTorch Geometric's `HGTConv` (PyG 2.8), with our own PrimeKG loader and schema
mapping, and cite HGTDR for the method.

## Architecture

All learned models share one encoder framework, feature set, graph, splits, pools and metric
code; **only the decoder differs** (`pcgate/models.py`).

### Shared HGT encoder

Each node type t has an input projection x ↦ W_t x (+ a learnable identity embedding for
*context* node types only — genes, pathways, phenotypes, …; drugs and diseases never get identity
embeddings, so held-out drugs and diseases are represented only through shared transformations).
L = 2 `HGTConv` layers with H heads follow, each wrapped as

  h_v^(l+1) = h_v^(l) + Dropout(GELU(HGTConv(h^(l))_v)),

giving embeddings h_d (drug) and h_s (disease) of width H. Training indication edges that are
being scored in a batch are removed from message passing together with their reverse copies;
contraindication and off-label edges are never in the graph.

### Message-passing graph and GPU memory

Full-graph HGT on PrimeKG does not fit on the available GPU. The primary-protocol graph has
8,028,160 directed message-passing edges, and HGT attention materialises several [E, H] tensors
per layer: we measured ~3.6 kB of saved activations per edge at H = 64 (gated: ~4.1 kB), i.e.
~27 GiB (gated ~31 GiB) for one training step, against 14.5 GiB on a T4; `pcgate profile`
confirms CUDA out-of-memory. We therefore cap message passing at **32 incoming edges per node per
relation**, sampled uniformly once with a fixed seed: a static form of HGT's own per-relation
neighbour budget [8]. The cap is label-free; it never touches training indication edges; node
features (degree counts) are still computed from the full training graph; and leakage check 4
rebuilds the uncapped graph to verify both. It mainly thins `anatomy_protein_present` and
`drug_drug`, ~71 % of all edges. **All learned models, GraphSAGE included, run on the same capped
graph**, so comparisons are like-for-like; Member 1's full-graph GraphSAGE results are reported as
a reference for the effect of the cap. With the cap, one training step (batch 1024, T4) peaks at
1.0 GB for GraphSAGE, 6.5 GB for HGT and 6.6 GB for gated HGT at hidden 64 (12.5 GB at hidden 128),
against ~27–31 GiB estimated without it (`results/primekg_eligible_capped/profile.csv`). Capped edge
count: 2,207,555 (random), 2,207,457 (drug-held-out) and 2,207,173 (disease-held-out) directed
message-passing edges, i.e. ~27.5 % of the 8,028,160 uncapped edges.

### Relation-specific summaries

For an endpoint v ∈ {d, s} and each relation r whose edges point into v's type,

  m_{v,r} = W_r · mean_{u ∈ N_r(v)} h_u      (W_r linear, so this equals the mean of W_r h_u)

with an availability mask μ_{v,r} = 1[|N_r(v)| > 0]. Unavailable relations get m = 0 and are
excluded from the gate's softmax.

### Pair query and pair-conditioned gate

  q_ds = MLP_q([h_d ‖ h_s ‖ h_d ⊙ h_s])
  a_{v,r} = wᵀ tanh(A q_ds + B m_{v,r} + C e_r)           (e_r: learned relation embedding)
  α_{v,·} = softmax over {r : μ_{v,r} = 1} of a_{v,r}
  c_v = Σ_r α_{v,r} m_{v,r}

An endpoint with no available relation gets c_v = 0 and a missing-indicator flag.

### Prediction and objective

  p̂_ds = σ(MLP_o[h_d ‖ h_s ‖ h_d ⊙ h_s ‖ c_d ‖ c_s ‖ miss_d ‖ miss_s])

trained positive–unlabeled: binary cross-entropy with positives and sampled unlabeled pairs
averaged separately (5 unlabeled per positive, made by corrupting one endpoint, never using
held-out entities or any known indication), Adam with weight decay, early stopping on
validation AP.

### Model family

| model | encoder | decoder input | question it answers |
|---|---|---|---|
| `hgt` | HGT | [h_d, h_s, h_d⊙h_s] | baseline: heterogeneous attention, no gate |
| `gated` | HGT | + c_d, c_s from the **pair-conditioned** gate | proposed |
| `uniform` | HGT | + c_v with α = 1/\|R_v\| | do summaries help *without* learned weighting? |
| `param_matched` | HGT | + Linear(concat_r μ·m_{v,r}) , widened to the gated decoder's size | is it just extra capacity? |

Parameter counts (hidden 64): GraphSAGE 6,769,089; HGT 7,462,413; uniform 7,511,693;
param_matched 7,541,249; gated 7,541,261. The parameter-matched model is within 12 parameters
(< 0.001 %) of the gated model; the test suite requires < 5 % (`tests/test_member2_model.py`).

### Tuning and freezing

Bounded search, identical for `hgt` and `gated` (proposal 9.2: at most four development
configurations per model): learning rate ∈ {1e-3, 5e-4} × dropout ∈ {0.2, 0.4}, hidden 64,
2 layers, 2 heads. Hidden 128 fits on the capped graph (12.5 GB peak on a T4) but doubles the
training step time (4.1 s vs 2.1 s per step), so it was excluded for compute budget, not memory.
Tuning used the disease-held-out **validation** pool, seed 0, selected by validation AP
(`pcgate tune`). The selected values were frozen in `configs/primekg_eligible_capped_frozen.yaml` before
any test evaluation. The controls inherit the gated model's values, so they differ from it only
in the decoder.

Selected configurations (`results/primekg_eligible_capped/tuning/best.json`; all eight trials in
`tuning/trials.csv`):

| model | lr | dropout | best val AP | val R@10 |
|---|---|---|---|---|
| hgt | 5e-4 | 0.4 | 0.2044 | 0.0541 |
| gated | 1e-3 | 0.4 | 0.1351 | 0.0516 |

Already on validation data the gated model was well below HGT (best of four configurations
0.135 vs 0.204 AP) — the same ordering later seen on test.

## Gate controls (E4)

Two kinds of control, both on the disease-held-out setting first (proposal 9.2).

**Trained controls** — separate models, three seeds each, same frozen hyperparameters as `gated`:
`uniform` and `param_matched` (table above). Paired per-seed differences and bootstrap CIs over
held-out diseases come from `pcgate summarize`.

**Evaluation-time controls** — applied to the *same* trained gated checkpoints, same pools, same
metric code (`pcgate gates`, `pcgate/gates.py`):

* `shuffled_query`: q_ds replaced by the query of a random *training* pair — weights no longer
  match the scored pair.
* `mean_query`: q_ds replaced by the mean training-pair query — weights then depend only on each
  endpoint's own summaries (node-conditioned, not pair-conditioned).
* `uniform_weights`: α forced to 1/|R_v| inside the trained model.

Queries come from a fixed bank of training pairs, so the controls do not depend on how the
evaluator batches pairs. If the gate's benefit comes from pair conditioning, `shuffled_query` and
`mean_query` must hurt.

**Is the gate actually pair-conditioned?** For each drug scored against ≥ 2 diseases we take the
standard deviation of its drug-side α across those diseases. This is exactly 0 for any node-only
weighting. We also report the normalised entropy H(α)/log|R_avail| (1 = uniform).

### Results

Test AP, mean ± sd over three seeds (`results/primekg_eligible_capped/summary.md`):

| model | random | drug-held-out | disease-held-out |
|---|---|---|---|
| popularity | 0.361 | 0.113 | **0.363** |
| GraphSAGE | 0.285 ± 0.007 | 0.113 ± 0.006 | 0.181 ± 0.016 |
| HGT | 0.291 ± 0.007 | **0.116 ± 0.003** | 0.208 ± 0.016 |
| gated HGT | **0.537 ± 0.025** | 0.105 ± 0.003 | 0.166 ± 0.013 |
| uniform (control) | — | — | 0.179 ± 0.004 |
| param_matched (control) | — | — | 0.197 ± 0.006 |

Paired differences (seeds matched one-to-one; CI = 95 % bootstrap over test diseases):

| comparison | setting | ΔAP per seed | mean ΔAP | mean ΔR@10 | 95 % CI ΔR@10 |
|---|---|---|---|---|---|
| gated − hgt | random | +0.225, +0.286, +0.224 | **+0.245** | +0.101 | [+0.081, +0.123] |
| gated − hgt | drug | −0.011, −0.010, −0.010 | −0.010 | −0.015 | [−0.030, −0.001] |
| gated − hgt | disease | −0.046, −0.038, −0.044 | **−0.043** | −0.005 | [−0.016, +0.006] |
| gated − uniform | disease | −0.001, −0.023, −0.017 | −0.014 | −0.015 | [−0.025, −0.006] |
| gated − param_matched | disease | −0.018, −0.046, −0.031 | −0.032 | −0.001 | [−0.015, +0.014] |

Evaluation-time controls on the trained gated checkpoints (`gates/disease/gates.md`; control − gated,
mean over 3 seeds; the random setting has seed 0 only, see Limitations):

| eval-time control | disease ΔAP | disease ΔR@10 | ΔAP sign (disease) | random seed 0 ΔAP | random seed 0 ΔR@10 |
|---|---|---|---|---|---|
| shuffled_query | +0.0020 | −0.0002 | mixed | −0.0446 | −0.0240 |
| mean_query | +0.0018 | +0.0009 | mixed | +0.0034 | +0.0056 |
| uniform_weights | +0.0020 | −0.0049 | all + | −0.0879 | −0.0504 |

Gate statistics, disease-held-out (normalised entropy: 1 = uniform; within-drug α std: 0 = the
weights do not depend on the partner disease):

| seed | best epoch | drug entropy | disease entropy | within-drug α std |
|---|---|---|---|---|
| 0 | 7 | 0.597 | 0.877 | 9.7e-03 |
| 1 | 1 | 0.989 | 0.981 | 4.9e-05 |
| 2 | 1 | 0.999 | 0.996 | 5.9e-05 |

Averaged over seeds, the drug-side gate puts most weight on `rev_indication` (the drug's other
training indications, α ≈ 0.41), then `drug_drug` (0.25), `rev_drug_protein` (0.18) and
`rev_drug_effect` (0.15); the disease side on `disease_disease` (0.56) and `rev_disease_protein`
(0.27). Weights are nearly identical for positive and unlabeled pairs.

### Interpretation

Interpretation rule, fixed before the test numbers were seen: the gate is supported only if it
beats `hgt` consistently across seeds in at least one setting **and** beats both trained controls,
and `shuffled_query` / `mean_query` reduce its score. If within-drug α variation is near zero the
gate is behaving as a near-uniform weighting and any gain must be attributed to the summaries, not
to pair conditioning. A negative result is an acceptable outcome (proposal 11.5).

**Outcome: the pair-conditioned gate is not supported for held-out entities.**

* *Random split — large gain, but not from pair conditioning.* Gated HGT beats HGT on every seed
  (+0.245 AP; Recall@10 CI excludes 0) and also beats popularity. On the same checkpoint (seed 0),
  replacing the gate with uniform weights costs 0.088 AP and a random training query costs 0.045,
  so the learned *relation weighting* matters; but a constant mean query costs nothing (+0.003),
  so the weights depend on each endpoint's own neighbourhood, not on the specific pair. The gate
  relies mostly on `rev_indication`, i.e. the drug's other known indications — information that is
  only available when the drug and disease were seen in training. Training length is a confound:
  gated runs on this split used 83–100 epochs (best validation epoch 73, 98 and 100, i.e. two still
  improving near the 100-epoch limit), HGT 22–31.
* *Drug-held-out — small consistent loss* (−0.010 AP on every seed).
* *Disease-held-out (the primary setting) — loss on every seed:* −0.043 AP vs HGT, and gated is also
  below both trained controls (−0.014 vs uniform with a Recall@10 CI excluding 0; −0.032 vs
  param_matched). The evaluation-time controls change nothing (|ΔAP| ≤ 0.002, mixed signs), and for
  two of three seeds early stopping selected epoch 1, where the gate is still essentially uniform
  (entropy ≥ 0.98, within-drug std ~5e-5). The extra decoder capacity is therefore not what limits
  the model; on unseen diseases the gate does not learn a useful pair-specific weighting.
* *Baselines.* Apart from gated HGT on the random split, no learned model beats the popularity
  baseline's AP on random or disease-held-out (popularity 0.36 on both), and on drug-held-out all
  models are within ±0.01 AP of it — a strong-hub effect of PrimeKG indications that Member 1's
  quantitative results discuss.

## Explanation case study (E5)

Scope: ten pairs from the disease-held-out gated model (seed 0): the four strongest recovered test
indications, the three highest-scoring unlabeled pairs, and three test indications with the
least graph evidence (lowest combined endpoint degree) (`pcgate explain`).

**Paths.** Only edges present in the training graph, never the target indication:
Drug → Gene/Protein → Disease and Drug → Gene/Protein → Pathway → Gene/Protein → Disease; up to
five per pair.

**Sensitivity.** For a path P, Δ_P = f(d, s | G) − f(d, s | G \ E_P), where E_P holds the
path's edges and their reverse copies. Each Δ_P is compared against `n_random` = 20 matched random
removals (same number of edges, same edge types, endpoints in the same log2-degree bucket where
possible); the empirical p-value is (1 + #{random Δ ≥ Δ_P}) / (1 + n_random), so its floor is 1/21 ≈ 0.048.

Each case also lists the gate's top relation per endpoint and its weight
(`candidates_gated_*.csv`, `explanations.json`).

Results (`results/primekg_eligible_capped/explanations.json`; disease-held-out gated model, seed 0):

| case type | drug → disease | score | drug / disease degree | paths | best Δ_P | random Δ (mean ± sd) | min p |
|---|---|---|---|---|---|---|---|
| strong test positive | Dexamethasone → asthma | 0.956 | 194 / 76 | 5 | +1.7e-04 | +1.6e-07 ± 3.7e-07 | 0.048 |
| strong test positive | Hydrocortisone → asthma | 0.953 | 188 / 76 | 5 | +1.8e-04 | +1.3e-07 ± 3.2e-07 | 0.048 |
| strong test positive | Betamethasone → asthma | 0.949 | 172 / 76 | 2 | +6.6e-07 | +6.0e-08 ± 1.3e-07 | 0.048 |
| strong test positive | Prednisone → asthma | 0.948 | 161 / 76 | 3 | +1.1e-06 | −1.5e-07 ± 6.4e-07 | 0.048 |
| high-scoring unlabeled | Doxorubicin → rheumatoid arthritis | 0.932 | 154 / 71 | 5 | −2.7e-06 | +4.2e-05 ± 1.3e-04 | 0.95 |
| high-scoring unlabeled | Benzylpenicillin → asthma | 0.930 | 125 / 76 | 0 | — | — | — |
| limited-evidence positive | Efinaconazole → tinea unguium | 0.083 | 0 / 2 | 0 | — | — | — |
| limited-evidence positive | Tavaborole → tinea unguium | 0.083 | 0 / 2 | 0 | — | — | — |
| limited-evidence positive | Nitrogen → persistent fetal circulation syndrome | 0.162 | 0 / 3 | 0 | — | — | — |

(The case selector returned Doxorubicin → rheumatoid arthritis twice, so there are nine distinct
pairs; the second copy gave min p = 0.86.)

Findings. (i) For the four recovered corticosteroid → asthma indications, removing the best
drug → protein → disease path lowers the score more than every matched random removal (p at its
floor of 0.048), but the absolute effect is tiny (≤ 2e-4 in probability): the prediction does not
hinge on any single path. (ii) For the high-scoring unlabeled pair no path matters more than random
edges (p ≥ 0.86). (iii) The three limited-evidence positives involve drugs with no message-passing
edges at all (degree 0), so no path exists and their scores stay low (0.08–0.16) — the model cannot
transfer to entities with no graph context. (iv) In every explained case the drug-side gate puts
~0.64 of its weight on `rev_indication` (the drug's other known indications), consistent with the
gate analysis above.

How to read this: a path whose removal lowers the score much more than matched random removals is
evidence the *model* relies on it. It is not evidence of a biological mechanism, and the absence
of a path (common for limited-evidence pairs) does not mean the prediction is wrong.

## Limitations (model side)

* **Capped message passing.** Memory forced a 32-per-relation in-degree cap; high-degree relations
  (tissue expression, drug–drug interactions) are subsampled. All models share the capped graph,
  but absolute numbers are not directly comparable to full-graph results.

* **Pair conditioning may be weak.** A gate that learns near-uniform or node-only weights adds cost
  without the intended mechanism; we measure this directly instead of assuming it.
* **Scoring cost.** Every scored pair gathers R × H summaries for both endpoints; at evaluation the
  gated model scored ~0.81 M pairs/s vs ~1.29 M for HGT (disease-held-out, T4), and training peaked
  at 6.6 GB vs 6.5 GB (`profile.csv`).
* **Early stopping on held-out entities.** Validation AP peaked within the first 1–10 epochs for
  every held-out run (gated disease seeds 1–2 at epoch 1), so some models are barely trained; on
  the random split gated models ran to the 100-epoch limit while HGT stopped after 22–31.
* **Incomplete random-setting gate analysis.** The checkpoints of random-split gated seeds 1–2 were
  lost in a Google Drive sync failure (their metrics survived), so the random evaluation-time
  controls cover seed 0 only.
* **Bounded tuning.** Four configurations per model on one setting and one seed; a model may be
  under-tuned for the other settings. The budget is identical for all models.
* **Single split.** One split seed per setting; seed variation covers optimisation only, and the
  bootstrap covers held-out diseases only.
* **Evaluation-time controls** perturb a model trained with the real gate; they show reliance, not
  what a model trained without pair conditioning would learn (the trained `uniform` control covers
  that).
* **Explanations** are perturbation-based on ten pairs; they describe model reliance, not
  mechanism, and path availability is biased toward well-studied entities.
* **Clinical.** Outputs are ranked computational hypotheses with no claim of efficacy or safety.

## References

[1] Chandak, Huang, Zitnik. Building a knowledge graph to enable precision medicine. *Scientific Data* 10, 67 (2023).
[2] PrimeKG repository. https://github.com/mims-harvard/PrimeKG
[3] PrimeKG dataset, Harvard Dataverse. https://doi.org/10.7910/DVN/IXA7BM
[4] Gharizadeh et al. HGTDR: Advancing drug repurposing with heterogeneous graph transformers. *Bioinformatics* 40(7), btae349 (2024).
[5] HGTDR source. https://github.com/bcb-sut/HGTDR
[6] Hamilton, Ying, Leskovec. Inductive representation learning on large graphs. NeurIPS (2017).
[7] Schlichtkrull et al. Modeling relational data with graph convolutional networks. ESWC (2018).
[8] Hu, Dong, Wang, Sun. Heterogeneous graph transformer. WWW (2020).
[9] Huang et al. A foundation model for clinician-centered drug repurposing. *Nature Medicine* 30 (2024).
[10] Liao et al. MRDGNN: multi-relational reasoning for predicting drug indications. *Computational Biology and Chemistry* (2026).
