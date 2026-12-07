# A Pair-Conditioned Relation-Gating Extension to HGT for Drug Repurposing Using PrimeKG

Final report. Sections 2, 3, 5, 6.1–6.3 and 6.5–6.8 are Member 1's (dataset, data engineering,
metrics, quantitative results); sections 1, 4, 6.4 and 7 are Member 2's (related work,
architecture, gate controls, explanations). Limitations are merged.

**Pinned snapshot.** `kg.csv` from doi:10.7910/DVN/IXA7BM (Dataverse file 6180620), downloaded
2026-11-17 02:08 UTC, 981,751,236 bytes, SHA-256
`0a5a010fcd88dcec572a573d98c26c1c244a11567092b6161d3ded611cfb5c69`.

**Primary protocol.** All model comparisons use `results/primekg_eligible_capped/`: the
eligible-drug candidate pool (section 6.2) on a message-passing graph capped at 32 incoming edges
per node per relation (sections 3 and 4). Every model, GraphSAGE included, runs on that same graph,
so the comparison is like-for-like. Two secondary protocols are reported where noted and are **not**
comparable to the primary table: `primekg_eligible` (uncapped) and `primekg` (uncapped, all-drug
pool).

---

## 1. Related work

**Knowledge graph.** PrimeKG integrates 20 biomedical resources into a heterogeneous graph of
diseases, drugs, genes/proteins, phenotypes, pathways, exposures and anatomy, with indication,
contraindication and off-label edges between drugs and diseases [1–3]. We use one pinned release
and treat its `indication` edges as the only positive labels.

**Heterogeneous graph learning.** R-GCN learns one transformation per relation type [7]. The
Heterogeneous Graph Transformer (HGT) [8] goes further: keys, queries, values and messages are
parameterised by source type, target type and relation, so attention over neighbours is type-aware.
GraphSAGE [6] aggregates neighbours without regard to relation type and serves here as the
relation-agnostic baseline.

**Drug repurposing on knowledge graphs.** HGTDR [4] applies HGT to drug repurposing on a
heterogeneous biomedical graph and scores drug–disease pairs from the encoder's embeddings.
TxGNN [9] trains on PrimeKG and stresses zero-shot prediction for diseases with few or no known
treatments — the motivation for our disease-held-out setting. MRDGNN [10] uses relation-aware,
query-conditioned attention for indication prediction; query-conditioned relation weighting is
therefore not new, and we position the gate as an incremental, carefully controlled extension.

**What differs here.** Standard HGT fixes a node's representation before the candidate partner is
known. Our gate re-weights relation-specific neighbourhood summaries *at scoring time, conditioned
on the pair* — the same drug can emphasise its protein targets for one disease and its drug–drug
neighbours for another. The contribution is the leakage-controlled evaluation of that one change
against matched controls, not a new architecture family.

**HGTDR reuse.** Reviewed in week 1. The public HGTDR repository [5] contains a notebook and
utilities targeting torch 1.13 / PyG 2.3 and the authors' own dataset; it ships **no licence file**,
so no reuse permission is granted and no HGTDR code is included. We implemented the published HGT
architecture with PyTorch Geometric's `HGTConv` (PyG 2.8), with our own PrimeKG loader and schema
mapping, and cite HGTDR for the method.

## 2. Dataset

**Source and licensing.** PrimeKG, static public release on Harvard Dataverse [1, 3].
`pcgate download` fetches `kg.csv` and writes `provenance.json` with the URL, download date,
SHA-256 and size. The PrimeKG repository's MIT licence covers software only; dataset use follows
the Dataverse terms and the licences of PrimeKG's upstream sources. No patient records, paid data
or the original HGTDR dataset are used.

**Snapshot statistics** (computed from the pinned file, not quoted from the paper):

| quantity | value |
|---|---|
| raw rows | 8,100,498 (each relationship stored in both directions) |
| invalid rows | 0 |
| unique canonical edges | 4,050,064 (published: 4,050,249) |
| canonical edge types | 30 (plus a `rev_*` copy each in the graph) |
| nodes | 129,312 — biological_process 28,642; gene_protein 27,610; disease 17,080; effect_phenotype 15,311; anatomy 14,033; molecular_function 11,169; drug 7,957; cellular_component 4,176; pathway 2,516; exposure 818 |
| unique indication pairs | 9,388 (1,801 drugs, 1,363 diseases) |
| contraindication / off-label edges | 30,675 / 2,568; overlap with indications 87 / 125 pairs; both excluded from the graph |

**The 185-edge gap against the published count is accounted for.** PrimeKG stores each relationship
twice, so raw rows ÷ 2 gives 4,050,249 — the published figure. Of those, 4,049,879 relationships
appear exactly twice and **185 appear four times**: the same `drug_protein` pair recorded under two
different `display_relation` sub-types, such as WARS2–Tryptophan as both *enzyme* and *target*, or
SLCO1B1–Fluticasone propionate as both *carrier* and *transporter*. They are not duplicate rows.
The graph is keyed on `relation`, so each collapses to one edge, giving 4,050,249 − 185 = 4,050,064.
The cost is that for those 185 pairs (0.36 % of 51,306 `drug_protein` edges) the sub-type
distinction is dropped; no model reads `display_relation`. `preprocess` computes this directly and
`dataset_report.md` reports it, so the figure is derived rather than asserted.

**Schema.** The ten released node types are kept as published; the combined `gene/protein` type is
retained and only sanitised to `gene_protein` for use as a key. No new node types or inferred
associations are created.

**Targets.** Positives are the documented `indication` drug→disease pairs, de-duplicated. All other
pairs are *unlabeled*, not negative. Contraindication and off-label-use pairs are never merged into
the labels; the audit reports their overlap with indications.

## 3. Data engineering

Every transformation is a script driven by a config; nothing is edited by hand. Configs record the
excluded relations, feature policy, candidate-pool policy, degree cap, split seed and fractions.

| stage | implementation | output |
|---|---|---|
| Audit | columns, missing values, relation labels, `relation \| x_type -> y_type` endpoint table | `audit.json` |
| Identifier mapping | node key = (type, source, id), so ids unique only within a source stay distinct; stable sort gives type-specific indices | `nodes.csv` |
| Cleaning | rows with missing relation/id/type, unknown node type or self-loop are logged with a reason and dropped; each relationship is put in a canonical direction and de-duplicated | `edges.csv`, `invalid_rows.csv` |
| Target extraction | unique `indication` pairs | `indications.csv` |
| Split generation | random-pair 70/15/15 over unique pairs; drug- and disease-held-out split *entity groups* 70/15/15. Splits are made on unique pairs **before** any inverse edge exists | `splits/<setting>_s<seed>[_<pool policy>]/` |
| Graph construction | context relations both directions; indication edges for the training partition only, plus reverse copies; contraindication and off-label excluded as treatment-label proxies; optional in-degree cap | in memory |
| Validation | integrity checks; `run` refuses to train if any fails | `integrity_checks.json` |

**Message-passing degree cap.** The primary protocol caps message passing at **32 incoming edges
per node per relation**, sampled uniformly once with a fixed seed (`data.max_in_degree: 32`). This
is a memory measure, not a modelling choice: full-graph HGT needs an estimated ~27 GiB of saved
activations per step against 14.5 GiB available on a T4 (section 4). The cap is **label-free**, never
touches training indication edges, and leaves node features computed from the *full* training graph.
It reduces 8,028,160 directed message-passing edges to ≈2.21 M (~27.5 %), mostly by thinning
`anatomy_protein_present` and `drug_drug`. Absolute numbers under the cap are not comparable with
full-graph numbers; section 6.3 quantifies the effect on the baselines.

**Integrity checks** (`pcgate/data/checks.py`):

1. no target pair appears in more than one partition;
2. no copy of a validation/test indication, in either direction, appears in any drug↔disease edge type, and the graph's indication edges are exactly the training pairs;
3. no training pair involves a held-out drug or disease;
4. features are reproducible from the training graph alone, and none derives from an excluded relation. Under the cap this additionally rebuilds the **uncapped** feature graph, verifies it carries no held-out indication copies (4a), and verifies the capped graph is a per-relation subset of it (4b);
5. the `nodes.csv` hash matches the hash recorded at preprocessing, so all models share one entity mapping;
6. evaluation pools match their stored hashes, every pool positive is a held-out label, and no "unlabeled" pair is a known indication.

The checks run twice: in `prepare`, and again at the start of `run` against the configuration
actually being trained, because an ablation or a cap can change the graph after `prepare` wrote its
result. `tests/test_pipeline.py` injects a leaked test pair and confirms check 2 fails.

**Evidence.** `results/<protocol>/splits/<setting>/` holds the split manifest (pair, pool and
entity-mapping hashes, partition sizes) and the check result for every setting, so the claim that
the checks pass is verifiable from the repository rather than asserted. Under the primary protocol
all three settings report `all_passed: true` over ten checks, including the two cap-specific ones:
the uncapped feature graph carries no held-out indication copies (4a) and the capped graph is a
per-relation subset of it (4b).

**Training-time controls.** Unlabeled pairs are made by corrupting one endpoint, never land on a
known indication from any partition, and never use a held-out drug or disease. While a training
indication is scored, it and its reverse copy are removed from message passing for that batch.

## 4. Architecture

All learned models share one encoder framework, feature set, graph, splits, pools and metric code;
**only the decoder differs** (`pcgate/models.py`).

### 4.1 Shared HGT encoder

Each node type t has an input projection x ↦ W_t x (+ a learnable identity embedding for *context*
node types only — genes, pathways, phenotypes, …; drugs and diseases never get identity embeddings,
so held-out drugs and diseases are represented only through shared transformations). L = 2
`HGTConv` layers with H heads follow, each wrapped as

  h_v^(l+1) = h_v^(l) + Dropout(GELU(HGTConv(h^(l))_v)),

giving embeddings h_d (drug) and h_s (disease) of width H.

### 4.2 Message-passing graph and GPU memory

Full-graph HGT on PrimeKG does not fit on the available GPU. The primary-protocol graph has
8,028,160 directed message-passing edges, and HGT attention materialises several [E, H] tensors per
layer: we measured ~3.6 kB of saved activations per edge at H = 64 (gated: ~4.1 kB), i.e. ~27 GiB
(gated ~31 GiB) for one training step, against 14.5 GiB on a T4; `pcgate profile` confirms CUDA
out-of-memory. Hence the 32-per-relation in-degree cap described in section 3 — a static form of
HGT's own per-relation neighbour budget [8]. Capped edge counts: 2,207,555 (random), 2,207,457
(drug-held-out) and 2,207,173 (disease-held-out). With the cap, one training step (batch 1024, T4)
peaks at 1.0 GB for GraphSAGE, 6.5 GB for HGT and 6.6 GB for gated HGT at hidden 64 (12.5 GB at
hidden 128).

### 4.3 Relation-specific summaries

For an endpoint v ∈ {d, s} and each relation r whose edges point into v's type,

  m_{v,r} = W_r · mean_{u ∈ N_r(v)} h_u      (W_r linear, so this equals the mean of W_r h_u)

with an availability mask μ_{v,r} = 1[|N_r(v)| > 0]. Unavailable relations get m = 0 and are
excluded from the gate's softmax.

### 4.4 Pair query and pair-conditioned gate

  q_ds = MLP_q([h_d ‖ h_s ‖ h_d ⊙ h_s])
  a_{v,r} = wᵀ tanh(A q_ds + B m_{v,r} + C e_r)           (e_r: learned relation embedding)
  α_{v,·} = softmax over {r : μ_{v,r} = 1} of a_{v,r}
  c_v = Σ_r α_{v,r} m_{v,r}

An endpoint with no available relation gets c_v = 0 and a missing-indicator flag.

### 4.5 Prediction and objective

  p̂_ds = σ(MLP_o[h_d ‖ h_s ‖ h_d ⊙ h_s ‖ c_d ‖ c_s ‖ miss_d ‖ miss_s])

trained positive–unlabeled: binary cross-entropy with positives and sampled unlabeled pairs averaged
separately (5 unlabeled per positive, made by corrupting one endpoint, never using held-out entities
or any known indication), Adam with weight decay, early stopping on validation AP.

### 4.6 Model family

| model | encoder | decoder input | question it answers |
|---|---|---|---|
| `hgt` | HGT | [h_d, h_s, h_d⊙h_s] | baseline: heterogeneous attention, no gate |
| `gated` | HGT | + c_d, c_s from the **pair-conditioned** gate | proposed |
| `uniform` | HGT | + c_v with α = 1/\|R_v\| | do summaries help *without* learned weighting? |
| `param_matched` | HGT | + Linear(concat_r μ·m_{v,r}), widened to the gated decoder's size | is it just extra capacity? |

Parameter counts (hidden 64): GraphSAGE 6,769,089; HGT 7,462,413; uniform 7,511,693;
param_matched 7,541,249; gated 7,541,261. The parameter-matched model is within 12 parameters
(< 0.001 %) of the gated model; the test suite requires < 5 % (`tests/test_member2_model.py`).

### 4.7 Tuning and freezing

Bounded search, identical for `hgt` and `gated` (proposal 9.2: at most four development
configurations per model): learning rate ∈ {1e-3, 5e-4} × dropout ∈ {0.2, 0.4}, hidden 64,
2 layers, 2 heads. Hidden 128 fits on the capped graph (12.5 GB peak on a T4) but doubles the
training step time (4.1 s vs 2.1 s per step), so it was excluded for compute budget, not memory.
Tuning used the disease-held-out **validation** pool, seed 0, selected by validation AP
(`pcgate tune`). The selected values were frozen in `configs/primekg_eligible_capped_frozen.yaml`
before any test evaluation. The controls inherit the gated model's values, so they differ from it
only in the decoder.

Selected configurations (`results/primekg_eligible_capped/tuning/best.json`; all eight trials in
`tuning/trials.csv`):

| model | lr | dropout | best val AP | val R@10 |
|---|---|---|---|---|
| hgt | 5e-4 | 0.4 | 0.2044 | 0.0541 |
| gated | 1e-3 | 0.4 | 0.1351 | 0.0516 |

Already on validation data the gated model was well below HGT (best of four configurations
0.135 vs 0.204 AP) — the same ordering later seen on test, and decided before any test pool was
touched.

## 5. Metrics

Implemented in `pcgate/evaluate.py`; `tests/test_pipeline.py` checks them against hand-computed values.

**Candidate pools.** Set by `data.eligible_drugs` and recorded in every split manifest. The primary
policy is `with_indication`: the 1,801 drug nodes carrying at least one documented indication.
Section 6.2 gives the evidence. Pools depend only on the splits, so they are identical under the
capped and uncapped protocols.

* *Random-pair and disease-held-out:* for each test disease, the eligible drugs minus that disease's known indications from the other partitions.
* *Drug-held-out:* the held-out test drug group. Reported separately because the pool differs.

**Main metrics.** Average Precision — every held-out positive against 10 pre-sampled unlabeled pairs
(1:10), fixed on disk and identical for every model; and Recall@10 per disease, macro-averaged so
each evaluable disease counts equally.

**Secondary.** AUROC on the AP pairs, Precision@10, NDCG@10, Recall@20, training time, peak memory,
scoring throughput.

**Ties** are broken by a fixed-seed random permutation; otherwise a scorer with many ties
(popularity in the drug-held-out setting, where every test drug has zero training labels) would be
ranked by arbitrary drug index.

**Aggregation and uncertainty.** Per-seed values, mean ± std over seeds, paired per-seed differences,
and a 95 % bootstrap CI on the Recall@10 difference resampling held-out diseases on the fixed split.
That CI does not capture split-to-split variance. Diseases without a held-out positive are not
evaluable; coverage is reported in section 6.6.

**Interpretation.** Every metric measures recovery of *documented* indications that were withheld.
An unlabeled pair ranked highly may be a real but undocumented treatment. Scores are ranking signals,
not calibrated probabilities of clinical efficacy.

## 6. Results

36 frozen runs — 30 main plus 6 controls, three seeds each, T4 GPU —
in `results/primekg_eligible_capped/`; the executed notebook is `colab/run_hgt_colab_executed.ipynb`.

### 6.1 Splits

All integrity checks pass in every setting.

| setting | train / val / test pairs | evaluable test diseases | candidate pool | test diseases with 0 training labels | median positives/disease |
|---|---|---|---|---|---|
| random-pair | 6,572 / 1,408 / 1,408 | 643 | 1,801 | 84 | 1 |
| drug-held-out | 6,523 / 1,462 / 1,403 | 640 | 270 (test drug group) | 67 | 1 |
| disease-held-out | 6,381 / 1,476 / 1,531 | 205 | 1,801 | 205 (by construction) | 3 |

### 6.2 Candidate-pool diagnostic

Measured by `pcgate pooldiag` on the fixed pools. The *eligibility oracle* scores 1 for any drug
ever indicated and 0 otherwise; it never looks at the disease, so whatever it reaches is attainable
without doing the task. Lift is AP ÷ prevalence, so a random scorer always scores 1.0.

| setting | unlabeled pairs whose drug is never indicated | oracle AUROC | popularity AP lift |
|---|---|---|---|
| random-pair, all drugs | 77.8 % | 0.890 | 6.8× |
| random-pair, eligible | 0.0 % | 0.499 | 4.0× |
| disease-held-out, all drugs | 77.9 % | 0.889 | 7.0× |
| disease-held-out, eligible | 0.0 % | 0.494 | 4.0× |
| drug-held-out (unchanged) | 0.0 % | 0.458 | 1.2× |

With all 7,957 drug nodes in the pool, ~78 % of unlabeled pairs are trivially rejectable and the
oracle alone reaches AUROC 0.89 — against 0.93 for popularity. Restricting to eligible drugs returns
the oracle to chance. **Recall@10 was unaffected either way**, because ineligible drugs already sort
to the bottom; the oracle's own Recall@10 is 0.003. Ranking metrics measured the task all along; AP
and AUROC on the all-drug pool largely did not. The eligible pool is therefore primary.

Eligibility is derived from the indication labels of the whole release — label-set-level information,
not the individual held-out pair — and applied identically to every model. Deriving it from training
labels alone is not viable: held-out drugs have no training indications by construction, so the
drug-held-out pool would be empty, and elsewhere a test positive whose drug appears only in test
would be removed from its own pool.

### 6.3 Main comparison (primary protocol)

Mean ± sd over three seeds; popularity is deterministic (one run).

| setting | model | AP | AUROC | Recall@10 | NDCG@10 |
|---|---|---|---|---|---|
| random-pair | popularity | 0.361 | 0.724 | 0.134 | 0.131 |
| random-pair | GraphSAGE | 0.285 ± 0.007 | 0.679 | 0.135 ± 0.003 | 0.129 |
| random-pair | HGT | 0.291 ± 0.007 | 0.706 | 0.141 ± 0.006 | 0.125 |
| random-pair | **gated** | **0.537 ± 0.025** | **0.790** | **0.242 ± 0.024** | **0.187** |
| drug-held-out | popularity | 0.113 | 0.587 | **0.065** | **0.030** |
| drug-held-out | GraphSAGE | 0.113 ± 0.006 | 0.571 | 0.032 ± 0.007 | 0.017 |
| drug-held-out | HGT | **0.116 ± 0.003** | 0.575 | 0.043 ± 0.002 | 0.023 |
| drug-held-out | gated | 0.105 ± 0.003 | 0.558 | 0.028 ± 0.002 | 0.016 |
| disease-held-out | popularity | **0.363** | **0.744** | **0.082** | **0.101** |
| disease-held-out | GraphSAGE | 0.181 ± 0.016 | 0.601 | 0.068 ± 0.006 | 0.082 |
| disease-held-out | HGT | 0.208 ± 0.016 | 0.623 | 0.052 ± 0.009 | 0.072 |
| disease-held-out | uniform (control) | 0.179 ± 0.004 | 0.611 | 0.062 ± 0.005 | 0.077 |
| disease-held-out | param_matched (control) | 0.197 ± 0.006 | 0.611 | 0.048 ± 0.007 | 0.060 |
| disease-held-out | gated | 0.166 ± 0.013 | 0.604 | 0.047 ± 0.013 | 0.069 |

Paired differences (seeds matched one-to-one; popularity's single run is reused for each seed;
CI = 95 % bootstrap over test diseases):

| comparison | setting | ΔAP per seed | mean ΔAP | mean ΔRecall@10 | 95 % CI ΔRecall@10 |
|---|---|---|---|---|---|
| gated − HGT | random | +0.2253, +0.2860, +0.2244 | **+0.245** | +0.101 | **[+0.081, +0.123]** |
| gated − HGT | drug | −0.0107, −0.0096, −0.0101 | −0.010 | −0.015 | **[−0.030, −0.001]** |
| gated − HGT | disease | −0.0459, −0.0378, −0.0442 | −0.043 | −0.005 | [−0.016, +0.006] |
| gated − uniform | disease | −0.0010, −0.0229, −0.0174 | −0.014 | −0.015 | **[−0.025, −0.006]** |
| gated − param_matched | disease | −0.0183, −0.0458, −0.0309 | −0.032 | −0.001 | [−0.015, +0.014] |
| HGT − GraphSAGE | random | +0.0062, +0.0029, +0.0100 | +0.006 | +0.006 | [+0.002, +0.010] |
| HGT − GraphSAGE | disease | +0.0705, +0.0049, +0.0053 | +0.027 | −0.017 | [−0.030, −0.004] |
| HGT − popularity | disease | −0.1334, −0.1703, −0.1602 | −0.155 | −0.030 | [−0.046, −0.015] |
| gated − popularity | disease | −0.1793, −0.2081, −0.2044 | −0.197 | −0.035 | [−0.053, −0.020] |
| gated − popularity | random | +0.1655, +0.2111, +0.1515 | +0.176 | +0.108 | [+0.088, +0.128] |

Every ΔAP above holds the same sign on all three seeds.

Three readings:

* **Only the random-pair setting favours the gate, and section 6.4 shows it is not pair conditioning that causes it.** There the gain over HGT is large and holds on every seed.
* **On both held-out settings the gate loses to plain HGT**, significantly so on drug-held-out Recall@10.
* **No learned model beats the popularity baseline on AP in the random or disease-held-out settings** except gated HGT on random; on drug-held-out all models sit within ±0.01 AP of it. Popularity's Recall@10 is the best of any model on both held-out settings. This strong-hub effect is the dominant finding of the study.

**Effect of the degree cap on the baselines.** Member 1's uncapped runs (`results/primekg_eligible/`)
are a reference point, not part of the comparison above:

| setting | model | AP uncapped | AP capped |
|---|---|---|---|
| random | GraphSAGE | 0.291 | 0.285 |
| disease | GraphSAGE | 0.174 | 0.181 |
| drug | GraphSAGE | 0.110 | 0.113 |
| drug | popularity | 0.097 | 0.113 |

GraphSAGE moves by ≤0.007 AP, so the cap costs it little. Popularity moves more in the
drug-held-out setting (0.097 → 0.113) for a structural reason: every test drug there has zero
training indications, so all candidates tie and the ranking is decided entirely by the
log-degree tie-breaker — and the cap changes degrees. That baseline is effectively "rank by graph
degree" in that setting, which is worth keeping in mind when reading its numbers.

### 6.4 Gate controls (E4)

Two kinds of control, both on the disease-held-out setting first (proposal 9.2).

**Trained controls** — separate models, three seeds each, same frozen hyperparameters as `gated`:
`uniform` and `param_matched` (table in 6.3).

**Evaluation-time controls** — applied to the *same* trained gated checkpoints, same pools, same
metric code (`pcgate gates`, `pcgate/gates.py`):

* `shuffled_query`: q_ds replaced by the query of a random *training* pair — weights no longer match the scored pair.
* `mean_query`: q_ds replaced by the mean training-pair query — weights then depend only on each endpoint's own summaries (node-conditioned, not pair-conditioned).
* `uniform_weights`: α forced to 1/|R_v| inside the trained model.

Queries come from a fixed bank of training pairs, so the controls do not depend on how the evaluator
batches pairs. If the gate's benefit comes from pair conditioning, `shuffled_query` and `mean_query`
must hurt.

**Is the gate actually pair-conditioned?** For each drug scored against ≥ 2 diseases we take the
standard deviation of its drug-side α across those diseases. This is exactly 0 for any node-only
weighting. We also report normalised entropy H(α)/log|R_avail| (1 = uniform).

| eval-time control | disease ΔAP | disease ΔR@10 | ΔAP sign | random seed 0 ΔAP | random seed 0 ΔR@10 |
|---|---|---|---|---|---|
| shuffled_query | +0.0020 | −0.0002 | mixed | −0.0446 | −0.0240 |
| mean_query | +0.0018 | +0.0009 | mixed | +0.0034 | +0.0056 |
| uniform_weights | +0.0020 | −0.0049 | all + | −0.0879 | −0.0504 |

Gate statistics, disease-held-out:

| seed | best epoch | drug entropy | disease entropy | within-drug α std |
|---|---|---|---|---|
| 0 | 7 | 0.597 | 0.877 | 9.7e-03 |
| 1 | 1 | 0.989 | 0.981 | 4.9e-05 |
| 2 | 1 | 0.999 | 0.996 | 5.9e-05 |

Averaged over seeds, the drug-side gate puts most weight on `rev_indication` (the drug's other
training indications, α ≈ 0.41), then `drug_drug` (0.25), `rev_drug_protein` (0.18) and
`rev_drug_effect` (0.15); the disease side on `disease_disease` (0.56) and `rev_disease_protein`
(0.27). Weights are nearly identical for positive and unlabeled pairs.

**Interpretation rule, fixed before the test numbers were seen:** the gate is supported only if it
beats `hgt` consistently across seeds in at least one setting **and** beats both trained controls,
and `shuffled_query` / `mean_query` reduce its score. If within-drug α variation is near zero the
gate is behaving as a near-uniform weighting and any gain must be attributed to the summaries, not
to pair conditioning. A negative result is an acceptable outcome (proposal 11.5).

**Outcome: the pair-conditioned gate is not supported for held-out entities.**

* *Random split — large gain, but not from pair conditioning.* Gated HGT beats HGT on every seed (+0.245 AP; Recall@10 CI excludes 0) and also beats popularity. On the same checkpoint (seed 0), replacing the gate with uniform weights costs 0.088 AP and a random training query costs 0.045, so the learned *relation weighting* matters; but a constant mean query costs nothing (+0.003), so the weights depend on each endpoint's own neighbourhood, not on the specific pair. The gate relies mostly on `rev_indication`, i.e. the drug's other known indications — information only available when the drug and disease were seen in training. Training length is a confound: gated runs on this split used 83–100 epochs (best validation epoch 73, 98 and 100, i.e. two still improving at the limit), HGT 22–31.
* *Drug-held-out — small consistent loss* (−0.010 AP on every seed).
* *Disease-held-out (the primary setting) — loss on every seed:* −0.043 AP vs HGT, and gated is also below both trained controls (−0.014 vs uniform with a Recall@10 CI excluding 0; −0.032 vs param_matched). The evaluation-time controls change nothing (|ΔAP| ≤ 0.002, mixed signs), and for two of three seeds early stopping selected epoch 1, where the gate is still essentially uniform (entropy ≥ 0.98, within-drug std ~5e-5). The extra decoder capacity is therefore not what limits the model; on unseen diseases the gate does not learn a useful pair-specific weighting.

This answers Research Question 1 in the negative for held-out entities, and Research Question 3
against the pair-conditioning hypothesis: where the gate helps, a node-conditioned weighting of the
same summaries would have done as well.

### 6.5 Ablation: indication-derived node features

**Secondary protocol — uncapped (`results/primekg_eligible_noindfeat/`); not comparable with 6.3.**
Each node carries a count of its *training* indication edges — 0 for every held-out disease, large
for every training disease. The ablation removes those 4 columns (103 → 99 features) and changes
nothing else.

| setting | metric | with | without |
|---|---|---|---|
| disease-held-out | Recall@10 | **0.053 ± 0.014** | 0.005 ± 0.000 |
| disease-held-out | AP | **0.174** | 0.116 |
| random-pair | AP | 0.291 | **0.359** |
| random-pair | NDCG@10 | **0.129** | 0.098 |
| drug-held-out | AP | 0.110 | 0.114 |

**Keep the feature.** Removing it does not fix disease-held-out; it collapses it, with Recall@10
falling to 0.005 — negative on all three seeds. The feature's dominant content appears to be
drug-side popularity rather than a disease-side shortcut, which is the strongest honest signal
available when a disease has no treatment history. This is consistent with section 6.4, where the
gate's largest weight also falls on `rev_indication`.

### 6.6 Coverage and degree

| setting | test pairs | evaluable diseases | median disease degree | median drug degree | diseases with 0 training labels |
|---|---|---|---|---|---|
| random-pair | 1,408 | 643 | 32 | 54 | 84 |
| drug-held-out | 1,403 | 640 | 29 | 44 | 67 |
| disease-held-out | 1,531 | 205 | 17 | 56 | 205 |

Recall@10 by test-disease degree tertile, disease-held-out (capped degrees):

| model | [1, 8] (66) | [8, 33] (66) | [33, 96] (73) |
|---|---|---|---|
| popularity | **0.071** | 0.085 | 0.090 |
| GraphSAGE | 0.028 | 0.056 | **0.116** |
| HGT | 0.025 | 0.043 | 0.085 |
| uniform | 0.035 | 0.054 | 0.093 |
| param_matched | 0.013 | 0.034 | 0.092 |
| gated | 0.023 | 0.055 | 0.063 |

Every learned model degrades sharply on sparsely connected diseases, while popularity is almost
flat (0.071 → 0.090). On the best-connected third GraphSAGE overtakes popularity (0.116 vs 0.090),
but on the least-connected third popularity is 2.5–5× better than any learned model. Since
repurposing matters most for under-studied diseases, this is the gap that matters, and no model in
this study closes it. The median test disease has a single held-out positive in two of three
settings, so per-disease recall is 0 or 1 and variance is high; results are macro-averaged over at
least 205 diseases and reported with bootstrap CIs.

### 6.7 Efficiency

Per training step, batch 1024, T4, capped graph (`results/primekg_eligible_capped/profile.csv`):

| model | hidden | params | step (s) | peak memory |
|---|---|---|---|---|
| GraphSAGE | 64 | 6.77 M | 0.12 | 1.0 GB |
| HGT | 64 | 7.46 M | 2.10 | 6.5 GB |
| gated | 64 | 7.54 M | 2.14 | 6.6 GB |
| HGT | 128 | 16.4 M | 4.02 | 12.5 GB |
| gated | 128 | 16.7 M | 4.09 | 12.5 GB |

The gate costs ~2 % extra step time and ~0.1 GB over HGT at hidden 64 — negligible for training.
The cost appears at **scoring**: every scored pair gathers R × H summaries for both endpoints, so
the gated model scored ~0.81 M pairs/s against ~1.29 M for HGT (disease-held-out). Hidden 128
roughly doubles memory to 12.5 GB, close to the T4's 14.5 GB usable, and is not justified by the
results. Without the cap, HGT needs an estimated ~27 GiB per step and does not run at all.

### 6.8 Candidate table

`pcgate candidates` lists, per disease with a documented indication, the top-10 drugs that are not
known indications in any partition, with source identifiers, score and, for gated models, the
highest-weighted relation per endpoint.

**Provenance.** No checkpoint from the 36 capped runs was retained (see Limitations), so the table
could not be extracted from the runs in §6.3. It was produced by re-training one run — random
setting, gated model, seed 0 — under `configs/primekg_colab_eligible_capped_rerun.yaml`, which
inherits every hyperparameter, split and pool from the frozen capped config and differs only in its
output directory. Artefacts are in `results/primekg_eligible_capped_rerun/`; the committed table is
`candidates_top_gated_random.csv`, the top 50 by score of 13,630 generated rows.

**The re-run does not reproduce the original run exactly.**

| metric | original seed 0 | re-run | difference |
|---|---|---|---|
| AP | 0.5260 | 0.4911 | −0.0348 |
| Recall@10 | 0.2394 | 0.2086 | −0.0308 |
| AUROC | 0.7790 | 0.7749 | −0.0041 |
| NDCG@10 | 0.1793 | 0.1485 | −0.0308 |
| epochs run | 100 | 82 | −18 |

The evaluation protocol is identical: both runs report 1,408 test pairs, 643 evaluable diseases, a
mean candidate pool of 1,791.5 and 7,541,261 parameters. The gap is training nondeterminism, and
its mechanism is visible in the two validation histories. The original run was still improving when
it reached the 100-epoch limit — its best validation AP was recorded at epoch 100 (0.5108) — while
the re-run's validation peaked at epoch 72 (0.4763) and early stopping fired at epoch 82 under
patience 10. The original therefore trained eighteen epochs past the point where the re-run
stopped. This is the training-length confound already reported in §6.3 and §8, now measured: a
single seed of this configuration carries a run-to-run spread of roughly 0.03 AP. That spread is
smaller than the seed spread in §6.3 (0.512–0.572 AP across three seeds), so the comparisons there
are unaffected, but no single-seed number from this configuration should be read to three decimals.

**What the table shows.** The 50 rows come from 22 diseases and concentrate on a few high-degree
cytotoxic and targeted oncology agents: Doxorubicin appears 19 times, Belotecan 7, Olaparib 6. The
diseases they are paired with are predominantly inflammatory and autoimmune — juvenile idiopathic
arthritis, atopic dermatitis, allergic and intrinsic asthma, systemic lupus erythematosus,
psoriasis, Crohn disease — so the head of the ranking matches broad-spectrum oncology drugs to
immune-mediated conditions. Scores span 0.99852 to 0.99934, a range of 0.0008, so the ordering
within the top 50 is not meaningfully discriminative. The gate adds nothing at the head either:
all 50 rows have `rev_indication` as their highest-weighted drug-side relation and `indication` as
their highest-weighted disease-side relation, meaning the model leans on the indication relation
itself rather than on mechanism-bearing relations such as `drug_protein` or `disease_protein`. This
is the hub effect seen throughout the results, and it is why we do not read these pairs as
pharmacological suggestions.

The tables produced earlier under the secondary uncapped protocol showed the same failure mode with
a different drug class: lists were dominated by corticosteroids — hydrocortisone acetate, cortisone
acetate, prednisolone, methylprednisolone and dexamethasone each appeared for over 1,000 diseases —
and the highest-scoring GraphSAGE pair was corticosteroids for hypertension, which is
pharmacologically implausible since corticosteroids can raise blood pressure.

These are computational hypotheses only. None has been validated, and no claim elsewhere in this
report rests on them.

## 7. Explanation case study (E5)

Scope: ten pairs from the disease-held-out gated model (seed 0): the four strongest recovered test
indications, the three highest-scoring unlabeled pairs, and three test indications with the least
graph evidence (lowest combined endpoint degree) (`pcgate explain`).

**Paths.** Only edges present in the training graph, never the target indication:
Drug → Gene/Protein → Disease and Drug → Gene/Protein → Pathway → Gene/Protein → Disease; up to five
per pair.

**Sensitivity.** For a path P, Δ_P = f(d, s | G) − f(d, s | G \ E_P), where E_P holds the path's
edges and their reverse copies. Each Δ_P is compared against 20 matched random removals (same number
of edges, same edge types, endpoints in the same log2-degree bucket where possible); the empirical
p-value is (1 + #{random Δ ≥ Δ_P}) / 21, so its floor is ≈ 0.048.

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
drug → protein → disease path lowers the score more than every matched random removal (p at its floor
of 0.048), but the absolute effect is tiny (≤ 2e-4 in probability): the prediction does not hinge on
any single path. (ii) For the high-scoring unlabeled pair no path matters more than random edges
(p ≥ 0.86). (iii) The three limited-evidence positives involve drugs with no message-passing edges at
all (degree 0), so no path exists and their scores stay low (0.08–0.16) — the model cannot transfer
to entities with no graph context. (iv) In every explained case the drug-side gate puts ~0.64 of its
weight on `rev_indication`, consistent with section 6.4.

How to read this: a path whose removal lowers the score much more than matched random removals is
evidence the *model* relies on it. It is not evidence of a biological mechanism, and the absence of a
path does not mean the prediction is wrong.

## 8. Limitations

**Data and labels**

* **Unlabeled ≠ negative.** Some unlabeled pairs are real but undocumented treatments, so precision-style metrics understate performance.
* **Uneven coverage.** Well-studied entities have richer neighbourhoods; results are reported by degree tertile (6.6).
* **Pool definition.** Eligibility uses label-set-level information; it is documented, applied identically to all models, and the all-drug protocol is retained for comparison.

**Graph and compute**

* **Capped message passing.** Memory forced a 32-per-relation in-degree cap; high-degree relations (tissue expression, drug–drug interactions) are subsampled. All models share the capped graph, but absolute numbers are not directly comparable to full-graph results.
* **Scoring cost.** Every scored pair gathers R × H summaries for both endpoints: ~0.81 M pairs/s for gated vs ~1.29 M for HGT.
* **Bounded tuning.** Four configurations per model on one setting and one seed; a model may be under-tuned for the other settings. The budget is identical for all models.
* **Single split.** One split seed per setting; seed variation covers optimisation only, and the bootstrap covers held-out diseases only.

**Model and evaluation**

* **Early stopping on held-out entities.** Validation AP peaked within the first 1–10 epochs for every held-out run (gated disease seeds 1–2 at epoch 1), so some models are barely trained; on the random split gated models ran to the 100-epoch limit while HGT stopped after 22–31. The random-split comparison is therefore not compute-matched.
* **Pair conditioning is weak where it was expected to help.** Measured directly (6.4) rather than assumed.
* **No trained checkpoints were retained, and the models cannot be inspected.** None of the 36 capped runs left a `model.pt` behind: results were written to the Colab runtime's local disk, and only the files in the downloaded result archive — metrics, summaries, gate analysis, explanations — survived the runtime ending. The results directory on Drive holds 8 KB, with 14 GB free, so this was neither a quota nor a sync problem. Consequences: the random-split evaluation-time controls cover seed 0 only (run while that checkpoint still existed); the candidate table for the primary protocol had to be regenerated by re-training seed 0 rather than taken from the reported run, which cost a further 23 minutes of GPU time and produced a run 0.035 AP below the original (6.8); and `explain` and `gates` cannot be re-run on the reported checkpoints at all. Every reported number comes from a committed result file and is unaffected. Avoiding this needs one change: point `paths.results` at Drive for the whole run, or copy checkpoints there before the runtime ends.
* **Evaluation-time controls** perturb a model trained with the real gate; they show reliance, not what a model trained without pair conditioning would learn (the trained `uniform` control covers that).
* **Explanations** are perturbation-based on ten pairs; they describe model reliance, not mechanism, and path availability is biased toward well-studied entities.

**Clinical.** Outputs are ranked computational hypotheses with no claim of efficacy, safety or
regulatory suitability.

## References

[1] Chandak, Huang, Zitnik. Building a knowledge graph to enable precision medicine. *Scientific Data* 10, 67 (2023). https://doi.org/10.1038/s41597-023-01960-3
[2] PrimeKG repository. https://github.com/mims-harvard/PrimeKG
[3] PrimeKG dataset, Harvard Dataverse. https://doi.org/10.7910/DVN/IXA7BM
[4] Gharizadeh et al. HGTDR: Advancing drug repurposing with heterogeneous graph transformers. *Bioinformatics* 40(7), btae349 (2024). https://doi.org/10.1093/bioinformatics/btae349
[5] HGTDR source. https://github.com/bcb-sut/HGTDR
[6] Hamilton, Ying, Leskovec. Inductive representation learning on large graphs. NeurIPS (2017). https://arxiv.org/abs/1706.02216
[7] Schlichtkrull et al. Modeling relational data with graph convolutional networks. ESWC (2018). https://arxiv.org/abs/1703.06103
[8] Hu, Dong, Wang, Sun. Heterogeneous graph transformer. WWW (2020). https://arxiv.org/abs/2003.01332
[9] Huang et al. A foundation model for clinician-centered drug repurposing. *Nature Medicine* 30 (2024). https://doi.org/10.1038/s41591-024-03233-x
[10] Liao et al. MRDGNN: multi-relational reasoning for predicting drug indications. *Computational Biology and Chemistry* (2026).
