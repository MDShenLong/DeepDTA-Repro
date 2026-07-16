# Stage 6: GraphDTA concept reproduction and scaffold generalization

## 1. Scientific question and scope

This stage tests whether replacing the SMILES character CNN with an explicit molecular graph improves drug–target affinity prediction. It preserves the stage-5 protein character CNN, label, sample table, and four frozen splits. It adds one separately frozen scaffold split. No Transformer, protein language model, external data, or test-driven model selection is used.

The implementation is a modern **GraphDTA concept reproduction**, not an exact reproduction of a particular GraphDTA paper architecture. The key controlled contrast is the drug representation: graph message passing versus a SMILES character CNN. GraphDTA nevertheless has 13,921 or 16,417 parameters versus 11,809 for DeepDTA-medium, so capacity is close but not exactly matched.

## 2. Molecular graph representation

RDKit parses each canonical SMILES once before training. Invalid SMILES, empty molecules, or sanitization failures raise an error; all 68 Davis drugs parsed successfully. Edges are stored in both directions.

The 41-dimensional atom vector contains:

- element category: B, C, N, O, F, P, S, Cl, Br, I, or other (11);
- degree 0–5 or higher/unknown (7);
- clipped formal charge -2 to +2 (5);
- hybridization SP, SP2, SP3, SP3D, SP3D2, or other (6);
- aromatic and ring flags (2);
- total hydrogens 0–4 or higher (6);
- chirality unspecified, clockwise, counter-clockwise, or other (4).

The 10-dimensional bond vector contains bond type (single, double, triple, aromatic), conjugation, ring membership, and stereo category (none, Z, E, or other).

The cache records the sample-table SHA-256, RDKit version, feature schema, and dimensions. It contains only molecule-derived data and is ignored by Git.

## 3. GraphDTA architecture

The drug branch uses two edge-aware graph convolutions. Each layer combines a self projection with the mean of neighbor-node and bond-feature messages, followed by ReLU. Global mean or max pooling creates one drug vector. The protein branch uses the same fixed protein encoder and two-layer character CNN family as stage 5. Drug and protein vectors are concatenated and passed through a 96/48 MLP to one pKd value.

Two candidates were preregistered, both with the same 15-epoch maximum, AdamW, learning rate 0.002, weight decay 0.0001, and validation early stopping:

| Candidate | Graph width | Pooling | Parameters |
| --- | ---: | --- | ---: |
| gcn24_mean | 24 | Mean | 13,921 |
| gcn32_max | 32 | Max | 16,417 |

Validation RMSE selected gcn32_max for official, random, cold-protein, and scaffold; gcn24_mean was selected for cold-drug. The search contained exactly two GraphDTA candidates. Scaffold DeepDTA separately compared tiny and medium on validation and selected medium.

## 4. Scaffold split

Bemis–Murcko scaffolds include chirality. Acyclic molecules have an empty Murcko scaffold, so each is assigned a deterministic singleton group derived from canonical SMILES. Group allocation searches only group sizes, never labels.

| Partition | Samples | Drugs | Scaffolds | Actual fraction | pKd mean | pKd SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 23,868 | 54 | 54 | 79.41% | 5.462 | 0.892 |
| Validation | 3,094 | 7 | 7 | 10.29% | 5.244 | 0.655 |
| Test | 3,094 | 7 | 7 | 10.29% | 5.580 | 1.073 |

Drug and scaffold overlap between partitions is zero; all 30,056 samples are covered. The scaffold test has zero sample overlap with the existing cold-drug test. However, all 68 Davis drugs receive distinct scaffold groups under this definition, so this dataset cannot test several analogues sharing one scaffold. The split is effectively a different group-disjoint cold-drug split with a substantial test-label shift, not a richer medicinal-chemistry scaffold benchmark.

## 5. Formal evaluation

GraphDTA uses the preregistered seeds 2025, 3407, and 7919. Official setting1 trains five folds per seed and averages their fixed-test predictions. DeepDTA values for the old splits are verified stage-5 three-seed ensembles; scaffold DeepDTA is a new three-seed medium ensemble. Ridge and HistGradientBoosting use the same Morgan-512 plus amino-acid-composition features as stages 4–5.

| Split | Model | RMSE | MAE | R² | Pearson | Spearman | CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Official | Dummy | 0.895 | 0.644 | 0.000 | — | — | 0.500 |
| Official | Ridge | 0.788 | 0.510 | 0.225 | 0.475 | 0.485 | 0.759 |
| Official | HGB | **0.612** | **0.381** | **0.533** | **0.735** | **0.637** | **0.848** |
| Official | DeepDTA | 0.745 | 0.471 | 0.307 | 0.556 | 0.539 | 0.791 |
| Official | GraphDTA | 0.773 | 0.481 | 0.254 | 0.518 | 0.518 | 0.778 |
| Random | Dummy | 0.896 | 0.642 | 0.000 | — | — | 0.500 |
| Random | Ridge | 0.787 | 0.504 | 0.228 | 0.479 | 0.485 | 0.758 |
| Random | HGB | **0.601** | **0.379** | **0.550** | **0.746** | **0.623** | **0.840** |
| Random | DeepDTA | 0.746 | 0.466 | 0.306 | 0.558 | 0.534 | 0.787 |
| Random | GraphDTA | 0.768 | 0.470 | 0.266 | 0.550 | 0.531 | 0.785 |
| Cold-drug | Dummy | 0.864 | 0.619 | 0.000 | — | — | 0.500 |
| Cold-drug | Ridge | 0.931 | 0.644 | -0.163 | 0.135 | 0.129 | 0.567 |
| Cold-drug | HGB | 0.904 | 0.644 | -0.096 | 0.320 | 0.256 | 0.634 |
| Cold-drug | DeepDTA | 0.851 | 0.600 | 0.028 | 0.307 | 0.331 | 0.670 |
| Cold-drug | GraphDTA | **0.800** | **0.510** | **0.141** | **0.388** | **0.383** | **0.701** |
| Cold-protein | Dummy | 0.828 | 0.620 | -0.002 | — | — | 0.500 |
| Cold-protein | Ridge | 0.706 | 0.476 | 0.272 | 0.523 | 0.465 | 0.750 |
| Cold-protein | HGB | **0.658** | **0.417** | **0.366** | **0.607** | **0.548** | **0.797** |
| Cold-protein | DeepDTA | 0.702 | 0.458 | 0.280 | 0.535 | 0.510 | 0.777 |
| Cold-protein | GraphDTA | 0.722 | 0.503 | 0.239 | 0.512 | 0.491 | 0.766 |
| Scaffold | Dummy | 1.079 | 0.760 | -0.012 | — | — | 0.500 |
| Scaffold | Ridge | 1.066 | 0.794 | 0.013 | 0.151 | 0.131 | 0.568 |
| Scaffold | HGB | 1.020 | 0.692 | 0.096 | 0.325 | 0.369 | 0.694 |
| Scaffold | DeepDTA | **0.961** | **0.594** | **0.197** | **0.512** | 0.473 | 0.749 |
| Scaffold | GraphDTA | 0.990 | 0.628 | 0.148 | 0.452 | **0.476** | **0.749** |

GraphDTA three-seed ensemble bootstrap intervals are: official RMSE 0.773 (0.743–0.807), random 0.768 (0.723–0.807), cold-drug 0.800 (0.760–0.839), cold-protein 0.722 (0.688–0.758), and scaffold 0.990 (0.949–1.028).

## 6. Multi-seed stability and compute

| Split | GraphDTA RMSE mean ± SD | Min–max |
| --- | ---: | ---: |
| Official | 0.7748 ± 0.0021 | 0.7729–0.7771 |
| Random | 0.7726 ± 0.0098 | 0.7658–0.7839 |
| Cold-drug | 0.8252 ± 0.0165 | 0.8153–0.8442 |
| Cold-protein | 0.7352 ± 0.0399 | 0.7060–0.7806 |
| Scaffold | 0.9969 ± 0.0194 | 0.9771–1.0159 |

Cold-protein is the least stable, driven by seed 7919. Formal GraphDTA training used 1,128 GPU model-seconds and approximately 1,277 seconds wall clock. Candidate selection used 791 GPU model-seconds. Peak allocated GPU memory was 148.4 MB on the RTX 4060 Laptop GPU. GraphDTA therefore costs more than stage-5 DeepDTA (636.6 formal model-seconds) while not improving four of five splits.

## 7. Paired evidence

Differences below are GraphDTA minus the comparator; negative RMSE/MAE favors GraphDTA.

| Split | Versus | RMSE difference (95% CI) | MAE difference (95% CI) | CI difference (95% CI) |
| --- | --- | ---: | ---: | ---: |
| Official | DeepDTA | +0.0280 (+0.0234, +0.0332) | +0.0104 (+0.0067, +0.0144) | -0.0128 (-0.0171, -0.0092) |
| Random | DeepDTA | +0.0215 (+0.0159, +0.0270) | +0.0038 (-0.0013, +0.0088) | -0.0022 (-0.0062, +0.0016) |
| Cold-drug | DeepDTA | **-0.0511 (-0.0635, -0.0403)** | **-0.0892 (-0.0979, -0.0800)** | **+0.0305 (+0.0242, +0.0373)** |
| Cold-protein | DeepDTA | +0.0199 (+0.0128, +0.0271) | +0.0447 (+0.0393, +0.0505) | -0.0116 (-0.0204, -0.0029) |
| Scaffold | DeepDTA | +0.0288 (+0.0235, +0.0339) | +0.0343 (+0.0288, +0.0396) | +0.0002 (-0.0069, +0.0076) |
| Cold-drug | HGB | **-0.1040 (-0.1245, -0.0833)** | **-0.1335 (-0.1497, -0.1176)** | **+0.0670 (+0.0523, +0.0820)** |
| Scaffold | HGB | **-0.0300 (-0.0473, -0.0173)** | **-0.0637 (-0.0763, -0.0524)** | **+0.0558 (+0.0426, +0.0710)** |

GraphDTA is stably better than DeepDTA only on cold-drug. It is stably worse on official, cold-protein, and scaffold RMSE; random RMSE is also worse, while random MAE/CI differences are inconclusive. HGB remains clearly superior on official, random, and cold-protein. GraphDTA does exceed HGB on cold-drug and scaffold.

## 8. Calibration, high pKd, and extreme errors

GraphDTA does **not** fix cold-drug range compression. Its prediction SD is 0.322 versus truth SD 0.864, smaller than DeepDTA's 0.460. Validation calibration learns a slope of 1.914 but worsens test RMSE from 0.800 to 0.847. Scaffold calibration also worsens RMSE from 0.990 to 1.057.

Cold-drug GraphDTA improves the lower pKd interval strongly (RMSE 0.388 versus DeepDTA 0.595) but worsens the upper interval (1.455 versus 1.358). Its overall gain therefore comes from the majority low-affinity region, not improved high-pKd prediction. GraphDTA top-5% squared-error share is 56.8%, versus DeepDTA 47.2%; it does not reduce tail concentration.

On scaffold, GraphDTA is worse than DeepDTA in both merged pKd intervals. This is consistent with the overall paired result.

## 9. Chemical similarity and molecule-level diagnosis

Maximum similarity uses Morgan radius 2, 512 bits, and Tanimoto similarity to any training drug. It is computed per test drug without labels and without a full sample-level matrix.

The analysis contains only seven held-out drugs per cold-drug split. GraphDTA improves over DeepDTA on 5/7 old cold-drug test drugs, but over HGB on only 3/7. On scaffold it improves over DeepDTA on 2/7 and over HGB on 5/7. The sample-weighted metrics and drug counts therefore tell complementary stories.

Spearman correlation between maximum training similarity and GraphDTA drug RMSE is +0.93 for cold-drug and +0.64 for scaffold, opposite to the simple expectation that lower similarity must mean larger error. Atom-count correlations are +0.64 and +0.46. With n=7, drug identity, label distribution, and molecular size are heavily confounded; these are exploratory observations, not evidence that similarity is harmful or size is causal.

## 10. Failures and limitations

- The graph model does not improve high-pKd cold-drug samples or calibration.
- GCN32/max is not universally best; cold-drug validation selects the smaller mean-pooling model.
- The scaffold split has one unique scaffold per drug, limiting its value as a scaffold-family benchmark.
- Exact parameter matching was not achieved; GraphDTA is 18–39% larger than DeepDTA-medium.
- A drug-only ablation was not promoted to a formal model because the controlled full models already keep the protein family fixed, and adding more test-evaluated variants would expand the preregistered search. This remains a future validation-only study.
- Sample bootstrap treats drug–protein pairs as resampling units; only seven independent held-out drugs underlie each drug-cold test. Drug-level conclusions are consequently cautious.

## 11. Final decision

GraphDTA is **not** a stable universal improvement over DeepDTA and is **not** stably superior to HGB. It provides a real, statistically supported improvement on the existing cold-drug split and beats HGB on the newly frozen scaffold split, but it loses to DeepDTA on scaffold and four of five splits overall. It also costs more and worsens prediction-range compression and high-pKd error.

The justified next step is **not** to add ESM, a Transformer, or a larger GraphDTA search. The project should stop model-family expansion for now and consolidate the reproducible evidence. If future work resumes, the highest-value task is a larger external dataset with many drugs per scaffold and an independently defined external test, followed by a predeclared graph ablation. Current results do not provide evidence that a protein language model is the limiting factor.
