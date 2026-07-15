# Baselines and compact DeepDTA results

## Scientific question and reproduction level

This experiment asks whether a modern PyTorch character-CNN can improve over a
training-mean predictor and a fixed traditional molecular/protein feature model,
and how much performance changes when drugs or complete protein sequences are
unseen. This is a **concept reproduction / approximate reproduction**, not an
exact reproduction of the original DeepDTA paper: the framework, compact model,
length policy, hyperparameters, and additional cold splits differ.

## Frozen data contract

All runs load stage-3 CSV indices and verify their file and source-sample hashes.
No experiment creates a split. The official test set is evaluated only after
validation-based checkpoint selection. Random, cold-drug, and
cold-protein-by-sequence use their single frozen partitions.

## Models

- DummyMean predicts the mean pKd of the training partition.
- RidgeMorganAAC uses a 512-bit radius-2 Morgan fingerprint, 20 amino-acid
  fractions, and log protein length (533 features), then StandardScaler and
  Ridge with fixed alpha 10. No test labels select features or alpha.
- DeepDTA has separate 8-dimensional embeddings; two Conv1d+ReLU layers with 8
  output channels per branch; masked global max pooling; concatenation; and a
  64-to-32 MLP with dropout 0.2. It predicts one pKd value.

DeepDTA uses AdamW, MSE, batch size 256, validation early stopping, a
ReduceLROnPlateau scheduler, gradient clipping, and at most four CPU epochs. The
same architecture and training configuration are used for every formal setting.
Official setting1 trains five models, each using one official training fold as
validation; their fixed-test predictions are averaged.

## Complete test results

| Split | Model | RMSE | MAE | R2 | Pearson | Spearman | CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| official_setting1 | DummyMean | 0.8953 | 0.6439 | -0.0000 | NA | NA | 0.5000 |
| official_setting1 | RidgeMorganAAC | 0.7881 | 0.5099 | 0.2251 | 0.4753 | 0.4849 | 0.7593 |
| official_setting1 | DeepDTA | 0.7915 | 0.4655 | 0.2184 | 0.5142 | 0.5080 | 0.7728 |
| random | DummyMean | 0.8963 | 0.6421 | -0.0001 | NA | NA | 0.5000 |
| random | RidgeMorganAAC | 0.7874 | 0.5039 | 0.2282 | 0.4785 | 0.4852 | 0.7583 |
| random | DeepDTA | 0.8109 | 0.4757 | 0.1815 | 0.5215 | 0.5028 | 0.7686 |
| cold_drug | DummyMean | 0.8637 | 0.6191 | -0.0001 | NA | NA | 0.5000 |
| cold_drug | RidgeMorganAAC | 0.9314 | 0.6445 | -0.1631 | 0.1351 | 0.1289 | 0.5670 |
| cold_drug | DeepDTA | 0.8676 | 0.5789 | -0.0091 | 0.3027 | 0.3394 | 0.6759 |
| cold_protein | DummyMean | 0.8278 | 0.6195 | -0.0015 | NA | NA | 0.5000 |
| cold_protein | RidgeMorganAAC | 0.7058 | 0.4757 | 0.2721 | 0.5235 | 0.4648 | 0.7504 |
| cold_protein | DeepDTA | 0.7233 | 0.5106 | 0.2355 | 0.4889 | 0.4321 | 0.7329 |

## Main comparisons

- official_setting1: lowest RMSE is RidgeMorganAAC (0.7881).
- random: lowest RMSE is RidgeMorganAAC (0.7874).
- cold_drug: lowest RMSE is DummyMean (0.8637).
- cold_protein: lowest RMSE is RidgeMorganAAC (0.7058).

DeepDTA does **not** consistently beat Ridge by RMSE in this constrained run.
On official and random splits it has better MAE, Pearson, and CI but slightly
worse RMSE, suggesting fewer typical absolute errors alongside some larger
errors. On cold-drug it beats Ridge substantially but remains 0.0039 RMSE above
Dummy. Ridge is strongest on cold-protein.

For DeepDTA, cold-drug RMSE changes by +0.0567
relative to random, while cold-protein-by-sequence changes by
-0.0876. A better random result can reflect
identity reuse: every drug and protein sequence group crosses random partitions,
whereas cold splits prohibit the corresponding identity overlap. Conversely,
short CPU training or the compact network can sometimes obscure the expected
ordering; results are interpreted as measured rather than forced.

Therefore this run does not demonstrate a universal random-split advantage:
cold-protein RMSE is lower for all three models. Its test set has a different
group and pKd composition, so raw RMSE across independently constructed splits
mixes model generalization with test-set difficulty. Identity overlap still makes
random scientifically less stringent, even when its observed scalar metric is
not the best.

## Recorded runtimes

- official_setting1 / DummyMean: 0.000 seconds.
- official_setting1 / RidgeMorganAAC: 0.746 seconds.
- official_setting1 / DeepDTA: 172.454 seconds.
- random / DummyMean: 0.000 seconds.
- random / RidgeMorganAAC: 0.217 seconds.
- random / DeepDTA: 38.227 seconds.
- cold_drug / DummyMean: 0.000 seconds.
- cold_drug / RidgeMorganAAC: 0.133 seconds.
- cold_drug / DeepDTA: 37.534 seconds.
- cold_protein / DummyMean: 0.000 seconds.
- cold_protein / RidgeMorganAAC: 0.136 seconds.
- cold_protein / DeepDTA: 38.199 seconds.

Official runtimes sum five independent models. DeepDTA times cover training only;
feature building and file/plot overhead are recorded separately in run artifacts.

## Leakage, truncation, and duplicate-sequence considerations

Stage 3 found 442 protein IDs but 379 unique full sequences. Cold-protein groups
by full-sequence SHA-256, so different IDs with identical inputs cannot leak.
Protein inputs are truncated to 1500 residues, affecting 17 IDs, 16 unique
sequences, and 3.846% of samples. This can remove useful terminal context and is
a limitation of every neural split result.

## Failures, limitations, and comparability

The first cold-drug implementation attempt in stage 3 exposed a numeric-looking
ID dtype mismatch and was fixed before any experiments. In this stage, tests are
run before formal evaluation and no failed or partial smoke result is promoted to
the table. The neural budget is deliberately small for reproducible CPU use; four
epochs are not evidence of full convergence. Ridge is linear over hand-crafted
features, and no hyperparameter sweep is performed. Correlation metrics for the
constant Dummy predictor are reported as undefined rather than fabricated.

Original-paper numbers are not directly comparable because exact preprocessing,
legacy Keras behavior, architecture widths, epoch budget, and evaluation details
are not identical. These results demonstrate the core representation-learning
idea and split sensitivity only.

## Future extensions (not implemented here)

Reasonable next steps include longer preregistered training, scaffold splitting,
external validation, uncertainty estimation, GraphDTA/GNN molecular encoders,
Transformers or ESM protein encoders, and interpretability analyses. None are
part of this stage.
