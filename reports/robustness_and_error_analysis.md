# Stage 5: robustness, controlled upgrade, and error analysis

## Scope and safeguards

This stage asks whether the stage-4 DeepDTA–Ridge differences are stable and why the cold settings behave differently. It does not introduce a new model family or data source. The sample table and all four frozen splits were loaded through their SHA-256-verifying readers; stage-4 results were not overwritten. Candidate selection used validation RMSE (MAE only as a tie-break), and test predictions were generated only after the selected configuration was written.

The preregistered seeds were 2025, 3407, and 7919. Bootstrap intervals use 500 paired resamples with seed 5105. Results remain a **concept reproduction / approximate modern reproduction**, not an exact reproduction of the original DeepDTA paper.

## Controlled model upgrade and validation selection

DeepDTA-tiny is the stage-4 model (5,569 parameters, embedding width 8, CNN channels 8, hidden widths 64/32, at most 4 epochs). DeepDTA-medium changes only capacity and budget within the same architecture (11,809 parameters, embedding width 12, CNN channels 12, hidden widths 96/48, at most 20 epochs, patience 4). Both use two character-CNN branches, masked global max pooling, concatenation, and an MLP regressor.

| Split | Tiny validation RMSE | Medium validation RMSE | Frozen choice |
| --- | ---: | ---: | --- |
| Official setting1 | 0.7850 | 0.7450 | Medium |
| Random | 0.8292 | 0.7838 | Medium |
| Cold-drug | 0.9244 | 0.8901 | Medium |
| Cold-protein-by-sequence | 0.8718 | 0.8751 | Tiny |

Cold-drug medium had worse validation MAE than tiny (0.6551 vs 0.5671), but the preregistered primary metric was RMSE, so medium remained the frozen choice. This is deliberately not changed after seeing test results.

## Multi-seed robustness

Official setting1 averages the five fold models within each seed. Other splits train one model per seed. Formal training used an RTX 4060 Laptop GPU with PyTorch 2.13.0+cu130; model selection had already been completed on CPU. Formal neural-network training took 636.6 model-seconds (672.3 seconds wall clock). Validation selection took 1,299.3 CPU model-seconds. Traditional baselines took 35.8 seconds.

| Split | Model | RMSE mean ± SD (min–max) | MAE mean ± SD | CI mean ± SD |
| --- | --- | ---: | ---: | ---: |
| Official | Medium | 0.7474 ± 0.0070 (0.7402–0.7541) | 0.4738 ± 0.0119 | 0.7899 ± 0.0036 |
| Random | Medium | 0.7539 ± 0.0051 (0.7500–0.7596) | 0.4783 ± 0.0105 | 0.7826 ± 0.0015 |
| Cold-drug | Medium | 0.8640 ± 0.0398 (0.8211–0.8995) | 0.6057 ± 0.0204 | 0.6608 ± 0.0192 |
| Cold-protein | Tiny | 0.7119 ± 0.0031 (0.7086–0.7146) | 0.4687 ± 0.0106 | 0.7650 ± 0.0022 |

Cold-drug is the most seed-sensitive setting. Ridge produced identical predictions for all three declared seeds, confirming deterministic feature construction and fitting.

## Ensemble results and nonlinear baseline

DeepDTA rows below average the three seed predictions. Intervals are 95% percentile bootstrap intervals over the shared test samples.

| Split | Model | RMSE (95% CI) | MAE (95% CI) | R² | Pearson | Spearman | CI (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Official | DeepDTA-medium | 0.745 (0.713–0.774) | 0.471 (0.455–0.487) | 0.307 | 0.556 | 0.539 | 0.791 (0.780–0.802) |
| Official | Ridge | 0.788 (0.756–0.818) | 0.510 (0.493–0.527) | 0.225 | 0.475 | 0.485 | 0.759 (0.748–0.770) |
| Official | HistGradientBoosting | 0.612 (0.587–0.640) | 0.381 (0.368–0.395) | 0.533 | 0.735 | 0.637 | 0.848 (0.840–0.857) |
| Random | DeepDTA-medium | 0.746 (0.707–0.785) | 0.466 (0.446–0.486) | 0.306 | 0.558 | 0.534 | 0.787 (0.773–0.800) |
| Random | Ridge | 0.787 (0.748–0.827) | 0.504 (0.483–0.525) | 0.228 | 0.479 | 0.485 | 0.758 (0.743–0.773) |
| Random | HistGradientBoosting | 0.601 (0.572–0.634) | 0.379 (0.363–0.395) | 0.550 | 0.746 | 0.623 | 0.840 (0.828–0.852) |
| Cold-drug | DeepDTA-medium | 0.851 (0.816–0.887) | 0.600 (0.578–0.621) | 0.028 | 0.307 | 0.331 | 0.670 (0.655–0.687) |
| Cold-drug | Ridge | 0.931 (0.890–0.969) | 0.644 (0.620–0.668) | -0.163 | 0.135 | 0.129 | 0.567 (0.550–0.585) |
| Cold-drug | HistGradientBoosting | 0.904 (0.871–0.937) | 0.644 (0.621–0.665) | -0.096 | 0.320 | 0.256 | 0.634 (0.617–0.652) |
| Cold-protein | DeepDTA-tiny | 0.702 (0.667–0.735) | 0.458 (0.440–0.476) | 0.280 | 0.535 | 0.510 | 0.777 (0.762–0.791) |
| Cold-protein | Ridge | 0.706 (0.671–0.737) | 0.476 (0.456–0.493) | 0.272 | 0.523 | 0.465 | 0.750 (0.732–0.767) |
| Cold-protein | HistGradientBoosting | 0.658 (0.626–0.687) | 0.417 (0.399–0.433) | 0.366 | 0.607 | 0.548 | 0.797 (0.784–0.811) |

HistGradientBoosting is the strongest point-estimate model on official, random, and cold-protein. DeepDTA is strongest on cold-drug. Thus a neural model is not automatically superior: a nonlinear tabular model can exploit Morgan fingerprints and protein composition very effectively when identities or similar feature patterns recur.

## Paired DeepDTA versus Ridge evidence

Differences are DeepDTA minus Ridge. Negative RMSE/MAE favors DeepDTA; positive CI favors DeepDTA.

| Split | RMSE difference (95% CI) | MAE difference (95% CI) | CI difference (95% CI) | Interpretation |
| --- | ---: | ---: | ---: | --- |
| Official | -0.0428 (-0.0500 to -0.0348) | -0.0388 (-0.0447 to -0.0331) | +0.0316 (+0.0255 to +0.0383) | Stable DeepDTA advantage over Ridge |
| Random | -0.0409 (-0.0497 to -0.0326) | -0.0377 (-0.0441 to -0.0312) | +0.0287 (+0.0216 to +0.0372) | Stable DeepDTA advantage over Ridge |
| Cold-drug | -0.0800 (-0.0886 to -0.0706) | -0.0448 (-0.0529 to -0.0361) | +0.1034 (+0.0917 to +0.1159) | Largest DeepDTA advantage over Ridge |
| Cold-protein | -0.0038 (-0.0142 to +0.0073) | -0.0172 (-0.0257 to -0.0088) | +0.0267 (+0.0172 to +0.0360) | RMSE inconclusive; MAE/ranking favor DeepDTA |

Cold-protein R² and Pearson differences also cross zero. The evidence does not support claiming a stable RMSE advantage there.

## Cold-drug calibration diagnosis

The ensemble prediction mean is 5.547 versus a test truth mean of 5.441. More importantly, prediction SD is only 0.460 versus truth SD 0.864. The model therefore retains ranking information but compresses the numeric range. In the lower merged pKd interval (4.999, 5.553], RMSE is 0.595 and mean residual is -0.439 (predictions too high). In the upper interval (5.553, 10.444], RMSE is 1.358 and mean residual is +0.897 (predictions too low).

A validation-only affine calibrator learned `1.4416 × prediction - 2.4181`. Applied unchanged to test, it worsened RMSE from 0.851 to 0.924, MAE from 0.600 to 0.634, and R² from 0.028 to -0.144. Pearson, Spearman, and CI were unchanged, as expected for a positive affine transformation. This negative result shows that under-dispersion alone does not guarantee transferable calibration.

## Extreme errors, truncation, and identity

DeepDTA cold-drug has 123/3,094 samples with absolute error above 2 pKd units. Its top 1% of samples contributes 17.8% of total squared error and the top 5% contributes 47.2%; a small tail materially inflates RMSE, but does not explain all error.

Protein truncation at length 1,500 is not consistently associated with higher error. Truncated versus non-truncated DeepDTA RMSE is 0.591 vs 0.751 (official), 0.687 vs 0.748 (random), 0.679 vs 0.858 (cold-drug), and 0.755 vs 0.699 (cold-protein). The truncated groups are small (99–199 samples), composition differs by split, and these observational comparisons do not establish a causal benefit or harm. Cold-protein is the only split where the truncated group is worse.

Random test contains all 68 drugs and all 379 protein-sequence groups, so identity overlap with training is extensive. This lets all models exploit recurring identities or feature patterns. Cold-drug has only seven held-out drug identities, making performance and seed behavior sensitive to those particular drugs. Cold-protein uses sequence groups, preventing identical sequences with different IDs from leaking across partitions.

## Why cold-protein RMSE is lower than random

The cold-protein test label SD is 0.827, lower than random's 0.896; its mean is 5.423 versus 5.459. The stage-4 Dummy RMSE similarly falls from 0.896 (random) to 0.828 (cold-protein). This indicates a narrower/more favorable test label distribution. Cold-protein also contains only 41 unique sequence groups (44 protein IDs), versus 379 groups in random test. Therefore its lower absolute RMSE cannot be interpreted as proof that novel proteins are easier. Within-split paired comparisons are the defensible evidence.

## Conclusions and next step

Increasing capacity and validation-controlled training budget gives a reliable improvement over Ridge on official, random, and especially cold-drug. The gain is not universal: cold-protein selected tiny, and its RMSE difference from Ridge is statistically inconclusive. HistGradientBoosting is a strong warning against equating neural complexity with scientific value.

The project remains an approximate/concept reproduction because the architecture, optimization, multi-seed protocol, and cold splits differ from the original paper. A graph or protein-language-model stage is scientifically worth considering only after treating HistGradientBoosting as a serious baseline, adding external or scaffold-aware validation, and predefining the hypothesis. The current evidence does not justify jumping directly to a larger protein language model merely to improve a headline metric.

Detailed machine-readable results are stored under `outputs/stage5/analysis/`; large predictions, checkpoints, and generated figures remain ignored by Git.
