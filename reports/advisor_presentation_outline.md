# 导师汇报 PPT 大纲（6—7 页，约 5 分钟）

## 第 1 页：问题与目标（35 秒）

- 问题：由药物表示和蛋白序列预测连续 pKd。
- 目标：复现 DeepDTA 核心思想，并检验它在新药物、新蛋白和新骨架上的真实泛化。
- 一句话结论：图表示只在 cold-drug 稳定改善，不是全面胜出。
- 建议图：`outputs/final/figures/08_project_workflow.png`。

## 第 2 页：数据、划分与防泄漏（45 秒）

- Davis：68 个药物、442 个蛋白 ID、30,056 对。
- official、random、cold-drug、cold-protein-by-sequence、scaffold。
- random 共享身份；cold/scaffold 隔离目标实体。
- 原始数据、样本表和 split 均以 SHA-256 冻结。
- 建议图：流程图或三种划分的简图。

## 第 3 页：模型与公平比较（40 秒）

- Dummy、Ridge、HGB、DeepDTA、GraphDTA。
- DeepDTA：SMILES CNN + protein CNN；GraphDTA 只把药物分支换成分子图。
- 三个预先固定种子；验证集选模型，测试集最终只评价冻结配置。
- 参数：DeepDTA 11,809；GraphDTA 13,921/16,417。

## 第 4 页：完整主结果（60 秒）

- 展示 5 split 的 RMSE 柱状图。
- HGB 赢 official/random/cold-protein；DeepDTA 赢 scaffold；GraphDTA 赢 cold-drug。
- 强调同 split 内比较，不把跨 split RMSE直接解释为难度。
- 建议图：`outputs/final/figures/01_primary_rmse_by_split.png`。

## 第 5 页：GraphDTA 的真实收益与代价（55 秒）

- cold-drug：Graph − Deep RMSE = -0.051，95% CI [-0.064, -0.040]。
- 其余四个 split 不优于 DeepDTA。
- GraphDTA 正式训练约 1,128 GPU 秒，DeepDTA 约 637 秒。
- 建议图：`03_graphdta_minus_deepdta.png` 和 `07_cost_performance.png`。

## 第 6 页：误差诊断（55 秒）

- cold-drug 真实 SD 0.864；Deep 预测 0.460；Graph 仅 0.322。
- Graph 改善低 pKd，却恶化高 pKd；最差 5% 贡献 56.8% 平方误差。
- validation 线性校准在 test 恶化，说明跨药物不稳定。
- 建议图：`04_cold_drug_true_vs_predicted.png`、`05_cold_drug_pkd_interval_error.png`。

## 第 7 页：结论与下一步（40 秒）

- 现代 PyTorch 概念/近似复现，不是精确论文复现。
- 最可靠发现：强传统基线不可缺；图表示收益依赖场景；新药物高 pKd 是瓶颈。
- 决策：停止继续堆模型，先寻找更大、多成员 scaffold、外部 test 数据。
- 可提问：为何不立刻上 ESM？回答见讲稿 Q&A。
