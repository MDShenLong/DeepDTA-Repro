# DeepDTA-Repro 最终研究报告

## 摘要

本项目以 DeepDTA 作者仓库中的 Davis 数据为固定来源，使用现代 PyTorch 重建“小分子 SMILES/分子图 + 蛋白序列 → 结合亲和力 pKd”的教学研究流程。项目从数据哈希、稳定样本 ID、冻结划分和泄漏审计开始，依次比较 Dummy、Ridge、HistGradientBoosting（HGB）、SMILES 字符 CNN DeepDTA 和分子图 GraphDTA。神经网络使用 3 个预先固定种子；超参数与早停只看训练/验证集，测试集在配置冻结后评价。

核心发现不是“图网络全面胜出”。HGB 在 official、random 和 cold-protein 上取得最低 RMSE；DeepDTA 在 scaffold 上最好；GraphDTA 只在 cold-drug 上对 DeepDTA 取得稳定、配对且有统计支持的改善。GraphDTA 仍存在预测范围收缩、高 pKd 误差和更高计算成本。现有证据支持停止继续堆叠模型家族，优先寻找更大、具有多个同骨架药物和外部测试的数据。

## 1. 科学问题

输入是药物与蛋白，输出为连续的结合亲和力。Davis 原始 Kd 单位为 nM，建模标签为：

\[
\mathrm{p}K_d=-\log_{10}(K_d/10^9)
\]

本项目重点区分“插值”与“新实体泛化”：random split 允许相同药物和蛋白身份跨集合；cold-drug 隔离药物；cold-protein-by-sequence 隔离完全相同蛋白序列；scaffold 按 Bemis–Murcko scaffold 隔离药物组。官方 setting1 保留作者固定 test 和 5 个训练 fold。

## 2. 数据与预处理

- 来源提交：`hkmztrk/DeepDTA@a546a8433a6822e958f36171c4356ad6f414d623`。
- 68 个药物、442 个蛋白 ID、379 条唯一蛋白序列。
- 30,056 个非缺失药物—蛋白组合；稳定展开顺序与 `np.where(~np.isnan(Y))` 一致。
- 原始 Kd 与 pKd 分列保存，避免二次转换。
- SMILES 固定公开字符表含 PAD/UNK，最大长度 100；蛋白 20 种标准氨基酸加 PAD/UNK，最大长度 1,500。
- 相同蛋白序列使用内容哈希合并为同一 group，防止不同 ID 跨 cold-protein 集合。
- 原始数据许可证状态不明确，故不随 Git 再分发。

## 3. 模型

**Dummy** 使用训练集 pKd 均值。**Ridge** 与 **HGB** 使用 512 位 Morgan 指纹（radius 2）、20 维氨基酸组成和蛋白长度，共 533 个特征。传统特征不读取标签以外的测试统计。

**DeepDTA-tuned** 的两个分支分别为字符 Embedding、两层 Conv1d、ReLU 与 masked global max pooling，再拼接进入 MLP；中型配置有 11,809 个参数。**GraphDTA** 仅替换药物分支：41 维原子特征经两层带键信息的图卷积和全局池化；10 维键特征进入邻居消息。蛋白 CNN 家族保持一致。候选只有 `gcn24_mean`（13,921 参数）和 `gcn32_max`（16,417 参数），按各自 validation RMSE 选择。

## 4. 实验与统计规则

- 神经网络种子预先固定为 2025、3407、7919；最终主结果为三种子预测集成，不是三次指标平均。
- official 每个种子训练 5 个 fold 模型并对固定 test 集成。
- Bootstrap 固定种子、500 次；模型差异使用相同测试样本的配对重采样。
- 主指标为 RMSE/MAE，同时报告 R²、Pearson、Spearman 和 Concordance Index（CI）。Dummy 常数预测的相关系数未定义，记为“—”。
- `outputs/final/final_model_comparison.*` 是唯一权威表；单种子、种子均值、集成和早期小模型均有独立行。

## 5. 最终结果

下表中的 DeepDTA/GraphDTA 均为三种子集成。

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

## 6. 配对证据与稳健性

GraphDTA − DeepDTA 的 RMSE 差值及 95% 配对 bootstrap 区间为：official `+0.0280 [0.0234, 0.0332]`、random `+0.0215 [0.0159, 0.0270]`、cold-drug `-0.0511 [-0.0635, -0.0403]`、cold-protein `+0.0199 [0.0128, 0.0271]`、scaffold `+0.0288 [0.0235, 0.0339]`。负值才表示 GraphDTA 更好，因此只有 cold-drug 支持图表示改善。

GraphDTA 对 HGB 在 cold-drug 的 RMSE 改善为 `-0.1040 [-0.1245, -0.0833]`，在 scaffold 为 `-0.0300 [-0.0473, -0.0173]`；但 HGB 在另外三套划分明显领先。阶段 5 还显示 DeepDTA 相对 Ridge 在 official、random、cold-drug 上稳定改善，而 cold-protein 的 RMSE 差异不足以下结论。

GraphDTA 单种子 RMSE 标准差在 official/random/cold-drug/cold-protein/scaffold 分别约为 0.002、0.010、0.017、0.040、0.019；cold-protein 对随机种子最敏感。

## 7. Cold-drug 误差诊断

GraphDTA 把 cold-drug RMSE 从 DeepDTA 的 0.851 降至 0.800，并提升 Pearson、Spearman 和 CI，但没有解决数值范围收缩。真实 pKd 标准差为 0.864，DeepDTA 预测标准差 0.460，GraphDTA 更窄至 0.322。只在 validation 拟合的线性校准使 GraphDTA test RMSE 从 0.800 恶化到 0.847，说明校准关系跨药物不稳定。

改善主要来自低 pKd 区域：GraphDTA 低区间 RMSE 0.388，DeepDTA 为 0.595；高 pKd 区间 GraphDTA 反而为 1.455，DeepDTA 为 1.358。GraphDTA 最差 5% 样本贡献总平方误差的 56.8%，高于 DeepDTA 的 47.2%。因此它改善了多数低亲和力样本和整体排序，却没有解决最重要的高亲和力尾部与极端误差。

## 8. Random、cold-protein 与 scaffold 的解释

random 中所有 68 个药物、442 个蛋白 ID 和 379 个序列组都跨集合重复，模型可以利用身份相关规律；其分数不能代表真正的新药物/新蛋白泛化。cold-protein 的 RMSE 低于 random 也不能简单解释为“新蛋白更容易”：其 test 标签标准差更窄（约 0.827 对 0.896），只含 41 个唯一序列组，Dummy 也同步变好。

scaffold split 为 23,868/3,094/3,094 个 train/validation/test 样本，54/7/7 个药物，组间无药物或 scaffold 泄漏。但 68 个药物都对应不同 scaffold 组，所以它实质上是一套标签分布偏移更明显的 cold-drug 划分。它没有提供“多个共享骨架类似物”的强 scaffold 外推检验。

训练—测试最大 Morgan Tanimoto 相似度与误差的相关只基于 7 个测试药物，且药物身份、标签、分子大小高度混杂；出现的正相关不能解释为“相似度越高越差”，只能视为探索性诊断。

## 9. 计算成本

阶段 6 GraphDTA 正式训练累计约 1,128 GPU 模型秒，候选选择另约 791 秒，峰值已分配显存约 148.4 MB；阶段 5 DeepDTA 正式模型时间约 636.6 秒。GraphDTA 计算成本更高，却只在一套旧 split 上稳定改善 DeepDTA。HGB 在三套 split 上更准且成本更低，说明模型复杂度不是科学有效性的替代品。

## 10. 失败、限制与复现等级

- validation 线性校准没有迁移到 cold-drug/scaffold test。
- GraphDTA 没有改善高 pKd、极端残差或范围压缩。
- 参数量近似匹配而非精确匹配；未扩展为无限消融或大规模搜索。
- Davis 的药物数与独立冷启动 test group 太少；逐样本置信区间不能替代药物级外部验证。
- Python/PyTorch、模型超参数、scaffold split 和部分评估流程均不同于原论文。

因此项目等级保持为**现代 PyTorch 的概念复现/近似复现**。它完整复现了研究问题、序列/图表示思想、严格划分与评价逻辑，但不声称精确复现论文指标。

## 11. 最终决策

没有证据支持继续无边界优化 GraphDTA，也没有证据表明蛋白语言模型是当前瓶颈。建议暂停 ESM/Transformer/更大 GNN：先整理本项目成果；若研究继续，优先获得药物数量更多、同 scaffold 有多个类似物、带独立外部 test 的数据，并预注册 group-level 统计与图表示消融。只有在新数据表明蛋白表示确实限制性能后，再考虑蛋白语言模型。

## 参考文献

1. Öztürk H, Özgür A, Ozkirimli E. DeepDTA. *Bioinformatics*. 2018;34:i821–i829. DOI: 10.1093/bioinformatics/bty593.
2. Davis MI et al. Comprehensive analysis of kinase inhibitor selectivity. *Nature Biotechnology*. 2011;29:1046–1051. DOI: 10.1038/nbt.1990.
3. Nguyen T et al. GraphDTA. *Bioinformatics*. 2021;37:1140–1147. DOI: 10.1093/bioinformatics/btaa921.
