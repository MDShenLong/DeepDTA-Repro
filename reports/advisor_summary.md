# 导师汇报一页摘要：从 DeepDTA 到 GraphDTA

## 研究问题

本项目预测小分子与蛋白质的结合亲和力 pKd。真正的问题不是模型能否在“见过相似身份”的随机测试集上得高分，而是面对**新药物、新蛋白序列或新分子骨架**时能否泛化。为此，我们固定 Davis 数据和五套划分，比较简单统计模型、传统机器学习、SMILES 字符 CNN（DeepDTA）和分子图网络（GraphDTA）。

## 为什么 random 和 cold 都要做

random split 中训练集和测试集共享大量药物/蛋白身份，模型可能通过身份相关模式获得较好成绩。cold-drug、cold-protein 和 scaffold split 强制隔离相应实体，更接近真实新实体预测。不同 split 的标签分布也不同，所以不应只比较跨 split 的绝对 RMSE；最可靠的是在**同一测试样本**上配对比较模型。

## 方法与可信度

- 30,056 个有效 Davis 药物—蛋白样本，原始文件、样本表和 split 全部哈希冻结。
- 测试集不用于调参；神经网络使用预先固定的 3 个种子并做预测集成。
- 同时报告 RMSE、MAE、R²、相关系数、CI 和配对 bootstrap 95% 区间。
- GraphDTA 只改变药物表示，蛋白 CNN 保持同一模型家族，减少混杂。

## 最可靠发现

1. **复杂模型并非总是更好。** HistGradientBoosting 在 official、random、cold-protein 上 RMSE 最低（0.612、0.601、0.658），超过 DeepDTA 和 GraphDTA。Morgan 指纹和蛋白组成已提供强信号，数据规模又较小。
2. **GraphDTA 的优势是场景特异的。** cold-drug 中 GraphDTA RMSE 0.800，优于 DeepDTA 0.851；配对差值为 -0.051，95% 区间 [-0.064, -0.040]。但它在另外四套 split 上均未超过 DeepDTA。
3. **新药物仍是最困难的核心问题。** GraphDTA 提升了 cold-drug 的平均误差与排序，却把预测标准差压缩到 0.322，而真实标签为 0.864；高 pKd 组 RMSE 仍达 1.455，最差 5% 样本贡献 56.8% 的平方误差。
4. **scaffold 结果要谨慎。** 68 个 Davis 药物恰好形成 68 个不同 scaffold 组，因此新 split 更像另一套 cold-drug；它不能代表含多个同骨架类似物的大型药物化学任务。
5. **cold-protein RMSE 较低不等于泛化更容易。** 该 test 的标签分布更窄、group 更少，Dummy 也同时更好。

## 结论与下一步

项目完成了现代 PyTorch 的 DeepDTA/GraphDTA 概念与近似复现，但不是原论文精确复现。GraphDTA 在 cold-drug 有真实收益，却没有稳定超过 DeepDTA 或 HGB，也没有解决高亲和力尾部和校准问题；增加的计算复杂度尚不值得继续无边界扩展。

建议先停止加入 ESM、Transformer 或更大 GNN。下一步最有研究价值的是：使用药物更多、每个 scaffold 有多个成员、带外部验证的数据集，预先规定 group-level 统计，再检验图表示是否真正改善新药物泛化。
