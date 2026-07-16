# 简历项目描述

## 中文长版

**DeepDTA-Repro｜药物—蛋白结合亲和力预测与泛化审计**  
使用 Python、PyTorch、PyTorch Geometric 风格图批处理、RDKit 和 scikit-learn，构建 Davis 数据上的现代 DeepDTA/GraphDTA 概念复现。完成固定上游提交下载、SHA-256 数据审计、30,056 行稳定样本表、字符编码、official/random/cold-drug/cold-protein-by-sequence/scaffold 五套冻结划分及泄漏检查；实现 Dummy、Ridge、HistGradientBoosting、双分支 CNN DeepDTA 和分子图 GraphDTA。采用验证集模型选择、3 个预注册随机种子、预测集成、配对 bootstrap、校准与分层误差诊断。发现 HGB 在 3/5 划分最优，GraphDTA 仅在 cold-drug 对 DeepDTA 稳定改善（RMSE 0.800 vs 0.851，配对 95% CI 不跨 0），并定位高 pKd、范围收缩和小样本 scaffold 为主要限制。项目含 69+ 项自动化测试、一键复现审计、Windows PowerShell 文档及 Git 分阶段可追溯交付。

## 中文精简版

- 以 PyTorch/RDKit 复现 DeepDTA 与 GraphDTA，比较 5 套无泄漏划分上的传统基线和神经网络。
- 构建 30,056 样本的数据哈希、冻结 split、3-seed 集成和配对 bootstrap 流程；测试集不参与调参。
- 证明 GraphDTA 的收益仅在 cold-drug 稳定存在，并通过校准、pKd 分层和极端残差分析解释模型限制。

## English version

**DeepDTA-Repro — Drug–target affinity prediction and generalization audit**  
Built a reproducible PyTorch/RDKit concept reproduction of DeepDTA and GraphDTA on 30,056 Davis drug–protein pairs. Implemented provenance and SHA-256 audits, stable sample identifiers, leakage-checked official/random/cold-drug/cold-protein-by-sequence/scaffold splits, strong Ridge and HistGradientBoosting baselines, three-seed neural ensembles, paired bootstrap confidence intervals, calibration, and stratified error analysis. Found that HGB won 3/5 protocols and GraphDTA improved DeepDTA only for cold-drug generalization (RMSE 0.800 vs 0.851), while high-pKd errors and prediction-range compression remained unresolved. Delivered automated tests, one-command verification, PowerShell reproduction instructions, and staged Git history.

## 面试可讲的技术点

- 为什么 random split 会产生身份泄漏，以及为何 cold-protein 要按相同序列而非 ID 分组。
- 如何保证测试集不进入模型选择，并区分单 seed、seed 指标均值与预测集成。
- 为什么 Morgan + HGB 能在小数据上超过神经网络。
- 如何用配对 bootstrap、误差分位数、预测方差和 top-5% 平方误差贡献避免只看一个 RMSE。
- 为什么“GraphDTA 在一个 cold split 更好”不足以推出“图网络普遍更好”。
