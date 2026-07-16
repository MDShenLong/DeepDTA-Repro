# DeepDTA-Repro 最终可复现性审计

审计日期：2026-07-16（Asia/Shanghai）  
审计范围：阶段 1—6 的源码、数据来源、冻结划分、正式结果、运行环境与 Git 交付策略。

## 审计结论

项目已达到“可追溯、可本地重建、结果口径明确”的教学研究交付标准。它是使用现代 PyTorch 对 DeepDTA/GraphDTA 核心思想的**概念复现与近似复现**，不是原论文的精确复现。所有最终结论均可追溯到固定数据版本、冻结划分、预先规定的验证集选择和逐样本预测；测试集没有用于调参。

从全新克隆开始，源码、配置、测试、摘要结果和报告可以由 Git 恢复。原始 Davis 文件、由其重建的完整样本表与 split CSV、图缓存、checkpoint、逐样本预测和训练日志不会随 Git 分发；这是有意的许可证与体积策略，而非缺失。用户需从固定上游提交下载数据并重新运行相应阶段。

## 数据与哈希边界

- 数据来源：DeepDTA 作者仓库 `hkmztrk/DeepDTA`，固定提交 `a546a8433a6822e958f36171c4356ad6f414d623`。
- 原始文件：`ligands_can.txt`、`proteins.txt`、`Y`、官方 train/test folds 和数据说明，共 6 个文件。
- 原始文件的 URL、字节数和 SHA-256 记录在 `data/raw/data_manifest.json`；本地 6 个文件均通过复核。
- 稳定样本表：30,056 行；其 CSV SHA-256 为 `373f393008a176995773db5fd096c6efd65447008af4e92fcc2ec5aaeaef5aee`。
- 已冻结并复核 5 套协议：official setting1、random、cold-drug、cold-protein-by-sequence 和 scaffold，共 23 个索引文件。
- 阶段 4 主结果 JSON 哈希：`11386c5013fc69456981be2042f05124ed651a3d49339cba8f9ef025f35b561a`。
- 阶段 5 集成与基线结果哈希：`f82311a767ff0dc0c60bfea5581ea5e11d8ed40abb3360ea2db855ebb93a8fb7`。
- 阶段 7 的唯一权威结果入口为 `outputs/final/final_model_comparison.csv` 和同名 JSON。表中明确区分 deterministic、single_seed、seed_mean、three_seed_ensemble；只有 deterministic 基线和三种子集成标记为最终展示结果。

## 可复现范围

在上游网络可访问、依赖仍可安装且本机资源足够时，可从头执行：

1. 固定提交的数据下载与哈希审计；
2. Kd 读取、pKd 转换、30,056 行样本表和编码器构建；
3. official/random/cold-drug/cold-protein/scaffold 划分的确定性重建与泄漏审计；
4. Dummy、Ridge、HistGradientBoosting、DeepDTA 和 GraphDTA 训练与评价；
5. 三种子集成、bootstrap、校准和误差诊断；
6. 最终表、图和报告一致性验证。

CPU 可以完成数据处理、测试、基线和 DeepDTA 流程；完整 GraphDTA 与多种子实验建议使用独立 GPU 环境。PyTorch 的确定性设置和固定种子降低了随机差异，但不同 GPU、CUDA/cuDNN、PyTorch 或 RDKit 版本仍可能产生微小数值差异。

## 不随 Git 分发的本地资产

以下资产可由固定输入重建，或受上游许可证状态限制，因此保持 Git 忽略：

- `data/raw/deepdta_davis/` 原始数据；
- `data/processed/` 中的完整 CSV、Parquet、编码结果；
- `data/splits/*/*.csv` 完整样本索引；
- `outputs/experiments/`、`outputs/stage5/`、`outputs/stage6/` 下的 checkpoint、逐样本预测、日志和图缓存；
- 大型或可再生成的图表。

Git 中保留生成代码、配置、小型 metadata、哈希、汇总表、关键最终图和报告。当前追踪文件中没有超过 1 MB 的文件，也没有 `.pt`/`.pth` checkpoint。

## 许可证与引用

DeepDTA 仓库中的 Davis 数据未找到明确的独立再分发许可证，因此项目将其记录为 `license_status: unclear`，不推定其适用项目自身的 MIT 许可证，也不把原始数据提交到 Git。用户应引用：

- Öztürk H, Özgür A, Ozkirimli E. *DeepDTA: deep drug-target binding affinity prediction*. Bioinformatics, 2018. DOI: 10.1093/bioinformatics/bty593.
- Davis MI et al. *Comprehensive analysis of kinase inhibitor selectivity*. Nature Biotechnology, 2011. DOI: 10.1038/nbt.1990.
- 若使用图模型结果，还应引用 Nguyen T et al. *GraphDTA: predicting drug-target binding affinity with graph neural networks*. Bioinformatics, 2021. DOI: 10.1093/bioinformatics/btaa921.

## 环境记录

- 操作系统：Windows；命令接口为 PowerShell。
- 实际 Python：3.14.5。项目声明支持 Python `>=3.11`；这偏离了最初优先使用 3.11 的建议，但在用户允许后保留现有可工作环境。
- CPU 环境：`.venv`，PyTorch CPU 构建可完成全量测试。
- GPU 环境：`.venv-gpu`，PyTorch 2.13.0+cu130、CUDA 13.0；设备为 NVIDIA GeForce RTX 4060 Laptop GPU。
- 正式 GraphDTA 峰值已分配显存约 148.4 MB；阶段 6 正式模型时间约 1,128 GPU 秒。

## 审计发现与修复

1. 阶段 6 前的 README 仍停留在阶段 4，且没有 GPU、GraphDTA、最终验证和三档运行说明。本阶段已整体重写。
2. 旧版 `reports/advisor_summary.md` 存在字符编码损坏。本阶段以 UTF-8 重写，不以损坏文本作为结果来源。
3. Dummy 是常数预测，Pearson/Spearman 数学上未定义。最终 CSV 保留空值，严格 JSON 使用 `null`，没有伪造为 0。
4. 旧阶段报告中的少数字符显示问题不改变底层 CSV/JSON 数值；最终研究报告只从权威结果表和阶段 6 结构化分析文件取数。
5. 本地没有 Git remote，也不会自动 push；最终版本仅创建本地 `v1.0.0` 标签。
6. 阶段 6 的 scaffold deterministic baseline 摘要没有保存 Dummy/Ridge/HGB 的运行时间；权威表将这三个值保留为空，而不是事后估算。Ridge/HGB 也没有统一可比的“神经网络参数量”，对应字段为空。

## 已知限制

- Davis 仅有 68 个药物、442 个蛋白 ID；cold-drug/scaffold 测试各只有 7 个独立药物，逐样本 bootstrap 会高估独立信息量。
- 该 scaffold 定义下 68 个药物恰好得到 68 个不同组，因此它更接近另一套 cold-drug，而不是包含多个同骨架类似物的药物化学基准。
- 蛋白最大编码长度为 1,500，超长序列被截断；原始完整序列仍保留。
- GraphDTA 与 DeepDTA 参数量接近但不完全相等；训练预算也不是原论文配置。
- 当前结论是 Davis 内部验证，不能外推为实验、临床、药物安全或剂量决策。

## 一键复核

```powershell
Set-Location D:\Codex\DeepDTA-Repro
.\.venv\Scripts\python.exe scripts\verify_project.py
```

该命令复核原始文件、样本表与冻结 split、历史结果哈希、最终 CSV/JSON 一致性、必需报告、配置可移植性、Git 大文件策略，并运行自动化测试。若只做快速结构审计，可加 `--skip-tests`。
