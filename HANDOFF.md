# DeepDTA-Repro 项目交接

## 当前状态

阶段 1—7 已完成。阶段 7 开始时的稳定基线 HEAD 为 `c39d713`；最终交付以本地 Git 标签 `v1.0.0` 指向的提交为准。项目没有配置 remote，也没有自动 push。

最终研究结论、权威表和复现审计分别位于：

- `reports/final_research_report.md`
- `outputs/final/final_model_comparison.csv` / `.json`
- `reports/final_reproducibility_audit.md`

## 接手后第一条命令

```powershell
Set-Location D:\Codex\DeepDTA-Repro
.\.venv\Scripts\python.exe scripts\verify_project.py
```

它会检查环境信息、原始数据、稳定样本表、5 套 split、阶段 4/5 历史结果、最终表、必需报告、可移植配置、Git 大文件策略及全量测试。

## 本地环境

- `.venv`：CPU，Python 3.14.5；保留并验证通过。
- `.venv-gpu`：GPU，Python 3.14.5、PyTorch 2.13.0+cu130、CUDA 13.0、RTX 4060 Laptop GPU；保留并验证通过。
- 项目元数据要求 Python `>=3.11`。新机器优先从 Python 3.11 建环境；不必强制复刻 3.14。

虚拟环境不提交 Git。GPU wheel 应按新机器的驱动和 PyTorch 官方说明重新安装，不要覆盖一个可工作的 CPU 环境。

## 从新克隆重建

1. 创建 CPU 环境并 `pip install -e ".[dev]"`。
2. 运行 `download_data.py` 和 `audit_davis_data.py`；上游固定提交与哈希在 manifest 中。
3. 运行 `prepare_data.py`、`create_splits.py`、`audit_splits.py`。
4. 首次运行 `create_scaffold_split.py`；若 metadata 已存在且哈希正确，不要重复运行。
5. 先跑 smoke，再按 README 的 Full 命令执行阶段 4—6。
6. 运行 `generate_final_results.py`，最后运行 `verify_project.py`。

原始数据许可证状态不明确，完整数据、split CSV、checkpoint、预测和图缓存均不会由 Git 提供。若网络不可用，可按 `download_data.py` 输出的固定 URL 手工下载到 manifest 指定路径，随后必须校验 SHA-256。

## 不要修改的资产

- `data/raw/data_manifest.json` 记录的上游版本和哈希；
- `data/processed/davis_samples.csv` 对应的样本哈希；
- `data/splits/` 下 official/random/cold-drug/cold-protein/scaffold 的索引与 metadata；
- 阶段 4、5、6 的历史结果与报告。

若研究需要不同 split 或超参数，应创建新命名的 stage/输出目录，不得覆盖既有证据。

## Git 策略

应提交源码、配置、测试、小型 metadata/summary、最终权威表、关键图与 Markdown 报告。不得提交：

- 原始或可重建完整数据；
- `.venv*`；
- `.pt`/`.pth` checkpoint；
- 图缓存、逐样本预测、训练日志；
- 临时文件、密钥或超过 1 MB 的生成资产。

`.gitignore` 已体现这些规则。提交前运行 `git status --short` 和 `verify_project.py`。

## 科学边界

- 这是 DeepDTA/GraphDTA 核心思想的现代 PyTorch 概念/近似复现，不是精确论文复现。
- GraphDTA 只在 cold-drug 稳定优于 DeepDTA；不能宣称普遍优越。
- HGB 在 official、random、cold-protein 最强；简单模型是正式结论的一部分。
- scaffold 测试只有 7 个药物，且一药物一 scaffold；统计外推有限。
- 输出不能用于临床、药物安全、剂量或实验决策。

## 已知工程注意事项

- `scripts/create_scaffold_split.py` 当前没有参数解析；传入 `--help` 仍会执行并更新生成时间。冻结 split 已存在时不要调用。
- Dummy 的 Pearson/Spearman 未定义；CSV 留空、JSON 为 `null` 是预期行为。
- 完整 official GraphDTA 需要 5 folds × 3 seeds；Full 流程明显比 smoke 慢。
- 不同 CUDA、PyTorch、RDKit 版本可能产生小数值差异，需保存环境信息并比较容差，而非期待逐 bit 相同。

## 建议的后续工作

不要直接继续 ESM/Transformer。优先寻找药物更多、多个药物共享 scaffold、带独立外部测试的数据，并预注册 group-level bootstrap 和表示消融。若新数据表明蛋白表示是瓶颈，再评估蛋白语言模型。
