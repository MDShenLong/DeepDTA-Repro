# DeepDTA-Repro

一个面向 AI for Science 学习的、可追溯的药物—蛋白结合亲和力预测项目。它使用现代 PyTorch 实现 DeepDTA 的 SMILES/蛋白字符 CNN，并进一步以 RDKit 分子图实现受控 GraphDTA 概念比较。

本项目是**概念复现/近似复现**，不是原 DeepDTA 或 GraphDTA 论文的精确复现，也不用于临床、安全、剂量或实验决策。

## 最终结论

- HistGradientBoosting 在 official、random、cold-protein 上优于神经网络，说明强传统基线不可省略。
- GraphDTA 只在 cold-drug 上稳定优于 DeepDTA：集成 RMSE 0.800 对 0.851；配对差值 95% CI 为 [-0.064, -0.040]。
- GraphDTA 没有稳定超过 DeepDTA 或 HGB，也没有解决高 pKd 尾部、极端误差和预测范围收缩。
- scaffold split 中 68 个药物形成 68 个不同 scaffold group，因此它更像另一套 cold-drug，不能替代大型多类似物 scaffold 基准。
- 当前最合理的下一步是外部数据验证，而不是继续添加 ESM、Transformer 或更大 GNN。

唯一权威结果表位于：

- `outputs/final/final_model_comparison.csv`
- `outputs/final/final_model_comparison.json`

完整结论见 `reports/final_research_report.md`，可复现边界见 `reports/final_reproducibility_audit.md`。

## 数据与许可证

主数据来自 DeepDTA 作者仓库 `hkmztrk/DeepDTA` 的固定提交 `a546a8433a6822e958f36171c4356ad6f414d623`。原始 Davis 数据的独立再分发许可证未明确，因此原始数据、完整样本表、split CSV、checkpoint 和逐样本预测均不提交 Git；下载 URL、文件大小和 SHA-256 保存在 `data/raw/data_manifest.json`。

请引用：

- Öztürk H, Özgür A, Ozkirimli E. DeepDTA. *Bioinformatics*, 2018. DOI: 10.1093/bioinformatics/bty593.
- Davis MI et al. *Nature Biotechnology*, 2011. DOI: 10.1038/nbt.1990.
- 使用图模型时：Nguyen T et al. GraphDTA. *Bioinformatics*, 2021. DOI: 10.1093/bioinformatics/btaa921.

## Windows PowerShell 环境

项目要求 Python 3.11 或更高。正式开发机保留了已经验证的 Python 3.14.5；如本机有 3.11，可显式使用它。CPU 环境足以完成下载、处理、测试、传统基线和 DeepDTA；完整 GraphDTA 建议使用独立 GPU 环境。

### CPU 环境

```powershell
Set-Location D:\Codex\DeepDTA-Repro
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pip check
python -m pytest -v
```

若 PowerShell 禁止激活脚本，可始终直接使用 `.\.venv\Scripts\python.exe`。

### 可选 GPU 环境

GPU 环境必须与 PyTorch 官方当期 Windows/CUDA 安装说明一致，不要破坏 CPU 环境。当前机器已经验证 `.venv-gpu`、PyTorch 2.13.0+cu130、CUDA 13.0 和 RTX 4060 Laptop GPU。

```powershell
Set-Location D:\Codex\DeepDTA-Repro
py -3.11 -m venv .venv-gpu
.\.venv-gpu\Scripts\Activate.ps1
# 先按 PyTorch 官方页面安装与你的驱动匹配的 CUDA wheel，再安装项目：
python -m pip install -e ".[dev]"
python -m pip check
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python -m pytest -v
```

## 从零准备数据

```powershell
Set-Location D:\Codex\DeepDTA-Repro
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe scripts\audit_davis_data.py
.\.venv\Scripts\python.exe scripts\prepare_data.py
.\.venv\Scripts\python.exe scripts\create_splits.py
.\.venv\Scripts\python.exe scripts\audit_splits.py
```

新增 scaffold split 只需在首次构建时运行：

```powershell
.\.venv\Scripts\python.exe scripts\create_scaffold_split.py
```

注意：该脚本会写入生成时间；已经冻结的仓库不要为了“查看帮助”重复调用。训练脚本只读取 split，不会自动重划。

## 三档运行方式

### 1. Smoke：验证流程

CPU DeepDTA 小样本、2 epoch：

```powershell
.\.venv\Scripts\python.exe scripts\train_deepdta.py --split random --smoke
```

GPU GraphDTA smoke：

```powershell
.\.venv-gpu\Scripts\python.exe scripts\stage6_experiments.py smoke
```

Smoke 只验证前向、反向、checkpoint 和评价流程，不是正式结果。

### 2. Single：运行一个正式实验

```powershell
# 固定特征的传统基线
.\.venv\Scripts\python.exe scripts\train_baselines.py

# 一个冻结 split 的 Stage-4 DeepDTA
.\.venv\Scripts\python.exe scripts\train_deepdta.py --split cold_drug

# official setting1 需分别运行 fold 0—4
.\.venv\Scripts\python.exe scripts\train_deepdta.py --split official_setting1 --fold 0
```

阶段 5/6 的单个 seed 与候选由预注册 orchestrator 管理，以避免在命令行临时改变配置；如只需检查一个已训练模型，可运行演示脚本。

### 3. Full：完整复现实验

完整流程计算成本较高，特别是 official 的 5 folds × 3 seeds。请先确认磁盘、GPU 与冻结数据均就绪。

```powershell
# Stage 4：CPU 基线与小型 DeepDTA
.\.venv\Scripts\python.exe scripts\run_experiments.py

# Stage 5：验证选择、三种子正式实验、强基线与稳健性分析
.\.venv-gpu\Scripts\python.exe scripts\stage5_experiments.py select
.\.venv-gpu\Scripts\python.exe scripts\stage5_experiments.py formal
.\.venv\Scripts\python.exe scripts\stage5_experiments.py baselines
.\.venv\Scripts\python.exe scripts\stage5_analyze.py

# Stage 6：GraphDTA 候选选择、正式实验与分析
.\.venv-gpu\Scripts\python.exe scripts\stage6_experiments.py select
.\.venv-gpu\Scripts\python.exe scripts\stage6_experiments.py formal
.\.venv\Scripts\python.exe scripts\stage6_analyze.py

# Stage 7：权威表与最终图
.\.venv\Scripts\python.exe scripts\generate_final_results.py
```

## 加载 checkpoint 演示

该演示从本地 Stage-4 random DeepDTA checkpoint 读取模型，对 Davis 中一个已有药物—蛋白 pair 输出 pKd。它不会训练、调参或写回模型。

```powershell
.\.venv\Scripts\python.exe scripts\demo_predict.py --sample-index 0 --device cpu
```

可选 GPU：

```powershell
.\.venv-gpu\Scripts\python.exe scripts\demo_predict.py --sample-index 0 --device auto
```

Checkpoint 被 Git 忽略；若不存在，先运行相应 Stage-4 正式实验。该输出仅用于可复现性演示。

## 测试与一键交付验证

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe scripts\verify_project.py
```

GPU 环境也应运行：

```powershell
.\.venv-gpu\Scripts\python.exe -m pip check
.\.venv-gpu\Scripts\python.exe -m pytest -v
```

`verify_project.py` 会复核原始数据、样本表、5 套 frozen split、历史结果、最终 CSV/JSON、报告、配置路径和 Git 大文件策略，再运行测试。快速检查可用 `--skip-tests`。

## 目录导航

- `configs/`：冻结划分、模型和实验配置。
- `src/deepdta_repro/`：数据、编码、split、模型、训练、评价与分析模块。
- `scripts/`：逐阶段可执行入口。
- `tests/`：单元和集成测试。
- `reports/`：数据审计、阶段报告、最终研究报告和导师材料。
- `outputs/final/`：最终权威表和 8 张核心图。
- `HANDOFF.md`：项目交接、重建顺序和已知限制。

## 复现纪律

测试集只用于冻结配置后的最终评价；相关性未定义时不伪造为 0；不同 split 的绝对 RMSE 不直接解释为纯泛化难度；原始 Kd 与 pKd 永不混淆；不要提交数据、checkpoint、缓存、日志或密钥；不要在现有冻结 split 上重复运行生成脚本。
