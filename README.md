# DeepDTA-Repro

DeepDTA-Repro is a reproducible teaching project that implements the core
DeepDTA idea with modern PyTorch: character-level CNN encoders for a molecular
SMILES string and a protein sequence, followed by feature fusion and affinity
regression.

This is a **concept reproduction**, not a claim of exact reproduction of the
original paper. Data provenance, frozen splits, baselines, training, evaluation,
and a detailed teaching report will be added in verified stages.

## Current status

Stage 1 initializes the isolated environment and repository structure. The
workstation currently provides Python 3.14.5; it is being used with the user's
approval and is recorded as a deviation from the preferred Python 3.11 setup.

## PowerShell quick start

```powershell
Set-Location D:\Codex\DeepDTA-Repro
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest
```

## Davis source data

Stage 2 uses the Davis files from the DeepDTA authors' repository, pinned to an
immutable source commit. Raw data are excluded from Git because the repository
does not state a clear data redistribution license. The small provenance
manifest is tracked separately.

Download and audit in PowerShell:

```powershell
Set-Location D:\Codex\DeepDTA-Repro
.\.venv\Scripts\Activate.ps1
python scripts\download_data.py
python scripts\audit_davis_data.py
python -m pytest -v
```

The downloader uses raw GitHub URLs, verifies SHA-256 values recorded in
`data/raw/data_manifest.json`, and reuses matching files. If automatic download
fails, it prints every source URL and exact placement path under
`data/raw/deepdta_davis/`; no placeholder file is created.

The audit report is written to `reports/davis_data_audit.md`. Regenerable JSON,
CSV, and figures are written below `outputs/` and remain excluded from Git.

Data preparation, encoding, split creation, training, and evaluation commands
will be added only after their implementations are completed and tested.
