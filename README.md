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

Dataset download, preparation, training, and evaluation commands will be added
as their implementations are completed and tested.
