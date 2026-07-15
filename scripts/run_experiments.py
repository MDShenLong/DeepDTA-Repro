"""Run all fixed baselines and compact DeepDTA experiments sequentially."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    python = sys.executable
    subprocess.run([python, str(root / "scripts" / "train_baselines.py")], check=True)
    for fold in range(5):
        subprocess.run(
            [
                python,
                str(root / "scripts" / "train_deepdta.py"),
                "--split",
                "official_setting1",
                "--fold",
                str(fold),
            ],
            check=True,
        )
    for split_name in ("random", "cold_drug", "cold_protein"):
        subprocess.run(
            [python, str(root / "scripts" / "train_deepdta.py"), "--split", split_name],
            check=True,
        )
    subprocess.run([python, str(root / "scripts" / "evaluate_models.py")], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
