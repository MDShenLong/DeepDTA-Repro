"""Build the local Davis sample table, sequence groups, and fixed encoders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from deepdta_repro.prepare import load_base_config, prepare_davis


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args()
    config = load_base_config(args.project_root / "configs" / "base.yaml")
    summary = prepare_davis(args.project_root, config)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
