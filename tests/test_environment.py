"""Stage-one smoke tests for the package and core dependencies."""

from __future__ import annotations

import importlib

import deepdta_repro


def test_package_version() -> None:
    """The installed package should expose its release semantic version."""
    assert deepdta_repro.__version__ == "1.0.0"


def test_core_dependencies_import() -> None:
    """Every declared runtime dependency must be importable."""
    modules = (
        "Bio",
        "matplotlib",
        "numpy",
        "pandas",
        "rdkit",
        "scipy",
        "sklearn",
        "torch",
        "tqdm",
        "yaml",
    )
    for module_name in modules:
        importlib.import_module(module_name)
