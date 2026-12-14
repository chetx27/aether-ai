"""Environment and configuration verification tests for Phase 1."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import yaml


def test_python_version() -> None:
    """Verify Python 3.11+ is active."""
    assert sys.version_info >= (3, 11), f"Expected Python >= 3.11, got {sys.version}"


def test_core_dependencies_importable() -> None:
    """Verify core ML, DL, XAI, tracking, and API packages import cleanly."""
    required_modules = [
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "xgboost",
        "torch",
        "shap",
        "mlflow",
        "fastapi",
        "pydantic",
        "sqlalchemy",
    ]
    for module_name in required_modules:
        module = importlib.import_module(module_name)
        assert module is not None


def test_torch_cpu_tensor_execution() -> None:
    """Verify PyTorch executes basic CPU tensor operations deterministically."""
    import torch

    torch.manual_seed(42)
    x = torch.randn(4, 30, 14)
    linear = torch.nn.Linear(14, 1)
    out = linear(x[:, -1, :])
    assert out.shape == (4, 1)
    assert out.device.type == "cpu"


def test_base_config_valid() -> None:
    """Verify base.yaml loads and contains expected keys."""
    config_path = Path(__file__).resolve().parents[2] / "configs" / "base.yaml"
    assert config_path.exists(), f"Missing config file: {config_path}"
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["project"]["random_seed"] == 42
    assert cfg["dataset"]["default_subset"] == "FD001"
    assert cfg["sequence"]["causal"] is True
