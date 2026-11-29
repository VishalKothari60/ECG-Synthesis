"""Configuration loading, path resolution and reproducibility helpers."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Load a YAML config and make every entry under ``paths`` an absolute Path.

    Paths are normalised without following symlinks, so a linked folder (e.g.
    ``outputs`` -> Google Drive on Colab) keeps its in-project path; files
    written there still land in the link target.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["paths"] = {k: Path(os.path.abspath(PROJECT_ROOT / v)) for k, v in cfg.get("paths", {}).items()}
    data = cfg.get("data", {})
    if "window_before" in data and "window_after" in data:
        data["beat_length"] = data["window_before"] + data["window_after"]
    return cfg


def load_split(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load the patient-level split referenced by the config."""
    with open(cfg["paths"]["split_file"], "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dirs(cfg: dict[str, Any]) -> None:
    """Create output/data directories listed in the config if they do not exist."""
    for key, p in cfg["paths"].items():
        if key != "split_file":
            Path(p).mkdir(parents=True, exist_ok=True)


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:  # torch is optional for data-only scripts
        pass


def get_device() -> "torch.device":  # noqa: F821
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
