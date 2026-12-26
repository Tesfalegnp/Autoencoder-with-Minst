"""Configuration loading, project paths, and compute device resolution."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "default.yaml"


@dataclass(frozen=True)
class ProjectPaths:
    """Canonical project directory layout."""

    root: Path = PROJECT_ROOT
    configs: Path = PROJECT_ROOT / "configs"
    data: Path = PROJECT_ROOT / "data"
    checkpoints: Path = PROJECT_ROOT / "checkpoints"
    experiments: Path = PROJECT_ROOT / "experiments"
    exp_configs: Path = PROJECT_ROOT / "experiments" / "configs"
    exp_results: Path = PROJECT_ROOT / "experiments" / "results"
    exp_histories: Path = PROJECT_ROOT / "experiments" / "histories"
    outputs: Path = PROJECT_ROOT / "outputs"
    figures: Path = PROJECT_ROOT / "outputs" / "figures"
    comparisons: Path = PROJECT_ROOT / "outputs" / "comparisons"
    docs: Path = PROJECT_ROOT / "docs"

    def ensure_all(self) -> None:
        """Create all runtime output directories if missing."""
        for directory in (
            self.data,
            self.checkpoints,
            self.experiments,
            self.exp_configs,
            self.exp_results,
            self.exp_histories,
            self.outputs,
            self.figures,
            self.comparisons,
            self.docs,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load YAML experiment configuration."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping in config file: {config_path}")
    return cfg


def resolve_device(requested: str = "auto") -> str:
    """Resolve compute device ('cpu' or 'cuda') cleanly."""
    req = requested.lower()
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return "cuda"
    if req == "cpu":
        return "cpu"
    raise ValueError(f"Unsupported device setting: {requested!r}")

