"""Model parameter counting and checkpoint inspection helpers."""

from pathlib import Path
from typing import Any

from torch import nn


def count_parameters(model: nn.Module) -> dict[str, Any]:
    """Count total and trainable parameters of a PyTorch module."""
    per_tensor: dict[str, int] = {}
    total = 0
    trainable = 0

    for name, param in model.named_parameters():
        num = int(param.numel())
        per_tensor[name] = num
        total += num
        if param.requires_grad:
            trainable += num

    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "per_tensor": per_tensor,
    }


def get_file_size_bytes(path: Path) -> int:
    """Return file size in bytes if path exists."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    return int(p.stat().st_size)

