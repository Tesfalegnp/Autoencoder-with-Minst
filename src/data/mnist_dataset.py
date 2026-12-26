"""Reproducible MNIST dataset pipeline with deterministic 55k / 5k / 10k partitions."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

from src.utils.config import ProjectPaths

EXPECTED_TRAIN_FULL = 60_000
EXPECTED_TRAIN = 55_000
EXPECTED_VAL = 5_000
EXPECTED_TEST = 10_000
IMAGE_SHAPE = (28, 28)
INPUT_DIM = 784


@dataclass(frozen=True)
class MNISTSplit:
    """Normalized MNIST split holding (N, 1, 28, 28) float32 images and int64 labels."""

    name: str
    images: np.ndarray  # shape [N, 1, 28, 28], float32 in [0, 1]
    labels: np.ndarray  # shape [N], int64 in 0..9
    indices: np.ndarray  # original partition indices

    @property
    def flat(self) -> np.ndarray:
        """Return flattened [N, 784] float32 view."""
        return self.images.reshape(self.images.shape[0], INPUT_DIM)

    @property
    def n_samples(self) -> int:
        return int(self.images.shape[0])


@dataclass(frozen=True)
class MNISTDatasetBundle:
    """Complete verified MNIST bundle with strict train/val/test isolation."""

    train: MNISTSplit
    validation: MNISTSplit
    test: MNISTSplit
    seed: int
    manifest_path: Path | None = None


def _verify_raw_partition(
    data_tensor: torch.Tensor,
    targets_tensor: torch.Tensor,
    expected_len: int,
    name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate raw uint8 image tensor shape, range, and integer labels."""
    if data_tensor.ndim != 3 or tuple(data_tensor.shape) != (expected_len, 28, 28):
        raise ValueError(
            f"{name} image shape mismatch: expected ({expected_len}, 28, 28), "
            f"got {tuple(data_tensor.shape)}"
        )
    if targets_tensor.ndim != 1 or int(targets_tensor.shape[0]) != expected_len:
        raise ValueError(
            f"{name} targets shape mismatch: expected ({expected_len},), "
            f"got {tuple(targets_tensor.shape)}"
        )

    raw_np = data_tensor.numpy()
    labels_np = targets_tensor.numpy().astype(np.int64)

    if int(raw_np.min()) < 0 or int(raw_np.max()) > 255:
        raise ValueError(f"{name} raw pixel range out of [0, 255]: [{raw_np.min()}, {raw_np.max()}]")
    if set(np.unique(labels_np).tolist()) != set(range(10)):
        raise ValueError(f"{name} missing digit classes: {np.unique(labels_np)}")

    norm_np = (raw_np.astype(np.float32) / np.float32(255.0))[:, np.newaxis, :, :]
    if not np.isfinite(norm_np).all():
        raise ValueError(f"{name} contains non-finite pixel values.")
    if float(norm_np.min()) < 0.0 or float(norm_np.max()) > 1.0:
        raise ValueError(f"{name} normalized pixel range outside [0, 1].")

    return norm_np, labels_np


def _class_counts(labels: np.ndarray) -> dict[str, int]:
    unique, counts = np.unique(labels, return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(unique, counts)}


def load_mnist_bundle(
    data_dir: Path | None = None,
    seed: int = 42,
    val_size: int = EXPECTED_VAL,
    download: bool | None = None,
    save_manifest: bool = True,
) -> MNISTDatasetBundle:
    """Download/load official MNIST, verify integrity, and split 60k train -> 55k / 5k."""
    paths = ProjectPaths()
    root = Path(data_dir) if data_dir is not None else paths.data
    root.mkdir(parents=True, exist_ok=True)

    if download is None:
        raw_dir = root / "MNIST" / "raw"
        expected_files = (
            "train-images-idx3-ubyte",
            "train-labels-idx1-ubyte",
            "t10k-images-idx3-ubyte",
            "t10k-labels-idx1-ubyte",
        )
        download = not all((raw_dir / f).exists() for f in expected_files)

    train_full = datasets.MNIST(root=str(root), train=True, download=download)
    test_official = datasets.MNIST(root=str(root), train=False, download=download)

    train_full_imgs, train_full_labels = _verify_raw_partition(
        train_full.data, train_full.targets, EXPECTED_TRAIN_FULL, "MNIST-train-full"
    )
    test_imgs, test_labels = _verify_raw_partition(
        test_official.data, test_official.targets, EXPECTED_TEST, "MNIST-test"
    )

    all_indices = np.arange(EXPECTED_TRAIN_FULL, dtype=np.int64)
    train_idx, val_idx = train_test_split(
        all_indices,
        test_size=val_size,
        random_state=seed,
        stratify=train_full_labels,
    )
    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)

    if len(np.intersect1d(train_idx, val_idx)) != 0:
        raise RuntimeError("Train and validation indices overlap!")
    if len(train_idx) != EXPECTED_TRAIN_FULL - val_size or len(val_idx) != val_size:
        raise RuntimeError("Unexpected split sizes.")

    train_split = MNISTSplit(
        name="train",
        images=train_full_imgs[train_idx],
        labels=train_full_labels[train_idx],
        indices=train_idx,
    )
    val_split = MNISTSplit(
        name="validation",
        images=train_full_imgs[val_idx],
        labels=train_full_labels[val_idx],
        indices=val_idx,
    )
    test_split = MNISTSplit(
        name="test",
        images=test_imgs,
        labels=test_labels,
        indices=np.arange(EXPECTED_TEST, dtype=np.int64),
    )

    manifest_path: Path | None = None
    if save_manifest:
        manifest_path = root / "split_manifest.json"
        manifest: dict[str, Any] = {
            "dataset": "MNIST",
            "seed": seed,
            "image_shape": list(IMAGE_SHAPE),
            "normalization": "x_float32 / 255.0 in [0.0, 1.0]",
            "splits": {
                "train": {
                    "count": train_split.n_samples,
                    "class_counts": _class_counts(train_split.labels),
                    "pixel_mean": float(train_split.images.mean()),
                    "pixel_std": float(train_split.images.std()),
                    "zero_fraction": float((train_split.images == 0.0).mean()),
                    "indices_sha256_head": train_idx[:10].tolist(),
                },
                "validation": {
                    "count": val_split.n_samples,
                    "class_counts": _class_counts(val_split.labels),
                    "pixel_mean": float(val_split.images.mean()),
                    "pixel_std": float(val_split.images.std()),
                    "zero_fraction": float((val_split.images == 0.0).mean()),
                    "indices_sha256_head": val_idx[:10].tolist(),
                },
                "test": {
                    "count": test_split.n_samples,
                    "class_counts": _class_counts(test_split.labels),
                    "pixel_mean": float(test_split.images.mean()),
                    "pixel_std": float(test_split.images.std()),
                    "zero_fraction": float((test_split.images == 0.0).mean()),
                    "official_untouched": True,
                },
            },
        }
        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    return MNISTDatasetBundle(
        train=train_split,
        validation=val_split,
        test=test_split,
        seed=seed,
        manifest_path=manifest_path,
    )


def build_dataloaders(
    bundle: MNISTDatasetBundle,
    batch_size: int = 128,
    seed: int = 42,
    flatten: bool = True,
    include_labels: bool = False,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    """Create deterministic PyTorch DataLoaders for train, validation, and test splits."""
    generator = torch.Generator()
    generator.manual_seed(seed)

    def _make_loader(split: MNISTSplit, shuffle: bool) -> DataLoader:
        x_np = split.flat if flatten else split.images
        x_tensor = torch.from_numpy(x_np)
        if include_labels:
            y_tensor = torch.from_numpy(split.labels)
            ds = TensorDataset(x_tensor, y_tensor)
        else:
            ds = TensorDataset(x_tensor)
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            generator=generator if shuffle else None,
            num_workers=num_workers,
            drop_last=False,
        )

    return {
        "train": _make_loader(bundle.train, shuffle=True),
        "validation": _make_loader(bundle.validation, shuffle=False),
        "test": _make_loader(bundle.test, shuffle=False),
    }


def save_dataset_overview_figures(
    bundle: MNISTDatasetBundle,
    figures_dir: Path | None = None,
) -> list[Path]:
    """Generate dataset sample grid, class distribution, and pixel histogram figures."""
    paths = ProjectPaths()
    out_dir = Path(figures_dir) if figures_dir is not None else paths.figures
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Class-balanced MNIST sample grid (10 digits x 5 examples from train split)
    fig, axes = plt.subplots(10, 5, figsize=(6.5, 11.0))
    for digit in range(10):
        idxs = np.where(bundle.train.labels == digit)[0][:5]
        for col, idx in enumerate(idxs):
            ax = axes[digit, col]
            ax.imshow(bundle.train.images[idx, 0], cmap="gray", vmin=0.0, vmax=1.0)
            ax.axis("off")
            if col == 0:
                ax.set_title(f"Digit {digit}", loc="left", fontsize=9, fontweight="bold")
    fig.suptitle("MNIST Training Samples (28x28 Grayscale, Normalized [0, 1])", fontsize=11, y=0.995)
    fig.tight_layout()
    sample_path = out_dir / "dataset_samples.png"
    fig.savefig(sample_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(sample_path)

    # 2. Class distribution & pixel intensity distribution
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
    digits = np.arange(10)
    width = 0.27
    train_counts = [int((bundle.train.labels == d).sum()) for d in digits]
    val_counts = [int((bundle.validation.labels == d).sum()) for d in digits]
    test_counts = [int((bundle.test.labels == d).sum()) for d in digits]

    axes[0].bar(digits - width, [c / len(bundle.train.labels) * 100 for c in train_counts], width, label="Train (55k)")
    axes[0].bar(digits, [c / len(bundle.validation.labels) * 100 for c in val_counts], width, label="Val (5k)")
    axes[0].bar(digits + width, [c / len(bundle.test.labels) * 100 for c in test_counts], width, label="Test (10k)")
    axes[0].set_xticks(digits)
    axes[0].set_xlabel("Digit Class")
    axes[0].set_ylabel("Share of Split (%)")
    axes[0].set_title("MNIST Class Balance Across Partitions")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.3)

    sample_pixels = bundle.train.images[:5000].ravel()
    axes[1].hist(sample_pixels, bins=32, color="#1f77b4", edgecolor="white", log=True)
    axes[1].set_xlabel("Normalized Pixel Intensity [0, 1]")
    axes[1].set_ylabel("Pixel Count (log scale)")
    axes[1].set_title("Normalized Pixel Intensity Distribution (Train Subset)")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    dist_path = out_dir / "dataset_distributions.png"
    fig.savefig(dist_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(dist_path)

    return saved


if __name__ == "__main__":
    bundle = load_mnist_bundle()
    figs = save_dataset_overview_figures(bundle)
    print(
        f"MNIST ready: train={bundle.train.n_samples}, "
        f"val={bundle.validation.n_samples}, test={bundle.test.n_samples}"
    )
    print(f"Manifest: {bundle.manifest_path}")
    for fig in figs:
        print(f"Saved figure: {fig}")
