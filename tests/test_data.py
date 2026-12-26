"""Data pipeline unit tests for MNIST loading, normalization, and split isolation."""

from pathlib import Path

import numpy as np
import pytest

from src.data.mnist_dataset import (
    EXPECTED_TEST,
    EXPECTED_TRAIN,
    EXPECTED_VAL,
    build_dataloaders,
    load_mnist_bundle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_mnist_download_shapes_normalization_and_splits() -> None:
    bundle = load_mnist_bundle(data_dir=PROJECT_ROOT / "data", seed=42, download=None, save_manifest=True)

    assert bundle.train.n_samples == EXPECTED_TRAIN
    assert bundle.validation.n_samples == EXPECTED_VAL
    assert bundle.test.n_samples == EXPECTED_TEST

    for split in (bundle.train, bundle.validation, bundle.test):
        assert split.images.dtype == np.float32
        assert split.images.shape[1:] == (1, 28, 28)
        assert split.flat.shape == (split.n_samples, 784)
        assert float(split.images.min()) >= 0.0
        assert float(split.images.max()) <= 1.0
        assert set(np.unique(split.labels).tolist()) == set(range(10))

    # Strict separation between train and validation indices
    assert len(np.intersect1d(bundle.train.indices, bundle.validation.indices)) == 0
    assert bundle.manifest_path is not None and bundle.manifest_path.exists()


def test_deterministic_split_and_dataloaders() -> None:
    b1 = load_mnist_bundle(data_dir=PROJECT_ROOT / "data", seed=42, download=False, save_manifest=False)
    b2 = load_mnist_bundle(data_dir=PROJECT_ROOT / "data", seed=42, download=False, save_manifest=False)

    assert np.array_equal(b1.train.indices, b2.train.indices)
    assert np.array_equal(b1.validation.indices, b2.validation.indices)

    loaders = build_dataloaders(b1, batch_size=256, seed=42, flatten=True, include_labels=True)
    batch_x, batch_y = next(iter(loaders["train"]))
    assert tuple(batch_x.shape) == (256, 784)
    assert tuple(batch_y.shape) == (256,)
    assert float(batch_x.min()) >= 0.0 and float(batch_x.max()) <= 1.0
