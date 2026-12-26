"""Training pipeline unit tests (smoke runs in tmp_path to avoid overwriting artifacts)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.mnist_dataset import MNISTDatasetBundle, MNISTSplit
from src.training.trainer import TrainingConfig, train_pca_models, train_reconstruction_model
from src.utils.config import ProjectPaths


def _make_tiny_bundle(seed: int = 42) -> MNISTDatasetBundle:
    rng = np.random.default_rng(seed)
    tr_x = rng.uniform(0.0, 1.0, size=(64, 1, 28, 28)).astype(np.float32)
    va_x = rng.uniform(0.0, 1.0, size=(32, 1, 28, 28)).astype(np.float32)
    te_x = rng.uniform(0.0, 1.0, size=(32, 1, 28, 28)).astype(np.float32)
    tr_y = (np.arange(64) % 10).astype(np.int64)
    va_y = (np.arange(32) % 10).astype(np.int64)
    te_y = (np.arange(32) % 10).astype(np.int64)
    return MNISTDatasetBundle(
        train=MNISTSplit("train", tr_x, tr_y, np.arange(64)),
        validation=MNISTSplit("validation", va_x, va_y, np.arange(32)),
        test=MNISTSplit("test", te_x, te_y, np.arange(32)),
        seed=seed,
    )


def _tmp_paths(tmp_path: Path) -> ProjectPaths:
    return ProjectPaths(
        root=tmp_path,
        configs=tmp_path / "configs",
        data=tmp_path / "data",
        checkpoints=tmp_path / "checkpoints",
        experiments=tmp_path / "experiments",
        exp_configs=tmp_path / "experiments" / "configs",
        exp_results=tmp_path / "experiments" / "results",
        exp_histories=tmp_path / "experiments" / "histories",
        outputs=tmp_path / "outputs",
        figures=tmp_path / "outputs" / "figures",
        comparisons=tmp_path / "outputs" / "comparisons",
        docs=tmp_path / "docs",
    )


@pytest.mark.parametrize("model_type", ["fc_ae", "conv_ae", "vae"])
def test_training_smoke_and_checkpoint_artifacts(tmp_path: Path, model_type: str) -> None:
    bundle = _make_tiny_bundle()
    paths = _tmp_paths(tmp_path)
    cfg = TrainingConfig(
        model_type=model_type,  # type: ignore[arg-type]
        latent_dim=16,
        batch_size=32,
        max_epochs=2,
        early_stopping_patience=2,
        seed=42,
        device="cpu",
    )
    res = train_reconstruction_model(bundle, cfg, paths=paths, verbose=False)
    assert Path(res["best_checkpoint_path"]).exists()
    assert Path(res["last_checkpoint_path"]).exists()
    assert (paths.exp_histories / f"{res['run_name']}_history.json").exists()
    assert (paths.exp_configs / f"{res['run_name']}_config.json").exists()
    assert 1 <= res["best_epoch"] <= 2


def test_pca_training_smoke(tmp_path: Path) -> None:
    bundle = _make_tiny_bundle()
    paths = _tmp_paths(tmp_path)
    rows = train_pca_models(bundle, latent_dims=(16,), svd_solver="full", paths=paths, verbose=False)
    assert len(rows) == 1
    assert Path(rows[0]["checkpoint_path"]).exists()
    assert (paths.exp_results / "pca_fit_summary.json").exists()

