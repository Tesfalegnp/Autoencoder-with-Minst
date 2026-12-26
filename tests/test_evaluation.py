"""Unit tests for reconstruction evaluation metrics (MSE, MAE, PSNR, SSIM)."""

import numpy as np
import pytest

from src.evaluation.metrics import (
    compute_mae,
    compute_mse,
    compute_per_image_metrics,
    compute_psnr,
    compute_ssim,
    summarize_metrics,
)


def test_identical_images_metrics() -> None:
    rng = np.random.default_rng(42)
    imgs = rng.uniform(0.0, 1.0, size=(5, 1, 28, 28)).astype(np.float32)

    assert compute_mse(imgs, imgs) == pytest.approx(0.0, abs=1e-12)
    assert compute_mae(imgs, imgs) == pytest.approx(0.0, abs=1e-12)
    assert compute_psnr(imgs, imgs) == pytest.approx(100.0, abs=1e-6)
    assert compute_ssim(imgs, imgs) == pytest.approx(1.0, abs=1e-6)


def test_known_offset_and_inverted_metrics() -> None:
    x = np.full((4, 1, 28, 28), 0.2, dtype=np.float32)
    y = np.full((4, 1, 28, 28), 0.4, dtype=np.float32)

    assert compute_mse(x, y) == pytest.approx(0.04, rel=1e-5)
    assert compute_mae(x, y) == pytest.approx(0.2, rel=1e-5)
    expected_psnr = 10.0 * np.log10(1.0 / 0.04)
    assert compute_psnr(x, y) == pytest.approx(expected_psnr, rel=1e-4)

    # Structured digit-like block vs. inverted block should have low SSIM
    pattern = np.zeros((2, 1, 28, 28), dtype=np.float32)
    pattern[:, 0, 6:22, 10:18] = 1.0
    inverted = 1.0 - pattern
    assert compute_ssim(pattern, inverted) < 0.1

    per_img = compute_per_image_metrics(pattern, inverted)
    assert per_img["mse"].shape == (2,)
    assert per_img["ssim"].shape == (2,)
    summary = summarize_metrics(per_img)
    assert set(summary.keys()) == {"mse", "mae", "psnr", "ssim"}
    assert set(summary["mse"].keys()) == {"mean", "std", "median", "min", "max"}

