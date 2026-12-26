"""Quantitative image reconstruction metrics: MSE, MAE, PSNR, and SSIM."""

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter


def _to_images_3d(arr: np.ndarray) -> np.ndarray:
    """Normalize input array to [N, 28, 28] float64."""
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim == 2:
        if x.shape == (28, 28):
            return x[np.newaxis, :, :]
        return x.reshape(x.shape[0], 28, 28)
    if x.ndim == 4 and x.shape[1] == 1:
        return x[:, 0, :, :]
    if x.ndim == 3:
        return x
    raise ValueError(f"Unsupported array shape for image metrics: {x.shape}")


def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute overall pixel-mean Squared Error."""
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    if a.shape != b.shape:
        b = b.reshape(a.shape)
    return float(np.mean((a - b) ** 2))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute overall pixel-mean Absolute Error."""
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    if a.shape != b.shape:
        b = b.reshape(a.shape)
    return float(np.mean(np.abs(a - b)))


def compute_psnr(y_true: np.ndarray, y_pred: np.ndarray, data_range: float = 1.0) -> float:
    """Compute mean per-image Peak Signal-to-Noise Ratio in dB."""
    imgs_t = _to_images_3d(y_true)
    imgs_p = _to_images_3d(y_pred)
    per_mse = np.mean((imgs_t - imgs_p) ** 2, axis=(1, 2))
    psnrs = np.where(
        per_mse > 1e-12,
        10.0 * np.log10((data_range**2) / np.maximum(per_mse, 1e-12)),
        100.0,
    )
    return float(np.mean(psnrs))


def _batch_ssim(
    imgs1: np.ndarray,
    imgs2: np.ndarray,
    data_range: float = 1.0,
    sigma: float = 1.5,
) -> np.ndarray:
    """Vectorized Wang et al. (2004) SSIM with a 2D Gaussian window across [N, 28, 28]."""
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    sig = (0.0, sigma, sigma)

    mu1 = gaussian_filter(imgs1, sigma=sig, truncate=2.0, mode="reflect")
    mu2 = gaussian_filter(imgs2, sigma=sig, truncate=2.0, mode="reflect")

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = np.maximum(gaussian_filter(imgs1 * imgs1, sigma=sig, truncate=2.0, mode="reflect") - mu1_sq, 0.0)
    sigma2_sq = np.maximum(gaussian_filter(imgs2 * imgs2, sigma=sig, truncate=2.0, mode="reflect") - mu2_sq, 0.0)
    sigma12 = gaussian_filter(imgs1 * imgs2, sigma=sig, truncate=2.0, mode="reflect") - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return np.mean(ssim_map, axis=(1, 2)).astype(np.float64)


def compute_ssim(y_true: np.ndarray, y_pred: np.ndarray, data_range: float = 1.0) -> float:
    """Compute mean Structural Similarity Index across images."""
    imgs_t = _to_images_3d(y_true)
    imgs_p = _to_images_3d(y_pred)
    return float(np.mean(_batch_ssim(imgs_t, imgs_p, data_range=data_range)))


def compute_per_image_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    data_range: float = 1.0,
) -> dict[str, np.ndarray]:
    """Compute per-image MSE, MAE, PSNR, and SSIM arrays."""
    imgs_t = _to_images_3d(y_true)
    imgs_p = _to_images_3d(y_pred)

    per_mse = np.mean((imgs_t - imgs_p) ** 2, axis=(1, 2))
    per_mae = np.mean(np.abs(imgs_t - imgs_p), axis=(1, 2))
    per_psnr = np.where(
        per_mse > 1e-12,
        10.0 * np.log10((data_range**2) / np.maximum(per_mse, 1e-12)),
        100.0,
    )
    per_ssim = _batch_ssim(imgs_t, imgs_p, data_range=data_range)
    return {
        "mse": per_mse,
        "mae": per_mae,
        "psnr": per_psnr,
        "ssim": per_ssim,
    }


def summarize_metrics(per_image: dict[str, np.ndarray]) -> dict[str, Any]:
    """Compute mean, std, median, min, and max summary for each metric."""
    summary: dict[str, Any] = {}
    for key, arr in per_image.items():
        summary[key] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "median": float(np.median(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }
    return summary

