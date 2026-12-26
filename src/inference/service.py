"""Shared model loading, reconstruction, generation, and identity classification service."""

from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

from src.evaluation.metrics import compute_mae, compute_mse, compute_psnr, compute_ssim
from src.models.autoencoder import FullyConnectedAutoencoder
from src.models.convolutional_autoencoder import ConvAutoencoder
from src.models.pca import PCAReconstructor
from src.models.vae import VariationalAutoencoder
from src.training.trainer import MNISTEvalClassifier
from src.utils.config import ProjectPaths
from src.utils.reproducibility import set_seed

ModelFamily = Literal["fc_ae", "conv_ae", "pca", "vae"]


def checkpoint_filename(model_type: ModelFamily, latent_dim: int, beta: float = 0.001) -> str:
    """Return canonical checkpoint filename for a model family and latent dimension."""
    if model_type == "pca":
        return f"pca_z{latent_dim}.npz"
    if model_type == "vae":
        return f"vae_z{latent_dim}_beta{beta:g}_best.pt"
    return f"{model_type}_z{latent_dim}_best.pt"


def load_trained_neural_model(
    model_type: Literal["fc_ae", "conv_ae", "vae"],
    latent_dim: int,
    beta: float = 0.001,
    checkpoints_dir: Path | None = None,
    device: str = "cpu",
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load a trained PyTorch checkpoint without retraining."""
    ckpt_dir = Path(checkpoints_dir) if checkpoints_dir is not None else ProjectPaths().checkpoints
    ckpt_path = ckpt_dir / checkpoint_filename(model_type, latent_dim, beta=beta)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {ckpt_path}. Train models first via `python -m src.training.run_all`."
        )
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = payload.get("config", {})
    if model_type == "fc_ae":
        hidden = tuple(cfg.get("hidden_dims", (256, 128)))
        model: torch.nn.Module = FullyConnectedAutoencoder(latent_dim=latent_dim, hidden_dims=hidden)
    elif model_type == "conv_ae":
        channels = tuple(cfg.get("conv_channels", (8, 16, 32)))
        model = ConvAutoencoder(latent_dim=latent_dim, channels=channels)
    elif model_type == "vae":
        hidden = tuple(cfg.get("hidden_dims", (256, 128)))
        model = VariationalAutoencoder(latent_dim=latent_dim, hidden_dims=hidden)
    else:
        raise ValueError(f"Unsupported neural model_type: {model_type!r}")

    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, payload


def load_pca_model(
    latent_dim: int,
    checkpoints_dir: Path | None = None,
) -> PCAReconstructor:
    """Load a fitted PCA model from checkpoints/."""
    ckpt_dir = Path(checkpoints_dir) if checkpoints_dir is not None else ProjectPaths().checkpoints
    ckpt_path = ckpt_dir / checkpoint_filename("pca", latent_dim)
    return PCAReconstructor.load(ckpt_path)


def load_eval_classifier(
    checkpoints_dir: Path | None = None,
    device: str = "cpu",
) -> tuple[MNISTEvalClassifier, dict[str, Any]]:
    """Load the independent MNIST evaluation classifier."""
    ckpt_dir = Path(checkpoints_dir) if checkpoints_dir is not None else ProjectPaths().checkpoints
    ckpt_path = ckpt_dir / "mnist_eval_classifier.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing evaluation classifier checkpoint: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    clf = MNISTEvalClassifier().to(device)
    clf.load_state_dict(payload["model_state_dict"])
    clf.eval()
    return clf, payload


def classify_digit_batch(
    classifier: MNISTEvalClassifier,
    images_28x28: np.ndarray,
    device: str = "cpu",
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (predicted_labels, max_confidences) for a batch of [N, 28, 28] or [28, 28] digits."""
    arr = np.asarray(images_28x28, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[np.newaxis, np.newaxis, :, :]
    elif arr.ndim == 3:
        arr = arr[:, np.newaxis, :, :]
    classifier.eval()
    all_preds: list[np.ndarray] = []
    all_confs: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, arr.shape[0], batch_size):
            x_t = torch.from_numpy(arr[i : i + batch_size]).to(device)
            probs = F.softmax(classifier(x_t), dim=1)
            confs, preds = probs.max(dim=1)
            all_preds.append(preds.cpu().numpy().astype(np.int64))
            all_confs.append(confs.cpu().numpy().astype(np.float32))
    return np.concatenate(all_preds, axis=0), np.concatenate(all_confs, axis=0)


def reconstruct_with_model(
    model_type: ModelFamily,
    model_obj: Any,
    image_28x28: np.ndarray,
    deterministic_vae: bool = True,
    seed: int = 42,
    device: str = "cpu",
    classifier: MNISTEvalClassifier | None = None,
) -> dict[str, Any]:
    """Run single-image reconstruction and compute metrics, latency, and optional identity check."""
    img = np.asarray(image_28x28, dtype=np.float32).reshape(28, 28)
    vec = img.reshape(1, 784)

    t0 = time.perf_counter()
    if model_type == "pca":
        assert isinstance(model_obj, PCAReconstructor)
        z = model_obj.encode(vec)
        recon_flat = model_obj.decode(z, clip=True)
        recon_28 = recon_flat.reshape(28, 28)
        latent_np = z.squeeze(0)
        extra = {"explained_variance_ratio": model_obj.total_explained_variance_ratio}
    elif model_type == "vae":
        assert isinstance(model_obj, VariationalAutoencoder)
        if not deterministic_vae:
            set_seed(seed, deterministic=False)
        x_t = torch.from_numpy(vec).to(device)
        model_obj.eval()
        with torch.no_grad():
            recon_t, mu, logvar, z = model_obj(x_t, deterministic=deterministic_vae)
        recon_28 = recon_t.squeeze(0).cpu().numpy().reshape(28, 28)
        latent_np = z.squeeze(0).cpu().numpy()
        extra = {
            "mode": "Posterior Mean (mu)" if deterministic_vae else f"Stochastic Sample (seed={seed})",
            "mu": mu.squeeze(0).cpu().numpy(),
            "logvar": logvar.squeeze(0).cpu().numpy(),
        }
    elif model_type in ("fc_ae", "conv_ae"):
        x_t = (
            torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)
            if model_type == "conv_ae"
            else torch.from_numpy(vec).to(device)
        )
        model_obj.eval()
        with torch.no_grad():
            z = model_obj.encode(x_t)
            recon_t = model_obj.decode(z)
        recon_28 = recon_t.squeeze().cpu().numpy().reshape(28, 28)
        latent_np = z.squeeze(0).cpu().numpy()
        extra = {}
    else:
        raise ValueError(f"Unsupported model_type: {model_type!r}")
    latency_ms = (time.perf_counter() - t0) * 1000.0

    mse = compute_mse(img, recon_28)
    mae = compute_mae(img, recon_28)
    psnr = compute_psnr(img, recon_28, data_range=1.0)
    ssim = compute_ssim(img, recon_28, data_range=1.0)

    identity_info: dict[str, Any] | None = None
    if classifier is not None:
        preds, confs = classify_digit_batch(classifier, np.stack([img, recon_28], axis=0), device=device)
        identity_info = {
            "orig_pred": int(preds[0]),
            "orig_conf": float(confs[0]),
            "recon_pred": int(preds[1]),
            "recon_conf": float(confs[1]),
            "identity_preserved": bool(preds[0] == preds[1]),
        }

    return {
        "model_type": model_type,
        "reconstruction_28x28": recon_28,
        "error_map_28x28": np.abs(img - recon_28),
        "latent": latent_np,
        "mse": mse,
        "mae": mae,
        "psnr": psnr,
        "ssim": ssim,
        "latency_ms": float(latency_ms),
        "identity": identity_info,
        "extra": extra,
    }


def generate_vae_prior_samples(
    vae_model: VariationalAutoencoder,
    n_samples: int = 16,
    seed: int = 42,
    device: str = "cpu",
) -> np.ndarray:
    """Sample z ~ N(0, I) from prior and return [n_samples, 28, 28] float32 images."""
    vae_model.eval()
    imgs = vae_model.sample_prior(n_samples=n_samples, device=device, seed=seed)
    return imgs.squeeze(1).cpu().numpy().astype(np.float32)
