"""PyTorch training loops, early stopping, checkpointing, and PCA fitting."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.mnist_dataset import MNISTDatasetBundle, build_dataloaders
from src.models.autoencoder import FullyConnectedAutoencoder
from src.models.convolutional_autoencoder import ConvAutoencoder
from src.models.pca import PCAReconstructor
from src.models.vae import VariationalAutoencoder, compute_vae_loss
from src.utils.config import ProjectPaths, resolve_device
from src.utils.model_utils import count_parameters
from src.utils.reproducibility import set_seed


@dataclass(frozen=True)
class TrainingConfig:
    """Immutable configuration for a neural model training run."""

    model_type: Literal["fc_ae", "conv_ae", "vae"]
    latent_dim: int
    beta: float = 0.001
    batch_size: int = 256
    learning_rate: float = 0.001
    max_epochs: int = 60
    early_stopping_patience: int = 7
    early_stopping_min_delta: float = 1e-5
    seed: int = 42
    device: str = "auto"
    hidden_dims: tuple[int, int] = (256, 128)
    conv_channels: tuple[int, int, int] = (8, 16, 32)
    run_name: str | None = None

    def resolved_run_name(self) -> str:
        if self.run_name:
            return self.run_name
        if self.model_type == "vae":
            return f"vae_z{self.latent_dim}_beta{self.beta:g}"
        return f"{self.model_type}_z{self.latent_dim}"


def build_model_from_config(config: TrainingConfig) -> nn.Module:
    """Instantiate the requested neural architecture."""
    if config.model_type == "fc_ae":
        return FullyConnectedAutoencoder(latent_dim=config.latent_dim, hidden_dims=config.hidden_dims)
    if config.model_type == "conv_ae":
        return ConvAutoencoder(latent_dim=config.latent_dim, channels=config.conv_channels)
    if config.model_type == "vae":
        return VariationalAutoencoder(latent_dim=config.latent_dim, hidden_dims=config.hidden_dims)
    raise ValueError(f"Unknown model_type: {config.model_type!r}")


def _run_ae_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: str,
) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    criterion = nn.MSELoss(reduction="mean")
    total_loss = 0.0
    total_n = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for (inputs,) in loader:
            inputs = inputs.to(device)
            bs = inputs.size(0)
            if is_train:
                optimizer.zero_grad()  # type: ignore[union-attr]
            recon = model(inputs)
            loss = criterion(recon, inputs)
            if is_train:
                loss.backward()
                optimizer.step()  # type: ignore[union-attr]
            total_loss += float(loss.item()) * bs
            total_n += bs
    return total_loss / total_n


def _run_vae_epoch(
    model: VariationalAutoencoder,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    beta: float,
    device: str,
    deterministic_eval: bool = True,
) -> tuple[float, float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    sum_total = 0.0
    sum_recon = 0.0
    sum_kl = 0.0
    total_n = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for (inputs,) in loader:
            inputs = inputs.to(device)
            bs = inputs.size(0)
            if is_train:
                optimizer.zero_grad()  # type: ignore[union-attr]
            recon, mu, logvar, _ = model(inputs, deterministic=(False if is_train else deterministic_eval))
            total_loss, recon_loss, kl_loss = compute_vae_loss(recon, inputs, mu, logvar, beta=beta)
            if is_train:
                total_loss.backward()
                optimizer.step()  # type: ignore[union-attr]
            sum_total += float(total_loss.item()) * bs
            sum_recon += float(recon_loss.item()) * bs
            sum_kl += float(kl_loss.item()) * bs
            total_n += bs

    return sum_total / total_n, sum_recon / total_n, sum_kl / total_n


def train_reconstruction_model(
    bundle: MNISTDatasetBundle,
    config: TrainingConfig,
    paths: ProjectPaths | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train FC-AE, Conv-AE, or VAE with validation-only checkpointing & early stopping."""
    p = paths or ProjectPaths()
    p.ensure_all()

    device = resolve_device(config.device)
    run_name = config.resolved_run_name()
    set_seed(config.seed)

    flatten = config.model_type in ("fc_ae", "vae")
    loaders = build_dataloaders(
        bundle=bundle,
        batch_size=config.batch_size,
        seed=config.seed,
        flatten=flatten,
        include_labels=False,
    )

    model = build_model_from_config(config).to(device)
    param_info = count_parameters(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    history: dict[str, Any] = {
        "run_name": run_name,
        "model_type": config.model_type,
        "latent_dim": config.latent_dim,
        "beta": config.beta if config.model_type == "vae" else None,
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "train_recon_mse": [],
        "val_recon_mse": [],
        "train_kl": [],
        "val_kl": [],
        "epoch_times_sec": [],
    }

    best_val_metric = float("inf")
    best_epoch = -1
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_val_recon_mse = float("inf")
    best_val_kl: float | None = None
    epochs_without_improve = 0

    if verbose:
        print(
            f"=== Training {run_name} (type={config.model_type}, z={config.latent_dim}, "
            f"params={param_info['total_parameters']:,}, device={device}) ==="
        )

    t_start = time.perf_counter()
    for epoch in range(1, config.max_epochs + 1):
        ep_t0 = time.perf_counter()
        if config.model_type == "vae":
            assert isinstance(model, VariationalAutoencoder)
            tr_tot, tr_rec, tr_kl = _run_vae_epoch(
                model, loaders["train"], optimizer, config.beta, device
            )
            va_tot, va_rec, va_kl = _run_vae_epoch(
                model, loaders["validation"], None, config.beta, device, deterministic_eval=True
            )
            monitor_val = va_tot
        else:
            tr_tot = _run_ae_epoch(model, loaders["train"], optimizer, device)
            va_tot = _run_ae_epoch(model, loaders["validation"], None, device)
            tr_rec, va_rec = tr_tot, va_tot
            tr_kl, va_kl = None, None
            monitor_val = va_tot

        ep_dt = time.perf_counter() - ep_t0
        history["epochs"].append(epoch)
        history["train_loss"].append(tr_tot)
        history["val_loss"].append(va_tot)
        history["train_recon_mse"].append(tr_rec)
        history["val_recon_mse"].append(va_rec)
        history["train_kl"].append(tr_kl)
        history["val_kl"].append(va_kl)
        history["epoch_times_sec"].append(ep_dt)

        improved_ckpt = monitor_val < best_val_metric
        improved_es = monitor_val < (best_val_metric - config.early_stopping_min_delta)

        if improved_ckpt:
            best_val_metric = monitor_val
            best_epoch = epoch
            best_val_recon_mse = va_rec
            best_val_kl = va_kl
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if improved_es:
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1

        if verbose and (epoch == 1 or epoch % 5 == 0 or improved_ckpt or epochs_without_improve >= config.early_stopping_patience):
            kl_str = f" | Val KL: {va_kl:.3f}" if va_kl is not None else ""
            mark = " *" if improved_ckpt else ""
            print(
                f"  Epoch {epoch:02d}/{config.max_epochs:02d} ({ep_dt:.2f}s) | "
                f"Train: {tr_tot:.6f} | Val: {va_tot:.6f} (Recon: {va_rec:.6f}){kl_str}{mark}"
            )

        if epochs_without_improve >= config.early_stopping_patience:
            if verbose:
                print(f"  Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}).")
            break

    total_time = time.perf_counter() - t_start
    epochs_ran = len(history["epochs"])

    # Persist config, history, best checkpoint, and last checkpoint
    cfg_payload = {
        **asdict(config),
        "resolved_device": device,
        "run_name": run_name,
        "parameter_count": param_info["total_parameters"],
        "epochs_ran": epochs_ran,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_metric,
        "best_val_recon_mse": best_val_recon_mse,
        "best_val_kl": best_val_kl,
        "training_time_sec": total_time,
    }
    with (p.exp_configs / f"{run_name}_config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg_payload, f, indent=2)

    history["best_epoch"] = best_epoch
    history["best_val_loss"] = best_val_metric
    history["best_val_recon_mse"] = best_val_recon_mse
    history["best_val_kl"] = best_val_kl
    history["training_time_sec"] = total_time
    with (p.exp_histories / f"{run_name}_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    best_ckpt_path = p.checkpoints / f"{run_name}_best.pt"
    last_ckpt_path = p.checkpoints / f"{run_name}_last.pt"

    torch.save(
        {
            "run_name": run_name,
            "model_type": config.model_type,
            "latent_dim": config.latent_dim,
            "beta": config.beta if config.model_type == "vae" else None,
            "checkpoint_type": "best",
            "best_epoch": best_epoch,
            "epochs_ran": epochs_ran,
            "best_val_loss": best_val_metric,
            "best_val_recon_mse": best_val_recon_mse,
            "best_val_kl": best_val_kl,
            "parameter_count": param_info["total_parameters"],
            "config": asdict(config),
            "model_state_dict": best_state_dict,
        },
        best_ckpt_path,
    )
    torch.save(
        {
            "run_name": run_name,
            "model_type": config.model_type,
            "latent_dim": config.latent_dim,
            "beta": config.beta if config.model_type == "vae" else None,
            "checkpoint_type": "last",
            "final_epoch": epochs_ran,
            "best_epoch": best_epoch,
            "parameter_count": param_info["total_parameters"],
            "config": asdict(config),
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        },
        last_ckpt_path,
    )

    return {
        "run_name": run_name,
        "best_checkpoint_path": str(best_ckpt_path),
        "last_checkpoint_path": str(last_ckpt_path),
        "best_epoch": best_epoch,
        "epochs_ran": epochs_ran,
        "best_val_loss": best_val_metric,
        "best_val_recon_mse": best_val_recon_mse,
        "best_val_kl": best_val_kl,
        "parameter_count": param_info["total_parameters"],
        "training_time_sec": total_time,
    }


def train_pca_models(
    bundle: MNISTDatasetBundle,
    latent_dims: tuple[int, ...] = (16, 32, 64, 128),
    svd_solver: str = "randomized",
    seed: int = 42,
    paths: ProjectPaths | None = None,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Fit PCA models strictly on training data for each component count."""
    p = paths or ProjectPaths()
    p.ensure_all()

    x_train = bundle.train.flat
    x_val = bundle.validation.flat
    summaries: list[dict[str, Any]] = []

    for dim in latent_dims:
        pca = PCAReconstructor(n_components=dim, svd_solver=svd_solver, random_state=seed)
        pca.fit(x_train)
        val_recon = pca.reconstruct(x_val, clip=True)
        val_mse = float(np.mean((x_val - val_recon) ** 2))
        val_raw_recon = pca.reconstruct(x_val, clip=False)
        val_raw_mse = float(np.mean((x_val - val_raw_recon) ** 2))

        save_path = pca.save(p.checkpoints / f"pca_z{dim}.npz")
        row = {
            "run_name": f"pca_z{dim}",
            "latent_dim": dim,
            "svd_solver": svd_solver,
            "explained_variance_ratio": pca.total_explained_variance_ratio,
            "val_mse_clipped": val_mse,
            "val_mse_raw": val_raw_mse,
            "fit_time_sec": pca.fit_time_sec,
            "checkpoint_path": str(save_path),
        }
        summaries.append(row)
        if verbose:
            print(
                f"=== Fitted PCA-{dim}D | Explained Var: {pca.total_explained_variance_ratio*100:.2f}% "
                f"| Val MSE: {val_mse:.6f} | Fit time: {pca.fit_time_sec:.3f}s ==="
            )

    with (p.exp_results / "pca_fit_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"models": summaries}, f, indent=2)

    return summaries


class MNISTEvalClassifier(nn.Module):
    """Independent CNN classifier used solely as a digit-identity evaluation instrument."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.view(x.size(0), 1, 28, 28)
        return self.classifier(self.features(x))


def train_independent_classifier(
    bundle: MNISTDatasetBundle,
    epochs: int = 10,
    batch_size: int = 128,
    learning_rate: float = 0.001,
    seed: int = 42,
    device: str = "auto",
    paths: ProjectPaths | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train an independent MNIST digit classifier on train/val only for identity evaluation."""
    p = paths or ProjectPaths()
    p.ensure_all()
    dev = resolve_device(device)
    set_seed(seed)

    loaders = build_dataloaders(
        bundle=bundle,
        batch_size=batch_size,
        seed=seed,
        flatten=False,
        include_labels=True,
    )

    clf = MNISTEvalClassifier().to(dev)
    optimizer = torch.optim.Adam(clf.parameters(), lr=learning_rate)
    best_val_acc = -1.0
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        clf.train()
        for xb, yb in loaders["train"]:
            xb, yb = xb.to(dev), yb.to(dev)
            optimizer.zero_grad()
            logits = clf(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()

        clf.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for xb, yb in loaders["validation"]:
                xb, yb = xb.to(dev), yb.to(dev)
                preds = clf(xb).argmax(dim=1)
                correct += int((preds == yb).sum().item())
                total += int(yb.size(0))
        val_acc = correct / total
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in clf.state_dict().items()}
        if verbose:
            print(f"  EvalClassifier Epoch {ep:02d}/{epochs:02d} | Val Acc: {val_acc*100:.2f}%")

    ckpt_path = p.checkpoints / "mnist_eval_classifier.pt"
    torch.save(
        {
            "best_epoch": best_epoch,
            "best_val_accuracy": best_val_acc,
            "parameter_count": count_parameters(clf)["total_parameters"],
            "model_state_dict": best_state,
        },
        ckpt_path,
    )

    summary = {
        "checkpoint_path": str(ckpt_path),
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "training_time_sec": time.perf_counter() - t0,
    }
    with (p.exp_results / "classifier_validation.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
