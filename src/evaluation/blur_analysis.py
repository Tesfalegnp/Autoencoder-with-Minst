"""Controlled Phase 6 experiments investigating causes of blurry digit reconstructions."""

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.data.mnist_dataset import load_mnist_bundle
from src.evaluation.metrics import compute_mse, compute_psnr, compute_ssim
from src.inference.service import load_eval_classifier, load_pca_model, load_trained_neural_model, classify_digit_batch
from src.models.vae import VariationalAutoencoder
from src.preprocessing.image_pipeline import preprocess_digit_image
from src.utils.config import DEFAULT_CONFIG_PATH, ProjectPaths, load_config
from src.utils.reproducibility import set_seed


def compute_gradient_sharpness_ratio(orig_imgs: np.ndarray, recon_imgs: np.ndarray) -> float:
    """Compute ratio of mean Sobel/finite-difference gradient energy in recon vs. original.

    Values < 1.0 indicate edge smoothing/blur relative to the original digits.
    """
    orig = orig_imgs[:, 0] if orig_imgs.ndim == 4 else orig_imgs
    rec = recon_imgs[:, 0] if recon_imgs.ndim == 4 else recon_imgs

    def _grad_mag(arr: np.ndarray) -> np.ndarray:
        gx = np.abs(arr[:, :, 1:] - arr[:, :, :-1]).mean(axis=(1, 2))
        gy = np.abs(arr[:, 1:, :] - arr[:, :-1, :]).mean(axis=(1, 2))
        return 0.5 * (gx + gy)

    g_orig = np.maximum(_grad_mag(orig), 1e-8)
    g_rec = _grad_mag(rec)
    return float(np.mean(g_rec / g_orig))


class _Tiny8x8AE(nn.Module):
    """Exact replica of the previous 8x8 assignment MLP (64 -> 32 -> z -> 32 -> 64)."""

    def __init__(self, latent_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, latent_dim),
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _train_8x8_controlled(
    x_tr: np.ndarray,
    x_va: np.ndarray,
    x_te: np.ndarray,
    epochs: int = 30,
    seed: int = 42,
) -> dict[str, float]:
    set_seed(seed)
    tr_ds = TensorDataset(torch.from_numpy(x_tr))
    tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True)
    model = _Tiny8x8AE(latent_dim=16)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    best_val = float("inf")
    best_state = None
    for _ in range(epochs):
        model.train()
        for (xb,) in tr_loader:
            opt.zero_grad()
            loss = F.mse_loss(model(xb), xb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v_loss = float(F.mse_loss(model(torch.from_numpy(x_va)), torch.from_numpy(x_va)).item())
            if v_loss < best_val:
                best_val = v_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_recon = model(torch.from_numpy(x_te)).numpy().reshape(-1, 8, 8)
    te_orig = x_te.reshape(-1, 8, 8)
    return {
        "test_mse": compute_mse(te_orig, te_recon),
        "test_psnr": compute_psnr(te_orig, te_recon),
        "sharpness_ratio": compute_gradient_sharpness_ratio(te_orig, te_recon),
    }


def run_blur_investigation(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Execute controlled blur-cause experiments and save analysis results + figures."""
    cfg = load_config(config_path)
    paths = ProjectPaths()
    paths.ensure_all()
    seed = int(cfg["seed"])
    default_beta = float(cfg["models"]["vae"]["default_beta"])
    latent_dims = [int(d) for d in cfg["latent_dims"]]

    bundle = load_mnist_bundle(data_dir=paths.data, seed=seed, save_manifest=False)
    x_test = bundle.test.images  # [10000, 1, 28, 28]

    # 1. Controlled 8x8 resolution & dataset size ablation (comparing against 28x28 at z=16)
    x_tr_8 = F.adaptive_avg_pool2d(torch.from_numpy(bundle.train.images), (8, 8)).numpy().reshape(-1, 64)
    x_va_8 = F.adaptive_avg_pool2d(torch.from_numpy(bundle.validation.images), (8, 8)).numpy().reshape(-1, 64)
    x_te_8 = F.adaptive_avg_pool2d(torch.from_numpy(x_test), (8, 8)).numpy().reshape(-1, 64)

    res_8x8_1257 = _train_8x8_controlled(x_tr_8[:1257], x_va_8[:270], x_te_8, epochs=30, seed=seed)
    res_8x8_55k = _train_8x8_controlled(x_tr_8, x_va_8, x_te_8, epochs=30, seed=seed)

    # 2. Compare sharpness & SSIM across architectures and latent dims on 28x28 MNIST test set
    sharpness_rows: list[dict[str, Any]] = []
    for dim in latent_dims:
        # PCA
        pca = load_pca_model(dim, paths.checkpoints)
        pca_rec = pca.reconstruct(x_test, clip=True)
        sharpness_rows.append({
            "model_family": "PCA",
            "latent_dim": dim,
            "test_mse": compute_mse(x_test, pca_rec),
            "test_ssim": compute_ssim(x_test, pca_rec),
            "sharpness_ratio": compute_gradient_sharpness_ratio(x_test, pca_rec),
        })

        for mkey, label in (("fc_ae", "FC-AE"), ("conv_ae", "Conv-AE"), ("vae", "VAE")):
            m, _ = load_trained_neural_model(mkey, dim, beta=default_beta, checkpoints_dir=paths.checkpoints)  # type: ignore[arg-type]
            m.eval()
            outs = []
            with torch.no_grad():
                for i in range(0, x_test.shape[0], 512):
                    xb = torch.from_numpy(x_test[i : i + 512])
                    if mkey == "conv_ae":
                        r = m(xb)
                    elif mkey == "fc_ae":
                        r = m(xb.view(xb.size(0), -1)).view(xb.size(0), 1, 28, 28)
                    else:
                        assert isinstance(m, VariationalAutoencoder)
                        r, _, _, _ = m(xb.view(xb.size(0), -1), deterministic=True)
                        r = r.view(xb.size(0), 1, 28, 28)
                    outs.append(r.numpy())
            rec = np.concatenate(outs, axis=0)
            sharpness_rows.append({
                "model_family": label,
                "latent_dim": dim,
                "test_mse": compute_mse(x_test, rec),
                "test_ssim": compute_ssim(x_test, rec),
                "sharpness_ratio": compute_gradient_sharpness_ratio(x_test, rec),
            })

    # 3. Training horizon check (epoch 30 vs best converged epoch from saved FC-AE histories)
    horizon_rows: list[dict[str, Any]] = []
    for dim in latent_dims:
        hp = paths.exp_histories / f"fc_ae_z{dim}_history.json"
        if hp.exists():
            with hp.open("r", encoding="utf-8") as f:
                h = json.load(f)
            ep30_val = h["val_recon_mse"][29] if len(h["val_recon_mse"]) >= 30 else h["val_recon_mse"][-1]
            horizon_rows.append({
                "latent_dim": dim,
                "val_mse_epoch_30": float(ep30_val),
                "best_val_mse": float(h["best_val_recon_mse"]),
                "best_epoch": int(h["best_epoch"]),
                "epochs_ran": int(len(h["epochs"])),
            })

    # 4. Preprocessing mismatch ablation (blind resize vs robust pipeline on a light-bg '7')
    img7 = Image.new("L", (160, 160), color=250)
    d7 = ImageDraw.Draw(img7)
    d7.line([(38, 30), (120, 30), (65, 134)], fill=12, width=12)
    blind_arr = np.asarray(img7.resize((28, 28), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    proper_arr = preprocess_digit_image(img7, invert_mode="auto").image_28x28

    conv32, _ = load_trained_neural_model("conv_ae", 32, checkpoints_dir=paths.checkpoints)
    clf, _ = load_eval_classifier(paths.checkpoints)
    with torch.no_grad():
        blind_recon = conv32(torch.from_numpy(blind_arr).unsqueeze(0).unsqueeze(0)).squeeze().numpy()
        proper_recon = conv32(torch.from_numpy(proper_arr).unsqueeze(0).unsqueeze(0)).squeeze().numpy()
    p_blind, c_blind = classify_digit_batch(clf, np.stack([blind_arr, blind_recon]))
    p_prop, c_prop = classify_digit_batch(clf, np.stack([proper_arr, proper_recon]))

    prep_ablation = {
        "blind_resize": {
            "mse": compute_mse(blind_arr, blind_recon),
            "orig_pred": int(p_blind[0]),
            "recon_pred": int(p_blind[1]),
            "recon_conf": float(c_blind[1]),
        },
        "proper_preprocessing": {
            "mse": compute_mse(proper_arr, proper_recon),
            "orig_pred": int(p_prop[0]),
            "recon_pred": int(p_prop[1]),
            "recon_conf": float(c_prop[1]),
        },
    }

    # Plot blur ablation figure
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))
    colors = {"FC-AE": "#1f77b4", "Conv-AE": "#2ca02c", "PCA": "#8c564b", "VAE": "#d62728"}
    for fam in ("FC-AE", "Conv-AE", "PCA", "VAE"):
        sub = sorted([r for r in sharpness_rows if r["model_family"] == fam], key=lambda r: r["latent_dim"])
        axes[0].plot([r["latent_dim"] for r in sub], [r["sharpness_ratio"] for r in sub], marker="o", label=fam, color=colors[fam])
        axes[1].plot([r["latent_dim"] for r in sub], [r["test_ssim"] for r in sub], marker="o", label=fam, color=colors[fam])
    axes[0].axhline(1.0, color="gray", linestyle="--", linewidth=1.0, label="Original Sharpness")
    axes[0].set_xticks(latent_dims); axes[0].set_xlabel("Latent Dim"); axes[0].set_ylabel("Gradient Sharpness Ratio")
    axes[0].set_title("Edge Sharpness Preservation vs. Latent Dim"); axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)
    axes[1].set_xticks(latent_dims); axes[1].set_xlabel("Latent Dim"); axes[1].set_ylabel("Mean Test SSIM")
    axes[1].set_title("Structural Similarity vs. Latent Dim"); axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)

    # Panel 3: Preprocessing mismatch visual (4 sub-images via inset/imshow composite)
    strip = np.concatenate([blind_arr, blind_recon, proper_arr, proper_recon], axis=1)
    axes[2].imshow(strip, cmap="gray", vmin=0.0, vmax=1.0)
    axes[2].set_title(
        f"Preprocessing Mismatch (Conv-AE-32)\nBlind->{p_blind[1]} vs Proper->{p_prop[1]}",
        fontsize=9.5,
    )
    axes[2].set_xticks([14, 42, 70, 98])
    axes[2].set_xticklabels(["Blind In", "Blind Rec", "Proper In", "Proper Rec"], fontsize=8)
    axes[2].set_yticks([])

    fig.tight_layout()
    fig.savefig(paths.figures / "blur_ablation_analysis.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "resolution_and_size_ablation_8x8_z16": {
            "8x8_1257_train_30ep": res_8x8_1257,
            "8x8_55k_train_30ep": res_8x8_55k,
        },
        "sharpness_and_ssim_28x28": sharpness_rows,
        "training_horizon_fc_ae": horizon_rows,
        "preprocessing_mismatch_ablation": prep_ablation,
    }
    with (paths.exp_results / "blur_analysis.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


if __name__ == "__main__":
    res = run_blur_investigation()
    print("Blur investigation complete.")
