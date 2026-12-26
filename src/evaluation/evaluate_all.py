"""Comprehensive Phase 5 evaluation, identity audit, generalization tests, and figure generation."""

import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.decomposition import PCA as SklearnPCA
import torch
import torch.nn.functional as F

from src.data.mnist_dataset import MNISTDatasetBundle, load_mnist_bundle
from src.evaluation.metrics import compute_per_image_metrics, summarize_metrics
from src.inference.service import (
    classify_digit_batch,
    load_eval_classifier,
    load_pca_model,
    load_trained_neural_model,
)
from src.models.pca import PCAReconstructor
from src.models.vae import VariationalAutoencoder, compute_vae_loss
from src.preprocessing.image_pipeline import preprocess_digit_image
from src.utils.config import DEFAULT_CONFIG_PATH, ProjectPaths, load_config
from src.utils.model_utils import count_parameters, get_file_size_bytes
from src.utils.reproducibility import set_seed


def _batch_reconstruct_neural(
    model: torch.nn.Module,
    model_type: str,
    test_images: np.ndarray,
    batch_size: int = 512,
    device: str = "cpu",
    deterministic_vae: bool = True,
) -> np.ndarray:
    """Reconstruct [N, 1, 28, 28] test images cleanly in batches."""
    model.eval()
    outs: list[np.ndarray] = []
    n = test_images.shape[0]
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = torch.from_numpy(test_images[i : i + batch_size]).to(device)
            if model_type == "fc_ae":
                recon = model(xb.view(xb.size(0), -1)).view(xb.size(0), 1, 28, 28)
            elif model_type == "conv_ae":
                recon = model(xb)
            elif model_type == "vae":
                assert isinstance(model, VariationalAutoencoder)
                recon, _, _, _ = model(xb.view(xb.size(0), -1), deterministic=deterministic_vae)
                recon = recon.view(xb.size(0), 1, 28, 28)
            else:
                raise ValueError(model_type)
            outs.append(recon.cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


def _measure_inference_latency(
    model_type: str,
    model_obj: Any,
    sample_batch: np.ndarray,
    sample_single: np.ndarray,
    warmup: int = 3,
    runs: int = 15,
) -> dict[str, float]:
    """Measure CPU inference latency for single image and 256-image batch."""
    if model_type == "pca":
        assert isinstance(model_obj, PCAReconstructor)
        b_flat = sample_batch.reshape(sample_batch.shape[0], 784)
        s_flat = sample_single.reshape(1, 784)
        for _ in range(warmup):
            _ = model_obj.reconstruct(b_flat)
            _ = model_obj.reconstruct(s_flat)
        b_times, s_times = [], []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model_obj.reconstruct(b_flat)
            b_times.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            _ = model_obj.reconstruct(s_flat)
            s_times.append((time.perf_counter() - t0) * 1000.0)
    else:
        model_obj.eval()
        xb = torch.from_numpy(
            sample_batch if model_type == "conv_ae" else sample_batch.reshape(sample_batch.shape[0], 784)
        )
        xs = torch.from_numpy(
            sample_single if model_type == "conv_ae" else sample_single.reshape(1, 784)
        )
        with torch.no_grad():
            for _ in range(warmup):
                _ = model_obj(xb)
                _ = model_obj(xs)
            b_times, s_times = [], []
            for _ in range(runs):
                t0 = time.perf_counter()
                _ = model_obj(xb)
                b_times.append((time.perf_counter() - t0) * 1000.0)
                t0 = time.perf_counter()
                _ = model_obj(xs)
                s_times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "single_image_ms": float(np.mean(s_times)),
        "batch_256_ms": float(np.mean(b_times)),
        "per_image_in_batch_ms": float(np.mean(b_times) / sample_batch.shape[0]),
    }


def _select_representative_indices(labels: np.ndarray, seed: int = 42) -> dict[int, int]:
    """Deterministically pick one fixed MNIST test index per digit class 0..9."""
    rng = np.random.default_rng(seed)
    selected: dict[int, int] = {}
    for d in range(10):
        candidates = np.where(labels == d)[0]
        # Pick a stable mid-list index so every model uses identical test digits
        selected[d] = int(candidates[min(5, len(candidates) - 1)])
    return selected


def _evaluate_identity_preservation(
    classifier: Any,
    orig_preds: np.ndarray,
    orig_confs: np.ndarray,
    true_labels: np.ndarray,
    recon_images: np.ndarray,
) -> dict[str, Any]:
    """Evaluate digit identity agreement on reconstructed images via independent classifier."""
    recon_preds, recon_confs = classify_digit_batch(classifier, recon_images[:, 0], device="cpu")
    agree = recon_preds == orig_preds
    acc_true = recon_preds == true_labels
    per_digit_agree = {
        str(d): float(np.mean(agree[true_labels == d])) for d in range(10)
    }
    return {
        "agreement_with_orig_pred": float(np.mean(agree)),
        "recon_accuracy_vs_true_label": float(np.mean(acc_true)),
        "mean_orig_confidence": float(np.mean(orig_confs)),
        "mean_recon_confidence": float(np.mean(recon_confs)),
        "per_digit_agreement": per_digit_agree,
    }


def _build_external_and_ood_inputs(out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create deterministic external handwritten-style digit images and OOD non-digit images."""
    out_dir.mkdir(parents=True, exist_ok=True)
    external_specs: list[dict[str, Any]] = []

    # Create external handwritten-like PNGs (varied backgrounds, stroke widths, slants, offsets)
    digit_drawings = {
        0: lambda d: d.ellipse((45, 25, 115, 130), outline=15, width=13),
        1: lambda d: (d.line([(72, 25), (90, 22), (82, 132)], fill=15, width=12), d.line([(62, 132), (105, 132)], fill=15, width=10)),
        2: lambda d: (d.arc((42, 22, 118, 82), start=190, end=20, fill=15, width=12), d.line([(114, 58), (44, 130), (118, 130)], fill=15, width=12)),
        5: lambda d: (d.line([(110, 26), (48, 26), (46, 72)], fill=15, width=12), d.arc((42, 66, 116, 132), start=250, end=140, fill=15, width=12)),
        7: lambda d: (d.line([(36, 28), (118, 28), (64, 134)], fill=15, width=12), d.line([(68, 82), (102, 82)], fill=15, width=9)),
        9: lambda d: (d.ellipse((46, 24, 110, 82), outline=15, width=12), d.line([(108, 48), (94, 134)], fill=15, width=12)),
    }
    for idx, (digit, fn) in enumerate(digit_drawings.items()):
        dark_on_light = (idx % 2 == 0)
        bg_val = 248 if dark_on_light else 12
        img = Image.new("L", (160, 160), color=bg_val)
        draw = ImageDraw.Draw(img)
        if dark_on_light:
            fn(draw)
        else:
            # Draw bright ink on dark background
            tmp = Image.new("L", (160, 160), color=255)
            fn(ImageDraw.Draw(tmp))
            arr = 255 - np.asarray(tmp, dtype=np.uint8)
            arr = np.maximum(arr, bg_val)
            img = Image.fromarray(arr, mode="L")
        path = out_dir / f"external_digit_{digit}.png"
        img.save(path)
        prep = preprocess_digit_image(img, invert_mode="auto")
        external_specs.append({
            "name": f"External Digit {digit}",
            "true_digit": digit,
            "polarity": prep.detected_polarity,
            "was_inverted": prep.was_inverted,
            "image_28x28": prep.image_28x28,
            "path": str(path),
        })

    # Create OOD non-digit inputs (already normalized 28x28)
    ood_specs: list[dict[str, Any]] = []
    # 1. Checkerboard
    chk = np.zeros((28, 28), dtype=np.float32)
    for r in range(4, 24):
        for c in range(4, 24):
            if ((r // 4) + (c // 4)) % 2 == 0:
                chk[r, c] = 1.0
    ood_specs.append({"name": "Checkerboard (OOD)", "image_28x28": chk})

    # 2. Horizontal stripes
    stripes = np.zeros((28, 28), dtype=np.float32)
    stripes[4:24:4, 4:24] = 1.0
    stripes[5:24:4, 4:24] = 1.0
    ood_specs.append({"name": "Horizontal Stripes (OOD)", "image_28x28": stripes})

    # 3. Filled square
    sq = np.zeros((28, 28), dtype=np.float32)
    sq[7:21, 7:21] = 1.0
    ood_specs.append({"name": "Solid Square (OOD)", "image_28x28": sq})

    # 4. Uniform Gaussian-clipped noise
    rng = np.random.default_rng(42)
    noise = np.clip(rng.normal(0.3, 0.25, size=(28, 28)), 0.0, 1.0).astype(np.float32)
    ood_specs.append({"name": "Random Noise (OOD)", "image_28x28": noise})

    return external_specs, ood_specs


def run_comprehensive_evaluation(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Evaluate all trained models on the untouched MNIST test set and generate all reports/figures."""
    cfg = load_config(config_path)
    paths = ProjectPaths()
    paths.ensure_all()

    seed = int(cfg["seed"])
    latent_dims = [int(d) for d in cfg["latent_dims"]]
    default_beta = float(cfg["models"]["vae"]["default_beta"])
    set_seed(seed)

    bundle = load_mnist_bundle(data_dir=paths.data, seed=seed, save_manifest=False)
    x_test = bundle.test.images  # [10000, 1, 28, 28]
    y_test = bundle.test.labels
    x_test_flat = bundle.test.flat

    clf, clf_payload = load_eval_classifier(paths.checkpoints, device="cpu")
    orig_preds, orig_confs = classify_digit_batch(clf, x_test[:, 0], device="cpu")
    clf_test_acc = float(np.mean(orig_preds == y_test))

    sample_batch = x_test[:256]
    sample_single = x_test[0:1]

    all_rows: list[dict[str, Any]] = []
    cached_recons: dict[tuple[str, int], np.ndarray] = {}
    cached_per_img_mse: dict[tuple[str, int], np.ndarray] = {}

    # 1. Evaluate all 4 model families x 4 latent dims
    for dim in latent_dims:
        print(f"Evaluating models for latent_dim={dim}...", flush=True)
        # PCA
        pca = load_pca_model(dim, paths.checkpoints)
        pca_recon_clip = pca.reconstruct(x_test, clip=True)
        pca_recon_raw = pca.reconstruct(x_test, clip=False)
        per_img = compute_per_image_metrics(x_test, pca_recon_clip)
        summary = summarize_metrics(per_img)
        raw_mse = float(np.mean((x_test - pca_recon_raw) ** 2))
        latency = _measure_inference_latency("pca", pca, sample_batch, sample_single)
        identity = _evaluate_identity_preservation(clf, orig_preds, orig_confs, y_test, pca_recon_clip)
        ckpt_bytes = get_file_size_bytes(paths.checkpoints / f"pca_z{dim}.npz")

        cached_recons[("pca", dim)] = pca_recon_clip
        cached_per_img_mse[("pca", dim)] = per_img["mse"]

        all_rows.append({
            "model_family": "PCA",
            "model_key": "pca",
            "latent_dim": dim,
            "compression_ratio": 784.0 / dim,
            "parameter_count": None,
            "checkpoint_size_bytes": ckpt_bytes,
            "metrics": summary,
            "per_digit_mse": {str(d): float(np.mean(per_img["mse"][y_test == d])) for d in range(10)},
            "identity": identity,
            "latency": latency,
            "extra": {
                "explained_variance_ratio": pca.total_explained_variance_ratio,
                "raw_unclipped_test_mse": raw_mse,
                "fit_time_sec": pca.fit_time_sec,
            },
        })

        # FC-AE & Conv-AE
        for mkey, label in (("fc_ae", "FC-AE"), ("conv_ae", "Conv-AE")):
            model, ckpt_meta = load_trained_neural_model(mkey, dim, checkpoints_dir=paths.checkpoints, device="cpu")
            recon = _batch_reconstruct_neural(model, mkey, x_test)
            per_img = compute_per_image_metrics(x_test, recon)
            summary = summarize_metrics(per_img)
            latency = _measure_inference_latency(mkey, model, sample_batch, sample_single)
            identity = _evaluate_identity_preservation(clf, orig_preds, orig_confs, y_test, recon)
            ckpt_bytes = get_file_size_bytes(paths.checkpoints / f"{mkey}_z{dim}_best.pt")

            cached_recons[(mkey, dim)] = recon
            cached_per_img_mse[(mkey, dim)] = per_img["mse"]

            all_rows.append({
                "model_family": label,
                "model_key": mkey,
                "latent_dim": dim,
                "compression_ratio": 784.0 / dim,
                "parameter_count": int(count_parameters(model)["total_parameters"]),
                "checkpoint_size_bytes": ckpt_bytes,
                "metrics": summary,
                "per_digit_mse": {str(d): float(np.mean(per_img["mse"][y_test == d])) for d in range(10)},
                "identity": identity,
                "latency": latency,
                "extra": {
                    "best_epoch": ckpt_meta.get("best_epoch"),
                    "epochs_ran": ckpt_meta.get("epochs_ran"),
                    "best_val_recon_mse": ckpt_meta.get("best_val_recon_mse"),
                },
            })

        # VAE (deterministic posterior mean + stochastic evaluation)
        vae_model, vae_meta = load_trained_neural_model(
            "vae", dim, beta=default_beta, checkpoints_dir=paths.checkpoints, device="cpu"
        )
        assert isinstance(vae_model, VariationalAutoencoder)
        recon_det = _batch_reconstruct_neural(vae_model, "vae", x_test, deterministic_vae=True)
        set_seed(seed)
        recon_stoch = _batch_reconstruct_neural(vae_model, "vae", x_test, deterministic_vae=False)
        stoch_mse = float(np.mean((x_test - recon_stoch) ** 2))

        # Compute test KL
        with torch.no_grad():
            mu_all, logvar_all = vae_model.encode(torch.from_numpy(x_test_flat))
            _, _, test_kl_t = compute_vae_loss(
                torch.from_numpy(recon_det.reshape(-1, 784)),
                torch.from_numpy(x_test_flat),
                mu_all,
                logvar_all,
                beta=default_beta,
            )
            test_kl = float(test_kl_t.item())

        per_img = compute_per_image_metrics(x_test, recon_det)
        summary = summarize_metrics(per_img)
        latency = _measure_inference_latency("vae", vae_model, sample_batch, sample_single)
        identity = _evaluate_identity_preservation(clf, orig_preds, orig_confs, y_test, recon_det)
        ckpt_bytes = get_file_size_bytes(paths.checkpoints / f"vae_z{dim}_beta{default_beta:g}_best.pt")

        cached_recons[("vae", dim)] = recon_det
        cached_per_img_mse[("vae", dim)] = per_img["mse"]

        all_rows.append({
            "model_family": "VAE",
            "model_key": "vae",
            "latent_dim": dim,
            "compression_ratio": 784.0 / dim,
            "parameter_count": int(count_parameters(vae_model)["total_parameters"]),
            "checkpoint_size_bytes": ckpt_bytes,
            "metrics": summary,
            "per_digit_mse": {str(d): float(np.mean(per_img["mse"][y_test == d])) for d in range(10)},
            "identity": identity,
            "latency": latency,
            "extra": {
                "beta": default_beta,
                "best_epoch": vae_meta.get("best_epoch"),
                "epochs_ran": vae_meta.get("epochs_ran"),
                "best_val_recon_mse": vae_meta.get("best_val_recon_mse"),
                "test_kl_nats": test_kl,
                "stochastic_test_mse": stoch_mse,
            },
        })

    # 2. Evaluate VAE beta ablation on test set (z=32)
    print("Evaluating VAE beta ablation and generating figures...", flush=True)
    beta_test_rows: list[dict[str, Any]] = []
    for beta in [float(b) for b in cfg["models"]["vae"]["beta_ablation"]]:
        vm, vmeta = load_trained_neural_model("vae", 32, beta=beta, checkpoints_dir=paths.checkpoints, device="cpu")
        assert isinstance(vm, VariationalAutoencoder)
        r_det = _batch_reconstruct_neural(vm, "vae", x_test, deterministic_vae=True)
        set_seed(seed)
        r_st = _batch_reconstruct_neural(vm, "vae", x_test, deterministic_vae=False)
        with torch.no_grad():
            mu_a, lv_a = vm.encode(torch.from_numpy(x_test_flat))
            _, _, kl_t = compute_vae_loss(
                torch.from_numpy(r_det.reshape(-1, 784)),
                torch.from_numpy(x_test_flat),
                mu_a,
                lv_a,
                beta=beta,
            )
        p_img = compute_per_image_metrics(x_test, r_det)
        s_img = summarize_metrics(p_img)
        ident = _evaluate_identity_preservation(clf, orig_preds, orig_confs, y_test, r_det)
        beta_test_rows.append({
            "beta": beta,
            "test_mse_det": s_img["mse"]["mean"],
            "test_mse_stoch": float(np.mean((x_test - r_st) ** 2)),
            "test_ssim": s_img["ssim"]["mean"],
            "test_psnr": s_img["psnr"]["mean"],
            "test_kl_nats": float(kl_t.item()),
            "identity_agreement": ident["agreement_with_orig_pred"],
            "best_epoch": vmeta.get("best_epoch"),
        })

    # 3. Generate required evaluation figures
    rep_indices = _select_representative_indices(y_test, seed=seed)
    _generate_all_figures(
        paths=paths,
        x_test=x_test,
        y_test=y_test,
        rep_indices=rep_indices,
        latent_dims=latent_dims,
        default_beta=default_beta,
        all_rows=all_rows,
        beta_test_rows=beta_test_rows,
        cached_recons=cached_recons,
        cached_per_img_mse=cached_per_img_mse,
        cfg=cfg,
    )

    # 4. Generalization testing (MNIST test vs External handwritten vs OOD)
    ext_specs, ood_specs = _build_external_and_ood_inputs(paths.comparisons / "external_inputs")
    gen_results = _evaluate_generalization(
        paths=paths,
        ext_specs=ext_specs,
        ood_specs=ood_specs,
        clf=clf,
        default_beta=default_beta,
        eval_dim=32,
    )

    eval_payload = {
        "dataset": "MNIST Official Test Set (10,000 untouched images)",
        "classifier_test_accuracy": clf_test_acc,
        "classifier_val_accuracy": clf_payload.get("best_val_accuracy"),
        "representative_test_indices": {str(k): v for k, v in rep_indices.items()},
        "models": all_rows,
        "vae_beta_ablation_z32": beta_test_rows,
        "generalization": gen_results,
    }
    with (paths.exp_results / "evaluation_results.json").open("w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2)

    return eval_payload


def _generate_all_figures(
    paths: ProjectPaths,
    x_test: np.ndarray,
    y_test: np.ndarray,
    rep_indices: dict[int, int],
    latent_dims: list[int],
    default_beta: float,
    all_rows: list[dict[str, Any]],
    beta_test_rows: list[dict[str, Any]],
    cached_recons: dict[tuple[str, int], np.ndarray],
    cached_per_img_mse: dict[tuple[str, int], np.ndarray],
    cfg: dict[str, Any],
) -> None:
    """Create all scientific plots and visual comparison grids."""
    # A. Side-by-side 10-digit grid at z=32
    idx_list = [rep_indices[d] for d in range(10)]
    models_order = [("orig", "Original"), ("fc_ae", "FC-AE-32"), ("conv_ae", "Conv-AE-32"), ("pca", "PCA-32"), ("vae", "VAE-32")]
    fig, axes = plt.subplots(len(models_order), 10, figsize=(13.5, 7.0))
    for r_i, (mkey, title) in enumerate(models_order):
        for c_i, tidx in enumerate(idx_list):
            img = x_test[tidx, 0] if mkey == "orig" else cached_recons[(mkey, 32)][tidx, 0]
            ax = axes[r_i, c_i]
            ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_i == 0:
                ax.set_title(f"Digit {c_i}", fontsize=9, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(title, fontsize=9, fontweight="bold")
    fig.suptitle("Untouched MNIST Test Reconstructions Across All Digit Classes (Latent Dim = 32)", fontsize=12, y=0.99)
    fig.tight_layout()
    fig.savefig(paths.comparisons / "test_reconstructions_z32.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # B. Error heatmaps on digits 0, 1, 2, 5, 7, 9 at z=32
    focus_digits = [0, 1, 2, 5, 7, 9]
    fig, axes = plt.subplots(5, len(focus_digits), figsize=(10.5, 8.2))
    hm_rows = [("orig", "Original"), ("fc_ae", "|Orig - FC-AE|"), ("conv_ae", "|Orig - Conv-AE|"), ("pca", "|Orig - PCA|"), ("vae", "|Orig - VAE|")]
    for r_i, (mkey, label) in enumerate(hm_rows):
        for c_i, dig in enumerate(focus_digits):
            tidx = rep_indices[dig]
            ax = axes[r_i, c_i]
            if mkey == "orig":
                ax.imshow(x_test[tidx, 0], cmap="gray", vmin=0.0, vmax=1.0)
            else:
                err = np.abs(x_test[tidx, 0] - cached_recons[(mkey, 32)][tidx, 0])
                ax.imshow(err, cmap="hot", vmin=0.0, vmax=0.7)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_i == 0:
                ax.set_title(f"Digit {dig}", fontsize=9, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(label, fontsize=8.5, fontweight="bold")
    fig.suptitle("Pixel-Wise Absolute Error Heatmaps (z = 32)", fontsize=12, y=0.99)
    fig.tight_layout()
    fig.savefig(paths.comparisons / "error_heatmaps_z32.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # C. Latent dimension progression for digit 7 and digit 2
    fig, axes = plt.subplots(4, 5, figsize=(8.5, 6.8))
    d7_idx = rep_indices[7]
    for r_i, (mkey, label) in enumerate([("fc_ae", "FC-AE"), ("conv_ae", "Conv-AE"), ("pca", "PCA"), ("vae", "VAE")]):
        axes[r_i, 0].imshow(x_test[d7_idx, 0], cmap="gray", vmin=0.0, vmax=1.0)
        axes[r_i, 0].set_ylabel(label, fontsize=9, fontweight="bold")
        if r_i == 0:
            axes[r_i, 0].set_title("Original", fontsize=9)
        axes[r_i, 0].set_xticks([]); axes[r_i, 0].set_yticks([])
        for c_i, dim in enumerate(latent_dims, start=1):
            ax = axes[r_i, c_i]
            ax.imshow(cached_recons[(mkey, dim)][d7_idx, 0], cmap="gray", vmin=0.0, vmax=1.0)
            if r_i == 0:
                ax.set_title(f"z = {dim}", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Latent Dimension Effect on Digit 7 Reconstruction", fontsize=11.5, y=0.99)
    fig.tight_layout()
    fig.savefig(paths.comparisons / "latent_dim_progression_digit7.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # D. Metrics comparison charts (MSE, PSNR, SSIM, Identity Agreement)
    colors = {"FC-AE": "#1f77b4", "Conv-AE": "#2ca02c", "PCA": "#8c564b", "VAE": "#d62728"}
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))
    metric_panels = [
        (axes[0, 0], lambda r: r["metrics"]["mse"]["mean"], "Test MSE (Lower is Better)"),
        (axes[0, 1], lambda r: r["metrics"]["psnr"]["mean"], "Test PSNR in dB (Higher is Better)"),
        (axes[1, 0], lambda r: r["metrics"]["ssim"]["mean"], "Test SSIM (Higher is Better)"),
        (axes[1, 1], lambda r: r["identity"]["agreement_with_orig_pred"] * 100.0, "Identity Agreement % (Higher is Better)"),
    ]
    for ax, getter, title in metric_panels:
        for fam in ("FC-AE", "Conv-AE", "PCA", "VAE"):
            sub = sorted([r for r in all_rows if r["model_family"] == fam], key=lambda r: r["latent_dim"])
            xs = [r["latent_dim"] for r in sub]
            ys = [getter(r) for r in sub]
            ax.plot(xs, ys, marker="o", linewidth=2.0, label=fam, color=colors[fam])
        ax.set_xticks(latent_dims)
        ax.set_xlabel("Latent Dimension")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Untouched MNIST Test Set Comparison (10,000 Images)", fontsize=13, y=0.99)
    fig.tight_layout()
    fig.savefig(paths.figures / "metrics_by_dimension.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # E. Training & validation curves
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))
    for ax, mkey, title in [
        (axes[0], "fc_ae", "FC-AE Val MSE Curves"),
        (axes[1], "conv_ae", "Conv-AE Val MSE Curves"),
        (axes[2], "vae", f"VAE (beta={default_beta:g}) Val Recon MSE"),
    ]:
        for dim in latent_dims:
            rname = f"vae_z{dim}_beta{default_beta:g}" if mkey == "vae" else f"{mkey}_z{dim}"
            hp = paths.exp_histories / f"{rname}_history.json"
            if hp.exists():
                with hp.open("r", encoding="utf-8") as f:
                    h = json.load(f)
                ax.plot(h["epochs"], h["val_recon_mse"], linewidth=1.8, label=f"Val z={dim}")
                ax.plot(h["epochs"], h["train_recon_mse"], linewidth=1.0, linestyle="--", alpha=0.6)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Recon MSE")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(paths.figures / "training_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # F. PCA explained variance curve
    pca_128 = load_pca_model(128, paths.checkpoints)
    assert pca_128.explained_variance_ratio_ is not None
    cum_var = np.cumsum(pca_128.explained_variance_ratio_) * 100.0
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.plot(np.arange(1, 129), cum_var, linewidth=2.2, color="#8c564b")
    for k in latent_dims:
        ax.scatter([k], [cum_var[k - 1]], zorder=5, color="#1f77b4")
        ax.annotate(f"{k}D: {cum_var[k-1]:.1f}%", (k, cum_var[k - 1]), textcoords="offset points", xytext=(4, -10), fontsize=8.5)
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.set_title("PCA Explained Variance on MNIST Training Split (55,000 Images)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(paths.figures / "pca_explained_variance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # G. VAE latent space visualization (2D PCA of posterior means mu on 2,000 test digits) & Prior samples
    vae_32, _ = load_trained_neural_model("vae", 32, beta=default_beta, checkpoints_dir=paths.checkpoints)
    assert isinstance(vae_32, VariationalAutoencoder)
    with torch.no_grad():
        mu_sub, _ = vae_32.encode(torch.from_numpy(x_test[:2500].reshape(2500, 784)))
    proj = SklearnPCA(n_components=2, random_state=42).fit_transform(mu_sub.numpy())
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    sc = ax.scatter(proj[:, 0], proj[:, 1], c=y_test[:2500], cmap="tab10", s=8, alpha=0.75)
    cbar = fig.colorbar(sc, ax=ax, ticks=range(10))
    cbar.set_label("Digit Class (Evaluation Label Only)")
    ax.set_title("VAE-32 Latent Space (2D PCA of Posterior Mean mu, 2,500 Test Digits)")
    ax.set_xlabel("PC 1 of mu")
    ax.set_ylabel("PC 2 of mu")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(paths.figures / "vae_latent_space.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Prior samples grid across dims
    fig, axes = plt.subplots(len(latent_dims), 8, figsize=(10.5, 5.5))
    for r_i, dim in enumerate(latent_dims):
        vm, _ = load_trained_neural_model("vae", dim, beta=default_beta, checkpoints_dir=paths.checkpoints)
        assert isinstance(vm, VariationalAutoencoder)
        samples = vm.sample_prior(n_samples=8, seed=42).squeeze(1).numpy()
        for c_i in range(8):
            axes[r_i, c_i].imshow(samples[c_i], cmap="gray", vmin=0.0, vmax=1.0)
            axes[r_i, c_i].set_xticks([]); axes[r_i, c_i].set_yticks([])
            if c_i == 0:
                axes[r_i, c_i].set_ylabel(f"VAE z={dim}", fontsize=9, fontweight="bold")
    fig.suptitle(f"VAE Prior Sampling z ~ N(0, I) (beta={default_beta:g})", fontsize=12, y=0.99)
    fig.tight_layout()
    fig.savefig(paths.figures / "vae_prior_samples.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # H. Beta ablation figure
    if beta_test_rows:
        fig, ax1 = plt.subplots(figsize=(7.5, 4.4))
        betas = [r["beta"] for r in beta_test_rows]
        mses = [r["test_mse_det"] for r in beta_test_rows]
        kls = [r["test_kl_nats"] for r in beta_test_rows]
        ax1.plot(betas, mses, marker="o", color="#d62728", linewidth=2.0, label="Det. Test MSE")
        ax1.set_xscale("log")
        ax1.set_xlabel("KL Weight (beta, log scale)")
        ax1.set_ylabel("Deterministic Test MSE", color="#d62728")
        ax2 = ax1.twinx()
        ax2.plot(betas, kls, marker="s", color="#1f77b4", linewidth=2.0, linestyle="--", label="Test KL (nats)")
        ax2.set_ylabel("KL Divergence (nats)", color="#1f77b4")
        ax1.set_title("VAE Regularization Trade-off (z = 32): MSE vs. KL Across beta")
        ax1.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(paths.figures / "vae_beta_ablation.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    # I. Best and worst reconstruction examples (Conv-AE-32 & FC-AE-32)
    fig, axes = plt.subplots(4, 5, figsize=(7.5, 6.2))
    for block_i, (mkey, label) in enumerate([("fc_ae", "FC-AE-32"), ("conv_ae", "Conv-AE-32")]):
        mses = cached_per_img_mse[(mkey, 32)]
        best_idx = np.argsort(mses)[:5]
        worst_idx = np.argsort(mses)[-5:][::-1]
        for c_i, idx in enumerate(best_idx):
            ax = axes[block_i * 2, c_i]
            ax.imshow(cached_recons[(mkey, 32)][idx, 0], cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"d={y_test[idx]} ({mses[idx]:.4f})", fontsize=7.5)
            ax.set_xticks([]); ax.set_yticks([])
            if c_i == 0:
                ax.set_ylabel(f"{label}\nBest", fontsize=8, fontweight="bold")
        for c_i, idx in enumerate(worst_idx):
            ax = axes[block_i * 2 + 1, c_i]
            ax.imshow(cached_recons[(mkey, 32)][idx, 0], cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"d={y_test[idx]} ({mses[idx]:.4f})", fontsize=7.5)
            ax.set_xticks([]); ax.set_yticks([])
            if c_i == 0:
                ax.set_ylabel(f"{label}\nWorst", fontsize=8, fontweight="bold")
    fig.suptitle("Best vs. Worst Test Reconstructions (z = 32)", fontsize=11.5, y=0.99)
    fig.tight_layout()
    fig.savefig(paths.figures / "best_worst_reconstructions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # J. Per-digit difficulty chart (z=32)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4))
    digits = np.arange(10)
    w = 0.2
    for offset_i, fam in enumerate(("FC-AE", "Conv-AE", "PCA", "VAE")):
        row = next(r for r in all_rows if r["model_family"] == fam and r["latent_dim"] == 32)
        d_mses = [row["per_digit_mse"][str(d)] for d in range(10)]
        d_agrees = [row["identity"]["per_digit_agreement"][str(d)] * 100.0 for d in range(10)]
        axes[0].bar(digits + (offset_i - 1.5) * w, d_mses, w, label=fam, color=colors[fam])
        axes[1].bar(digits + (offset_i - 1.5) * w, d_agrees, w, label=fam, color=colors[fam])
    axes[0].set_xticks(digits); axes[0].set_xlabel("Digit Class"); axes[0].set_ylabel("Mean Test MSE")
    axes[0].set_title("Per-Digit Reconstruction Error (z = 32)"); axes[0].legend(fontsize=8); axes[0].grid(True, axis="y", alpha=0.3)
    axes[1].set_xticks(digits); axes[1].set_xlabel("Digit Class"); axes[1].set_ylabel("Identity Agreement (%)")
    axes[1].set_title("Per-Digit Identity Preservation (z = 32)"); axes[1].legend(fontsize=8); axes[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(paths.figures / "per_digit_difficulty.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _evaluate_generalization(
    paths: ProjectPaths,
    ext_specs: list[dict[str, Any]],
    ood_specs: list[dict[str, Any]],
    clf: Any,
    default_beta: float,
    eval_dim: int = 32,
) -> dict[str, Any]:
    """Evaluate external handwritten digits and OOD non-digit images across all 4 model families."""
    models = {
        "FC-AE": ("fc_ae", load_trained_neural_model("fc_ae", eval_dim, checkpoints_dir=paths.checkpoints)[0]),
        "Conv-AE": ("conv_ae", load_trained_neural_model("conv_ae", eval_dim, checkpoints_dir=paths.checkpoints)[0]),
        "PCA": ("pca", load_pca_model(eval_dim, paths.checkpoints)),
        "VAE": ("vae", load_trained_neural_model("vae", eval_dim, beta=default_beta, checkpoints_dir=paths.checkpoints)[0]),
    }

    from src.inference.service import reconstruct_with_model

    def _run_group(specs: list[dict[str, Any]], is_ext: bool) -> tuple[list[dict[str, Any]], np.ndarray]:
        rows = []
        vis_grid = []
        for item in specs:
            img = item["image_28x28"]
            row_imgs = [img]
            per_model = {}
            for fam, (mtype, mobj) in models.items():
                res = reconstruct_with_model(mtype, mobj, img, deterministic_vae=True, classifier=clf)  # type: ignore[arg-type]
                row_imgs.append(res["reconstruction_28x28"])
                per_model[fam] = {
                    "mse": res["mse"],
                    "ssim": res["ssim"],
                    "psnr": res["psnr"],
                    "orig_pred": res["identity"]["orig_pred"],
                    "recon_pred": res["identity"]["recon_pred"],
                    "identity_preserved": res["identity"]["identity_preserved"],
                }
            vis_grid.append(row_imgs)
            entry = {"name": item["name"], "models": per_model}
            if is_ext:
                entry["true_digit"] = item["true_digit"]
                entry["polarity"] = item["polarity"]
                entry["was_inverted"] = item["was_inverted"]
            rows.append(entry)
        return rows, np.array(vis_grid)

    ext_rows, ext_imgs = _run_group(ext_specs, is_ext=True)
    ood_rows, ood_imgs = _run_group(ood_specs, is_ext=False)

    # Save generalization comparison visual
    total_rows = len(ext_specs) + len(ood_specs)
    fig, axes = plt.subplots(total_rows, 5, figsize=(8.8, total_rows * 1.55))
    col_titles = ["Preprocessed Input", "FC-AE-32", "Conv-AE-32", "PCA-32", "VAE-32"]
    combined_imgs = np.concatenate([ext_imgs, ood_imgs], axis=0)
    combined_names = [x["name"] for x in ext_specs] + [x["name"] for x in ood_specs]

    for r_i in range(total_rows):
        for c_i in range(5):
            ax = axes[r_i, c_i]
            ax.imshow(combined_imgs[r_i, c_i], cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([]); ax.set_yticks([])
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=9, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(combined_names[r_i], fontsize=8, fontweight="bold")
    fig.suptitle("Generalization Testing: External Digits vs. Out-of-Distribution Inputs (z = 32)", fontsize=11.5, y=0.995)
    fig.tight_layout()
    fig.savefig(paths.comparisons / "generalization_external_vs_ood.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {"external_digits": ext_rows, "ood_inputs": ood_rows}


if __name__ == "__main__":
    results = run_comprehensive_evaluation()
    print("Comprehensive evaluation complete. Models evaluated:", len(results["models"]))

