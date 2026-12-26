"""Cached loaders, plotting utilities, and metric tables shared across Streamlit pages."""

import json
from pathlib import Path
from typing import Any, Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.data.mnist_dataset import MNISTDatasetBundle, load_mnist_bundle
from src.inference.service import (
    generate_vae_prior_samples,
    load_eval_classifier,
    load_pca_model,
    load_trained_neural_model,
    reconstruct_with_model,
)
from src.utils.config import DEFAULT_CONFIG_PATH, ProjectPaths, load_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@st.cache_resource
def get_config() -> dict[str, Any]:
    return load_config(DEFAULT_CONFIG_PATH)


@st.cache_resource
def get_mnist_bundle() -> MNISTDatasetBundle:
    paths = ProjectPaths()
    return load_mnist_bundle(data_dir=paths.data, seed=42, download=False, save_manifest=False)


@st.cache_resource
def get_neural_model(model_type: Literal["fc_ae", "conv_ae", "vae"], latent_dim: int, beta: float = 0.001):
    return load_trained_neural_model(model_type, latent_dim, beta=beta, checkpoints_dir=ProjectPaths().checkpoints)


@st.cache_resource
def get_pca_model(latent_dim: int):
    return load_pca_model(latent_dim, checkpoints_dir=ProjectPaths().checkpoints)


@st.cache_resource
def get_eval_classifier():
    return load_eval_classifier(checkpoints_dir=ProjectPaths().checkpoints)


@st.cache_data
def load_json_artifact(rel_path: str) -> dict[str, Any] | None:
    path = PROJECT_ROOT / rel_path
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_single_28x28(img: np.ndarray, title: str = "", cmap: str = "gray") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(2.4, 2.4))
    ax.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    return fig


def plot_reconstruction_row(
    orig_img: np.ndarray,
    results: list[dict[str, Any]],
    show_error_maps: bool = True,
) -> plt.Figure:
    n_cols = 1 + len(results)
    n_rows = 2 if show_error_maps else 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.6 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    axes[0, 0].imshow(orig_img, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0, 0].set_title("Input (28x28)", fontsize=9.5, fontweight="bold")
    axes[0, 0].set_xticks([]); axes[0, 0].set_yticks([])
    if show_error_maps:
        axes[1, 0].axis("off")
        axes[1, 0].text(0.5, 0.5, "Absolute Error\n|Input - Recon|", ha="center", va="center", fontsize=8.5, color="#475569")

    for idx, res in enumerate(results, start=1):
        ax_top = axes[0, idx]
        ax_top.imshow(res["reconstruction_28x28"], cmap="gray", vmin=0.0, vmax=1.0)
        title = f"{res['display_name']}\nMSE: {res['mse']:.5f}"
        if res.get("identity"):
            id_info = res["identity"]
            title += f" | Pred: {id_info['recon_pred']}"
        ax_top.set_title(title, fontsize=8.5)
        ax_top.set_xticks([]); ax_top.set_yticks([])

        if show_error_maps:
            ax_bot = axes[1, idx]
            ax_bot.imshow(res["error_map_28x28"], cmap="hot", vmin=0.0, vmax=0.7)
            ax_bot.set_title(f"SSIM: {res['ssim']:.3f} | PSNR: {res['psnr']:.1f}dB", fontsize=8)
            ax_bot.set_xticks([]); ax_bot.set_yticks([])

    fig.tight_layout()
    return fig


def run_all_models_for_input(
    image_28x28: np.ndarray,
    latent_dim: int,
    selected_models: list[str],
    deterministic_vae: bool = True,
    vae_seed: int = 42,
    beta: float = 0.001,
) -> list[dict[str, Any]]:
    """Run selected models on a single 28x28 image with cached model loading."""
    try:
        clf, _ = get_eval_classifier()
    except FileNotFoundError:
        clf = None

    outputs: list[dict[str, Any]] = []
    mapping = {
        "FC-AE": ("fc_ae", f"FC-AE ({latent_dim}D)"),
        "Conv-AE": ("conv_ae", f"Conv-AE ({latent_dim}D)"),
        "PCA": ("pca", f"PCA ({latent_dim}D)"),
        "VAE": ("vae", f"VAE ({latent_dim}D)"),
    }
    for name in selected_models:
        mtype, disp = mapping[name]
        if mtype == "pca":
            mobj = get_pca_model(latent_dim)
        elif mtype == "vae":
            mobj, _ = get_neural_model("vae", latent_dim, beta=beta)
        else:
            mobj, _ = get_neural_model(mtype, latent_dim)  # type: ignore[arg-type]

        res = reconstruct_with_model(
            model_type=mtype,  # type: ignore[arg-type]
            model_obj=mobj,
            image_28x28=image_28x28,
            deterministic_vae=deterministic_vae,
            seed=vae_seed,
            device="cpu",
            classifier=clf,
        )
        res["display_name"] = disp
        outputs.append(res)
    return outputs

