"""Page 5: VAE Generation Studio (Prior Sampling vs. Posterior Reconstruction)."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

st.set_page_config(page_title="VAE Generation Studio", layout="wide")

from app.components.env_check import ensure_runtime_dependencies

ensure_runtime_dependencies()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from app.components.shared import (
    get_config,
    get_eval_classifier,
    get_mnist_bundle,
    get_neural_model,
)
from src.inference.service import (
    classify_digit_batch,
    generate_vae_prior_samples,
    reconstruct_with_model,
)

st.title("Page 5: VAE Generation Studio")
st.markdown(
    "Explore **probabilistic generative modeling** with the trained Variational Autoencoders. "
    "This page strictly separates **Novel Prior Generation** ($z \\sim \\mathcal{N}(0, I)$) from "
    "**Posterior Reconstruction** ($q(z \\mid x)$)."
)

cfg = get_config()
default_beta = float(cfg["models"]["vae"]["default_beta"])

with st.sidebar:
    st.header("VAE Studio Settings")
    latent_dim = st.selectbox("VAE Latent Dimension", options=[16, 32, 64, 128], index=1)
    n_samples = st.slider("Number of Prior Samples", min_value=4, max_value=36, value=16, step=4)
    prior_seed = st.number_input("Prior Sampling Seed", min_value=0, max_value=99999, value=42, step=1)

tab_prior, tab_interp = st.tabs(["1. Prior Generation z ~ N(0, I)", "2. Posterior Reconstruction vs. Latent Interpolation"])

with tab_prior:
    st.info(
        "**Prior Generation:** Samples random vectors $z \\sim \\mathcal{N}(0, I)$ without any input image "
        "and passes them through the VAE decoder to synthesize novel digit-like images."
    )
    try:
        vae_model, vae_meta = get_neural_model("vae", latent_dim, beta=default_beta)
        samples = generate_vae_prior_samples(vae_model, n_samples=int(n_samples), seed=int(prior_seed))
        try:
            clf, _ = get_eval_classifier()
            preds, confs = classify_digit_batch(clf, samples)
        except FileNotFoundError:
            preds, confs = None, None

        cols_grid = min(6, int(n_samples))
        rows_grid = int(np.ceil(int(n_samples) / cols_grid))
        fig, axes = plt.subplots(rows_grid, cols_grid, figsize=(cols_grid * 1.7, rows_grid * 1.9))
        axes_flat = np.array(axes).ravel()
        for i in range(len(axes_flat)):
            ax = axes_flat[i]
            if i < int(n_samples):
                ax.imshow(samples[i], cmap="gray", vmin=0.0, vmax=1.0)
                if preds is not None:
                    ax.set_title(f"Clf: {preds[i]} ({confs[i]*100:.0f}%)", fontsize=8)
            else:
                ax.axis("off")
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"Prior-Generated Digits (VAE-{latent_dim}D, beta={default_beta:g}, seed={prior_seed})", fontsize=11)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
    except FileNotFoundError as exc:
        st.error(str(exc))

with tab_interp:
    st.info(
        "**Posterior Reconstruction vs. Latent Interpolation:** Encodes two real MNIST test digits into their "
        "posterior means $\\mu_A, \\mu_B$, shows their deterministic reconstructions alongside stochastic samples, "
        "and linearly interpolates $(1 - \\alpha)\\mu_A + \\alpha\\mu_B$ across the continuous VAE latent manifold."
    )
    bundle = get_mnist_bundle()
    col1, col2 = st.columns(2)
    with col1:
        idx_a = st.number_input("Test Image A Index", min_value=0, max_value=bundle.test.n_samples - 1, value=0, step=1)
    with col2:
        idx_b = st.number_input("Test Image B Index", min_value=0, max_value=bundle.test.n_samples - 1, value=1, step=1)

    try:
        vae_model, _ = get_neural_model("vae", latent_dim, beta=default_beta)
        img_a = bundle.test.images[int(idx_a), 0]
        img_b = bundle.test.images[int(idx_b), 0]

        det_a = reconstruct_with_model("vae", vae_model, img_a, deterministic_vae=True)
        sto_a = reconstruct_with_model("vae", vae_model, img_a, deterministic_vae=False, seed=int(prior_seed))

        c_a, c_b, c_c = st.columns(3)
        for col, im, cap in [
            (c_a, img_a, f"Original Test #{idx_a} (Label {bundle.test.labels[int(idx_a)]})"),
            (c_b, det_a["reconstruction_28x28"], f"Posterior Mean Recon (MSE: {det_a['mse']:.5f})"),
            (c_c, sto_a["reconstruction_28x28"], f"Stochastic Recon (MSE: {sto_a['mse']:.5f})"),
        ]:
            with col:
                f_s, a_s = plt.subplots(figsize=(2.4, 2.4))
                a_s.imshow(im, cmap="gray", vmin=0.0, vmax=1.0)
                a_s.set_title(cap, fontsize=8.5)
                a_s.set_xticks([]); a_s.set_yticks([])
                f_s.tight_layout()
                st.pyplot(f_s, use_container_width=False)

        with torch.no_grad():
            mu_a, _ = vae_model.encode(torch.from_numpy(img_a.reshape(1, 784)))
            mu_b, _ = vae_model.encode(torch.from_numpy(img_b.reshape(1, 784)))
            alphas = np.linspace(0.0, 1.0, 9)
            z_interp = torch.cat([(1.0 - float(a)) * mu_a + float(a) * mu_b for a in alphas], dim=0)
            decoded = vae_model.decode(z_interp).view(9, 28, 28).numpy()

        fig_in, axes_in = plt.subplots(1, 9, figsize=(12.0, 1.8))
        for i, a in enumerate(alphas):
            axes_in[i].imshow(decoded[i], cmap="gray", vmin=0.0, vmax=1.0)
            axes_in[i].set_title(f"a={a:.2f}", fontsize=8)
            axes_in[i].set_xticks([]); axes_in[i].set_yticks([])
        fig_in.suptitle("Latent Space Interpolation Between Digit A and Digit B", fontsize=10.5)
        fig_in.tight_layout()
        st.pyplot(fig_in, use_container_width=True)
    except FileNotFoundError as exc:
        st.error(str(exc))

