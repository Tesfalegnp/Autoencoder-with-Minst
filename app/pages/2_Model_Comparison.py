"""Page 2: Side-by-Side Model Comparison Across Identical Inputs."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

st.set_page_config(page_title="Model Comparison", layout="wide")

from app.components.env_check import ensure_runtime_dependencies

ensure_runtime_dependencies()

import numpy as np
import pandas as pd

from app.components.shared import (
    get_config,
    get_mnist_bundle,
    plot_reconstruction_row,
    run_all_models_for_input,
)

st.title("Page 2: Model Comparison on Identical Test Digits")
st.markdown(
    "Compare **FC-AE**, **Conv-AE**, **Linear PCA**, and **VAE** on the exact same untouched MNIST test digit."
)

cfg = get_config()
default_beta = float(cfg["models"]["vae"]["default_beta"])
bundle = get_mnist_bundle()

c1, c2, c3 = st.columns(3)
with c1:
    digit_cls = st.selectbox("Digit Class (0–9)", options=list(range(10)), index=7)
with c2:
    class_indices = np.where(bundle.test.labels == digit_cls)[0]
    offset = st.slider("Example within Class", min_value=0, max_value=min(50, len(class_indices) - 1), value=5)
    test_idx = int(class_indices[offset])
with c3:
    latent_dim = st.selectbox("Latent Dimension", options=[16, 32, 64, 128], index=1)

models_sel = st.multiselect(
    "Select Models to Compare",
    options=["FC-AE", "Conv-AE", "PCA", "VAE"],
    default=["FC-AE", "Conv-AE", "PCA", "VAE"],
)

img = bundle.test.images[test_idx, 0]
st.caption(f"Comparing models on untouched MNIST test index `{test_idx}` (True digit: `{digit_cls}`).")

if models_sel:
    try:
        results = run_all_models_for_input(
            image_28x28=img,
            latent_dim=latent_dim,
            selected_models=models_sel,
            deterministic_vae=True,
            beta=default_beta,
        )
        fig = plot_reconstruction_row(img, results, show_error_maps=True)
        st.pyplot(fig, use_container_width=True)

        table_rows = []
        for r in results:
            ident = r.get("identity") or {}
            table_rows.append({
                "Model": r["display_name"],
                "MSE": r["mse"],
                "MAE": r["mae"],
                "PSNR (dB)": r["psnr"],
                "SSIM": r["ssim"],
                "Inference (ms)": r["latency_ms"],
                "Orig Clf Pred": ident.get("orig_pred"),
                "Recon Clf Pred": ident.get("recon_pred"),
                "Identity Match": ident.get("identity_preserved"),
            })
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        # Also show latent progression for a single selected family
        st.markdown("### Latent Dimension Progression for Selected Model Family")
        fam = st.selectbox("Model Family for 16D -> 128D Progression", options=["FC-AE", "Conv-AE", "PCA", "VAE"], index=1)
        prog_results = []
        for d in [16, 32, 64, 128]:
            res_d = run_all_models_for_input(img, d, [fam], deterministic_vae=True, beta=default_beta)[0]
            res_d["display_name"] = f"{fam} ({d}D)"
            prog_results.append(res_d)
        fig_prog = plot_reconstruction_row(img, prog_results, show_error_maps=True)
        st.pyplot(fig_prog, use_container_width=True)
    except FileNotFoundError as exc:
        st.error(str(exc))

