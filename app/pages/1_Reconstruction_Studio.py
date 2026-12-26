"""Page 1: Interactive Reconstruction Studio (Canvas Drawing, Upload, and Test Digits)."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

st.set_page_config(page_title="Reconstruction Studio", layout="wide")

from app.components.env_check import ensure_runtime_dependencies

ensure_runtime_dependencies()

import numpy as np
import pandas as pd

from app.components.digit_canvas import render_digit_canvas
from app.components.shared import (
    get_config,
    get_mnist_bundle,
    plot_reconstruction_row,
    plot_single_28x28,
    run_all_models_for_input,
)
from src.preprocessing.image_pipeline import (
    EmptyDigitImageError,
    load_image_from_source,
    preprocess_digit_image,
)

st.title("Page 1: Interactive Reconstruction Studio")
st.markdown(
    "Draw a handwritten digit, upload an image (PNG/JPG/JPEG), or select an untouched MNIST test digit. "
    "View the preprocessed $28 \\times 28$ input and compare reconstructions and digit identity preservation."
)

cfg = get_config()
default_beta = float(cfg["models"]["vae"]["default_beta"])

with st.sidebar:
    st.header("Reconstruction Controls")
    latent_dim = st.selectbox("Latent Dimension", options=[16, 32, 64, 128], index=1)
    selected_models = st.multiselect(
        "Models to Run",
        options=["FC-AE", "Conv-AE", "PCA", "VAE"],
        default=["FC-AE", "Conv-AE", "PCA", "VAE"],
    )
    vae_mode = st.radio(
        "VAE Inference Mode",
        options=["Posterior Mean (Deterministic)", "Stochastic Sample (z = mu + sigma*eps)"],
        index=0,
    )
    vae_seed = st.number_input("VAE Sample Seed", min_value=0, max_value=9999, value=42, step=1)
    invert_mode = st.selectbox(
        "Polarity Handling (Uploads/Canvas)",
        options=["auto", "invert", "keep"],
        index=0,
        help="auto detects dark-on-light vs light-on-dark borders and normalizes to bright ink on dark canvas.",
    )

input_mode = st.radio(
    "Input Source",
    options=["Draw Digit (Canvas)", "Upload Image (PNG / JPG / JPEG)", "MNIST Test Sample"],
    horizontal=True,
)

orig_pil = None
prep_info = None
input_28x28 = None
true_label = None

if input_mode == "Draw Digit (Canvas)":
    col_draw, col_hint = st.columns([1.2, 1.8])
    with col_draw:
        drawn_pil = render_digit_canvas(key="studio_canvas")
        if drawn_pil is not None:
            st.session_state["last_drawn_pil"] = drawn_pil
    with col_hint:
        st.info(
            "Draw a single digit (0–9) using the mouse or touch screen, then click **Reconstruct Drawing**. "
            "The drawing is automatically cropped, aspect-preserved into a 20×20 box, and center-of-mass aligned onto a 28×28 canvas."
        )
    active_drawn = st.session_state.get("last_drawn_pil")
    if active_drawn is not None:
        try:
            orig_pil = active_drawn
            prep_info = preprocess_digit_image(active_drawn, invert_mode=invert_mode)  # type: ignore[arg-type]
            input_28x28 = prep_info.image_28x28
        except EmptyDigitImageError as exc:
            st.warning(str(exc))

elif input_mode == "Upload Image (PNG / JPG / JPEG)":
    uploaded = st.file_uploader("Upload a handwritten digit image", type=["png", "jpg", "jpeg"])
    if uploaded is not None:
        try:
            orig_pil = load_image_from_source(uploaded)
            prep_info = preprocess_digit_image(orig_pil, invert_mode=invert_mode)  # type: ignore[arg-type]
            input_28x28 = prep_info.image_28x28
        except (EmptyDigitImageError, ValueError) as exc:
            st.error(f"Preprocessing error: {exc}")
    else:
        st.info("Upload a PNG, JPG, or JPEG image of a handwritten digit to begin.")

else:
    bundle = get_mnist_bundle()
    col_a, col_b = st.columns(2)
    with col_a:
        digit_filter = st.selectbox("Filter by True Digit Class", options=["All"] + list(range(10)), index=8)
    if digit_filter == "All":
        candidate_indices = list(range(bundle.test.n_samples))
    else:
        candidate_indices = np.where(bundle.test.labels == int(digit_filter))[0].tolist()
    with col_b:
        chosen_idx = st.selectbox("Select Test Sample Index", options=candidate_indices[:100], index=0)
    input_28x28 = bundle.test.images[chosen_idx, 0]
    true_label = int(bundle.test.labels[chosen_idx])

if input_28x28 is not None:
    st.markdown("### Preprocessed Input Preview")
    p_cols = st.columns([1, 1, 2])
    with p_cols[0]:
        if orig_pil is not None:
            st.image(orig_pil, caption="Original Input", width=180)
        else:
            st.markdown(f"**MNIST Test Sample** (True Label: `{true_label}`)")
            st.caption("Already normalized to 28×28 float32 [0, 1].")
    with p_cols[1]:
        fig_in = plot_single_28x28(input_28x28, title="Preprocessed 28x28")
        st.pyplot(fig_in, use_container_width=False)
    with p_cols[2]:
        if prep_info is not None:
            st.markdown(
                f"- **Detected Polarity:** `{prep_info.detected_polarity}`\n"
                f"- **Inverted to MNIST Convention:** `{prep_info.was_inverted}`\n"
                f"- **Foreground BBox:** `{prep_info.bbox}`\n"
                f"- **Center of Mass (28×28):** `({prep_info.center_of_mass[0]:.1f}, {prep_info.center_of_mass[1]:.1f})`"
            )

    if not selected_models:
        st.warning("Select at least one model in the sidebar.")
    else:
        try:
            results = run_all_models_for_input(
                image_28x28=input_28x28,
                latent_dim=latent_dim,
                selected_models=selected_models,
                deterministic_vae=vae_mode.startswith("Posterior Mean"),
                vae_seed=int(vae_seed),
                beta=default_beta,
            )
            st.markdown("### Reconstructions & Error Heatmaps")
            fig_cmp = plot_reconstruction_row(input_28x28, results, show_error_maps=True)
            st.pyplot(fig_cmp, use_container_width=True)

            rows = []
            for r in results:
                ident = r.get("identity") or {}
                rows.append({
                    "Model": r["display_name"],
                    "MSE": round(r["mse"], 6),
                    "MAE": round(r["mae"], 6),
                    "PSNR (dB)": round(r["psnr"], 2),
                    "SSIM": round(r["ssim"], 4),
                    "Latency (ms)": round(r["latency_ms"], 3),
                    "Orig Pred (Conf)": f"{ident.get('orig_pred', '-')} ({ident.get('orig_conf', 0)*100:.1f}%)" if ident else "-",
                    "Recon Pred (Conf)": f"{ident.get('recon_pred', '-')} ({ident.get('recon_conf', 0)*100:.1f}%)" if ident else "-",
                    "Identity Preserved": "Yes" if ident.get("identity_preserved") else ("No" if ident else "-"),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.caption(
                "Note: Classifier prediction agreement is an independent semantic check (not proof of pixel-perfect reconstruction). "
                "Reconstruction models never use digit labels during training or inference."
            )
        except FileNotFoundError as exc:
            st.error(str(exc))

