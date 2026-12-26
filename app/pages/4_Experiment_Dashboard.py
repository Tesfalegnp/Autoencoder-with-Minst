"""Page 4: Training Curves, Test Metrics, Efficiency, and Blur Analysis Dashboard."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

st.set_page_config(page_title="Experiment Dashboard", layout="wide")

from app.components.env_check import ensure_runtime_dependencies

ensure_runtime_dependencies()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from app.components.shared import PROJECT_ROOT as ROOT, get_config, load_json_artifact

st.title("Page 4: Training & Experiment Dashboard")
st.markdown(
    "Explore actual saved training histories, untouched 10,000-image MNIST test metrics, "
    "efficiency trade-offs, $\\beta$-VAE ablations, and the blurry-reconstruction investigation."
)

cfg = get_config()
default_beta = float(cfg["models"]["vae"]["default_beta"])
eval_data = load_json_artifact("experiments/results/evaluation_results.json")
blur_data = load_json_artifact("experiments/results/blur_analysis.json")

if eval_data is None:
    st.warning("Evaluation results not generated yet. Run `python -m src.evaluation.evaluate_all` first.")
else:
    clf_acc = eval_data.get("classifier_test_accuracy", 0.0)
    st.info(
        f"Independent Evaluation Classifier Test Accuracy: **{clf_acc*100:.2f}%** "
        "(used solely to measure digit identity agreement, never for training or selecting reconstruction models)."
    )

    rows = []
    for r in eval_data["models"]:
        m = r["metrics"]
        ident = r["identity"]
        lat = r["latency"]
        rows.append({
            "Model": r["model_family"],
            "Latent Dim": r["latent_dim"],
            "Ratio": f"{r['compression_ratio']:.1f}:1",
            "Test MSE": round(m["mse"]["mean"], 6),
            "Test MAE": round(m["mae"]["mean"], 6),
            "PSNR (dB)": round(m["psnr"]["mean"], 2),
            "SSIM": round(m["ssim"]["mean"], 4),
            "Identity Agree %": round(ident["agreement_with_orig_pred"] * 100.0, 2),
            "Params": r["parameter_count"] if r["parameter_count"] is not None else "Analytical",
            "Ckpt (KB)": round(r["checkpoint_size_bytes"] / 1024.0, 1),
            "Single Inf (ms)": round(lat["single_image_ms"], 3),
            "Best Epoch": r["extra"].get("best_epoch", "-"),
        })
    df = pd.DataFrame(rows)
    st.markdown("### Untouched MNIST Test Set Results (All 16 Configurations)")
    st.dataframe(df, use_container_width=True, hide_index=True)

st.markdown("### Saved Training & Validation Curves")
model_fam = st.selectbox("Select Neural Family", options=["fc_ae", "conv_ae", "vae"], index=0)
fig_c, ax_c = plt.subplots(figsize=(8.5, 4.2))
found_any = False
for dim in [16, 32, 64, 128]:
    rname = f"vae_z{dim}_beta{default_beta:g}" if model_fam == "vae" else f"{model_fam}_z{dim}"
    hist = load_json_artifact(f"experiments/histories/{rname}_history.json")
    if hist is not None:
        found_any = True
        ax_c.plot(hist["epochs"], hist["val_recon_mse"], linewidth=2.0, label=f"Val z={dim} (best ep {hist['best_epoch']})")
        ax_c.plot(hist["epochs"], hist["train_recon_mse"], linewidth=1.0, linestyle="--", alpha=0.6)
if found_any:
    ax_c.set_xlabel("Epoch")
    ax_c.set_ylabel("Reconstruction MSE")
    ax_c.set_title(f"{model_fam.upper()} Training (dashed) vs. Validation (solid) Recon MSE")
    ax_c.legend(fontsize=8.5)
    ax_c.grid(True, alpha=0.3)
    st.pyplot(fig_c, use_container_width=True)
else:
    st.info("No saved training histories found for this model family yet.")

st.markdown("### Key Research Figures")
fig_candidates = [
    ("Metrics vs. Latent Dimension", "outputs/figures/metrics_by_dimension.png"),
    ("PCA Explained Variance", "outputs/figures/pca_explained_variance.png"),
    ("Per-Digit Reconstruction Difficulty", "outputs/figures/per_digit_difficulty.png"),
    ("VAE Beta Ablation", "outputs/figures/vae_beta_ablation.png"),
    ("Blurry Reconstruction Ablation", "outputs/figures/blur_ablation_analysis.png"),
]
cols = st.columns(2)
col_idx = 0
for title, rel in fig_candidates:
    p = ROOT / rel
    if p.exists():
        with cols[col_idx % 2]:
            st.image(str(p), caption=title, use_container_width=True)
        col_idx += 1

if blur_data is not None:
    st.markdown("### Blurry Reconstruction Investigation Data")
    st.json(blur_data["resolution_and_size_ablation_8x8_z16"])

