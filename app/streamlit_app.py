"""Main entry point for the Advanced MNIST Representation Learning Streamlit App."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

st.set_page_config(
    page_title="MNIST Representation Learning | AE vs Conv-AE vs PCA vs VAE",
    page_icon="🔢",
    layout="wide",
)

from app.components.env_check import ensure_runtime_dependencies

ensure_runtime_dependencies()

from app.components.shared import get_config, load_json_artifact


def main() -> None:
    st.title("Advanced MNIST Representation Learning")
    st.subheader("Autoencoder vs. Convolutional Autoencoder vs. Linear PCA vs. Variational Autoencoder")

    st.markdown(
        """
        Welcome to the interactive research demonstration extending the $8 \\times 8$ digits study to **MNIST ($28 \\times 28$, 70,000 images)**.
        All models are trained offline on `55,000` training images (`5,000` validation / `10,000` untouched test) and loaded directly from saved checkpoints—**no silent retraining occurs in the UI**.
        """
    )

    cfg = get_config()
    eval_data = load_json_artifact("experiments/results/evaluation_results.json")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dataset Resolution", "28 x 28 (784-D)", "12.25x vs 8x8")
    col2.metric("Partitions", "55k / 5k / 10k", "Zero test leakage")
    col3.metric("Latent Dimensions", "16, 32, 64, 128", "4 bottlenecks")
    if eval_data:
        best_row = min(eval_data["models"], key=lambda r: r["metrics"]["mse"]["mean"])
        col4.metric(
            "Lowest Test MSE",
            f"{best_row['metrics']['mse']['mean']:.5f}",
            f"{best_row['model_family']} ({best_row['latent_dim']}D)",
        )
    else:
        col4.metric("Model Families", "4 Paradigms", "FC-AE, Conv-AE, PCA, VAE")

    st.markdown("---")
    st.markdown(
        """
        ### Navigation Guide (Use Left Sidebar Pages)
        1. **Reconstruction Studio:** Draw a digit on the interactive canvas or upload a PNG/JPG/JPEG image, inspect the automated $28 \\times 28$ preprocessing, and reconstruct across models.
        2. **Model Comparison:** Compare `FC-AE`, `Conv-AE`, `PCA`, and `VAE` side-by-side on identical untouched MNIST test digits with pixel error heatmaps and identity preservation scores.
        3. **Dataset Explorer:** Browse MNIST classes, inspect train/val/test partitions, pixel distributions, and preprocessing transformations.
        4. **Experiment Dashboard:** Explore training/validation curves, latent scaling, parameter & latency trade-offs, $\\beta$-VAE ablation, and the blurry-reconstruction investigation.
        5. **VAE Generation Studio:** Sample novel digits from the prior $z \\sim \\mathcal{N}(0, I)$, explore latent dimensions, and contrast prior generation against posterior reconstruction.
        """
    )


if __name__ == "__main__":
    main()

