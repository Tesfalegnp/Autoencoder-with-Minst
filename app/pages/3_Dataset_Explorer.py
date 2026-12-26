"""Page 3: MNIST Dataset Explorer and Preprocessing Inspector."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

st.set_page_config(page_title="Dataset Explorer", layout="wide")

from app.components.env_check import ensure_runtime_dependencies

ensure_runtime_dependencies()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from app.components.shared import get_mnist_bundle, load_json_artifact
from src.preprocessing.image_pipeline import preprocess_digit_image

st.title("Page 3: MNIST Dataset Explorer")
st.markdown(
    "Inspect the official **MNIST** dataset (`55,000` train / `5,000` validation / `10,000` untouched test), "
    "class distributions, pixel intensity histograms, and the reusable preprocessing pipeline."
)

bundle = get_mnist_bundle()
manifest = load_json_artifact("data/split_manifest.json")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Train Partition", f"{bundle.train.n_samples:,}")
c2.metric("Validation Partition", f"{bundle.validation.n_samples:,}")
c3.metric("Official Test Partition", f"{bundle.test.n_samples:,}")
c4.metric("Image Dimensions", "28 x 28 (784 px)")

st.markdown("### Sample Digits by Class")
split_name = st.radio("Select Partition", options=["train", "validation", "test"], horizontal=True)
split_obj = getattr(bundle, split_name)
n_per_class = st.slider("Samples per Digit Class", min_value=3, max_value=10, value=6)

fig, axes = plt.subplots(10, n_per_class, figsize=(n_per_class * 1.1, 10.5))
for digit in range(10):
    idxs = np.where(split_obj.labels == digit)[0][:n_per_class]
    for col_i, idx in enumerate(idxs):
        ax = axes[digit, col_i]
        ax.imshow(split_obj.images[idx, 0], cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_xticks([]); ax.set_yticks([])
        if col_i == 0:
            ax.set_ylabel(f"Class {digit}", fontsize=8.5, fontweight="bold")
fig.tight_layout()
st.pyplot(fig, use_container_width=False)

st.markdown("### Partition Class Balance & Pixel Intensity Distribution")
col_left, col_right = st.columns(2)
with col_left:
    counts_df = pd.DataFrame({
        "Digit": list(range(10)),
        "Train (55k)": [int((bundle.train.labels == d).sum()) for d in range(10)],
        "Validation (5k)": [int((bundle.validation.labels == d).sum()) for d in range(10)],
        "Test (10k)": [int((bundle.test.labels == d).sum()) for d in range(10)],
    })
    st.dataframe(counts_df, use_container_width=True, hide_index=True)

with col_right:
    fig_h, ax_h = plt.subplots(figsize=(6.0, 3.8))
    ax_h.hist(split_obj.images[:3000].ravel(), bins=30, color="#1f77b4", edgecolor="white", log=True)
    ax_h.set_xlabel("Normalized Pixel Intensity [0, 1]")
    ax_h.set_ylabel("Count (log scale)")
    ax_h.set_title(f"{split_name.title()} Split Pixel Histogram (3,000-Image Sample)")
    ax_h.grid(True, alpha=0.3)
    fig_h.tight_layout()
    st.pyplot(fig_h, use_container_width=True)

st.markdown("### Preprocessing Pipeline Demonstration")
st.markdown(
    "External images go through: `Grayscale -> Auto Polarity Detection -> Background Suppression -> "
    "Tight Foreground Crop -> 20x20 Aspect-Preserving Resize -> Center-of-Mass 28x28 Alignment -> [0, 1] Normalization`."
)
demo_polarity = st.radio("Synthetic Demo Input Style", options=["Dark Ink on Light Paper", "Light Ink on Dark Canvas"], horizontal=True)
demo_img = Image.new("L", (160, 160), color=245 if demo_polarity.startswith("Dark") else 15)
draw = ImageDraw.Draw(demo_img)
ink = 20 if demo_polarity.startswith("Dark") else 240
# Off-center '5'
draw.line([(115, 35), (55, 35), (52, 78)], fill=ink, width=12)
draw.arc((48, 72, 120, 138), start=250, end=140, fill=ink, width=12)

prep = preprocess_digit_image(demo_img, invert_mode="auto")
p1, p2, p3 = st.columns([1, 1, 1.5])
with p1:
    st.image(demo_img, caption="Raw Off-Center Input (160x160)", width=180)
with p2:
    fig_p, ax_p = plt.subplots(figsize=(2.4, 2.4))
    ax_p.imshow(prep.image_28x28, cmap="gray", vmin=0.0, vmax=1.0)
    ax_p.set_title("Centered 28x28 Output", fontsize=9)
    ax_p.set_xticks([]); ax_p.set_yticks([])
    fig_p.tight_layout()
    st.pyplot(fig_p, use_container_width=False)
with p3:
    st.json({
        "detected_polarity": prep.detected_polarity,
        "was_inverted": prep.was_inverted,
        "foreground_bbox": list(prep.bbox),
        "center_of_mass": [round(prep.center_of_mass[0], 2), round(prep.center_of_mass[1], 2)],
        "output_range": [float(prep.image_28x28.min()), float(prep.image_28x28.max())],
    })

