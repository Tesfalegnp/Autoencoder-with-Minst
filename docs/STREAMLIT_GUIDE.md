# Streamlit Application User Guide

## 1. Overview & Operational Principles

The interactive demonstration in [app/streamlit_app.py](file:///home/hope/Projects/autoencoder-MNIST/app/streamlit_app.py) provides a multi-page visual interface for exploring all trained models (`FC-AE`, `Conv-AE`, `PCA`, `VAE`) and the MNIST dataset.

- **Pretrained Inference Only:** Models and PCA parameters are loaded directly from `checkpoints/` and cached via `@st.cache_resource`. The UI never silently retrains models.
- **Reusable Preprocessing:** Drawn digits and uploaded PNG/JPG/JPEG images pass through the exact same [image_pipeline.py](file:///home/hope/Projects/autoencoder-MNIST/src/preprocessing/image_pipeline.py) module used in automated evaluation and unit tests.

---

## 2. Launching the Application

From the repository root (`/home/hope/Projects/autoencoder-MNIST`), use the project `.venv` (which has `torch`, `torchvision`, and all dependencies installed):

```bash
.venv/bin/streamlit run app/streamlit_app.py
# or:
./run_app.sh
# or activate first:
source .venv/bin/activate && streamlit run app/streamlit_app.py
```

By default, Streamlit opens on `http://localhost:8501`.

---

## 3. Page-by-Page Guide

### Page 1: Interactive Reconstruction Studio (`1_Reconstruction_Studio.py`)
- **Input Modes:**
  - *Draw Digit (Canvas):* Offline HTML5 canvas (`252×252`) with adjustable brush size and Clear/Reconstruct buttons.
  - *Upload Image:* Supports `.png`, `.jpg`, `.jpeg` with automatic background polarity detection (`auto`, plus manual `invert` / `keep` overrides).
  - *MNIST Test Sample:* Filter by true digit class `0–9` and choose held-out test indices.
- **Outputs:** Side-by-side preview of Original vs. Preprocessed `28×28` image, reconstructions for selected models, pixel error heatmaps, MSE/MAE/PSNR/SSIM/latency table, and independent classifier identity predictions.

### Page 2: Model Comparison (`2_Model_Comparison.py`)
- Evaluates `FC-AE`, `Conv-AE`, `PCA`, and `VAE` on the **exact same untouched MNIST test digit** at a chosen latent dimension, plus a `16D -> 32D -> 64D -> 128D` progression view for any chosen model family.

### Page 3: Dataset Explorer (`3_Dataset_Explorer.py`)
- Displays balanced MNIST grids across `train` (`55,000`), `validation` (`5,000`), and `test` (`10,000`), class count tables, log-scale pixel intensity histograms, and an interactive polarity/centering preprocessing demo.

### Page 4: Training & Experiment Dashboard (`4_Experiment_Dashboard.py`)
- Reads saved artifacts from `experiments/results/` and `experiments/histories/` to show the full 16-configuration test benchmark table, train/validation MSE curves, and saved research figures.

### Page 5: VAE Generation Studio (`5_VAE_Generation_Studio.py`)
- **Tab 1 (Prior Generation):** Samples novel latent codes $z \sim \mathcal{N}(0, I)$ with configurable count and seed, displaying classifier predictions on generated digits.
- **Tab 2 (Posterior vs. Interpolation):** Compares deterministic posterior-mean reconstruction ($z = \mu$) against stochastic posterior sampling ($z = \mu + \sigma \odot \epsilon$), and renders linear latent interpolations between any two MNIST test digits.

