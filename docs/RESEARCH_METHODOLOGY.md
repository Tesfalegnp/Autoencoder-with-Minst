# Research Methodology

## 1. Scientific Framing: Reconstruction vs. Classification

A foundational principle of this project is the strict separation between **unsupervised representation learning** and **supervised digit classification**:

- **Reconstruction Models (`FC-AE`, `Conv-AE`, `PCA`, `VAE`)** never receive digit class labels (`0–9`) during training, validation, or inference. Their objective is purely to map an input image $\mathbf{x} \in [0, 1]^{28 \times 28}$ into a lower-dimensional latent code $\mathbf{z} \in \mathbb{R}^d$ ($d \in \{16, 32, 64, 128\}$) and reconstruct $\hat{\mathbf{x}} \approx \mathbf{x}$.
- **Auxiliary Evaluation Classifier (`MNISTEvalClassifier`)** is a separately trained CNN used *exclusively* during evaluation to test whether reconstructed images retain human- and classifier-recognizable digit identity (`0–9`). It is never included in any reconstruction loss, regularization term, or checkpoint selection criterion.

---

## 2. Dataset Protocol & Zero-Leakage Guarantees

1. **Source:** Official MNIST dataset (LeCun et al., 1998) loaded via `torchvision.datasets.MNIST`.
2. **Partitions:**
   - Official 60,000-image training pool is deterministically split (`seed = 42`, stratified by digit class `0–9`) into **55,000 training** and **5,000 validation** images (`data/split_manifest.json`).
   - Official **10,000-image test set** remains strictly untouched during all fitting, training, early stopping, checkpoint selection, and $\beta$-ablation studies.
3. **Consistent Preprocessing Across Models:**
   - Training/evaluation pixels are cast to `float32` and scaled identically via $x_{\text{norm}} = x_{\text{raw}} / 255.0 \in [0.0, 1.0]$.
   - External uploaded and canvas-drawn digits pass through `src/preprocessing/image_pipeline.py` (grayscale conversion $\rightarrow$ automatic border-based polarity detection $\rightarrow$ background floor suppression $\rightarrow$ tight foreground bounding-box crop $\rightarrow$ aspect-preserving 20×20 resize $\rightarrow$ center-of-mass placement on 28×28 canvas $\rightarrow$ `[0, 1]` normalization).

---

## 3. Fair Experimental Comparison Protocol

To ensure scientific fairness across all four paradigms:
- **Identical Data Splits:** All models train/fit on the exact same 55,000 images, validate on the exact same 5,000 images, and are evaluated on the exact same 10,000 test images.
- **Matched Latent Dimensions:** $d \in \{16, 32, 64, 128\}$ (compression ratios `49.0:1`, `24.5:1`, `12.25:1`, `6.125:1`).
- **Matched Optimization Budget & Stopping Criterion:** All neural models use `Adam(lr = 0.001)`, `batch_size = 256`, `seed = 42`, and validation-only early stopping (`patience = 7`, `min_delta = 1e-5`) rather than an arbitrary 30-epoch cap.
- **Transparent Cost Reporting:** Parameter counts, checkpoint sizes (bytes), training durations, and single-image vs. batch CPU inference latencies are recorded separately for every configuration.
- **Deterministic vs. Stochastic VAE Evaluation:** VAE reconstruction fidelity is measured deterministically using the posterior mean ($\mathbf{z} = \boldsymbol{\mu}$), while stochastic reconstruction ($\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$) and prior sampling ($\mathbf{z} \sim \mathcal{N}(0, I)$) are evaluated and reported separately.

---

## 4. Multi-Faceted Evaluation Strategy

1. **Pixel & Perceptual Metrics:** Mean Squared Error (MSE, primary), Mean Absolute Error (MAE), Peak Signal-to-Noise Ratio (PSNR, dB), and Structural Similarity Index (SSIM, Wang et al. 2004).
2. **Per-Class Error Breakdown:** Per-digit MSE (`0–9`) to test which topological structures (e.g., open strokes vs. loops) suffer most under compression.
3. **Digit Identity Preservation:** Independent classifier agreement between $\arg\max f_{\text{clf}}(\mathbf{x})$ and $\arg\max f_{\text{clf}}(\hat{\mathbf{x}})$ plus softmax confidence shifts.
4. **Generalization Categories:** (i) Official unseen MNIST test digits, (ii) external handwritten-style digits of varied polarity and stroke geometry, and (iii) out-of-distribution (OOD) non-digit patterns.
5. **Controlled Blur Investigation:** Single-factor ablations isolating resolution (`8×8` vs. `28×28`), sample count (`1,257` vs. `55,000`), training horizon, bottleneck size, architecture inductive bias, and preprocessing alignment.

