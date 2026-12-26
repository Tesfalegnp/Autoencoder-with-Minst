# Technical Report: Advanced MNIST Representation Learning — Autoencoder vs. PCA vs. Variational Autoencoder

## 1. Executive Summary
Extending an earlier $8 \times 8$ handwritten-digit study (`1,797` images, `digits_autoencoder.csv`), this project investigates unsupervised representation learning and reconstruction fidelity on **MNIST** (`70,000` $28 \times 28$ images: `55,000` train / `5,000` validation / `10,000` untouched test) across four paradigms—**Fully Connected Autoencoder (`FC-AE`)**, **Convolutional Autoencoder (`Conv-AE`)**, **Linear Principal Component Analysis (`PCA`)**, and **Variational Autoencoder (`VAE`)**—at latent dimensions $d \in \{16, 32, 64, 128\}$.

On the untouched `10,000`-image MNIST test set:
- **`Conv-AE-128`** achieved the best overall pixel and perceptual reconstruction (**MSE `0.002454`**, **MAE `0.015569`**, **PSNR `26.69 dB`**, **SSIM `0.9799`**) with `414,849` parameters and `99.53%` independent classifier identity agreement.
- **`Conv-AE-64`** (`0.002779` MSE, `0.9774` SSIM, `99.52%` identity) and **`Conv-AE-32`** (`0.004597` MSE, `0.9625` SSIM, `99.21%` identity) deliver strong compression-fidelity trade-offs (`12.25:1` and `24.5:1`).
- Unlike the prior $8 \times 8$ study where 30-epoch MLPs underperformed PCA, properly trained nonlinear `FC-AE` and `Conv-AE` decisively outperform `PCA` across `16D`, `32D`, and `64D`; at `128D` (`93.65%` linear variance explained), `PCA-128` achieves `0.003403` MSE and `99.64%` identity agreement, beating `FC-AE-128` (`0.004189`) on MSE while lagging on SSIM (`0.8314` vs. `0.9609`) due to background ringing.
- Controlled ablations demonstrate that prior blurry outputs stemmed from tiny sample size (`8×` MSE penalty at `1,257` vs `55,000`), `8×8` spatial coarseness, premature 30-epoch stopping, MSE/KL smoothing, and unaligned upload preprocessing.

---

## 2. Dataset & Preprocessing Pipeline
- **Partitions (`data/split_manifest.json`):** Official 60,000 MNIST training images deterministically stratified (`seed=42`) into `55,000` train (`pixel_mean=0.1307`) and `5,000` validation (`pixel_mean=0.1300`); official `10,000` test images (`pixel_mean=0.1325`) kept untouched until final evaluation.
- **Upload/Canvas Pipeline ([image_pipeline.py](file:///home/hope/Projects/autoencoder-MNIST/src/preprocessing/image_pipeline.py)):** Converts PNG/JPG/JPEG to grayscale, detects background polarity from border medians, inverts dark-on-light inputs to bright-on-dark MNIST convention, suppresses background noise, tightly crops foreground, resizes with aspect ratio preserved into `20×20`, and aligns by center of mass onto `28×28`.

---

## 3. Architectures & Training Protocol
- **FC-AE:** `784 -> 256 -> 128 -> z -> 128 -> 256 -> 784` (`472.6k–501.4k` params), ReLU hidden, Sigmoid output, 60 epochs, `Adam(lr=0.001)`.
- **Conv-AE:** 3 strided/unit `Conv2d` layers (`8, 16, 32` channels) + linear latent projection + `ConvTranspose2d` decoder (`63.5k–414.8k` params), 25 epochs, `Adam(lr=0.001)`.
- **PCA:** Exact `full` SVD fitted strictly on `55,000` training images.
- **VAE:** `784 -> 256 -> 128 -> (mu, logvar)` + reparameterization + symmetric decoder (`474.7k–517.9k` params), `L = MSE + beta * KL`, default `beta = 0.001`, up to 45 epochs with early stopping (`patience=6`).
- **Evaluation Classifier:** Independent CNN (`98.98%` val accuracy, `99.17%` test accuracy), strictly decoupled from reconstruction training and selection.

---

## 4. Quantitative & Scientific Findings
Detailed tables and figures are documented in [EXPERIMENTAL_RESULTS.md](file:///home/hope/Projects/autoencoder-MNIST/docs/EXPERIMENTAL_RESULTS.md) and [BLUR_RECONSTRUCTION_ANALYSIS.md](file:///home/hope/Projects/autoencoder-MNIST/docs/BLUR_RECONSTRUCTION_ANALYSIS.md). Key findings:
1. **Spatial Inductive Bias vs. Latency:** `Conv-AE` achieves the lowest MSE and highest SSIM at every dimension with fewer parameters than `FC-AE`, though `FC-AE` (`~0.71–0.83 ms/img`) and `PCA` (`~0.12–0.21 ms/img`) run 4–30× faster on CPU than `Conv-AE` (`~3.3–4.8 ms/img`).
2. **VAE $\beta$-Regularization Trade-off:** Across $\beta \in \{0.0002, 0.001, 0.005, 0.02\}$ at `z=32`, deterministic test MSE rises monotonically (`0.008480` $\rightarrow$ `0.015606` $\rightarrow$ `0.040528` $\rightarrow$ `0.067510`) as KL shrinks (`32.02` $\rightarrow$ `12.60` $\rightarrow$ `2.56` $\rightarrow$ `0.00004` nats, full posterior collapse at $\beta=0.02$).
3. **Generalization vs. OOD:** External digits (`0, 1, 2, 5, 7, 9`) achieve `100%` (6/6) identity preservation after preprocessing (`Conv-AE-32` MSE `0.0007–0.0039`), whereas OOD patterns (`Checkerboard`, `Horizontal Stripes`, `Random Noise`) map onto curved digit-like shapes (`MSE 0.096–0.198`).

---

## 5. Limitations & Future Work
- Pure $L_2$ MSE optimization still induces mild edge softening (`~0.94–0.95` gradient sharpness ratio) relative to perceptual or adversarial objectives.
- `Conv-AE` was trained for 25 epochs on CPU and was still gently improving at epoch 25 (`0.002512` Val MSE at 128D); extended GPU training or perceptual/SSIM hybrid losses would likely push sharpness higher.
- Natural photographs containing complex clutter remain out-of-distribution for MNIST-trained autoencoders.
