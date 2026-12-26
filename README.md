# Advanced MNIST Representation Learning: Autoencoder vs. Conv-AE vs. PCA vs. VAE

A reproducible machine-learning research and engineering study comparing **Fully Connected Autoencoders (`FC-AE`)**, **Convolutional Autoencoders (`Conv-AE`)**, **Linear Principal Component Analysis (`PCA`)**, and **Variational Autoencoders (`VAE`)** on the **MNIST** handwritten-digit dataset across latent dimensions `16`, `32`, `64`, and `128`.

---

## 1. Project Overview & Research Questions

Extending an earlier $8 \times 8$ digits study (`1,797` images), this project investigates how data scale, spatial resolution, latent bottleneck size, model architecture, KL regularization, and input preprocessing govern **reconstruction sharpness** and **digit identity preservation**:

1. How does scaling from `1,257` ($8 \times 8$) images to `55,000` ($28 \times 28$) MNIST images affect reconstruction?
2. How does $28 \times 28$ resolution affect fine stroke fidelity vs. $8 \times 8$?
3. How do latent dimensions `16`, `32`, `64`, and `128` govern information preservation?
4. Do converged nonlinear `FC-AE` and `Conv-AE` models outperform analytical linear `PCA`?
5. How does VAE KL-divergence weighting ($\beta$) trade off reconstruction fidelity vs. latent smoothness and posterior collapse?
6. Why did earlier models produce blurry reconstructions (controlled single-factor ablations)?
7. How do models generalize across unseen MNIST test digits, external handwritten digits, and out-of-distribution (OOD) inputs?
8. Do pixel metrics (MSE, MAE, PSNR, SSIM) align with independent classifier digit-identity agreement?

---

## 2. Dataset & Zero-Leakage Splits

- **Source:** Official MNIST (`28 × 28` grayscale, `[0, 255]` normalized to `float32` `[0.0, 1.0]`).
- **Deterministic Partitions (`seed=42`, stratified by digit `0–9`, saved in [split_manifest.json](file:///home/hope/Projects/autoencoder-MNIST/data/split_manifest.json)):**
  - `train`: **55,000** images (model training, PCA fitting, independent classifier training)
  - `validation`: **5,000** images (early stopping & best-checkpoint selection)
  - `test`: **10,000** official MNIST test images (**untouched** until final evaluation)

---

## 3. Model Architectures

- **FC-AE ([autoencoder.py](file:///home/hope/Projects/autoencoder-MNIST/src/models/autoencoder.py)):** `784 -> 256 -> 128 -> z -> 128 -> 256 -> 784` (ReLU hidden, Sigmoid output, `472.6k–501.4k` params).
- **Conv-AE ([convolutional_autoencoder.py](file:///home/hope/Projects/autoencoder-MNIST/src/models/convolutional_autoencoder.py)):** `Conv2d(1->8->16->32) -> z -> ConvTranspose2d(32->16->8->1)` (`63.5k–414.8k` params).
- **Linear PCA ([pca.py](file:///home/hope/Projects/autoencoder-MNIST/src/models/pca.py)):** Exact `full` SVD fitted strictly on the `55,000` training images.
- **VAE ([vae.py](file:///home/hope/Projects/autoencoder-MNIST/src/models/vae.py)):** `784 -> 256 -> 128 -> (mu, logvar)` with reparameterization trick and `L = MSE + beta * KL` (`beta = 0.001` default; ablation over `{0.0002, 0.001, 0.005, 0.02}`).
- **Independent Evaluation Classifier ([trainer.py](file:///home/hope/Projects/autoencoder-MNIST/src/training/trainer.py)):** CNN achieving **`99.17%`** test accuracy, used strictly post-hoc to evaluate digit identity agreement (never used to train or select reconstruction models).

---

## 4. Key Experimental Results (10,000 Untouched MNIST Test Images)

| Model | Latent Dim | Test MSE ↓ | Test MAE ↓ | PSNR (dB) ↑ | SSIM ↑ | Identity Agree ↑ | Params |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Conv-AE** | 16 | **0.008947** | 0.031122 | **21.47** | **0.9263** | 97.17% | 63,505 |
| **FC-AE** | 16 | 0.009079 | **0.030867** | 21.39 | 0.9189 | **97.58%** | 472,608 |
| **VAE** ($\beta=0.001$) | 16 | 0.015725 | 0.047845 | 18.80 | 0.8471 | 95.09% | 474,672 |
| **PCA** | 16 | 0.025381 | 0.077032 | 16.31 | 0.6377 | 88.98% | Analytical |
| **Conv-AE** | 32 | **0.004597** | **0.021083** | **24.23** | **0.9625** | **99.21%** | 113,697 |
| **FC-AE** | 32 | 0.005271 | 0.022607 | 23.67 | 0.9514 | 98.95% | 476,720 |
| **PCA** | 32 | 0.015210 | 0.056896 | 18.56 | 0.7074 | 97.09% | Analytical |
| **VAE** ($\beta=0.001$) | 32 | 0.015606 | 0.048202 | 18.79 | 0.8439 | 95.03% | 480,848 |
| **Conv-AE** | 64 | **0.002779** | **0.016415** | **26.22** | **0.9774** | **99.52%** | 214,081 |
| **FC-AE** | 64 | 0.004541 | 0.020943 | 24.29 | 0.9575 | 99.19% | 484,944 |
| **PCA** | 64 | 0.007753 | 0.038852 | 21.49 | 0.7660 | 99.12% | Analytical |
| **VAE** ($\beta=0.001$) | 64 | 0.014726 | 0.046492 | 19.04 | 0.8531 | 95.64% | 493,200 |
| **Conv-AE** | 128 | **0.002454** | **0.015569** | **26.69** | **0.9799** | 99.53% | 414,849 |
| **PCA** | 128 | 0.003403 | 0.024727 | 25.11 | 0.8314 | **99.64%** | Analytical |
| **FC-AE** | 128 | 0.004189 | 0.019893 | 24.59 | 0.9609 | 99.20% | 501,392 |
| **VAE** ($\beta=0.001$) | 128 | 0.016123 | 0.048961 | 18.70 | 0.8412 | 94.55% | 517,904 |

---

## 5. Visual Comparisons

- **Test Reconstructions (`z=32`):** [test_reconstructions_z32.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/comparisons/test_reconstructions_z32.png)
- **Metrics vs. Latent Dimension:** [metrics_by_dimension.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/metrics_by_dimension.png)
- **Blurry Reconstruction Ablation:** [blur_ablation_analysis.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/blur_ablation_analysis.png)
- **External Digits vs. OOD:** [generalization_external_vs_ood.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/comparisons/generalization_external_vs_ood.png)

---

## 6. Installation & Reproduction Commands

### Setup Virtual Environment (CPU PyTorch)
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt
```

### Run Pipeline End-to-End
```bash
# 1. Download MNIST, generate split manifest & dataset figures
.venv/bin/python -m src.data.mnist_dataset

# 2. Train all models (PCA, FC-AE, VAE beta ablation, VAE, Conv-AE, Eval Classifier)
.venv/bin/python -m src.training.run_all --stage all

# 3. Evaluate on untouched 10,000 MNIST test images + external/OOD + figures
.venv/bin/python -m src.evaluation.evaluate_all

# 4. Run controlled blurry-reconstruction ablations
.venv/bin/python -m src.evaluation.blur_analysis

# 5. Run all 35 automated tests
.venv/bin/pytest -v

# 6. Launch the 5-page interactive Streamlit application
.venv/bin/streamlit run app/streamlit_app.py
```

---

## 7. Documentation Index

- [PROJECT_PLAN.md](file:///home/hope/Projects/autoencoder-MNIST/docs/PROJECT_PLAN.md)
- [RESEARCH_METHODOLOGY.md](file:///home/hope/Projects/autoencoder-MNIST/docs/RESEARCH_METHODOLOGY.md)
- [MODEL_ARCHITECTURES.md](file:///home/hope/Projects/autoencoder-MNIST/docs/MODEL_ARCHITECTURES.md)
- [EXPERIMENTAL_RESULTS.md](file:///home/hope/Projects/autoencoder-MNIST/docs/EXPERIMENTAL_RESULTS.md)
- [BLUR_RECONSTRUCTION_ANALYSIS.md](file:///home/hope/Projects/autoencoder-MNIST/docs/BLUR_RECONSTRUCTION_ANALYSIS.md)
- [STREAMLIT_GUIDE.md](file:///home/hope/Projects/autoencoder-MNIST/docs/STREAMLIT_GUIDE.md)
- [TESTING_REPORT.md](file:///home/hope/Projects/autoencoder-MNIST/docs/TESTING_REPORT.md)
- [TECHNICAL_REPORT.md](file:///home/hope/Projects/autoencoder-MNIST/docs/TECHNICAL_REPORT.md)
- [presentation.md](file:///home/hope/Projects/autoencoder-MNIST/docs/presentation.md)

---

## 8. Known Limitations

- Models trained purely under pixel-wise MSE exhibit mild edge smoothing (`~0.94–0.95` gradient sharpness ratio) compared to perceptual/adversarial objectives.
- `Conv-AE` runs ~4–5× slower per image on CPU (`~3.3–4.8 ms`) than `FC-AE` (`~0.7–0.8 ms`) and was capped at 25 epochs for CPU runtime budget.
- Arbitrary photographs and non-digit patterns are out-of-distribution and project onto learned digit-like strokes rather than reconstructing general textures.

## 9. References

1. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). *Gradient-based learning applied to document recognition.* Proceedings of the IEEE.
2. Kingma, D. P., & Welling, M. (2014). *Auto-Encoding Variational Bayes.* ICLR.
3. Higgins, I., et al. (2017). *$\beta$-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework.* ICLR.
4. Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). *Image quality assessment: from error visibility to structural similarity.* IEEE TIP.
5. PyTorch (`torch`, `torchvision.datasets.MNIST`) and scikit-learn (`sklearn.decomposition.PCA`) official documentation.
