# Experimental Results: Untouched MNIST Test Evaluation

All metrics in this report are computed directly on the **untouched 10,000-image official MNIST test set** (`experiments/results/evaluation_results.json`) using checkpoints selected strictly via validation loss.

---

## 1. Master 16-Configuration Benchmark (`{FC-AE, Conv-AE, PCA, VAE} × {16, 32, 64, 128}`)

- **Independent Evaluation Classifier:** `98.98%` validation accuracy; **`99.17%`** test accuracy (used exclusively for semantic identity agreement, never for model training or selection).
- **VAE Evaluation Mode:** Reconstruction metrics below report **deterministic posterior-mean** reconstruction ($\mathbf{z} = \boldsymbol{\mu}$, $\beta = 0.001$); stochastic sampling ($\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma}\odot\boldsymbol{\epsilon}$) is reported separately.

| Model Family | Latent Dim | Ratio | Test MSE ↓ | Test MAE ↓ | PSNR (dB) ↑ | SSIM ↑ | Identity Agree ↑ | Params | Ckpt Size (KB) | Single Inf (ms) | Best Epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PCA** | 16 | 49.0:1 | 0.025381 | 0.077032 | 16.31 | 0.6377 | 88.98% | Analytical | 53.7 | 0.119 | N/A |
| **FC-AE** | 16 | 49.0:1 | 0.009079 | 0.030867 | 21.39 | 0.9189 | **97.58%** | 472,608 | 1,851.2 | 0.790 | 60/60 |
| **Conv-AE** | 16 | 49.0:1 | **0.008947** | 0.031122 | **21.47** | **0.9263** | 97.17% | 63,505 | 254.2 | 4.802 | 25/25 |
| **VAE** ($\beta=0.001$) | 16 | 49.0:1 | 0.015725 | 0.047845 | 18.80 | 0.8471 | 95.09% | 474,672 | 1,860.0 | 0.930 | 44/45 |
| **PCA** | 32 | 24.5:1 | 0.015210 | 0.056896 | 18.56 | 0.7074 | 97.09% | Analytical | 102.9 | 0.129 | N/A |
| **FC-AE** | 32 | 24.5:1 | 0.005271 | 0.022607 | 23.67 | 0.9514 | 98.95% | 476,720 | 1,867.2 | 0.709 | 60/60 |
| **Conv-AE** | 32 | 24.5:1 | **0.004597** | **0.021083** | **24.23** | **0.9625** | **99.21%** | 113,697 | 450.3 | 3.341 | 25/25 |
| **VAE** ($\beta=0.001$) | 32 | 24.5:1 | 0.015606 | 0.048202 | 18.79 | 0.8439 | 95.03% | 480,848 | 1,884.2 | 0.901 | 33/45 |
| **PCA** | 64 | 12.25:1 | 0.007753 | 0.038852 | 21.49 | 0.7660 | 99.12% | Analytical | 201.1 | 0.211 | N/A |
| **FC-AE** | 64 | 12.25:1 | 0.004541 | 0.020943 | 24.29 | 0.9575 | 99.19% | 484,944 | 1,899.4 | 0.710 | 60/60 |
| **Conv-AE** | 64 | 12.25:1 | **0.002779** | **0.016415** | **26.22** | **0.9774** | **99.52%** | 214,081 | 842.4 | 3.307 | 25/25 |
| **VAE** ($\beta=0.001$) | 64 | 12.25:1 | 0.014726 | 0.046492 | 19.04 | 0.8531 | 95.64% | 493,200 | 1,932.4 | 0.940 | 44/45 |
| **PCA** | 128 | 6.125:1 | 0.003403 | 0.024727 | 25.11 | 0.8314 | **99.64%** | Analytical | 397.6 | 0.214 | N/A |
| **FC-AE** | 128 | 6.125:1 | 0.004189 | 0.019893 | 24.59 | 0.9609 | 99.20% | 501,392 | 1,963.6 | 0.830 | 60/60 |
| **Conv-AE** | 128 | 6.125:1 | **0.002454** | **0.015569** | **26.69** | **0.9799** | 99.53% | 414,849 | 1,626.7 | 4.391 | 25/25 |
| **VAE** ($\beta=0.001$) | 128 | 6.125:1 | 0.016123 | 0.048961 | 18.70 | 0.8412 | 94.55% | 517,904 | 2,029.0 | 0.984 | 43/45 |

### Key Takeaways
1. **Best Overall Reconstruction Model:** `Conv-AE-128` achieved the lowest Test MSE (`0.002454`), lowest MAE (`0.015569`), highest PSNR (`26.69 dB`), and highest SSIM (`0.9799`). Across all four latent dimensions, `Conv-AE` consistently outperformed `FC-AE`, `PCA`, and `VAE` on MSE, PSNR, and SSIM while using fewer parameters than `FC-AE` (`63.5k–414.8k` vs. `472.6k–501.4k`), at the cost of slower CPU latency (`3.3–4.8 ms` vs. `0.71–0.83 ms` for `FC-AE` and `0.12–0.21 ms` for `PCA`).
2. **Nonlinear vs. Linear Crossover:** Unlike the previous $8 \times 8$ study where 30-epoch MLPs lost to PCA, on MNIST both `Conv-AE` and `FC-AE` decisively beat `PCA` at `16D`, `32D`, and `64D` (`0.004597` / `0.005271` vs. `0.015210` at `32D`). At `128D`, where PCA captures **`93.65%`** of linear variance (`0.003403` clipped / `0.004207` unclipped), linear PCA edges out `FC-AE-128` (`0.004189`) on MSE and reaches `99.64%` identity agreement, though `FC-AE-128` achieves markedly higher SSIM (`0.9609` vs. `0.8314`) because PCA exhibits faint background ringing.
3. **Optimal Efficiency Sweet Spot:** `Conv-AE-64` (`0.002779` MSE, `0.9774` SSIM, `99.52%` identity) captures nearly the full gain of `128D` at half the bottleneck width and half the checkpoint size; `Conv-AE-32` (`24.5:1` compression) already achieves `99.21%` identity agreement and `0.9625` SSIM.

---

## 2. VAE Regularization ($\beta$ Ablation at $z = 32$) & Stochastic Gap

| $\beta$ Weight | Det. Test MSE | Stoch. Test MSE | Test SSIM | Test PSNR (dB) | Test KL (nats) | Identity Agree | Best Epoch |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.0002` | **0.008480** | 0.010292 | **0.9188** | **21.55** | 32.02 | **97.97%** | 41 |
| `0.0010` | 0.015606 | 0.020170 | 0.8439 | 18.79 | 12.60 | 95.03% | 33 |
| `0.0050` | 0.040528 | 0.047107 | 0.5911 | 14.40 | 2.56 | 66.55% | 40 |
| `0.0200` | 0.067510 | 0.067523 | 0.3357 | 11.86 | **0.00004** | 9.74% | 28 |

- Increasing $\beta$ monotonically trades reconstruction fidelity for stronger prior regularization: at $\beta = 0.02$, the model undergoes **posterior collapse** ($\text{KL} \approx 0.00004$ nats), collapsing all reconstructions to the dataset pixel mean (`MSE = 0.067510`, random-chance `9.74%` classifier agreement).
- At $\beta = 0.001$, deterministic posterior-mean MSE (`0.0147–0.0161`) consistently beats stochastic sampling (`0.0194–0.0204`), confirming why deterministic reconstruction must be separated from stochastic generation.

---

## 3. Per-Digit Difficulty Analysis ($z = 32$)

Across all models, **Digit `1`** has the lowest reconstruction error (`Conv-AE-32`: `0.001351`, `FC-AE-32`: `0.001502`, `PCA-32`: `0.006782`, `VAE-32`: `0.005084`) due to its simple single-stroke geometry, whereas **Digit `8`** (`Conv-AE-32`: `0.007045`, `FC-AE-32`: `0.007496`, `VAE-32`: `0.022461`) and **Digit `2`** (`Conv-AE-32`: `0.005933`, `PCA-32`: `0.020042`) are hardest due to curved loops and crossing strokes.

---

## 4. Generalization: MNIST Test vs. External Handwritten Digits vs. OOD ($z = 32$)

- **External Handwritten Digits (`0, 1, 2, 5, 7, 9`, varied dark-on-light & light-on-dark backgrounds):** After passing through the automated `preprocess_digit_image` pipeline, **all four model families achieved 6/6 (`100%`) digit identity preservation** (`Conv-AE-32` MSE range `0.000741–0.003921`, SSIM `0.9583–0.9946`; `FC-AE-32` MSE `0.001019–0.006755`).
- **Out-of-Distribution (OOD) Non-Digit Inputs (`Checkerboard`, `Horizontal Stripes`, `Solid Square`, `Random Noise`):** Reconstruction errors jump dramatically (`MSE = 0.096–0.198`, `SSIM = -0.006–0.413` on patterned/noisy inputs), and models project alien textures onto curved digit-like shapes (e.g., classifier predicts `2`, `3`, `8`, or `0` on reconstructions). This confirms that MNIST autoencoders learn a **domain-specific digit manifold**, not a general-purpose image compressor.

---

## 5. Saved Visual Artifacts

- [test_reconstructions_z32.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/comparisons/test_reconstructions_z32.png)
- [error_heatmaps_z32.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/comparisons/error_heatmaps_z32.png)
- [latent_dim_progression_digit7.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/comparisons/latent_dim_progression_digit7.png)
- [generalization_external_vs_ood.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/comparisons/generalization_external_vs_ood.png)
- [metrics_by_dimension.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/metrics_by_dimension.png)
- [training_curves.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/training_curves.png)
- [pca_explained_variance.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/pca_explained_variance.png)
- [vae_latent_space.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/vae_latent_space.png)
- [vae_prior_samples.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/vae_prior_samples.png)
- [vae_beta_ablation.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/vae_beta_ablation.png)
- [best_worst_reconstructions.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/best_worst_reconstructions.png)
- [per_digit_difficulty.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/per_digit_difficulty.png)
