# Blurry Reconstruction Investigation & Controlled Ablation Analysis

**Source Data:** `experiments/results/blur_analysis.json`, `experiments/results/evaluation_results.json`, and [blur_ablation_analysis.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/blur_ablation_analysis.png).

---

## 1. Why the Previous Assignment Produced Blurry & Misaligned Digits

In `/home/hope/Projects/Autoencoder-assignment`, models trained on `1,257` images of $8 \times 8$ digits (`64` pixels) for 30 epochs often yielded blurry reconstructions and failed to preserve uploaded digit identities. Through controlled single-factor experiments (without any post-hoc image sharpening), we isolated **six concrete causes**:

### Factor 1: Tiny Training Dataset (`1,257` vs. `55,000` Samples at Fixed $8 \times 8$, $z=16$, 30 Epochs)
Downsampling MNIST to $8 \times 8$ and training the exact `64 -> 32 -> 16 -> 32 -> 64` MLP baseline reveals:
- **`1,257` training samples:** Test MSE = **`0.016015`**, PSNR = `18.51 dB`, gradient sharpness ratio = **`0.7739`**.
- **`55,000` training samples:** Test MSE = **`0.002012`**, PSNR = `28.14 dB`, gradient sharpness ratio = **`0.9603`**.
Scaling the training set alone (with resolution, architecture, and epochs held fixed) reduces test MSE by **8.0×** and raises edge gradient sharpness from `0.774` to `0.960`.

### Factor 2: Coarse Image Resolution ($8 \times 8$ vs. $28 \times 28$)
At $8 \times 8$, thin diagonal strokes and loops (`2`, `5`, `7`, `8`, `9`) occupy sub-pixel fractions and are blurred before any model even sees them. Moving to $28 \times 28$ (`784` pixels) provides 12.25× spatial area so stroke topology survives downsampling and encoding.

### Factor 3: Premature Training Termination (30 Epochs vs. Converged Horizon)
Inspecting `FC-AE` validation trajectories (`training_horizon_fc_ae`) shows that stopping at epoch 30 artificially degraded every bottleneck:
- `16D`: Val MSE `0.010630` (ep 30) $\rightarrow$ `0.009263` (ep 60, **`-12.9%`**)
- `32D`: Val MSE `0.007219` (ep 30) $\rightarrow$ `0.005400` (ep 60, **`-25.2%`**)
- `64D`: Val MSE `0.006600` (ep 30) $\rightarrow$ `0.004632` (ep 60, **`-29.8%`**)
- `128D`: Val MSE `0.006251` (ep 30) $\rightarrow$ `0.004291` (ep 60, **`-31.4%`**)

### Factor 4: Architecture Inductive Bias & Bottleneck Compression
Comparing gradient sharpness ratio (`mean(|∇x_hat|) / mean(|∇x|)`) and SSIM on the 10,000 MNIST test images:
- **Aggressive bottleneck (`16D` vs `128D`):** Raising `Conv-AE` from `16D` to `128D` improves sharpness ratio (`0.899` $\rightarrow$ `0.950`), SSIM (`0.9263` $\rightarrow$ `0.9799`), and cuts MSE nearly 4× (`0.008947` $\rightarrow$ `0.002454`).
- **Conv-AE vs. FC-AE vs. PCA:** `Conv-AE` achieves the highest SSIM across all dimensions (`0.9263–0.9799`), while `PCA` exhibits low SSIM (`0.6377–0.8314`) despite an artificially high `1.048` gradient ratio at `128D`—because linear orthogonal basis truncation introduces background ringing/ghosting rather than clean stroke edges.

### Factor 5: $L_2$ MSE Optimization & VAE KL Regularization
Any deterministic decoder trained under pixel-wise MSE predicts the conditional expectation $\mathbb{E}[\mathbf{x} \mid \mathbf{z}]$, mildly averaging uncertain stroke edges (`~0.93–0.95` sharpness ratio even at `128D`). Adding KL regularization in the VAE ($\beta = 0.001$) forces posterior overlap $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2)$, further softening stroke edges (`0.839–0.846` sharpness ratio, `0.841–0.853` SSIM) and creating a monotonic blur-vs-KL curve across $\beta \in \{0.0002, 0.001, 0.005, 0.02\}$.

### Factor 6: Upload Preprocessing Mismatch (Polarity, Framing, & Aspect Ratio)
Testing `Conv-AE-32` on an external light-background handwritten `7` (`160×160` PNG):
- **Blind resize (`28×28` without polarity inversion/crop/centering):** Test MSE = **`0.5800`**, and the reconstructed image turns into a ring predicted as **`0`** (`94.7%` classifier confidence).
- **Robust preprocessing pipeline (`auto` polarity inversion + foreground crop + `20×20` aspect-preserving resize + center-of-mass `28×28` alignment):** MSE drops **160×** to **`0.003627`**, and the reconstruction is classified as **`7`** (`99.996%` confidence).

---

## 2. Scientific Conclusion
Blurry outputs and digit identity flips in the prior project were caused by **compounding data, optimization, architectural, and preprocessing bottlenecks**—not an inherent failure of autoencoders. Addressing dataset scale, spatial resolution, convergence horizon, convolutional inductive bias, and MNIST-aligned preprocessing resolves blurry reconstruction cleanly without any post-hoc image manipulation.
