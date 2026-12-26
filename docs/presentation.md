# Technical Presentation: Advanced MNIST Representation Learning

*Narrative slide deck with titles, core content, figure references, and speaker notes.*

---

## Slide 1: Title & Project Evolution
- **Title:** Advanced MNIST Representation Learning: Autoencoder vs. Conv-AE vs. PCA vs. VAE
- **Subtitle:** Diagnosing Blurry Reconstructions and Preserving Digit Identity at Scale
- **Key Points:**
  - Builds upon prior $8 \times 8$ digits study (`1,797` images, 30 epochs).
  - Scales to `70,000` MNIST images ($28 \times 28$), adds `Conv-AE`, `VAE` $\beta$-ablations, `SSIM`/`PSNR`, identity preservation auditing, and a 5-page Streamlit studio.
- **Speaker Notes:** Introduce the transition from the original internship assignment. Emphasize that the central engineering question is not just "can we compress digits?" but "why did earlier reconstructions blur or flip digit identities, and how do linear, MLP, convolutional, and probabilistic models compare fairly?"

---

## Slide 2: Diagnosing the Original $8 \times 8$ Prototype
- **Key Content:**
  - Prior dataset: `1,257` train / `270` val / `270` test, coarse `64`-pixel grid, unlabeled.
  - Prior anomaly: Linear PCA beat MLP Autoencoder across all dims (`2D, 8D, 16D`), and all neural runs hit `best_epoch=30` (unconverged).
  - Upload gap: Blind `7×7` resizing and manual inversion distorted stroke geometry.
- **Speaker Notes:** Walk the evaluator through our audit of `/home/hope/Projects/Autoencoder-assignment`. Show that PCA beating MLP there wasn't a mathematical law—it was an artifact of tiny data, coarse resolution, and truncated 30-epoch training.

---

## Slide 3: Scientific Framing & Zero-Leakage Dataset Protocol
- **Visual Reference:** [dataset_samples.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/dataset_samples.png), [dataset_distributions.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/dataset_distributions.png)
- **Key Content:**
  - Official MNIST (`28×28`, `[0, 1]` float32): `55,000` train / `5,000` stratified validation (`seed=42`) / `10,000` untouched test.
  - Unsupervised reconstruction models never see class labels `0–9`.
  - Auxiliary CNN classifier (`99.17%` test accuracy) acts purely as a post-hoc semantic identity instrument.
- **Speaker Notes:** Stress experimental hygiene: no test leakage in PCA fitting, early stopping, or $\beta$ selection, and clear distinction between pixel fidelity and semantic classification.

---

## Slide 4: Reusable Preprocessing for Uploaded & Drawn Digits
- **Visual Reference:** [blur_ablation_analysis.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/blur_ablation_analysis.png) (Panel 3)
- **Key Content:**
  - Pipeline: Grayscale $\rightarrow$ Border-based polarity auto-detection $\rightarrow$ Background floor suppression $\rightarrow$ Tight foreground crop $\rightarrow$ `20×20` aspect-preserving resize $\rightarrow$ Center-of-mass `28×28` alignment.
  - Controlled ablation on a light-paper `7`: Blind resize gives `MSE=0.5800` and flips prediction to `0` (`94.7%` conf); proper preprocessing gives `MSE=0.0036` and preserves `7` (`99.996%` conf).
- **Speaker Notes:** Point directly to Panel 3 of `blur_ablation_analysis.png`. Explain how a single polarity/centering mismatch turns a clean `7` into an unrecognizable blob—and how a domain-aligned pipeline fixes it without touching model weights.

---

## Slide 5: Four Model Paradigms at Matched Latent Dimensions
- **Key Content:**
  - `PCA` (`55k × 784` full SVD): globally optimal linear $L_2$ subspace.
  - `FC-AE`: `784 -> 256 -> 128 -> z -> 128 -> 256 -> 784` (`472.6k–501.4k` params).
  - `Conv-AE`: `Conv2d(8->16->32) -> z -> ConvTranspose2d(32->16->8->1)` (`63.5k–414.8k` params).
  - `VAE`: Gaussian posterior $(\mu, \log\sigma^2)$, reparameterization, `MSE + beta * KL`.
  - Latent dimensions: `16` (`49:1`), `32` (`24.5:1`), `64` (`12.25:1`), `128` (`6.125:1`).
- **Speaker Notes:** Highlight the parameter efficiency of `Conv-AE`: at `z=32`, `Conv-AE` uses `113,697` parameters—over 4× fewer than `FC-AE` (`476,720`).

---

## Slide 6: Untouched Test Set Results — Nonlinear vs. Linear Crossover
- **Visual Reference:** [metrics_by_dimension.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/metrics_by_dimension.png), [pca_explained_variance.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/pca_explained_variance.png)
- **Key Content:**
  - `16D–64D`: `Conv-AE` and `FC-AE` beat `PCA` decisively (`Conv-AE-32`: `0.004597` MSE, `0.9625` SSIM vs `PCA-32`: `0.015210` MSE, `0.7074` SSIM).
  - `128D`: `Conv-AE-128` leads overall (`0.002454` MSE, `26.69 dB` PSNR, `0.9799` SSIM). `PCA-128` (`93.65%` variance) beats `FC-AE-128` on MSE (`0.003403` vs `0.004189`), while `FC-AE-128` retains higher SSIM (`0.9609` vs `0.8314`).
- **Speaker Notes:** Explain why MSE and SSIM tell complementary stories: PCA captures 93.65% of energy linearly at `128D` but leaves faint gray background ringing that SSIM penalizes heavily.

---

## Slide 7: Visual Reconstructions & Error Heatmaps ($z = 32$)
- **Visual Reference:** [test_reconstructions_z32.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/comparisons/test_reconstructions_z32.png), [error_heatmaps_z32.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/comparisons/error_heatmaps_z32.png)
- **Key Content:**
  - `Conv-AE-32` (`99.21%` identity) and `FC-AE-32` (`98.95%` identity) preserve crisp loops and crossbars across all 10 digits.
  - Hardest vs. Easiest Digit: `1` (`MSE 0.00135`) vs. `8` (`MSE 0.00705`).
- **Speaker Notes:** Walk across columns `0–9` in `test_reconstructions_z32.png` and `per_digit_difficulty.png`. Note how `8` has double loops and crossing strokes, making it ~5× harder in pixel MSE than `1`.

---

## Slide 8: VAE Regularization ($\beta$-Ablation) & Prior Sampling
- **Visual Reference:** [vae_beta_ablation.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/vae_beta_ablation.png), [vae_latent_space.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/vae_latent_space.png), [vae_prior_samples.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/vae_prior_samples.png)
- **Key Content:**
  - $\beta \in \{0.0002, 0.001, 0.005, 0.02\}$ at `z=32`: MSE rises (`0.00848` $\rightarrow$ `0.06751`), KL drops (`32.02` $\rightarrow$ `0.00004` nats — full posterior collapse at $\beta=0.02$).
  - Posterior mean (`0.01561`) vs. stochastic (`0.02017`) at $\beta=0.001$.
  - Prior sampling $z \sim \mathcal{N}(0, I)$ synthesizes diverse, recognizable digits.
- **Speaker Notes:** Emphasize why a VAE should not be judged purely by MSE against an AE: KL regularization purposefully trades pixel sharpness for a smooth generative manifold.

---

## Slide 9: Why Were Reconstructions Blurry? (Controlled Ablations)
- **Visual Reference:** [blur_ablation_analysis.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/blur_ablation_analysis.png), [training_curves.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/figures/training_curves.png)
- **Key Content:**
  - Dataset size (`8×8`, `z=16`): `1,257` train (`0.016015` MSE, `0.774` sharpness) vs. `55,000` train (`0.002012` MSE, `0.960` sharpness) $\rightarrow$ **8× error reduction**.
  - Training horizon (`FC-AE`): extending from 30 to 60 epochs cut Val MSE by `12.9%–31.4%`.
  - Architecture & objective: `Conv-AE` preserves edges best (`SSIM 0.980`); KL penalty softens VAE edges (`sharpness ~0.84`).
- **Speaker Notes:** Summarize the six root causes clearly and note that no artificial sharpening filters were used.

---

## Slide 10: Generalization — External Digits vs. OOD Inputs
- **Visual Reference:** [generalization_external_vs_ood.png](file:///home/hope/Projects/autoencoder-MNIST/outputs/comparisons/generalization_external_vs_ood.png)
- **Key Content:**
  - External digits (`0, 1, 2, 5, 7, 9`, mixed polarities): **100% (6/6)** identity preserved across all 4 families.
  - OOD inputs (`Checkerboard`, `Stripes`, `Noise`): MSE jumps to `0.096–0.198`; models project alien patterns onto digit-like curves.
- **Speaker Notes:** Explain manifold projection: an MNIST autoencoder can only represent combinations of learned digit features, so arbitrary non-digit images are mapped back onto the digit manifold.

---

## Slide 11: Interactive Streamlit Demonstration & Engineering Quality
- **Key Content:**
  - 5-page modular Streamlit app (`Reconstruction Studio` with offline HTML5 drawing canvas + upload, `Model Comparison`, `Dataset Explorer`, `Experiment Dashboard`, `VAE Generation Studio`).
  - Cached pretrained inference (zero silent retraining).
  - **35/35 automated `pytest` tests passing** across data, preprocessing, models, metrics, training, and Streamlit pages.
- **Speaker Notes:** Transition cleanly into a live demo of the Streamlit app using both a drawn digit `7` and an uploaded image.
