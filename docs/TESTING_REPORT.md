# Testing & Quality Assurance Report

**Test Runner:** `pytest 9.2.0` (`Python 3.12.15`, `.venv/bin/pytest -v`)  
**Result:** **35 passed in 29.66s** (`0` failed, `0` skipped)

---

## 1. Test Suite Coverage Summary

| Test Module | Tests | Scope Verified | Status |
|---|---:|---|---|
| [test_data.py](file:///home/hope/Projects/autoencoder-MNIST/tests/test_data.py) | 2 | MNIST loading, `(N, 1, 28, 28)` & `(N, 784)` shapes, `float32` `[0, 1]` normalization, deterministic `55,000 / 5,000 / 10,000` splits, zero index overlap, seeded DataLoader batches | **Passed** |
| [test_preprocessing.py](file:///home/hope/Projects/autoencoder-MNIST/tests/test_preprocessing.py) | 3 | Automatic `dark_on_light` vs `light_on_dark` polarity detection, foreground cropping, aspect-ratio preservation (`20×20` box), center-of-mass `28×28` alignment, PNG/JPG/JPEG loading, blank & corrupt image `ValueError` handling | **Passed** |
| [test_models.py](file:///home/hope/Projects/autoencoder-MNIST/tests/test_models.py) | 15 | Forward/encode/decode shapes across `d ∈ {16, 32, 64, 128}` for FC-AE, Conv-AE, PCA, VAE; VAE reparameterization gradient flow & deterministic vs stochastic modes; `.npz` & `.pt` save/load parity | **Passed** |
| [test_evaluation.py](file:///home/hope/Projects/autoencoder-MNIST/tests/test_evaluation.py) | 2 | Analytical MSE, MAE, PSNR, and Gaussian-window SSIM verification (identical images -> `MSE=0, SSIM=1.0`, known offsets, inverted patterns) | **Passed** |
| [test_training.py](file:///home/hope/Projects/autoencoder-MNIST/tests/test_training.py) | 4 | Isolated `tmp_path` smoke training loops for FC-AE, Conv-AE, VAE, and PCA verifying best/last checkpoints, configs, and history persistence | **Passed** |
| [test_streamlit_app.py](file:///home/hope/Projects/autoencoder-MNIST/tests/test_streamlit_app.py) | 9 | Compilation of `streamlit_app.py` and all 5 pages; missing-checkpoint error handling; end-to-end reconstruction of MNIST test, uploaded light-paper, and drawn dark-canvas digits `0, 1, 2, 5, 7, 9`; headless `AppTest` execution of `streamlit_app.py` and all 5 pages | **Passed** |

---

## 2. Reproduction Command

```bash
.venv/bin/pytest -v
```
