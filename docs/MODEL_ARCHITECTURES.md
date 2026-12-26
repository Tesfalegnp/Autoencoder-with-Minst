# Model Architectures

This project implements four distinct representation-learning paradigms over normalized $28 \times 28$ (`784`-dimensional) MNIST images, plus an independent evaluation classifier.

---

## 1. Fully Connected Autoencoder (`src/models/autoencoder.py`)

**Class:** `FullyConnectedAutoencoder(latent_dim, input_dim=784, hidden_dims=(256, 128))`

| Stage | Layer Specification | Output Shape | Activation |
|---|---|---|---|
| Input | Flattened image vector | `[N, 784]` | — |
| Encoder 1 | `Linear(784, 256)` | `[N, 256]` | `ReLU` |
| Encoder 2 | `Linear(256, 128)` | `[N, 128]` | `ReLU` |
| Bottleneck | `Linear(128, d)` | `[N, d]` | Linear (unbounded) |
| Decoder 1 | `Linear(d, 128)` | `[N, 128]` | `ReLU` |
| Decoder 2 | `Linear(128, 256)` | `[N, 256]` | `ReLU` |
| Output | `Linear(256, 784)` | `[N, 784]` | `Sigmoid` (`[0, 1]`) |

- **Objective:** Pixel-wise Mean Squared Error (`MSELoss(reduction="mean")`).
- **Parameter Counts:**
  - `16D`: `472,608` | `32D`: `476,720` | `64D`: `484,944` | `128D`: `501,392`.

---

## 2. Convolutional Autoencoder (`src/models/convolutional_autoencoder.py`)

**Class:** `ConvAutoencoder(latent_dim, channels=(8, 16, 32))`

Designed to preserve 2D spatial neighborhood structure while staying CPU-efficient (`~110k–146k` parameters—roughly 4× fewer parameters than FC-AE):

| Stage | Layer Specification | Output Shape | Activation |
|---|---|---|---|
| Input | 2D Grayscale Image | `[N, 1, 28, 28]` | — |
| Enc Conv 1 | `Conv2d(1 -> 8, k=3, s=2, p=1)` | `[N, 8, 14, 14]` | `ReLU` |
| Enc Conv 2 | `Conv2d(8 -> 16, k=3, s=2, p=1)` | `[N, 16, 7, 7]` | `ReLU` |
| Enc Conv 3 | `Conv2d(16 -> 32, k=3, s=1, p=1)` | `[N, 32, 7, 7]` | `ReLU` |
| Latent Proj | `Flatten -> Linear(1568, d)` | `[N, d]` | Linear |
| Dec Proj | `Linear(d, 1568) -> Unflatten(32, 7, 7)` | `[N, 32, 7, 7]` | `ReLU` |
| Dec Deconv 1 | `ConvTranspose2d(32 -> 16, k=3, s=2, p=1, op=1)` | `[N, 16, 14, 14]` | `ReLU` |
| Dec Deconv 2 | `ConvTranspose2d(16 -> 8, k=3, s=2, p=1, op=1)` | `[N, 8, 28, 28]` | `ReLU` |
| Output Conv | `Conv2d(8 -> 1, k=3, s=1, p=1)` | `[N, 1, 28, 28]` | `Sigmoid` (`[0, 1]`) |

---

## 3. Linear PCA Reconstructor (`src/models/pca.py`)

**Class:** `PCAReconstructor(n_components=d, svd_solver="full", random_state=42)`

- Fitted analytically via exact full SVD strictly on the `55,000 × 784` training matrix:
  $$\mathbf{z} = (\mathbf{x} - \bar{\mathbf{x}})\mathbf{W}_d^\top, \qquad \hat{\mathbf{x}} = \text{clip}(\mathbf{z}\mathbf{W}_d + \bar{\mathbf{x}}, 0, 1)$$
- By the Eckart–Young–Mirsky theorem, unclipped PCA achieves the globally optimal rank-$d$ linear subspace under $L_2$ reconstruction error.

---

## 4. Variational Autoencoder (`src/models/vae.py`)

**Class:** `VariationalAutoencoder(latent_dim, input_dim=784, hidden_dims=(256, 128))`

- **Shared Encoder Trunk:** `784 -> 256 (ReLU) -> 128 (ReLU)`
- **Posterior Heads:** $\boldsymbol{\mu} = \text{Linear}(128, d)$ and $\log\boldsymbol{\sigma}^2 = \text{clamp}(\text{Linear}(128, d), -20, 20)$.
- **Reparameterization Trick:** $\mathbf{z} = \boldsymbol{\mu} + \exp(0.5 \log\boldsymbol{\sigma}^2) \odot \boldsymbol{\epsilon}$, $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$.
- **Decoder:** `d -> 128 (ReLU) -> 256 (ReLU) -> 784 (Sigmoid)`.
- **Loss Function:**
  $$\mathcal{L}_{\text{VAE}} = \text{MSE}(\mathbf{x}, \hat{\mathbf{x}}) + \beta \cdot \frac{1}{N}\sum_{n=1}^{N}\left(-\frac{1}{2}\sum_{j=1}^{d}\left(1 + \log\sigma_{n,j}^2 - \mu_{n,j}^2 - \sigma_{n,j}^2\right)\right)$$
  with default $\beta = 0.001$ and controlled ablation over $\beta \in \{0.0002, 0.001, 0.005, 0.02\}$ at $d = 32$.

---

## 5. Independent Evaluation Classifier (`src/training/trainer.py`)

**Class:** `MNISTEvalClassifier`

- `Conv2d(1, 32, 3, pad=1) -> ReLU -> MaxPool2d(2) -> Conv2d(32, 64, 3, pad=1) -> ReLU -> MaxPool2d(2) -> Flatten -> Linear(3136, 128) -> ReLU -> Dropout(0.25) -> Linear(128, 10)`
- Trained strictly on `train` (55,000) and `validation` (5,000) using cross-entropy loss, saved to `checkpoints/mnist_eval_classifier.pt`, and used solely as an evaluation instrument for digit identity agreement.

