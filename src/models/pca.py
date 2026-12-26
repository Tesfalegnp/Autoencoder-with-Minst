"""Linear Principal Component Analysis (PCA) reconstruction wrapper."""

from pathlib import Path
import time

import numpy as np
from sklearn.decomposition import PCA


class PCAReconstructor:
    """Linear orthogonal dimensionality reduction and inverse reconstruction via PCA."""

    def __init__(
        self,
        n_components: int,
        svd_solver: str = "randomized",
        random_state: int = 42,
    ) -> None:
        if n_components <= 0:
            raise ValueError(f"n_components must be positive, got {n_components}")
        self.n_components = n_components
        self.svd_solver = svd_solver
        self.random_state = random_state

        self.components_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None
        self.fit_time_sec: float | None = None

    def fit(self, x_train: np.ndarray) -> "PCAReconstructor":
        """Fit PCA strictly on flattened training images [N, 784]."""
        if x_train.ndim != 2:
            x_train = x_train.reshape(x_train.shape[0], -1)
        t0 = time.perf_counter()
        pca = PCA(
            n_components=self.n_components,
            svd_solver=self.svd_solver,
            random_state=self.random_state,
        )
        pca.fit(x_train.astype(np.float32))
        self.fit_time_sec = float(time.perf_counter() - t0)

        self.components_ = pca.components_.astype(np.float32)
        self.mean_ = pca.mean_.astype(np.float32)
        self.explained_variance_ = pca.explained_variance_.astype(np.float32)
        self.explained_variance_ratio_ = pca.explained_variance_ratio_.astype(np.float32)
        return self

    def _check_fitted(self) -> None:
        if self.components_ is None or self.mean_ is None:
            raise RuntimeError("PCAReconstructor is not fitted yet.")

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Project flattened [N, 784] or [N, 1, 28, 28] inputs onto principal subspace."""
        self._check_fitted()
        if x.ndim != 2:
            x = x.reshape(x.shape[0], -1)
        centered = x.astype(np.float32) - self.mean_  # type: ignore[operator]
        return centered @ self.components_.T  # type: ignore[union-attr]

    def decode(self, z: np.ndarray, clip: bool = True) -> np.ndarray:
        """Inverse-transform latent coordinates [N, k] back to [N, 784]."""
        self._check_fitted()
        recon = z.astype(np.float32) @ self.components_ + self.mean_  # type: ignore[operator]
        if clip:
            recon = np.clip(recon, 0.0, 1.0)
        return recon.astype(np.float32)

    def reconstruct(self, x: np.ndarray, clip: bool = True) -> np.ndarray:
        """Encode and decode inputs back to original shape."""
        was_image = x.ndim == 4
        n = x.shape[0]
        z = self.encode(x)
        recon = self.decode(z, clip=clip)
        if was_image:
            return recon.reshape(n, 1, 28, 28)
        return recon

    @property
    def total_explained_variance_ratio(self) -> float:
        self._check_fitted()
        return float(np.sum(self.explained_variance_ratio_))  # type: ignore[arg-type]

    def save(self, path: Path) -> Path:
        """Persist fitted PCA parameters to an .npz archive."""
        self._check_fitted()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out,
            n_components=np.array([self.n_components], dtype=np.int64),
            components=self.components_,
            mean=self.mean_,
            explained_variance=self.explained_variance_,
            explained_variance_ratio=self.explained_variance_ratio_,
            fit_time_sec=np.array([self.fit_time_sec or 0.0], dtype=np.float64),
        )
        return out

    @classmethod
    def load(cls, path: Path) -> "PCAReconstructor":
        """Load fitted PCA parameters from an .npz archive."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"PCA parameter file not found: {p}")
        with np.load(p) as data:
            n_comp = int(data["n_components"][0])
            obj = cls(n_components=n_comp)
            obj.components_ = data["components"].astype(np.float32)
            obj.mean_ = data["mean"].astype(np.float32)
            obj.explained_variance_ = data["explained_variance"].astype(np.float32)
            obj.explained_variance_ratio_ = data["explained_variance_ratio"].astype(np.float32)
            obj.fit_time_sec = float(data["fit_time_sec"][0])
        return obj

