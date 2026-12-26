"""Unit tests for FC-AE, Conv-AE, PCA, and VAE architectures, losses, and persistence."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.autoencoder import FullyConnectedAutoencoder
from src.models.convolutional_autoencoder import ConvAutoencoder
from src.models.pca import PCAReconstructor
from src.models.vae import VariationalAutoencoder, compute_vae_loss


@pytest.mark.parametrize("latent_dim", [16, 32, 64, 128])
def test_fc_autoencoder_shapes_and_range(latent_dim: int) -> None:
    model = FullyConnectedAutoencoder(latent_dim=latent_dim)
    x_flat = torch.rand(8, 784)
    with torch.no_grad():
        z = model.encode(x_flat)
        recon = model(x_flat)
        x_img = torch.rand(4, 1, 28, 28)
        recon_img = model(x_img)
    assert tuple(z.shape) == (8, latent_dim)
    assert tuple(recon.shape) == (8, 784)
    assert float(recon.min()) >= 0.0 and float(recon.max()) <= 1.0
    assert tuple(recon_img.shape) == (4, 1, 28, 28)


@pytest.mark.parametrize("latent_dim", [16, 32, 64, 128])
def test_conv_autoencoder_shapes_and_range(latent_dim: int) -> None:
    model = ConvAutoencoder(latent_dim=latent_dim)
    x_img = torch.rand(5, 1, 28, 28)
    with torch.no_grad():
        z = model.encode(x_img)
        recon = model(x_img)
    assert tuple(z.shape) == (5, latent_dim)
    assert tuple(recon.shape) == (5, 1, 28, 28)
    assert float(recon.min()) >= 0.0 and float(recon.max()) <= 1.0


@pytest.mark.parametrize("latent_dim", [16, 32])
def test_pca_fit_reconstruct_and_save_load(tmp_path: Path, latent_dim: int) -> None:
    rng = np.random.default_rng(42)
    x_train = rng.uniform(0.0, 1.0, size=(200, 784)).astype(np.float32)
    x_test = rng.uniform(0.0, 1.0, size=(12, 784)).astype(np.float32)

    pca = PCAReconstructor(n_components=latent_dim, random_state=42).fit(x_train)
    z = pca.encode(x_test)
    recon = pca.reconstruct(x_test)
    assert z.shape == (12, latent_dim)
    assert recon.shape == (12, 784)
    assert 0.0 < pca.total_explained_variance_ratio <= 1.0

    save_path = pca.save(tmp_path / f"pca_{latent_dim}d.npz")
    loaded = PCAReconstructor.load(save_path)
    assert np.allclose(recon, loaded.reconstruct(x_test), atol=1e-6)


@pytest.mark.parametrize("latent_dim", [16, 32, 64, 128])
def test_vae_reparameterization_loss_and_prior_sampling(latent_dim: int) -> None:
    vae = VariationalAutoencoder(latent_dim=latent_dim)
    x = torch.rand(6, 784)

    recon_det1, mu1, logvar1, z1 = vae(x, deterministic=True)
    recon_det2, _, _, z2 = vae(x, deterministic=True)
    assert tuple(recon_det1.shape) == (6, 784)
    assert torch.allclose(z1, mu1)
    assert torch.allclose(recon_det1, recon_det2)

    recon_stoch, mu, logvar, z_stoch = vae(x, deterministic=False)
    assert not torch.allclose(z_stoch, mu)

    # Check gradients flow through reparameterization
    total_loss, recon_mse, kl_div = compute_vae_loss(recon_stoch, x, mu, logvar, beta=0.001)
    assert total_loss.item() > 0.0
    assert recon_mse.item() >= 0.0
    assert kl_div.item() >= 0.0
    total_loss.backward()
    assert vae.fc_mu.weight.grad is not None
    assert vae.fc_logvar.weight.grad is not None

    samples = vae.sample_prior(n_samples=10, seed=42)
    assert tuple(samples.shape) == (10, 1, 28, 28)
    assert float(samples.min()) >= 0.0 and float(samples.max()) <= 1.0


def test_pytorch_model_save_load_roundtrip(tmp_path: Path) -> None:
    ae = FullyConnectedAutoencoder(latent_dim=32)
    ae.eval()
    x = torch.rand(3, 784)
    expected = ae(x).detach()

    ckpt = tmp_path / "ae_32.pt"
    torch.save({"model_state_dict": ae.state_dict(), "latent_dim": 32}, ckpt)

    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    reloaded = FullyConnectedAutoencoder(latent_dim=payload["latent_dim"])
    reloaded.load_state_dict(payload["model_state_dict"])
    reloaded.eval()
    assert torch.allclose(expected, reloaded(x))
