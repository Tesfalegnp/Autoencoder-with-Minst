"""Variational Autoencoder (VAE) architecture, reparameterization, and ELBO/beta-VAE loss."""

import torch
from torch import nn
import torch.nn.functional as F


class VariationalAutoencoder(nn.Module):
    """Fully connected Variational Autoencoder for 28x28 MNIST digits.

    Encoder: 784 -> 256 (ReLU) -> 128 (ReLU) -> (mu, logvar) in R^latent_dim
    Decoder: latent_dim -> 128 (ReLU) -> 256 (ReLU) -> 784 (Sigmoid)
    """

    def __init__(
        self,
        latent_dim: int,
        input_dim: int = 784,
        hidden_dims: tuple[int, int] = (256, 128),
    ) -> None:
        super().__init__()
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")
        if len(hidden_dims) != 2:
            raise ValueError(f"hidden_dims must have 2 elements, got {hidden_dims}")

        h1, h2 = hidden_dims
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim

        self.encoder_trunk = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(h2, latent_dim)
        self.fc_logvar = nn.Linear(h2, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, h2),
            nn.ReLU(),
            nn.Linear(h2, h1),
            nn.ReLU(),
            nn.Linear(h1, input_dim),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return posterior (mu, logvar) each of shape [N, latent_dim]."""
        if x.ndim == 4:
            x = x.view(x.size(0), -1)
        h = self.encoder_trunk(x)
        mu = self.fc_mu(h)
        logvar = torch.clamp(self.fc_logvar(h), min=-20.0, max=20.0)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample z = mu + sigma * eps, eps ~ N(0, I)."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent codes [N, latent_dim] into [N, 784] images in (0, 1)."""
        return self.decoder(z)

    def forward(
        self,
        x: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (reconstruction, mu, logvar, z).

        Preserves spatial shape [N, 1, 28, 28] if input was 4D, else [N, 784].
        """
        is_image = x.ndim == 4
        mu, logvar = self.encode(x)
        z = mu if deterministic else self.reparameterize(mu, logvar)
        recon = self.decode(z)
        if is_image:
            recon = recon.view(x.size(0), 1, 28, 28)
        return recon, mu, logvar, z

    def sample_prior(
        self,
        n_samples: int = 16,
        device: str | torch.device = "cpu",
        seed: int | None = None,
    ) -> torch.Tensor:
        """Sample z ~ N(0, I) and decode into [n_samples, 1, 28, 28] images."""
        gen = None
        if seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)
        z = torch.randn(n_samples, self.latent_dim, generator=gen, device=device)
        with torch.no_grad():
            imgs = self.decode(z).view(n_samples, 1, 28, 28)
        return imgs


def compute_vae_loss(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 0.001,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (total_loss, recon_mse, kl_div).

    - recon_mse: mean squared error averaged over batch and 784 pixels.
    - kl_div: mean KL(N(mu, sigma^2) || N(0, I)) per sample in nats.
    - total_loss = recon_mse + beta * kl_div.
    """
    if reconstruction.shape != target.shape:
        target = target.view_as(reconstruction)
    recon_mse = F.mse_loss(reconstruction, target, reduction="mean")
    kl_per_sample = -0.5 * torch.sum(
        1.0 + logvar - mu.pow(2) - logvar.exp(),
        dim=1,
    )
    kl_div = torch.mean(kl_per_sample)
    total_loss = recon_mse + beta * kl_div
    return total_loss, recon_mse, kl_div

