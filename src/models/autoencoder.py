"""Fully connected baseline Autoencoder for 28x28 MNIST digits."""

import torch
from torch import nn


class FullyConnectedAutoencoder(nn.Module):
    """MLP Autoencoder: 784 -> 256 -> 128 -> z -> 128 -> 256 -> 784.

    Uses ReLU hidden activations and Sigmoid output activation for [0, 1] pixels.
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

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, h2),
            nn.ReLU(),
            nn.Linear(h2, h1),
            nn.ReLU(),
            nn.Linear(h1, input_dim),
            nn.Sigmoid(),
        )

    def _flatten_if_needed(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            return x.view(x.size(0), -1)
        return x

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode [N, 784] or [N, 1, 28, 28] tensor into [N, latent_dim]."""
        return self.encoder(self._flatten_if_needed(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent codes [N, latent_dim] into [N, 784] pixels in [0, 1]."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input x, preserving input shape ([N, 784] or [N, 1, 28, 28])."""
        is_image = x.ndim == 4
        z = self.encode(x)
        recon = self.decode(z)
        if is_image:
            return recon.view(x.size(0), 1, 28, 28)
        return recon

