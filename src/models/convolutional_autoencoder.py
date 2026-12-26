"""Convolutional Autoencoder architecture for 28x28 MNIST images."""

import torch
from torch import nn


class ConvAutoencoder(nn.Module):
    """Spatial Convolutional Autoencoder for 28x28 grayscale images.

    Encoder:
        Conv2d(1 -> c1, k=3, s=2, p=1) + ReLU   [28x28 -> 14x14]
        Conv2d(c1 -> c2, k=3, s=2, p=1) + ReLU  [14x14 -> 7x7]
        Conv2d(c2 -> c3, k=3, s=1, p=1) + ReLU  [7x7 -> 7x7]
        Flatten + Linear(c3 * 7 * 7, latent_dim)

    Decoder:
        Linear(latent_dim, c3 * 7 * 7) + ReLU + Unflatten(c3, 7, 7)
        ConvTranspose2d(c3 -> c2, k=3, s=2, p=1, output_padding=1) + ReLU [7x7 -> 14x14]
        ConvTranspose2d(c2 -> c1, k=3, s=2, p=1, output_padding=1) + ReLU [14x14 -> 28x28]
        Conv2d(c1 -> 1, k=3, s=1, p=1) + Sigmoid                          [28x28 -> 28x28]
    """

    def __init__(
        self,
        latent_dim: int,
        channels: tuple[int, int, int] = (8, 16, 32),
    ) -> None:
        super().__init__()
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")
        if len(channels) != 3:
            raise ValueError(f"channels must have 3 elements, got {channels}")

        c1, c2, c3 = channels
        self.latent_dim = latent_dim
        self.channels = channels
        self._flat_dim = c3 * 7 * 7

        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )
        self.encoder_fc = nn.Linear(self._flat_dim, latent_dim)

        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, self._flat_dim),
            nn.ReLU(),
        )
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(c3, c2, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(c2, c1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.Conv2d(c1, 1, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def _to_image(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            return x.view(x.size(0), 1, 28, 28)
        return x

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode [N, 1, 28, 28] or [N, 784] images to [N, latent_dim]."""
        img = self._to_image(x)
        feat = self.encoder_conv(img).flatten(start_dim=1)
        return self.encoder_fc(feat)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode [N, latent_dim] latent codes to [N, 1, 28, 28] images in [0, 1]."""
        feat = self.decoder_fc(z).view(z.size(0), self.channels[2], 7, 7)
        return self.decoder_conv(feat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode and reconstruct input, preserving [N, 1, 28, 28] or [N, 784] shape."""
        was_flat = x.ndim == 2
        z = self.encode(x)
        recon = self.decode(z)
        if was_flat:
            return recon.view(x.size(0), -1)
        return recon
