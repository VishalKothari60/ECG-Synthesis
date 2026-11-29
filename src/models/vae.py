"""Conditional 1D convolutional VAE for single ECG beats (comparison model).

Kingma & Welling (2014) VAE, conditioned on the beat class (Sohn et al. 2015
CVAE): the encoder sees the beat plus one-hot label channels, the decoder sees
the latent code concatenated with the one-hot label.

    q(z | x, c) = N(mu(x, c), diag(sigma^2(x, c)))
    p(x | z, c) : Gaussian with fixed variance -> squared-error reconstruction
    p(z)        = N(0, I)

Beats are scaled to [-1, 1] (same as the GAN), so the decoder ends in tanh.
Sampling a new class-c beat: z ~ N(0, I), x = decoder(z, c).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _enc_block(c_in, c_out):
    return nn.Sequential(nn.Conv1d(c_in, c_out, 5, stride=2, padding=2),
                         nn.BatchNorm1d(c_out), nn.LeakyReLU(0.2, inplace=True))


def _dec_block(c_in, c_out):
    return nn.Sequential(nn.ConvTranspose1d(c_in, c_out, 4, stride=2, padding=1),
                         nn.BatchNorm1d(c_out), nn.LeakyReLU(0.2, inplace=True))


class ConvCVAE(nn.Module):
    def __init__(self, seq_len: int = 256, n_classes: int = 3, latent_dim: int = 16,
                 channels=(16, 32, 64, 64)):
        super().__init__()
        n_down = len(channels)
        if seq_len % (2 ** n_down):
            raise ValueError(f"seq_len must be divisible by {2 ** n_down}")
        self.seq_len, self.n_classes, self.latent_dim = seq_len, n_classes, latent_dim
        self.bottom_len, self.bottom_ch = seq_len // 2 ** n_down, channels[-1]

        enc, c_in = [], 1 + n_classes
        for c in channels:
            enc.append(_enc_block(c_in, c))
            c_in = c
        self.encoder = nn.Sequential(*enc, nn.Flatten())
        flat = self.bottom_ch * self.bottom_len
        self.fc_mu = nn.Linear(flat, latent_dim)
        self.fc_logvar = nn.Linear(flat, latent_dim)

        self.fc_dec = nn.Linear(latent_dim + n_classes, flat)
        rev = list(channels[::-1])
        dec = [_dec_block(rev[i], rev[i + 1] if i + 1 < len(rev) else rev[-1] // 2)
               for i in range(len(rev))]
        self.decoder = nn.Sequential(*dec, nn.Conv1d(rev[-1] // 2, 1, 7, padding=3))

    def _onehot(self, labels, dtype):
        return F.one_hot(labels, self.n_classes).to(dtype)

    def encode(self, x: torch.Tensor, labels: torch.Tensor):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        oh = self._onehot(labels, x.dtype).unsqueeze(-1).expand(-1, -1, x.size(-1))
        h = self.encoder(torch.cat([x, oh], dim=1))
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(torch.cat([z, self._onehot(labels, z.dtype)], dim=1))
        h = h.view(-1, self.bottom_ch, self.bottom_len)
        return torch.tanh(self.decoder(h).squeeze(1))

    @staticmethod
    def reparameterize(mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def forward(self, x, labels):
        mu, logvar = self.encode(x, labels)
        return self.decode(self.reparameterize(mu, logvar), labels), mu, logvar

    @torch.no_grad()
    def generate(self, labels: torch.Tensor, batch_size: int = 1024) -> torch.Tensor:
        """Sample one beat per label from the prior (same interface as the GAN generator)."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        outs = []
        for i in range(0, len(labels), batch_size):
            lb = labels[i:i + batch_size].to(device)
            z = torch.randn(len(lb), self.latent_dim, device=device)
            outs.append(self.decode(z, lb).cpu())
        self.train(was_training)
        return torch.cat(outs) if outs else torch.empty(0, self.seq_len)


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(q(z|x) || N(0, I)) per sample, summed over latent dimensions."""
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)


def vae_loss(x, x_hat, mu, logvar, beta: float = 1.0):
    """Negative ELBO (per-sample mean): summed squared error + beta * KL.

    Returns (total, reconstruction, kl) as scalars.
    """
    if x.dim() == 3:
        x = x.squeeze(1)
    recon = F.mse_loss(x_hat, x, reduction="none").sum(dim=1).mean()
    kl = kl_divergence(mu, logvar).mean()
    return recon + beta * kl, recon, kl


def load_vae(path, map_location="cpu") -> ConvCVAE:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = ConvCVAE(ckpt["seq_len"], ckpt["n_classes"], **ckpt["model_config"])
    model.load_state_dict(ckpt["model"])
    return model.eval()
