"""
VAE (Variational Autoencoder) Baseline.

AE와 달리 latent space에 확률 분포를 학습:
  encoder → (μ, σ) → z = μ + σ·ε (reparameterization trick) → decoder
  Loss: L2 + LPIPS + β·KL divergence

StyleGAN prior 없음. AE보다는 latent space가 smooth해서 보간/편집 가능.
"""

import sys
import os

_SFGAN = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../sfgan'))
import importlib.util as _ilu

def _sfgan_import(alias, rel):
    if alias not in sys.modules:
        spec = _ilu.spec_from_file_location(alias, os.path.join(_SFGAN, rel))
        mod = _ilu.module_from_spec(spec)
        sys.modules[alias] = mod
        spec.loader.exec_module(mod)
    return sys.modules[alias]

_encoder_mod = _sfgan_import('_sfgan.encoder4', 'models/encoder.py')
ResNetEncoder = _encoder_mod.ResNetEncoder

import torch
import torch.nn as nn


class VAEDecoder(nn.Module):
    """latent z [B, 512] → 이미지 [B, 3, 256, 256]"""
    def __init__(self, latent_dim=512):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 512 * 8 * 8)
        self.decode = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, z):
        x = self.fc(z).view(-1, 512, 8, 8)
        return self.decode(x)


class VAEEncoder(nn.Module):
    """ResNet34 features → (μ, log_σ²) [B, latent_dim]"""
    def __init__(self, latent_dim=512):
        super().__init__()
        self.backbone = ResNetEncoder(pretrained=True)
        self.gap = nn.AdaptiveAvgPool2d(1)
        # f4: 512ch
        self.fc_mu  = nn.Linear(512, latent_dim)
        self.fc_logvar = nn.Linear(512, latent_dim)

    def forward(self, x):
        feats = self.backbone(x)
        h = self.gap(feats[3]).flatten(1)   # [B, 512]
        mu     = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


class VAEModel(nn.Module):
    def __init__(self, latent_dim=512):
        super().__init__()
        self.encoder = VAEEncoder(latent_dim)
        self.decoder = VAEDecoder(latent_dim)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = (0.5 * logvar).exp()
            eps = torch.randn_like(std)
            return mu + std * eps
        return mu  # inference 시 deterministic

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z   = self.reparameterize(mu, logvar)
        gen = self.decoder(z)
        return gen, mu, logvar

    @torch.no_grad()
    def encode(self, x):
        mu, _ = self.encoder(x)
        return mu
