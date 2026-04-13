"""
Simple Autoencoder Baseline.

StyleGAN prior 없이 ResNet34 encoder + CNN decoder만 사용.
→ "StyleGAN prior가 왜 필요한가"를 보여주는 하한선 baseline.

Loss: L2 + LPIPS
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

_encoder_mod = _sfgan_import('_sfgan.encoder2', 'models/encoder.py')
ResNetEncoder = _encoder_mod.ResNetEncoder

import torch
import torch.nn as nn


class CNNDecoder(nn.Module):
    """
    Multi-scale feature → 256×256 이미지.
    encoder의 f4 [B, 512, 8, 8] → upsample → [B, 3, 256, 256]
    """
    def __init__(self):
        super().__init__()
        self.decode = nn.Sequential(
            # 8 → 16
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            # 16 → 32
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            # 32 → 64
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            # 64 → 128
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            # 128 → 256
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, f4):
        return self.decode(f4)


class SimpleAEModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ResNetEncoder(pretrained=True)
        self.decoder = CNNDecoder()

    def forward(self, x):
        feats = self.encoder(x)
        f4 = feats[3]           # [B, 512, 8, 8]
        gen = self.decoder(f4)  # [B, 3, 256, 256]
        return gen
