"""
PatchGAN Discriminator (70×70).
pix2pix 구조 그대로 사용.
"""

import torch.nn as nn


class PatchGAN(nn.Module):
    def __init__(self, in_channels: int = 3, ndf: int = 64):
        super().__init__()

        def block(in_ch, out_ch, stride=2, norm=True):
            layers = [nn.Conv2d(in_ch, out_ch, 4, stride, 1, bias=not norm)]
            if norm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(in_channels, ndf,      norm=False),  # 256 → 128
            *block(ndf,         ndf * 2),               # 128 → 64
            *block(ndf * 2,     ndf * 4),               # 64  → 32
            *block(ndf * 4,     ndf * 8, stride=1),     # 32  → 32
            nn.Conv2d(ndf * 8, 1, 4, stride=1, padding=1),  # → 31×31 patch
        )

    def forward(self, x):
        return self.model(x)
