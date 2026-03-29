"""
Re-coloring Network.

V1의 HarmonizationNet 대체.
조명/색감 차이를 보정하면서 얼굴과 배경의 이질감을 제거.
"""

import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.InstanceNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.InstanceNorm2d(ch),
        )

    def forward(self, x):
        return x + self.block(x)


class RecoloringNet(nn.Module):
    def __init__(self, n_res_blocks=4):
        super().__init__()

        # 입력: blended(3) + mask(1) = 4ch
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 32, 7, padding=3, bias=False),
            nn.InstanceNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(128),
            nn.ReLU(inplace=True),
        )

        self.res_blocks = nn.Sequential(
            *[ResBlock(128) for _ in range(n_res_blocks)]
        )

        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            nn.InstanceNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 7, padding=3),
            nn.Tanh(),
        )

    def forward(self, blended, mask):
        x = torch.cat([blended, mask], dim=1)
        feat = self.encoder(x)
        feat = self.res_blocks(feat)
        residual = self.decoder(feat)
        return (blended + residual * 0.1).clamp(-1, 1)
