"""
Region Branch concat → delta W+ mapper.

branch concat feature [B, branch_ch * n_regions, 16, 16]
    → delta W+ [B, n_styles, 512]

이 delta W+를 pSp의 base W+ codes에 더해서 최종 W+를 만듦.
"""

import torch
import torch.nn as nn


class DeltaWPlusMapper(nn.Module):
    def __init__(self, in_channels: int, n_styles: int = 18, style_dim: int = 512):
        """
        Args:
            in_channels: branch concat 채널 수 (branch_ch * n_regions)
            n_styles: StyleGAN2 W+ 차원 수 (1024→18, 256→14)
            style_dim: 각 style vector 차원 (512)
        """
        super().__init__()
        self.n_styles = n_styles
        self.style_dim = style_dim

        # 공간 정보를 압축하면서 채널 축소
        self.compress = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, stride=2, padding=1, bias=False),  # 16→8
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),   # → [B, 256, 1, 1]
        )

        # 각 style layer에 대한 독립적인 FC
        self.mappers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(256, 512),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Linear(512, style_dim),
            )
            for _ in range(n_styles)
        ])

    def forward(self, x):
        """
        Args:
            x: [B, in_channels, 16, 16]
        Returns:
            delta_w: [B, n_styles, style_dim]
        """
        feat = self.compress(x).squeeze(-1).squeeze(-1)  # [B, 256]

        deltas = []
        for mapper in self.mappers:
            deltas.append(mapper(feat))  # [B, 512]

        return torch.stack(deltas, dim=1)  # [B, n_styles, 512]
