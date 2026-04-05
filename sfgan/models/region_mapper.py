"""
Per-Region W+ Mapper.

각 region branch가 독립적으로 자신의 W+ 기여분을 생성.
최종 W+ = Σ W+_region_i

swap 시 특정 region의 W+ 기여분만 교체하면 해당 부위만 변경됨.
"""

import torch
import torch.nn as nn


class SingleRegionMapper(nn.Module):
    """단일 region의 branch feature → W+ 기여분."""

    def __init__(self, branch_ch, n_styles, style_dim=512):
        super().__init__()

        self.compress = nn.Sequential(
            nn.Conv2d(branch_ch, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )

        self.fc = nn.Sequential(
            nn.Linear(128, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, n_styles * style_dim),
        )

        self.n_styles = n_styles
        self.style_dim = style_dim

    def forward(self, x):
        """
        Args:
            x: [B, branch_ch, 8, 8]
        Returns:
            w_plus: [B, n_styles, style_dim]
        """
        feat = self.compress(x).squeeze(-1).squeeze(-1)  # [B, 128]
        out = self.fc(feat)  # [B, n_styles * style_dim]
        return out.view(-1, self.n_styles, self.style_dim)


class PerRegionWPlusMapper(nn.Module):
    """
    각 region마다 독립 mapper.
    최종 W+ = Σ mapper_i(branch_feat_i)
    """

    def __init__(self, region_names, branch_ch, n_styles, style_dim=512):
        super().__init__()
        self.region_names = region_names

        self.mappers = nn.ModuleDict({
            name: SingleRegionMapper(branch_ch, n_styles, style_dim)
            for name in region_names
        })

    def forward(self, branch_feats):
        """
        Args:
            branch_feats: {region_name: [B, branch_ch, 8, 8]}
        Returns:
            region_w_plus: {region_name: [B, n_styles, style_dim]}
            total_w_plus:  [B, n_styles, style_dim]  (모든 region의 합)
        """
        region_w_plus = {}
        total = None

        for name in self.region_names:
            w = self.mappers[name](branch_feats[name])
            region_w_plus[name] = w
            total = w if total is None else total + w

        return region_w_plus, total
