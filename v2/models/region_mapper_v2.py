"""
Per-Region Wr+ Mapper (V2).

V1과의 차이:
- 각 region mapper가 W+ 전체가 아닌, 해당 region에 관련된
  style layer에 더 강하게 기여하도록 learnable layer attention 포함
- 각 mapper에서 CAM용 style vector도 함께 출력
"""

import torch
import torch.nn as nn


class SingleRegionMapperV2(nn.Module):
    def __init__(self, branch_ch, n_styles, style_dim=512):
        super().__init__()
        self.n_styles = n_styles
        self.style_dim = style_dim

        self.compress = nn.Sequential(
            nn.Conv2d(branch_ch, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )

        # W+ codes 생성
        self.fc_wplus = nn.Sequential(
            nn.Linear(128, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, n_styles * style_dim),
        )

        # CAM용 style vector (해상도별 공유)
        self.fc_cam_style = nn.Sequential(
            nn.Linear(128, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, style_dim),
        )

        # layer attention: 이 region이 어떤 style layer에 강하게 기여할지
        self.layer_attn = nn.Parameter(torch.ones(n_styles))

    def forward(self, x):
        """
        Returns:
            w_plus: [B, n_styles, style_dim]  (layer attention 적용됨)
            cam_style: [B, style_dim]  (CAM 모듈에 전달)
        """
        feat = self.compress(x).squeeze(-1).squeeze(-1)  # [B, 128]

        w_plus = self.fc_wplus(feat).view(-1, self.n_styles, self.style_dim)
        attn = torch.sigmoid(self.layer_attn)  # [n_styles], 0~1
        w_plus = w_plus * attn.unsqueeze(0).unsqueeze(-1)  # layer별 가중

        cam_style = self.fc_cam_style(feat)  # [B, style_dim]

        return w_plus, cam_style


class PerRegionWPlusMapperV2(nn.Module):
    def __init__(self, region_names, branch_ch, n_styles, style_dim=512):
        super().__init__()
        self.region_names = region_names
        self.mappers = nn.ModuleDict({
            name: SingleRegionMapperV2(branch_ch, n_styles, style_dim)
            for name in region_names
        })

    def forward(self, branch_feats):
        """
        Returns:
            region_w_plus: {name: [B, n_styles, style_dim]}
            region_cam_styles: {name: [B, style_dim]}
            total_w_plus: [B, n_styles, style_dim]
        """
        region_w_plus = {}
        region_cam_styles = {}
        total = None

        for name in self.region_names:
            w, cam_s = self.mappers[name](branch_feats[name])
            region_w_plus[name] = w
            region_cam_styles[name] = cam_s
            total = w if total is None else total + w

        return region_w_plus, region_cam_styles, total
