"""
Component Adaptive Modulation (CAM).

Frozen StyleGAN2의 각 해상도 레이어 출력에
region별 독립 affine transform을 적용.

feature_out = feature + Σ_k (gamma_k * mask_k * feature + beta_k * mask_k)

각 region의 style code가 해당 region의 feature만 조절하므로,
decoder 내에서도 region 분리가 유지된다.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CAMLayer(nn.Module):
    """단일 해상도에서의 CAM."""

    def __init__(self, feat_ch, style_dim, region_names, hidden_dim=128):
        super().__init__()
        self.region_names = region_names

        # 각 region마다 style → (gamma, beta) 변환
        self.affine = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(style_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, feat_ch * 2),  # gamma + beta
            )
            for name in region_names
        })

    def forward(self, feature, masks, region_styles):
        """
        Args:
            feature: [B, C, H, W]  frozen StyledConv 출력
            masks: {name: [B, 1, H_orig, W_orig]}
            region_styles: {name: [B, style_dim]}
        Returns:
            modulated: [B, C, H, W]
        """
        H, W = feature.shape[2], feature.shape[3]
        residual = torch.zeros_like(feature)

        for name in self.region_names:
            if name == 'background':
                continue  # 배경은 CAM 적용하지 않음

            mask = F.interpolate(masks[name], size=(H, W), mode='nearest')
            params = self.affine[name](region_styles[name])  # [B, C*2]
            gamma, beta = params.chunk(2, dim=1)  # [B, C] each
            gamma = gamma.unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
            beta = beta.unsqueeze(-1).unsqueeze(-1)

            # 해당 region에만 affine 적용
            residual = residual + mask * (gamma * feature + beta)

        return feature + residual * 0.1  # scale down for stability
