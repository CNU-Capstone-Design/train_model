"""
Harmonization Network.

BlendNet의 naive blend 결과에서 조명/색감/텍스처 이질감을 보정.

입력: naive_blend(3ch) + blend_mask(1ch) = 4ch
    mask를 같이 주는 이유: 경계 부근에 집중해서 보정해야 하므로
출력: harmonized image (3ch)

잔차 학습 (residual learning):
    harmonized = naive_blend + residual
    → 대부분은 그대로 두고 이질감 있는 부분만 수정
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


class HarmonizationNet(nn.Module):
    def __init__(self, n_res_blocks=4):
        super().__init__()

        # 입력: naive_blend(3) + mask(1) = 4ch
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 32, 7, padding=3, bias=False),
            nn.InstanceNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),   # 128
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),  # 64
            nn.InstanceNorm2d(128),
            nn.ReLU(inplace=True),
        )

        # ResBlock으로 조명/색감 조정
        self.res_blocks = nn.Sequential(
            *[ResBlock(128) for _ in range(n_res_blocks)]
        )

        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 128
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 256
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            nn.InstanceNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 7, padding=3),
            nn.Tanh(),
        )

    def forward(self, naive_blend, mask):
        """
        Args:
            naive_blend: [B, 3, H, W]  blendnet 출력 (이질감 있음)
            mask: [B, 1, H, W]  refined blend mask
        Returns:
            harmonized: [B, 3, H, W]  보정된 이미지
        """
        x = torch.cat([naive_blend, mask], dim=1)  # [B, 4, H, W]
        feat = self.encoder(x)
        feat = self.res_blocks(feat)
        residual = self.decoder(feat)  # [B, 3, H, W]  range [-1, 1]

        # 잔차를 mask 영역 경계 부근에만 적용 (scale down)
        harmonized = naive_blend + residual * 0.1

        # [-1, 1] 범위 유지
        return harmonized.clamp(-1, 1)
