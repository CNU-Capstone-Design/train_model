"""
Noise Decoder.

Branch concat feature → StyleGAN2 각 레이어의 noise 텐서 생성.

StyleGAN2에서 noise는 각 conv layer 직후에 더해지는 공간 텐서:
    out = styled_conv(input) + noise_weight * noise

입력:  [B, branch_ch * n_regions, H/8, W/8]  예) [B, 576, 32, 32]
출력:  list of [B, 1, H_l, W_l]  (StyleGAN2 각 레이어 해상도에 맞춘 noise)

256×256 StyleGAN2 기준 noise 레이어 수 = 13
    4,  8,  8,  16, 16, 32, 32, 64, 64, 128, 128, 256, 256
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# 256×256 StyleGAN2의 noise 레이어별 해상도
NOISE_SIZES_256 = [4, 8, 8, 16, 16, 32, 32, 64, 64, 128, 128, 256, 256]


class NoiseDecoder(nn.Module):
    def __init__(self, in_channels: int,
                 noise_sizes: list = None):
        """
        Args:
            in_channels : branch concat 채널 수  (e.g. 576)
            noise_sizes : StyleGAN2 각 레이어의 noise 해상도 리스트
                          기본값 = NOISE_SIZES_256 (256×256 기준)
        """
        super().__init__()
        self.noise_sizes = noise_sizes or NOISE_SIZES_256

        # 1. 채널 압축 (공간 구조 유지)
        self.compress = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # 2. 각 noise 레이어마다 독립된 1×1 conv (64ch → 1ch)
        #    해상도별로 같은 크기가 2개씩 묶여 있어서 unique 사이즈만 만듦
        unique_sizes = sorted(set(self.noise_sizes))
        self.to_noise = nn.ModuleDict({
            str(s): nn.Conv2d(64, 1, 1)
            for s in unique_sizes
        })

    def forward(self, x: torch.Tensor) -> list:
        """
        Args:
            x: [B, in_channels, H, W]
        Returns:
            noise_list: list of [B, 1, H_l, W_l]
                        len = len(self.noise_sizes) = 13 (256×256 기준)
        """
        feat = self.compress(x)  # [B, 64, H, W]

        noise_list = []
        for size in self.noise_sizes:
            # feature map을 해당 해상도로 resize
            resized = F.interpolate(feat, size=(size, size),
                                    mode='bilinear', align_corners=False)
            # 1채널로 projection
            noise = self.to_noise[str(size)](resized)  # [B, 1, size, size]
            noise_list.append(noise)

        return noise_list  # 13개 텐서 리스트
