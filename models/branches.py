"""
Multi-Scale Region Branch 모듈.

각 branch는 4개 scale의 feature map을 점진적으로 합침:
    F1 × mask (64,64) → conv → downsample (32,32)
    concat F2 × mask  → conv → downsample (16,16)
    concat F3 × mask  → conv → downsample (8,8)
    concat F4 × mask  → conv → branch output (8,8)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class MultiScaleBranch(nn.Module):
    """
    단일 region에 대한 multi-scale branch.

    encoder_channels: [64, 128, 256, 512]  (각 scale의 채널 수)
    branch_ch: branch 내부 채널 수 (기본 64)
    """

    def __init__(self, encoder_channels, branch_ch=64):
        super().__init__()
        c1, c2, c3, c4 = encoder_channels

        # scale 1: F1 (64ch) → branch_ch
        self.conv1 = ConvBlock(c1, branch_ch)

        # scale 2: (branch_ch + c2) → branch_ch
        self.conv2 = ConvBlock(branch_ch + c2, branch_ch)

        # scale 3: (branch_ch + c3) → branch_ch
        self.conv3 = ConvBlock(branch_ch + c3, branch_ch)

        # scale 4: (branch_ch + c4) → branch_ch
        self.conv4 = ConvBlock(branch_ch + c4, branch_ch)

    def forward(self, features, mask):
        """
        Args:
            features: [F1, F2, F3, F4]  각각 다른 scale
            mask: [B, 1, H_orig, W_orig]  원본 해상도 마스크
        Returns:
            out: [B, branch_ch, 8, 8]
        """
        f1, f2, f3, f4 = features

        # scale 1: 64×64
        m1 = F.interpolate(mask, size=f1.shape[2:], mode='nearest')
        x = self.conv1(f1 * m1)

        # downsample → 32×32, concat F2
        x = F.interpolate(x, size=f2.shape[2:], mode='bilinear', align_corners=False)
        m2 = F.interpolate(mask, size=f2.shape[2:], mode='nearest')
        x = self.conv2(torch.cat([x, f2 * m2], dim=1))

        # downsample → 16×16, concat F3
        x = F.interpolate(x, size=f3.shape[2:], mode='bilinear', align_corners=False)
        m3 = F.interpolate(mask, size=f3.shape[2:], mode='nearest')
        x = self.conv3(torch.cat([x, f3 * m3], dim=1))

        # downsample → 8×8, concat F4
        x = F.interpolate(x, size=f4.shape[2:], mode='bilinear', align_corners=False)
        m4 = F.interpolate(mask, size=f4.shape[2:], mode='nearest')
        x = self.conv4(torch.cat([x, f4 * m4], dim=1))

        return x  # [B, branch_ch, 8, 8]


class RegionBranches(nn.Module):
    """
    region_names에 해당하는 독립 multi-scale branch 집합.

    forward:
        features : [F1, F2, F3, F4]  (encoder 출력)
        masks    : {name: [B, 1, H', W']}  (parser 출력)
    returns:
        concat       : [B, branch_ch * n_regions, 8, 8]
        branch_feats : {name: [B, branch_ch, 8, 8]}  (swap용)
    """

    def __init__(self, region_names: list,
                 encoder_channels: list = None,
                 branch_channels: int = 64):
        super().__init__()
        if encoder_channels is None:
            encoder_channels = [64, 128, 256, 512]

        self.region_names = region_names
        self.branch_channels = branch_channels

        self.branches = nn.ModuleDict({
            name: MultiScaleBranch(encoder_channels, branch_channels)
            for name in region_names
        })

    def forward(self, features, masks):
        branch_feats = {}

        for name in self.region_names:
            mask = masks[name]
            branch_feats[name] = self.branches[name](features, mask)

        concat = torch.cat(
            [branch_feats[n] for n in self.region_names], dim=1
        )

        return concat, branch_feats
