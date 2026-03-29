"""
Multi-Scale Region Branch.

pSp encoder의 3-level feature (c1, c2, c3)를 region mask와 곱하여
점진적으로 합치는 구조.

    c1 × mask (64,64) → conv → downsample (32,32)
    concat c2 × mask  → conv → downsample (16,16)
    concat c3 × mask  → conv → output (16,16)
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
    def __init__(self, feat_channels, branch_ch=64):
        """
        Args:
            feat_channels: [128, 256, 512]  (c1, c2, c3 채널 수)
            branch_ch: branch 내부 채널 수
        """
        super().__init__()
        c1_ch, c2_ch, c3_ch = feat_channels

        self.conv1 = ConvBlock(c1_ch, branch_ch)           # c1: 128 → 64
        self.conv2 = ConvBlock(branch_ch + c2_ch, branch_ch)  # 64+256 → 64
        self.conv3 = ConvBlock(branch_ch + c3_ch, branch_ch)  # 64+512 → 64

    def forward(self, features, mask):
        """
        Args:
            features: [c1, c2, c3]
            mask: [B, 1, H, W]  원본 해상도
        Returns:
            out: [B, branch_ch, 16, 16]
        """
        c1, c2, c3 = features

        # scale 1: 64×64
        m1 = F.interpolate(mask, size=c1.shape[2:], mode='nearest')
        x = self.conv1(c1 * m1)

        # downsample → 32×32, concat c2
        x = F.interpolate(x, size=c2.shape[2:], mode='bilinear', align_corners=False)
        m2 = F.interpolate(mask, size=c2.shape[2:], mode='nearest')
        x = self.conv2(torch.cat([x, c2 * m2], dim=1))

        # downsample → 16×16, concat c3
        x = F.interpolate(x, size=c3.shape[2:], mode='bilinear', align_corners=False)
        m3 = F.interpolate(mask, size=c3.shape[2:], mode='nearest')
        x = self.conv3(torch.cat([x, c3 * m3], dim=1))

        return x  # [B, branch_ch, 16, 16]


class RegionBranches(nn.Module):
    def __init__(self, region_names, feat_channels=None, branch_channels=64):
        super().__init__()
        if feat_channels is None:
            feat_channels = [128, 256, 512]

        self.region_names = region_names
        self.branch_channels = branch_channels

        self.branches = nn.ModuleDict({
            name: MultiScaleBranch(feat_channels, branch_channels)
            for name in region_names
        })

    def forward(self, features, masks):
        branch_feats = {}
        for name in self.region_names:
            branch_feats[name] = self.branches[name](features, masks[name])

        concat = torch.cat(
            [branch_feats[n] for n in self.region_names], dim=1
        )
        return concat, branch_feats
