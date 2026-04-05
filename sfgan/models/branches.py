"""
Multi-Scale Region Branch.

각 branch는 4개 scale feature를 점진적으로 합침:
    F1 × mask (64,64) → conv → down (32,32)
    concat F2 × mask  → conv → down (16,16)
    concat F3 × mask  → conv → down (8,8)
    concat F4 × mask  → conv → output (8,8)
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
    def __init__(self, encoder_channels, branch_ch=64):
        super().__init__()
        c1, c2, c3, c4 = encoder_channels
        self.conv1 = ConvBlock(c1, branch_ch)
        self.conv2 = ConvBlock(branch_ch + c2, branch_ch)
        self.conv3 = ConvBlock(branch_ch + c3, branch_ch)
        self.conv4 = ConvBlock(branch_ch + c4, branch_ch)

    def forward(self, features, mask):
        f1, f2, f3, f4 = features

        m1 = F.interpolate(mask, size=f1.shape[2:], mode='nearest')
        x = self.conv1(f1 * m1)

        x = F.interpolate(x, size=f2.shape[2:], mode='bilinear', align_corners=False)
        m2 = F.interpolate(mask, size=f2.shape[2:], mode='nearest')
        x = self.conv2(torch.cat([x, f2 * m2], dim=1))

        x = F.interpolate(x, size=f3.shape[2:], mode='bilinear', align_corners=False)
        m3 = F.interpolate(mask, size=f3.shape[2:], mode='nearest')
        x = self.conv3(torch.cat([x, f3 * m3], dim=1))

        x = F.interpolate(x, size=f4.shape[2:], mode='bilinear', align_corners=False)
        m4 = F.interpolate(mask, size=f4.shape[2:], mode='nearest')
        x = self.conv4(torch.cat([x, f4 * m4], dim=1))

        return x  # [B, branch_ch, 8, 8]


class RegionBranches(nn.Module):
    def __init__(self, region_names, encoder_channels, branch_channels=64):
        super().__init__()
        self.region_names = region_names
        self.branches = nn.ModuleDict({
            name: MultiScaleBranch(encoder_channels, branch_channels)
            for name in region_names
        })

    def forward(self, features, masks):
        branch_feats = {}
        for name in self.region_names:
            branch_feats[name] = self.branches[name](features, masks[name])
        return branch_feats
