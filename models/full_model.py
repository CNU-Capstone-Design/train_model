"""
전체 Generator 조립.

FaceParser   (frozen)  →  masks
ResNetEncoder          →  feature_map  [B, 256, 32, 32]
RegionBranches         →  concat       [B, 576, 32, 32]
NoiseDecoder           →  noise_list   13 × [B, 1, H_l, W_l]
StyleGAN2Generator     →  output image [B, 3, 256, 256]
    ↑ W = mean W (고정), noise = NoiseDecoder 출력
"""

import torch
import torch.nn as nn

from .parser             import FaceParser
from .encoder            import ResNetEncoder
from .branches           import RegionBranches
from .decoder            import NoiseDecoder
from .stylegan_wrapper   import StyleGAN2Generator


class FaceBranchGenerator(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        self.cfg    = cfg
        self.device = device

        # ── Frozen ───────────────────────────────────────
        self.parser = FaceParser(cfg.bisenet_weights, cfg.REGIONS, device)

        # ── Trainable ────────────────────────────────────
        self.encoder = ResNetEncoder(pretrained=True)

        self.branches = RegionBranches(
            region_names     = list(cfg.REGIONS.keys()),
            encoder_channels = self.encoder.channels,    # [64, 128, 256, 512]
            branch_channels  = cfg.branch_out_channels,  # 64
        )

        concat_ch = cfg.branch_out_channels * cfg.num_regions  # 576
        self.noise_decoder = NoiseDecoder(in_channels=concat_ch)

        # StyleGAN2: W는 mean W 고정, noise만 교체
        self.stylegan = StyleGAN2Generator(
            ckpt_path           = cfg.stylegan2_ckpt,
            size                = cfg.stylegan2_size,
            repo_path           = cfg.stylegan2_repo,
            finetune_layers     = cfg.stylegan_finetune_layers,
            channel_multiplier  = getattr(cfg, 'stylegan2_channel_multiplier', 2),
        )

    # ── 내부 헬퍼 ────────────────────────────────────────

    def _get_branch_feats(self, x):
        masks                = self.parser(x)
        features             = self.encoder(x)       # [F1, F2, F3, F4]
        concat, branch_feats = self.branches(features, masks)
        return concat, branch_feats

    def _decode(self, concat):
        noise_list = self.noise_decoder(concat)
        return self.stylegan(noise_list)

    # ── Public API ───────────────────────────────────────

    def forward(self, x):
        """
        일반 순전파 (자기 재구성).

        Returns:
            output      : 재구성 이미지 [B, 3, H, W]
            branch_feats: {name: tensor}  ← swap 시 활용
        """
        concat, branch_feats = self._get_branch_feats(x)
        output = self._decode(concat)
        return output, branch_feats

    def forward_with_swap(self, x, donor_branch_feats: dict, swap_regions: list):
        """base 얼굴에서 swap_regions만 donor feature로 교체해 생성."""
        concat, base_feats = self._get_branch_feats(x)

        composed = {
            name: donor_branch_feats[name] if name in swap_regions
                  else base_feats[name]
            for name in self.cfg.REGIONS
        }

        concat_composed = torch.cat(
            [composed[n] for n in self.cfg.REGIONS], dim=1
        )
        return self._decode(concat_composed)

    def forward_compose_n(self, x_base, region_feats_map: dict):
        """N명에서 region별로 다른 feature를 가져와 합성."""
        concat, base_feats = self._get_branch_feats(x_base)

        composed = {
            name: region_feats_map.get(name, base_feats[name])
            for name in self.cfg.REGIONS
        }

        concat_composed = torch.cat(
            [composed[n] for n in self.cfg.REGIONS], dim=1
        )
        return self._decode(concat_composed)
