"""
Region-Decomposed Face Inversion Model.

구조:
    이미지 → ResNet34 Encoder → multi-scale features
    이미지 → BiSeNet (frozen) → region masks
    feature × mask → 9개 Region Branch → Per-Region W+ Mapper
    → mean_W + Σ W+_region_i → StyleGAN2 (frozen) → generated
    → seg mask 기반 blending (얼굴=generated, 배경=원본)
    → HarmonizationNet → 최종 출력
"""

import torch
import torch.nn as nn

from .parser import FaceParser
from .encoder import ResNetEncoder
from .branches import RegionBranches
from .region_mapper import PerRegionWPlusMapper
from .stylegan_wrapper import StyleGAN2Generator
from .blend_net import make_face_mask, make_swap_mask, blend
from .harmonizer import HarmonizationNet


class RegionInversionModel(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.region_names = list(cfg.REGIONS.keys())

        # ── Frozen ──────────────────────────────────────
        self.parser = FaceParser(cfg.bisenet_weights, cfg.REGIONS, device)

        self.stylegan = StyleGAN2Generator(
            ckpt_path=cfg.stylegan2_ckpt,
            size=cfg.stylegan2_size,
            repo_path=cfg.stylegan2_repo,
            channel_multiplier=cfg.channel_multiplier,
            finetune_layers=cfg.stylegan_finetune_layers,
        )

        # ── Trainable ──────────────────────────────────
        self.encoder = ResNetEncoder(pretrained=True)

        self.branches = RegionBranches(
            region_names=self.region_names,
            encoder_channels=cfg.encoder_channels,
            branch_channels=cfg.branch_channels,
        )

        self.mapper = PerRegionWPlusMapper(
            region_names=self.region_names,
            branch_ch=cfg.branch_channels,
            n_styles=cfg.n_styles,
            style_dim=cfg.style_dim,
        )

        self.harmonizer = HarmonizationNet()

    def _encode(self, x):
        masks = self.parser(x)
        features = self.encoder(x)
        branch_feats = self.branches(features, masks)
        region_w_plus, total_w_plus = self.mapper(branch_feats)
        return masks, branch_feats, region_w_plus, total_w_plus

    def _decode(self, total_w_plus):
        B = total_w_plus.shape[0]
        mean_w = self.stylegan.mean_w
        mean_w = mean_w.unsqueeze(1).expand(B, self.cfg.n_styles, -1)
        final_w = mean_w + total_w_plus
        return self.stylegan(final_w)

    def forward(self, x):
        """
        자기 재구성.

        Returns:
            harmonized:    최종 출력
            generated:     StyleGAN2 raw 출력
            face_mask:     blending mask
            region_w_plus: {name: [B, n_styles, 512]}
        """
        masks, branch_feats, region_w_plus, total_w_plus = self._encode(x)
        generated = self._decode(total_w_plus)

        face_mask = make_face_mask(masks)
        blended = blend(x, generated, face_mask)
        harmonized = self.harmonizer(blended, face_mask)

        return harmonized, generated, face_mask, region_w_plus

    def forward_with_swap(self, x_base, x_donor, donor_region_w_plus, swap_regions):
        """base 얼굴에서 swap_regions만 donor로 교체."""
        masks_base, _, base_region_w, _ = self._encode(x_base)
        masks_donor = self.parser(x_donor)

        total = None
        for name in self.region_names:
            w = donor_region_w_plus[name] if name in swap_regions \
                else base_region_w[name]
            total = w if total is None else total + w

        generated = self._decode(total)

        swap_mask = make_swap_mask(masks_base, masks_donor, swap_regions)
        blended = blend(x_base, generated, swap_mask)
        harmonized = self.harmonizer(blended, swap_mask)

        return harmonized, generated, swap_mask
