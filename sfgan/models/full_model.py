"""
SF-GAN: Semantic-aware Face GAN Inversion Model.

E4E 확장:
  E4E:  W+ = W_avg + Σ_i(Δw_layer_i)        ← per-layer delta
  Ours: W+ = W_avg + Σ_k(Δw_region_k)        ← per-region delta

각 region의 W+ offset은 해당 region의 masked feature에서만 유도됨.
→ region k를 편집해도 다른 region의 W+ offset에 영향 없음 (수학적 보장).
"""

import torch
import torch.nn as nn

from .parser import FaceParser
from .encoder import ResNetEncoder
from .branches import RegionBranches
from .region_mapper import PerRegionWPlusMapper
from .stylegan_wrapper import StyleGAN2Generator


class SFGANModel(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        self.cfg    = cfg
        self.device = device
        self.region_names = list(cfg.REGIONS.keys())

        # ── Frozen ──────────────────────────────────────────
        self.parser = FaceParser(cfg.bisenet_weights, cfg.REGIONS, device)

        self.stylegan = StyleGAN2Generator(
            ckpt_path=cfg.stylegan2_ckpt,
            size=cfg.stylegan2_size,
            repo_path=cfg.stylegan2_repo,
            channel_multiplier=cfg.channel_multiplier,
            finetune_layers=cfg.stylegan_finetune_layers,
        )

        # ── Trainable ────────────────────────────────────────
        self.encoder = ResNetEncoder(pretrained=True)

        self.branches = RegionBranches(
            region_names=self.region_names,
            encoder_channels=cfg.encoder_channels,
            branch_channels=cfg.branch_channels,
        )

        # E4E와의 차이: per-LAYER → per-REGION mapper
        self.mapper = PerRegionWPlusMapper(
            region_names=self.region_names,
            branch_ch=cfg.branch_channels,
            n_styles=cfg.n_styles,
            style_dim=cfg.style_dim,
        )

    def encode(self, x):
        """
        이미지 → (region_w_plus dict, total_w_plus)
        total_w_plus: [B, n_styles, 512]  ← Σ_k(Δw_region_k)
        """
        masks        = self.parser(x)
        features     = self.encoder(x)
        branch_feats = self.branches(features, masks)
        region_w_plus, total_w_plus = self.mapper(branch_feats)
        return region_w_plus, total_w_plus

    def decode(self, total_w_plus):
        """
        W+ = W_avg + total_w_plus → StyleGAN2 → 이미지
        """
        B      = total_w_plus.shape[0]
        mean_w = self.stylegan.mean_w.unsqueeze(1).expand(B, self.cfg.n_styles, -1)
        final_w = mean_w + total_w_plus
        return self.stylegan(final_w)

    def forward(self, x):
        """
        재구성 forward.

        Returns:
            generated:    StyleGAN2 출력 [-1,1]
            total_w_plus: W+ offset [B, n_styles, 512]  (W-norm loss용)
            region_w_plus: {name: [B, n_styles, 512]}   (swap용)
        """
        region_w_plus, total_w_plus = self.encode(x)
        generated = self.decode(total_w_plus)
        return generated, total_w_plus, region_w_plus

    @torch.no_grad()
    def swap(self, x_base, x_donor, swap_regions):
        """
        base 얼굴의 swap_regions를 donor로 교체.
        논문 qualitative 실험용.
        """
        base_region_w, _  = self.encode(x_base)
        donor_region_w, _ = self.encode(x_donor)

        total = None
        for name in self.region_names:
            w = donor_region_w[name] if name in swap_regions else base_region_w[name]
            total = w if total is None else total + w

        return self.decode(total)
