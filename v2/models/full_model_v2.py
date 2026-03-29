"""
SF-GAN V2: Semantically Factorized GAN Inversion.

V1 대비 추가:
    - Face Icon Branch: 전체 얼굴 구조 보존 (ConstantInput에 residual)
    - CAM: decoder 각 레이어에서 region별 독립 style modulation
    - Wr+ Mapper: layer attention + CAM style 출력
    - Re-coloring Net: 조명/색감 보정

파이프라인:
    이미지 → Encoder → multi-scale features [F1~F4]
    이미지 → BiSeNet → region masks
    F4 → Face Icon Branch → icon [B, 512, 4, 4]
    features × masks → Region Branches → branch_feats
    branch_feats → Per-Region Wr+ Mapper → region W+, CAM styles
    StyleGAN2 (frozen, step-through):
        ConstantInput + Face Icon → conv1
        각 레이어 출력에 CAM(masks, CAM styles) 적용
        W+ = mean_W + Σ region_W+
    → generated
    → seg mask blending (얼굴=generated, 배경=원본)
    → Re-coloring Net → 최종 출력
"""

import torch
import torch.nn as nn

from .parser import FaceParser
from .encoder import ResNetEncoder
from .branches import RegionBranches
from .face_icon import FaceIconBranch
from .region_mapper_v2 import PerRegionWPlusMapperV2
from .stylegan_wrapper_v2 import StyleGAN2GeneratorV2
from .recoloring import RecoloringNet
from .blend_net import make_face_mask, make_swap_mask, blend


class SFGANv2(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.region_names = list(cfg.REGIONS.keys())

        # ── Frozen ──────────────────────────────────────
        self.parser = FaceParser(cfg.bisenet_weights, cfg.REGIONS, device)

        self.stylegan = StyleGAN2GeneratorV2(
            ckpt_path=cfg.stylegan2_ckpt,
            size=cfg.stylegan2_size,
            repo_path=cfg.stylegan2_repo,
            channel_multiplier=cfg.channel_multiplier,
            region_names=self.region_names,
            cam_hidden_dim=cfg.cam_hidden_dim,
            style_dim=cfg.style_dim,
        )

        # ── Trainable ──────────────────────────────────
        self.encoder = ResNetEncoder(pretrained=True)

        self.face_icon = FaceIconBranch(
            in_ch=cfg.encoder_channels[-1],  # 512
            out_ch=cfg.face_icon_ch,         # 512
        )

        self.branches = RegionBranches(
            region_names=self.region_names,
            encoder_channels=cfg.encoder_channels,
            branch_channels=cfg.branch_channels,
        )

        self.mapper = PerRegionWPlusMapperV2(
            region_names=self.region_names,
            branch_ch=cfg.branch_channels,
            n_styles=cfg.n_styles,
            style_dim=cfg.style_dim,
        )

        self.recoloring = RecoloringNet()

    def _encode(self, x):
        masks = self.parser(x)
        features = self.encoder(x)
        icon = self.face_icon(features[-1])  # F4 → [B, 512, 4, 4]
        branch_feats = self.branches(features, masks)
        region_w, cam_styles, total_w = self.mapper(branch_feats)
        return masks, icon, region_w, cam_styles, total_w

    def _decode(self, total_w, icon, masks, cam_styles):
        B = total_w.shape[0]
        mean_w = self.stylegan.mean_w
        mean_w = mean_w.unsqueeze(1).expand(B, self.cfg.n_styles, -1)
        final_w = mean_w + total_w
        return self.stylegan(final_w, face_icon=icon, masks=masks,
                             cam_styles=cam_styles)

    def forward(self, x):
        """
        자기 재구성.

        Returns:
            recolored:     최종 출력
            generated:     StyleGAN2 + CAM 출력
            face_mask:     blending mask
            region_w_plus: {name: W+}
            cam_styles:    {name: style}
        """
        masks, icon, region_w, cam_styles, total_w = self._encode(x)
        generated = self._decode(total_w, icon, masks, cam_styles)

        face_mask = make_face_mask(masks)
        blended = blend(x, generated, face_mask)
        recolored = self.recoloring(blended, face_mask)

        return recolored, generated, face_mask, region_w, cam_styles

    def forward_with_swap(self, x_base, x_donor, donor_region_w,
                          donor_cam_styles, swap_regions):
        """base 얼굴에서 swap_regions만 donor로 교체."""
        masks_base, icon_base, base_region_w, base_cam, _ = self._encode(x_base)
        masks_donor = self.parser(x_donor)

        # W+ 합성
        total = None
        composed_cam = {}
        for name in self.region_names:
            if name in swap_regions:
                w = donor_region_w[name]
                cam_s = donor_cam_styles[name]
            else:
                w = base_region_w[name]
                cam_s = base_cam[name]
            region_w_name = w
            composed_cam[name] = cam_s
            total = w if total is None else total + w

        generated = self._decode(total, icon_base, masks_base, composed_cam)

        swap_mask = make_swap_mask(masks_base, masks_donor, swap_regions)
        blended = blend(x_base, generated, swap_mask)
        recolored = self.recoloring(blended, swap_mask)

        return recolored, generated, swap_mask
