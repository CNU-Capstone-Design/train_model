"""
pSp + Region Branch 전체 모델.

Frozen:
    - pSp encoder (IR-SE50) → multi-scale features + base W+
    - pSp decoder (StyleGAN2 1024) → 이미지 생성
    - BiSeNet → face parsing masks

Trainable:
    - RegionBranches → feature × mask 기반 region 분리
    - DeltaWPlusMapper → branch concat → delta W+

최종 W+ = base_W+ + delta_W+  →  StyleGAN2  →  출력 이미지
"""

import sys
import torch
import torch.nn as nn

from .psp_wrapper import load_psp, PSPFeatureExtractor
from .branches import RegionBranches
from .region_mapper import DeltaWPlusMapper


class FaceParser(nn.Module):
    """BiSeNet face parser (frozen). capstone 프로젝트의 parser 재사용."""

    def __init__(self, weight_path, regions, device):
        super().__init__()
        self.regions = regions
        self.device = device

        import importlib.util
        bisenet_repo = '/root/jupyter/capstone/face-parsing.PyTorch'

        resnet_spec = importlib.util.spec_from_file_location(
            "bisenet_resnet", f"{bisenet_repo}/resnet.py")
        resnet_mod = importlib.util.module_from_spec(resnet_spec)
        sys.modules['resnet'] = resnet_mod
        resnet_spec.loader.exec_module(resnet_mod)

        model_spec = importlib.util.spec_from_file_location(
            "bisenet_model", f"{bisenet_repo}/model.py")
        model_mod = importlib.util.module_from_spec(model_spec)
        model_spec.loader.exec_module(model_mod)

        self.net = model_mod.BiSeNet(n_classes=19)
        self.net.load_state_dict(torch.load(weight_path, map_location=device))
        self.net.to(device).eval()
        for p in self.net.parameters():
            p.requires_grad = False

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, x):
        mean = self.mean.to(x.device)
        std = self.std.to(x.device)
        x_norm = (x * 0.5 + 0.5 - mean) / std

        h, w = x.shape[2], x.shape[3]
        x_512 = nn.functional.interpolate(x_norm, size=(512, 512),
                                           mode='bilinear', align_corners=False)
        out = self.net(x_512)[0]
        label = out.argmax(dim=1, keepdim=True)
        label = nn.functional.interpolate(label.float(), size=(h, w),
                                           mode='nearest').long()

        masks = {}
        for name, label_ids in self.regions.items():
            mask = torch.zeros_like(label, dtype=torch.float32)
            for lid in label_ids:
                mask += (label == lid).float()
            masks[name] = mask.clamp(0, 1)
        return masks


class PSPRegionModel(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        self.cfg = cfg
        self.device = device

        # ── Frozen ──────────────────────────────────────
        psp_net = load_psp(cfg.psp_repo, cfg.psp_ckpt, device)
        self.feature_extractor = PSPFeatureExtractor(psp_net)
        self.decoder = psp_net.decoder       # StyleGAN2 Generator (frozen)
        self.face_pool = psp_net.face_pool   # AdaptiveAvgPool2d(256)

        self.parser = FaceParser(cfg.bisenet_weights, cfg.REGIONS, device)

        # ── Trainable ───────────────────────────────────
        self.branches = RegionBranches(
            region_names=list(cfg.REGIONS.keys()),
            feat_channels=cfg.encoder_feat_channels,
            branch_channels=cfg.branch_channels,
        )

        concat_ch = cfg.branch_channels * cfg.num_regions
        self.mapper = DeltaWPlusMapper(
            in_channels=concat_ch,
            n_styles=cfg.n_styles,
            style_dim=512,
        )

    def _get_branch_feats(self, x):
        masks = self.parser(x)
        features, base_codes = self.feature_extractor(x)
        concat, branch_feats = self.branches(features, masks)
        return concat, branch_feats, base_codes

    def forward(self, x):
        """
        자기 재구성.

        Returns:
            output: 재구성 이미지 [B, 3, 256, 256]
            branch_feats: {name: tensor}  (swap용)
            base_codes: [B, 18, 512]
        """
        concat, branch_feats, base_codes = self._get_branch_feats(x)

        delta_w = self.mapper(concat)           # [B, 18, 512]
        final_codes = base_codes + delta_w      # [B, 18, 512]

        images, _ = self.decoder(
            [final_codes],
            input_is_latent=True,
            randomize_noise=False,
            return_latents=False,
        )
        images = self.face_pool(images)         # 1024 → 256

        return images, branch_feats, base_codes

    def forward_with_swap(self, x, donor_branch_feats, swap_regions):
        """base 얼굴에서 swap_regions만 donor feature로 교체."""
        masks = self.parser(x)
        features, base_codes = self.feature_extractor(x)
        _, base_feats = self.branches(features, masks)

        composed = {
            name: donor_branch_feats[name] if name in swap_regions
                  else base_feats[name]
            for name in self.cfg.REGIONS
        }
        concat = torch.cat([composed[n] for n in self.cfg.REGIONS], dim=1)

        delta_w = self.mapper(concat)
        final_codes = base_codes + delta_w

        images, _ = self.decoder(
            [final_codes],
            input_is_latent=True,
            randomize_noise=False,
            return_latents=False,
        )
        return self.face_pool(images)
