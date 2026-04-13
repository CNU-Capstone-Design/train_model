"""
HierInv: Hierarchical W+ Inversion.

핵심 아이디어: StyleGAN의 각 W+ 레이어는 담당 해상도가 다름.
→ 해상도에 맞는 encoder feature를 W+ 레이어에 매핑 (PSP insight + E4E loss).

W+ layer별 feature 할당 (256px StyleGAN, 14 layers):
  W[0~3]   ← 깊은 feature  (512ch, 8×8)   → 얼굴 윤곽, 구조
  W[4~7]   ← 중간 feature  (256ch, 16×16)  → 눈코입 위치
  W[8~10]  ← 얕은 feature  (128ch, 32×32)  → 텍스처 중간
  W[11~13] ← 가장 얕은     (64ch,  64×64)  → 세밀한 텍스처

Loss: L2 + LPIPS + ID + W-norm (Discriminator 없음 → 깔끔한 W+ 조작)
"""

import sys
import os

_SFGAN = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../sfgan'))
import importlib.util as _ilu

def _sfgan_import(alias, rel):
    if alias not in sys.modules:
        spec = _ilu.spec_from_file_location(alias, os.path.join(_SFGAN, rel))
        mod = _ilu.module_from_spec(spec)
        sys.modules[alias] = mod
        spec.loader.exec_module(mod)
    return sys.modules[alias]

_encoder_mod = _sfgan_import('_sfgan.encoder_hi', 'models/encoder.py')
_wrapper_mod = _sfgan_import('_sfgan.wrapper_hi', 'models/stylegan_wrapper.py')

ResNetEncoder         = _encoder_mod.ResNetEncoder
StyleGAN2GeneratorADA = _wrapper_mod.StyleGAN2GeneratorADA

import torch
import torch.nn as nn


# W+ 레이어 → feature 레벨 매핑 (256px, 14 layers)
# ResNet34: f0=64ch@64, f1=128ch@32, f2=256ch@16, f3=512ch@8
LAYER_TO_FEAT = {
    0: 3, 1: 3, 2: 3, 3: 3,       # W[0~3]  ← f3 (512ch, 8×8)
    4: 2, 5: 2, 6: 2, 7: 2,       # W[4~7]  ← f2 (256ch, 16×16)
    8: 1, 9: 1, 10: 1,            # W[8~10] ← f1 (128ch, 32×32)
    11: 0, 12: 0, 13: 0,          # W[11~13]← f0 (64ch,  64×64)
}


class HierMapper(nn.Module):
    """
    Resolution-matched hierarchical W+ mapper.
    각 feature 레벨마다 독립적인 projection head 세트.
    """

    def __init__(self, encoder_channels, n_styles=14, style_dim=512):
        super().__init__()
        self.n_styles = n_styles

        # feature 레벨별 공유 projection (GAP → 512)
        self.level_proj = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(ch, 512),
                nn.LeakyReLU(0.2, inplace=True),
            )
            for ch in encoder_channels  # [64, 128, 256, 512]
        ])

        # W+ 레이어별 개별 head
        self.layer_heads = nn.ModuleList([
            nn.Linear(512, style_dim) for _ in range(n_styles)
        ])

        # 작은 delta로 시작 (E4E 초기화 전략)
        for head in self.layer_heads:
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

    def forward(self, features):
        """
        Args:
            features: list of 4 tensors [f0, f1, f2, f3]
        Returns:
            delta_w: [B, n_styles, 512]
        """
        # 레벨별 feature projection
        level_feats = [proj(f) for proj, f in zip(self.level_proj, features)]

        deltas = []
        for i, head in enumerate(self.layer_heads):
            feat_level = LAYER_TO_FEAT[i]
            deltas.append(head(level_feats[feat_level]))

        return torch.stack(deltas, dim=1)  # [B, n_styles, 512]


class HierInvModel(nn.Module):
    """
    Hierarchical GAN Inversion Model.
    PSP의 resolution-matched 매핑 + E4E의 W-norm/ID loss 구조.
    """

    def __init__(self, cfg, device):
        super().__init__()
        self.cfg    = cfg
        self.device = device

        # Frozen StyleGAN
        self.stylegan = StyleGAN2GeneratorADA(
            ckpt_path=cfg.stylegan2_ckpt,
            ada_repo_path=cfg.stylegan2_ada_repo,
        )

        # Trainable
        self.encoder = ResNetEncoder(pretrained=True)
        self.mapper  = HierMapper(
            encoder_channels=cfg.encoder_channels,
            n_styles=cfg.n_styles,
            style_dim=cfg.style_dim,
        )

    def encode(self, x):
        features = self.encoder(x)          # [f0, f1, f2, f3]
        delta_w  = self.mapper(features)    # [B, n_styles, 512]
        B = x.shape[0]
        mean_w = self.stylegan.mean_w.unsqueeze(1).expand(B, self.cfg.n_styles, -1)
        w_plus = mean_w + delta_w
        return w_plus, delta_w

    def decode(self, w_plus):
        return self.stylegan(w_plus)

    def forward(self, x):
        w_plus, delta_w = self.encode(x)
        return self.decode(w_plus), delta_w
