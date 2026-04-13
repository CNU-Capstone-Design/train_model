"""
W-space Encoder Baseline (편집 가능 모델).

W+ (14×512) 대신 W (단일 512-dim 벡터)로 매핑.
→ StyleGAN의 native W 공간에 있어 InterFaceGAN 등 편집 도구 바로 적용 가능.
→ 단, W+보다 표현력이 낮아 reconstruction 품질은 떨어짐.

Loss: L2 + LPIPS + W-norm (editability 유지)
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

_encoder_mod = _sfgan_import('_sfgan.encoder3', 'models/encoder.py')
_wrapper_mod = _sfgan_import('_sfgan.wrapper3', 'models/stylegan_wrapper.py')
ResNetEncoder         = _encoder_mod.ResNetEncoder
StyleGAN2GeneratorADA = _wrapper_mod.StyleGAN2GeneratorADA

import torch
import torch.nn as nn


class WMapper(nn.Module):
    """
    ResNet34 features → W [B, 512] → replicate → W+ [B, n_styles, 512].
    W 공간: 모든 레이어에 동일한 벡터 사용 → 편집 친화적.
    """
    def __init__(self, encoder_channels, n_styles, style_dim=512):
        super().__init__()
        self.n_styles = n_styles
        total_ch = sum(encoder_channels)  # 960

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(total_ch, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, style_dim),
        )

    def forward(self, features):
        pooled = [self.gap(f).flatten(1) for f in features]
        x = torch.cat(pooled, dim=1)
        w = self.fc(x)                                      # [B, 512]
        return w.unsqueeze(1).expand(-1, self.n_styles, -1) # [B, n_styles, 512]


class WEncoderModel(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        self.cfg    = cfg
        self.device = device

        # Frozen
        self.stylegan = StyleGAN2GeneratorADA(
            ckpt_path=cfg.stylegan2_ckpt,
            ada_repo_path=cfg.stylegan2_ada_repo,
        )

        # Trainable
        self.encoder = ResNetEncoder(pretrained=True)
        self.mapper  = WMapper(
            encoder_channels=cfg.encoder_channels,
            n_styles=cfg.n_styles,
            style_dim=cfg.style_dim,
        )

    def encode(self, x):
        features = self.encoder(x)
        w_rep = self.mapper(features)       # [B, n_styles, 512] (동일 벡터 반복)
        B = x.shape[0]
        mean_w = self.stylegan.mean_w.unsqueeze(1).expand(B, self.cfg.n_styles, -1)
        w_plus = mean_w + w_rep
        return w_plus, w_rep

    def decode(self, w_plus):
        return self.stylegan(w_plus)

    def forward(self, x):
        w_plus, w_rep = self.encode(x)
        gen = self.decode(w_plus)
        return gen, w_rep

    @torch.no_grad()
    def get_w(self, x):
        """편집용: W 벡터 추출 [B, 512]"""
        features = self.encoder(x)
        pooled = [self.mapper.gap(f).flatten(1) for f in features]
        z = torch.cat(pooled, dim=1)
        return self.mapper.fc(z)  # [B, 512]
