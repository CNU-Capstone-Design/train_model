"""
PSP Baseline: pixel2style2pixel 스타일 GAN inversion.

SF-GAN과 동일한 backbone/StyleGAN을 사용하되, W+ 매핑 방식만 다름:
  PSP: encoder feature → global pool → per-layer FC → W+ (direct)
  (region branching 없음, W-norm/ID loss 없음)
"""

import sys
import os

# sfgan 모듈 경로를 최우선으로 설정
_SFGAN = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../sfgan'))
# benchmark/models/ 가 'models' 패키지로 잡히지 않도록 sfgan을 먼저 삽입
if _SFGAN not in sys.path:
    sys.path.insert(0, _SFGAN)
# benchmark/models/__init__.py 로 인한 충돌 방지: sfgan.models를 명시적으로 등록
import importlib.util as _ilu

def _sfgan_import(alias, rel):
    if alias not in sys.modules:
        spec = _ilu.spec_from_file_location(alias, os.path.join(_SFGAN, rel))
        mod = _ilu.module_from_spec(spec)
        sys.modules[alias] = mod
        spec.loader.exec_module(mod)
    return sys.modules[alias]

_encoder_mod  = _sfgan_import('_sfgan.encoder',  'models/encoder.py')
_parser_mod   = _sfgan_import('_sfgan.parser',   'models/parser.py')
_wrapper_mod  = _sfgan_import('_sfgan.wrapper',  'models/stylegan_wrapper.py')

ResNetEncoder      = _encoder_mod.ResNetEncoder
FaceParser         = _parser_mod.FaceParser
StyleGAN2GeneratorADA = _wrapper_mod.StyleGAN2GeneratorADA

import torch
import torch.nn as nn


class PSPMapper(nn.Module):
    """
    ResNet34 multi-scale features → W+ [B, n_styles, 512].
    PSP 스타일: 각 스타일 레이어마다 독립 FC head.
    """
    def __init__(self, encoder_channels, n_styles, style_dim=512):
        super().__init__()
        total_ch = sum(encoder_channels)  # 64+128+256+512 = 960

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc_shared = nn.Sequential(
            nn.Linear(total_ch, 512),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.style_heads = nn.ModuleList([
            nn.Linear(512, style_dim) for _ in range(n_styles)
        ])

    def forward(self, features):
        pooled = [self.gap(f).flatten(1) for f in features]
        x = torch.cat(pooled, dim=1)
        x = self.fc_shared(x)
        styles = [head(x) for head in self.style_heads]
        return torch.stack(styles, dim=1)  # [B, n_styles, 512]


class PSPModel(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        self.cfg = cfg
        self.device = device

        self.stylegan = StyleGAN2GeneratorADA(
            ckpt_path=cfg.stylegan2_ckpt,
            ada_repo_path=cfg.stylegan2_ada_repo,
        )
        self.encoder = ResNetEncoder(pretrained=True)
        self.mapper = PSPMapper(
            encoder_channels=cfg.encoder_channels,
            n_styles=cfg.n_styles,
            style_dim=cfg.style_dim,
        )

    def encode(self, x):
        features = self.encoder(x)
        return self.mapper(features)  # [B, n_styles, 512]

    def decode(self, w_plus):
        return self.stylegan(w_plus)

    def forward(self, x):
        w_plus = self.encode(x)
        return self.decode(w_plus), w_plus
