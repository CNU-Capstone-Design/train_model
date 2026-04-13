"""
E4E Baseline: encoder4editing 스타일 GAN inversion.

SF-GAN과 동일한 backbone/StyleGAN을 사용하되, W+ 매핑 방식만 다름:
  E4E: W_avg + Σ(Δw_layer_i)  per-layer delta + W-norm + ID loss
  (region branching 없음)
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

_encoder_mod = _sfgan_import('_sfgan.encoder', 'models/encoder.py')
_wrapper_mod = _sfgan_import('_sfgan.wrapper', 'models/stylegan_wrapper.py')

ResNetEncoder         = _encoder_mod.ResNetEncoder
StyleGAN2GeneratorADA = _wrapper_mod.StyleGAN2GeneratorADA

import torch
import torch.nn as nn


class E4EMapper(nn.Module):
    """
    ResNet34 features → per-layer W+ delta [B, n_styles, 512].
    E4E 핵심: W_avg에 더해질 Δw를 per-layer로 독립 예측.
    """
    def __init__(self, encoder_channels, n_styles, style_dim=512):
        super().__init__()
        total_ch = sum(encoder_channels)  # 960

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc_shared = nn.Sequential(
            nn.Linear(total_ch, 512),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.delta_heads = nn.ModuleList([
            nn.Linear(512, style_dim) for _ in range(n_styles)
        ])
        for head in self.delta_heads:
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

    def forward(self, features):
        pooled = [self.gap(f).flatten(1) for f in features]
        x = torch.cat(pooled, dim=1)
        x = self.fc_shared(x)
        deltas = [head(x) for head in self.delta_heads]
        return torch.stack(deltas, dim=1)  # [B, n_styles, 512]


class E4EModel(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        self.cfg = cfg
        self.device = device

        self.stylegan = StyleGAN2GeneratorADA(
            ckpt_path=cfg.stylegan2_ckpt,
            ada_repo_path=cfg.stylegan2_ada_repo,
        )
        self.encoder = ResNetEncoder(pretrained=True)
        self.mapper = E4EMapper(
            encoder_channels=cfg.encoder_channels,
            n_styles=cfg.n_styles,
            style_dim=cfg.style_dim,
        )

    def encode(self, x):
        features = self.encoder(x)
        delta_w = self.mapper(features)
        B = x.shape[0]
        mean_w = self.stylegan.mean_w.unsqueeze(1).expand(B, self.cfg.n_styles, -1)
        return mean_w + delta_w, delta_w

    def decode(self, w_plus):
        return self.stylegan(w_plus)

    def forward(self, x):
        w_plus, delta_w = self.encode(x)
        return self.decode(w_plus), delta_w
