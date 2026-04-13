"""
HierInv-Region v2: Global Reconstruction + Region Residual

핵심 구조:
  W+ = W_avg + global_delta + Σ(region_delta_k)
                 ↑                    ↑
           재구성 담당 (E4E)     편집 담당 (작은 값)

- global_delta: 전체 feature → HierMapper → E4E 수준 재구성
- region_delta_k: 마스킹 feature → RegionHierMapper → 세밀한 편집용 (작은 값 유지)

학습:
  L = L_recon + λ_id * L_id + λ_wnorm * ||global_delta|| + λ_region * Σ||region_delta_k||

편집 (swap):
  W+ = W_avg + global_delta_base
       + Σ_{k∉swap}(region_delta_k_base)
       + Σ_{k∈swap}(region_delta_k_donor)
"""

import sys, os
import importlib.util as _ilu

_SFGAN = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../sfgan'))

def _sfgan_import(alias, rel):
    if alias not in sys.modules:
        spec = _ilu.spec_from_file_location(alias, os.path.join(_SFGAN, rel))
        mod  = _ilu.module_from_spec(spec)
        sys.modules[alias] = mod
        spec.loader.exec_module(mod)
    return sys.modules[alias]

ResNetEncoder         = _sfgan_import('_sfgan.enc_hr2', 'models/encoder.py').ResNetEncoder
FaceParser            = _sfgan_import('_sfgan.par_hr2', 'models/parser.py').FaceParser
StyleGAN2GeneratorADA = _sfgan_import('_sfgan.wrap_hr2', 'models/stylegan_wrapper.py').StyleGAN2GeneratorADA

import torch
import torch.nn as nn
import torch.nn.functional as F


# W+ layer → feature level 매핑 (256px, 14 layers)
LAYER_TO_FEAT = {
    0: 3, 1: 3, 2: 3, 3: 3,   # f3 (512ch, 8×8)   → 구조
    4: 2, 5: 2, 6: 2, 7: 2,   # f2 (256ch, 16×16) → 부위 위치
    8: 1, 9: 1, 10: 1,        # f1 (128ch, 32×32) → 중간 텍스처
    11: 0, 12: 0, 13: 0,      # f0 (64ch,  64×64) → 세밀한 텍스처
}


class GlobalHierMapper(nn.Module):
    """전체 feature → global W+ delta (E4E 스타일, 해상도 매칭)."""
    def __init__(self, encoder_channels, n_styles=14, style_dim=512):
        super().__init__()
        self.level_proj = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(ch, 512),
                nn.LeakyReLU(0.2, inplace=True),
            )
            for ch in encoder_channels
        ])
        self.layer_heads = nn.ModuleList([
            nn.Linear(512, style_dim) for _ in range(n_styles)
        ])
        for head in self.layer_heads:
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

    def forward(self, features):
        level_feats = [proj(f) for proj, f in zip(self.level_proj, features)]
        deltas = [self.layer_heads[i](level_feats[LAYER_TO_FEAT[i]])
                  for i in range(len(self.layer_heads))]
        return torch.stack(deltas, dim=1)  # [B, n_styles, 512]


class RegionHierMapper(nn.Module):
    """마스킹된 feature → region W+ delta (작은 값, 편집 전용)."""
    def __init__(self, encoder_channels, n_styles=14, style_dim=512, hidden=128):
        super().__init__()
        # hidden을 GlobalHierMapper보다 작게 → region delta를 작게 유도
        self.level_proj = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(ch, hidden),
                nn.LeakyReLU(0.2, inplace=True),
            )
            for ch in encoder_channels
        ])
        self.layer_heads = nn.ModuleList([
            nn.Linear(hidden, style_dim) for _ in range(n_styles)
        ])
        # 매우 작은 초기값 → 처음엔 global이 재구성 주도
        for head in self.layer_heads:
            nn.init.normal_(head.weight, std=0.001)
            nn.init.zeros_(head.bias)

    def forward(self, masked_features):
        level_feats = [proj(f) for proj, f in zip(self.level_proj, masked_features)]
        deltas = [self.layer_heads[i](level_feats[LAYER_TO_FEAT[i]])
                  for i in range(len(self.layer_heads))]
        return torch.stack(deltas, dim=1)  # [B, n_styles, 512]


class HierInvRegionModel(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        self.cfg          = cfg
        self.device       = device
        self.region_names = list(cfg.REGIONS.keys())

        # Frozen
        self.parser   = FaceParser(cfg.bisenet_weights, cfg.REGIONS, device)
        self.stylegan = StyleGAN2GeneratorADA(
            ckpt_path=cfg.stylegan2_ckpt,
            ada_repo_path=cfg.stylegan2_ada_repo,
        )

        # Trainable — encoder 공유
        self.encoder = ResNetEncoder(pretrained=True)

        # Global mapper (재구성 담당)
        self.global_mapper = GlobalHierMapper(
            encoder_channels=cfg.encoder_channels,
            n_styles=cfg.n_styles,
            style_dim=cfg.style_dim,
        )

        # Region mapper 9개 (편집 담당, 작은 delta)
        self.region_mappers = nn.ModuleDict({
            name: RegionHierMapper(
                encoder_channels=cfg.encoder_channels,
                n_styles=cfg.n_styles,
                style_dim=cfg.style_dim,
            )
            for name in self.region_names
        })

    def _mask_features(self, features, mask):
        return [f * F.interpolate(mask, size=f.shape[2:], mode='nearest')
                for f in features]

    def encode(self, x):
        """
        Returns:
            global_delta:  [B, n_styles, 512]
            region_deltas: {name: [B, n_styles, 512]}
            total_delta:   global_delta + Σ(region_delta_k)
        """
        features = self.encoder(x)
        masks    = self.parser(x)

        global_delta = self.global_mapper(features)

        region_deltas = {}
        region_sum    = None
        for name in self.region_names:
            masked = self._mask_features(features, masks[name])
            rd = self.region_mappers[name](masked)
            region_deltas[name] = rd
            region_sum = rd if region_sum is None else region_sum + rd

        total_delta = global_delta + region_sum
        return global_delta, region_deltas, total_delta

    def decode(self, total_delta):
        B      = total_delta.shape[0]
        mean_w = self.stylegan.mean_w.unsqueeze(1).expand(B, self.cfg.n_styles, -1)
        return self.stylegan(mean_w + total_delta)

    def forward(self, x):
        """
        Returns:
            generated:    [B, 3, 256, 256]
            global_delta: [B, n_styles, 512]  (W-norm loss용)
            region_deltas: {name: tensor}      (region W-norm loss용)
        """
        global_delta, region_deltas, total_delta = self.encode(x)
        return self.decode(total_delta), global_delta, region_deltas

    @torch.no_grad()
    def swap(self, x_base, x_donor, swap_regions):
        """
        base의 swap_regions를 donor로 교체.
        global_delta는 base 유지, 특정 region_delta만 교체.
        """
        g_base, rd_base, _ = self.encode(x_base)
        _, rd_donor, _     = self.encode(x_donor)

        region_sum = None
        for name in self.region_names:
            rd = rd_donor[name] if name in swap_regions else rd_base[name]
            region_sum = rd if region_sum is None else region_sum + rd

        return self.decode(g_base + region_sum)
