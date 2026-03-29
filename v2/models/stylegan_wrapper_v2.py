"""
StyleGAN2 Step-Through Wrapper (V2).

Frozen StyleGAN2의 forward를 레이어별로 실행하면서:
1. ConstantInput 후 Face Icon residual 추가
2. 각 해상도의 StyledConv 출력에 CAM 적용

Generator weight는 완전히 frozen.
학습되는 것: Face Icon, CAM 모듈.
"""

import sys
import torch
import torch.nn as nn

from .cam import CAMLayer


def _add_repo(repo_path):
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)


class StyleGAN2GeneratorV2(nn.Module):
    def __init__(self, ckpt_path, size, repo_path,
                 channel_multiplier=1, region_names=None,
                 cam_hidden_dim=128, style_dim=512,
                 n_mean_latent=4096):
        super().__init__()
        _add_repo(repo_path)
        from model import Generator

        self.g = Generator(size=size, style_dim=style_dim, n_mlp=8,
                           channel_multiplier=channel_multiplier)

        ckpt = torch.load(ckpt_path, map_location='cpu')
        state = ckpt.get('g_ema', ckpt.get('g', ckpt))
        self.g.load_state_dict(state, strict=False)

        # mean W
        with torch.no_grad():
            mean_w = self.g.mean_latent(n_mean_latent)
        self.register_buffer('mean_w', mean_w)

        # 완전 freeze
        for p in self.g.parameters():
            p.requires_grad = False

        # CAM 모듈: 각 해상도마다 하나
        # 256×256 기준: 8, 16, 32, 64, 128, 256 → 6개 해상도
        if region_names is None:
            region_names = []

        self.region_names = region_names
        log_size = int(torch.log2(torch.tensor(size)).item())

        # 각 해상도의 채널 수
        channels = self.g.channels
        self.cam_layers = nn.ModuleList()
        for i in range(3, log_size + 1):
            out_ch = channels[2 ** i]
            self.cam_layers.append(
                CAMLayer(out_ch, style_dim, region_names, cam_hidden_dim)
            )

    def forward(self, w_plus, face_icon=None, masks=None, cam_styles=None):
        """
        Step-through forward with Face Icon + CAM injection.

        Args:
            w_plus: [B, n_styles, 512]
            face_icon: [B, 512, 4, 4] or None
            masks: {name: [B, 1, H, W]} or None
            cam_styles: {name: [B, 512]} or None
        Returns:
            image: [B, 3, H, W]
        """
        g = self.g
        latent = w_plus
        noise = [None] * g.num_layers  # randomize_noise=True equivalent

        # ── ConstantInput + Face Icon ──────────────────
        out = g.input(latent)  # [B, 512, 4, 4]

        if face_icon is not None:
            out = out + face_icon  # residual addition

        # ── conv1 at 4×4 ──────────────────────────────
        out = g.conv1(out, latent[:, 0], noise=noise[0])
        skip = g.to_rgb1(out, latent[:, 1])

        # ── 나머지 레이어 (8×8 ~ 256×256) ──────────────
        i = 1
        cam_idx = 0
        for conv1, conv2, noise1, noise2, to_rgb in zip(
            g.convs[::2], g.convs[1::2], noise[1::2], noise[2::2], g.to_rgbs
        ):
            out = conv1(out, latent[:, i], noise=noise1)
            out = conv2(out, latent[:, i + 1], noise=noise2)

            # CAM 적용
            if masks is not None and cam_styles is not None and cam_idx < len(self.cam_layers):
                out = self.cam_layers[cam_idx](out, masks, cam_styles)
                cam_idx += 1

            skip = to_rgb(out, latent[:, i + 2], skip)
            i += 2

        return skip
