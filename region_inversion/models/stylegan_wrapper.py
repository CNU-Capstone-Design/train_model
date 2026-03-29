"""
StyleGAN2 Generator / Discriminator 래퍼.

Generator: pretrained weight 로드, W+ codes를 받아 이미지 생성.
"""

import sys
import torch
import torch.nn as nn


def _add_repo(repo_path):
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)


class StyleGAN2Generator(nn.Module):
    def __init__(self, ckpt_path, size, repo_path,
                 channel_multiplier=1, finetune_layers=0,
                 n_mean_latent=4096):
        super().__init__()
        _add_repo(repo_path)
        from model import Generator

        self.g = Generator(size=size, style_dim=512, n_mlp=8,
                           channel_multiplier=channel_multiplier)

        ckpt = torch.load(ckpt_path, map_location='cpu')
        state = ckpt.get('g_ema', ckpt.get('g', ckpt))
        self.g.load_state_dict(state, strict=False)

        # mean W 계산
        with torch.no_grad():
            mean_w = self.g.mean_latent(n_mean_latent)
        self.register_buffer('mean_w', mean_w)

        # freeze 설정
        for p in self.g.parameters():
            p.requires_grad = False
        if finetune_layers > 0:
            trainable = list(self.g.convs)[-finetune_layers:] + \
                        list(self.g.to_rgbs)[-finetune_layers:]
            for module in trainable:
                for p in module.parameters():
                    p.requires_grad = True

    def forward(self, w_plus):
        """
        Args:
            w_plus: [B, n_styles, 512]
        Returns:
            img: [B, 3, H, W]
        """
        img, _ = self.g(
            [w_plus],
            input_is_latent=True,
            randomize_noise=False,
        )
        return img


class StyleGAN2Discriminator(nn.Module):
    def __init__(self, size, repo_path, channel_multiplier=1):
        super().__init__()
        _add_repo(repo_path)
        from model import Discriminator

        self.d = Discriminator(size=size,
                               channel_multiplier=channel_multiplier)

    def forward(self, x):
        return self.d(x)
