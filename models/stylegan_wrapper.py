"""
StyleGAN2 Generator / Discriminator 래퍼.

Generator forward 방식:
    - W: StyleGAN2 자체 mean W 사용 (truncation trick)
         → W 공간은 건드리지 않음
    - noise: NoiseDecoder가 생성한 structured noise 주입
         → semantic 정보는 noise pathway로만 흐름

사전 준비:
    git clone https://github.com/rosinality/stylegan2-pytorch
    → checkpoint: stylegan2-ffhq-256.pt 를 pretrained/ 에 저장
"""

import sys
import torch
import torch.nn as nn


def _add_repo(repo_path: str):
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)


class StyleGAN2Generator(nn.Module):
    def __init__(self, ckpt_path: str, size: int, repo_path: str,
                 finetune_layers: int = 4,
                 n_mean_latent: int = 4096,
                 truncation: float = 0.7,
                 channel_multiplier: int = 2):
        super().__init__()
        _add_repo(repo_path)
        from model import Generator

        self.g = Generator(size=size, style_dim=512, n_mlp=8,
                           channel_multiplier=channel_multiplier)

        ckpt = torch.load(ckpt_path, map_location='cpu')
        state = ckpt.get('g_ema', ckpt.get('g', ckpt))
        self.g.load_state_dict(state, strict=False)

        # mean W 미리 계산 후 버퍼로 등록 (학습 안 함)
        with torch.no_grad():
            mean_w = self.g.mean_latent(n_mean_latent)  # [1, 512]
        self.register_buffer('mean_w', mean_w)
        self.truncation = truncation

        self._freeze_except_last(finetune_layers)

    def _freeze_except_last(self, n: int):
        for p in self.g.parameters():
            p.requires_grad = False
        trainable = list(self.g.convs)[-n:] + list(self.g.to_rgbs)[-n:]
        for module in trainable:
            for p in module.parameters():
                p.requires_grad = True

    def forward(self, noise_list: list) -> torch.Tensor:
        """
        W는 mean W (고정), semantic 정보는 noise로만 주입.

        Args:
            noise_list: NoiseDecoder 출력, list of [B, 1, H_l, W_l]
        Returns:
            img: [B, 3, H, W]  range [-1, 1]
        """
        B = noise_list[0].shape[0]

        # mean W를 batch 크기에 맞게 확장
        w = self.mean_w.expand(B, -1)  # [B, 512]

        img, _ = self.g(
            [w],
            input_is_latent = True,
            truncation       = self.truncation,
            truncation_latent= self.mean_w,
            noise            = noise_list,    # ← 여기로 semantic 정보 주입
            randomize_noise  = False,
        )
        return img


class StyleGAN2Discriminator(nn.Module):
    def __init__(self, size: int, repo_path: str, ckpt_path: str = None,
                 channel_multiplier: int = 2):
        super().__init__()
        _add_repo(repo_path)
        from model import Discriminator

        self.d = Discriminator(size=size, channel_multiplier=channel_multiplier)

        if ckpt_path is not None:
            ckpt = torch.load(ckpt_path, map_location='cpu')
            state = ckpt.get('d', ckpt)
            self.d.load_state_dict(state, strict=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.d(x)
