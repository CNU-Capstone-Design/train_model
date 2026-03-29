"""
Pretrained pSp 모델 래퍼.

pSp encoder의 중간 feature (c1, c2, c3)와 W+ codes를 추출.
encoder, decoder 모두 frozen.
"""

import sys
import math
import torch
import torch.nn as nn
from argparse import Namespace


def load_psp(psp_repo: str, ckpt_path: str, device: torch.device):
    """
    pSp 모델을 로드하고 완전히 freeze한 상태로 반환.
    """
    import importlib.util

    # pSp repo의 모듈들을 직접 로드 (sys.path 오염 방지)
    def _load_module(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    # pSp 의존성 순서대로 로드
    _load_module('models', f'{psp_repo}/models/__init__.py')
    _load_module('models.stylegan2', f'{psp_repo}/models/stylegan2/__init__.py')
    _load_module('models.stylegan2.model', f'{psp_repo}/models/stylegan2/model.py')
    _load_module('models.encoders', f'{psp_repo}/models/encoders/__init__.py')
    _load_module('models.encoders.helpers', f'{psp_repo}/models/encoders/helpers.py')
    _load_module('models.encoders.model_irse', f'{psp_repo}/models/encoders/model_irse.py')
    _load_module('models.encoders.psp_encoders', f'{psp_repo}/models/encoders/psp_encoders.py')
    _load_module('configs', f'{psp_repo}/configs/__init__.py')
    _load_module('configs.paths_config', f'{psp_repo}/configs/paths_config.py')
    _load_module('models.psp', f'{psp_repo}/models/psp.py')

    from models.psp import pSp

    opts = Namespace(
        checkpoint_path=ckpt_path,
        device=str(device),
        encoder_type='GradualStyleEncoder',
        input_nc=3,
        label_nc=0,
        output_size=1024,
        n_styles=18,
        start_from_latent_avg=True,
        learn_in_w=False,
        stylegan_weights=None,
    )

    net = pSp(opts).to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False

    return net


class PSPFeatureExtractor(nn.Module):
    """
    Frozen pSp에서 multi-scale features와 base W+ codes 추출.

    Returns:
        features: [c1, c2, c3]
            c1: [B, 128, 64, 64]
            c2: [B, 256, 32, 32]
            c3: [B, 512, 16, 16]
        base_codes: [B, 18, 512]  (pSp encoder의 W+ 예측)
    """

    def __init__(self, psp_net):
        super().__init__()
        self.psp = psp_net
        self.encoder = psp_net.encoder
        self.latent_avg = psp_net.latent_avg   # [18, 512]

    @torch.no_grad()
    def forward(self, x):
        """
        Args:
            x: [B, 3, 256, 256] range [-1, 1]
        """
        # pSp encoder는 256×256 입력을 받음
        enc = self.encoder

        x_input = enc.input_layer(x)

        # IR-SE50 body를 순회하면서 중간 feature 추출
        modulelist = list(enc.body._modules.values())
        for i, l in enumerate(modulelist):
            x_input = l(x_input)
            if i == 6:
                c1 = x_input    # [B, 128, 64, 64]
            elif i == 20:
                c2 = x_input    # [B, 256, 32, 32]
            elif i == 23:
                c3 = x_input    # [B, 512, 16, 16]

        # W+ codes 계산 (pSp의 원래 방식)
        latents = []
        for j in range(enc.coarse_ind):
            latents.append(enc.styles[j](c3))

        p2 = enc._upsample_add(c3, enc.latlayer1(c2))
        for j in range(enc.coarse_ind, enc.middle_ind):
            latents.append(enc.styles[j](p2))

        p1 = enc._upsample_add(p2, enc.latlayer2(c1))
        for j in range(enc.middle_ind, enc.style_count):
            latents.append(enc.styles[j](p1))

        base_codes = torch.stack(latents, dim=1)  # [B, 18, 512]

        # latent_avg offset 적용
        base_codes = base_codes + self.latent_avg.repeat(base_codes.shape[0], 1, 1)

        return [c1, c2, c3], base_codes
