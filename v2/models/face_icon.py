"""
Face Icon Branch.

ResNet encoder의 F4 [B, 512, 8, 8]에서 전체 얼굴 구조를 보존하는
spatial tensor [B, 512, 4, 4]를 생성.

이 tensor는 StyleGAN2의 ConstantInput 출력에 더해져서,
배경/헤어/얼굴 윤곽 등 글로벌 정보를 제공한다.
"""

import torch.nn as nn


class FaceIconBranch(nn.Module):
    def __init__(self, in_ch=512, out_ch=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1, bias=False),  # 8→4
            nn.InstanceNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.Tanh(),  # ConstantInput과 비슷한 scale
        )

    def forward(self, f4):
        """
        Args:
            f4: ResNet encoder layer4 출력 [B, 512, 8, 8]
        Returns:
            icon: [B, 512, 4, 4]  (ConstantInput에 더해질 residual)
        """
        return self.net(f4)
