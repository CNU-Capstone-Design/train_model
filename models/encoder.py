"""
ResNet34 기반 Multi-Scale Encoder.
layer1~4의 feature map을 모두 반환.

256×256 입력 기준:
    layer1: [B,  64, 64, 64]
    layer2: [B, 128, 32, 32]
    layer3: [B, 256, 16, 16]
    layer4: [B, 512,  8,  8]
"""

import torch.nn as nn
import torchvision.models as models


class ResNetEncoder(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        resnet = models.resnet34(pretrained=pretrained)

        self.stem   = nn.Sequential(resnet.conv1, resnet.bn1,
                                    resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1   # [B,  64, 64, 64]
        self.layer2 = resnet.layer2   # [B, 128, 32, 32]
        self.layer3 = resnet.layer3   # [B, 256, 16, 16]
        self.layer4 = resnet.layer4   # [B, 512,  8,  8]

        self.channels = [64, 128, 256, 512]

    def forward(self, x):
        x = self.stem(x)
        f1 = self.layer1(x)   # [B,  64, 64, 64]
        f2 = self.layer2(f1)  # [B, 128, 32, 32]
        f3 = self.layer3(f2)  # [B, 256, 16, 16]
        f4 = self.layer4(f3)  # [B, 512,  8,  8]
        return [f1, f2, f3, f4]
