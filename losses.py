"""
손실 함수 모음.

- ReconLoss  : L1 + Perceptual (VGG16)
- StyleGANLoss: non-saturating GAN loss (StyleGAN2 표준)
- r1_penalty  : R1 gradient penalty (StyleGAN2 discriminator 안정화)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class PerceptualLoss(nn.Module):
    """VGG16 relu2_2 feature space L1 loss."""

    def __init__(self, device):
        super().__init__()
        vgg = models.vgg16(pretrained=True).features
        self.slice = nn.Sequential(*list(vgg.children())[:10]).to(device)
        for p in self.slice.parameters():
            p.requires_grad = False
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
        self.register_buffer('std',  torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))

    def forward(self, pred, target):
        mean = self.mean.to(pred.device)
        std = self.std.to(pred.device)
        pred_n   = (pred   * 0.5 + 0.5 - mean) / std
        target_n = (target * 0.5 + 0.5 - mean) / std
        return F.l1_loss(self.slice(pred_n), self.slice(target_n))


class ReconLoss(nn.Module):
    def __init__(self, device, lambda_l1=10.0, lambda_percep=5.0):
        super().__init__()
        self.lambda_l1    = lambda_l1
        self.lambda_percep = lambda_percep
        self.perceptual   = PerceptualLoss(device)

    def forward(self, pred, target):
        l1     = F.l1_loss(pred, target)
        percep = self.perceptual(pred, target)
        return self.lambda_l1 * l1 + self.lambda_percep * percep


class StyleGANLoss:
    """
    Non-saturating GAN loss (StyleGAN2 표준).

    G loss: softplus(-D(fake))      → D를 속이도록
    D loss: softplus(D(fake))
           + softplus(-D(real))     → real/fake 구분
    """

    @staticmethod
    def g_loss(fake_pred: torch.Tensor) -> torch.Tensor:
        return F.softplus(-fake_pred).mean()

    @staticmethod
    def d_loss(real_pred: torch.Tensor,
               fake_pred: torch.Tensor) -> torch.Tensor:
        return F.softplus(fake_pred).mean() + F.softplus(-real_pred).mean()


def r1_penalty(real_pred: torch.Tensor,
               real_img: torch.Tensor) -> torch.Tensor:
    """
    R1 gradient penalty.
    StyleGAN2 discriminator 학습 안정화 핵심 기법.

    real_img는 requires_grad=True 상태여야 함.
    """
    grad, = torch.autograd.grad(
        outputs=real_pred.sum(),
        inputs=real_img,
        create_graph=True,
    )
    return grad.pow(2).reshape(grad.shape[0], -1).sum(1).mean()
