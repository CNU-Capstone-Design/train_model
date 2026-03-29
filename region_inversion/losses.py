"""
손실 함수.
- ReconLoss: L1 + Perceptual (VGG16)
- StyleGANLoss: non-saturating GAN loss
- r1_penalty: R1 gradient penalty
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class PerceptualLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        vgg = models.vgg16(pretrained=True).features
        self.slice = nn.Sequential(*list(vgg.children())[:10]).to(device)
        for p in self.slice.parameters():
            p.requires_grad = False
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred, target):
        mean = self.mean.to(pred.device)
        std = self.std.to(pred.device)
        pred_n = (pred * 0.5 + 0.5 - mean) / std
        target_n = (target * 0.5 + 0.5 - mean) / std
        return F.l1_loss(self.slice(pred_n), self.slice(target_n))


class ReconLoss(nn.Module):
    def __init__(self, device, lambda_l1=10.0, lambda_percep=5.0):
        super().__init__()
        self.lambda_l1 = lambda_l1
        self.lambda_percep = lambda_percep
        self.perceptual = PerceptualLoss(device)

    def forward(self, pred, target):
        l1 = F.l1_loss(pred, target)
        percep = self.perceptual(pred, target)
        return self.lambda_l1 * l1 + self.lambda_percep * percep


class StyleGANLoss:
    @staticmethod
    def g_loss(fake_pred):
        return F.softplus(-fake_pred).mean()

    @staticmethod
    def d_loss(real_pred, fake_pred):
        return F.softplus(fake_pred).mean() + F.softplus(-real_pred).mean()


def r1_penalty(real_pred, real_img):
    grad, = torch.autograd.grad(
        outputs=real_pred.sum(), inputs=real_img, create_graph=True)
    return grad.pow(2).reshape(grad.shape[0], -1).sum(1).mean()


class BlendLoss(nn.Module):
    """
    BlendNet 학습을 위한 loss.

    1. blended 이미지가 원본과 가까워야 함 (자기 재구성이니까)
    2. mask가 얼굴 영역에 집중하도록 유도 (face_mask와 유사하게)
    3. mask가 너무 크지 않도록 sparsity regularization
    """

    def __init__(self, lambda_mask_reg=0.1, lambda_mask_guide=1.0):
        super().__init__()
        self.lambda_mask_reg = lambda_mask_reg
        self.lambda_mask_guide = lambda_mask_guide

    def forward(self, blend_mask, face_mask):
        """
        Args:
            blend_mask: BlendNet이 예측한 mask [B, 1, H, W]
            face_mask:  BiSeNet 기반 얼굴 영역 mask [B, 1, H, W]
        Returns:
            loss: mask regularization loss
        """
        # mask가 얼굴 영역과 일치하도록 guide
        guide_loss = F.binary_cross_entropy(blend_mask, face_mask)

        # mask가 너무 크지 않도록 sparsity
        sparsity_loss = blend_mask.mean()

        return self.lambda_mask_guide * guide_loss + \
               self.lambda_mask_reg * sparsity_loss
