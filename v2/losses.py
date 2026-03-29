"""
V2 손실 함수.

V1 대비 추가:
- Region Disentanglement Loss: region별 style code 직교성 강제
- Identity Loss: ArcFace cosine similarity (optional, pretrained 필요)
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


class DisentanglementLoss(nn.Module):
    """
    Region별 W+ style code 간 직교성 강제.
    서로 다른 region의 style code가 낮은 cosine similarity를 갖도록 유도.
    """

    def forward(self, region_w_plus):
        """
        Args:
            region_w_plus: {name: [B, n_styles, style_dim]}
        """
        names = list(region_w_plus.keys())
        codes = []
        for name in names:
            w = region_w_plus[name]
            codes.append(w.reshape(w.shape[0], -1))  # [B, n_styles*style_dim]

        loss = 0.0
        count = 0
        for i in range(len(codes)):
            for j in range(i + 1, len(codes)):
                cos_sim = F.cosine_similarity(codes[i], codes[j], dim=1)  # [B]
                loss = loss + cos_sim.pow(2).mean()
                count += 1

        return loss / max(count, 1)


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
