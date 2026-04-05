"""
BiSeNet face parser wrapper.

사전 준비:
    git clone https://github.com/zllrunning/face-parsing.PyTorch
    → pretrained weight: bisenet.pth 를 pretrained/ 폴더에 저장

    또는 pip install gdown 후:
    gdown https://drive.google.com/uc?id=154JgKpcrhhBpBkIVBEOzp7v4fVp7pCO5 \
          -O /root/jupyter/capstone/pretrained/bisenet.pth
"""

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── BiSeNet 구현체 경로 ─────────────────────────────────
BISENET_REPO = '/home/jungbug/coding/capstone/face-parsing.PyTorch'


def load_bisenet(weight_path: str, device: torch.device) -> nn.Module:
    import importlib.util

    # resnet 모듈 먼저 로드 (face-parsing 내부 의존성)
    resnet_spec = importlib.util.spec_from_file_location(
        "bisenet_resnet", f"{BISENET_REPO}/resnet.py")
    resnet_mod = importlib.util.module_from_spec(resnet_spec)
    sys.modules['resnet'] = resnet_mod
    resnet_spec.loader.exec_module(resnet_mod)

    # BiSeNet model 로드
    model_spec = importlib.util.spec_from_file_location(
        "bisenet_model", f"{BISENET_REPO}/model.py")
    model_mod = importlib.util.module_from_spec(model_spec)
    model_spec.loader.exec_module(model_mod)
    BiSeNet = model_mod.BiSeNet

    net = BiSeNet(n_classes=19)
    net.load_state_dict(torch.load(weight_path, map_location=device))
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False  # 완전 frozen
    return net


class FaceParser(nn.Module):
    """
    BiSeNet을 감싼 frozen face parser.
    입력 이미지로부터 region별 binary mask를 반환한다.
    """

    def __init__(self, weight_path: str, regions: dict, device: torch.device):
        super().__init__()
        self.net     = load_bisenet(weight_path, device)
        self.regions = regions   # config.REGIONS
        self.device  = device

        # BiSeNet은 내부적으로 mean/std 정규화를 기대함
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
        self.register_buffer('std',  torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict:
        """
        Args:
            x: [-1, 1] 범위 이미지 [B, 3, H, W]
        Returns:
            masks: {region_name: [B, 1, H, W] float tensor (0 or 1)}
        """
        # [-1,1] → [0,1] → ImageNet 정규화
        x_norm = (x * 0.5 + 0.5 - self.mean) / self.std

        # BiSeNet은 512×512를 기대 → resize 후 parsing
        h, w = x.shape[2], x.shape[3]
        x_512 = F.interpolate(x_norm, size=(512, 512), mode='bilinear', align_corners=False)

        out   = self.net(x_512)[0]           # [B, 19, 512, 512]
        label = out.argmax(dim=1, keepdim=True)  # [B, 1, 512, 512]

        # 원본 해상도로 복원 (nearest: label 값 유지)
        label = F.interpolate(label.float(), size=(h, w), mode='nearest').long()

        masks = {}
        for name, label_ids in self.regions.items():
            mask = torch.zeros_like(label, dtype=torch.float32)
            for lid in label_ids:
                mask += (label == lid).float()
            masks[name] = mask.clamp(0, 1)   # [B, 1, H, W]

        return masks
