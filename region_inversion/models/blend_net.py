"""
Segmentation Mask 기반 단순 블렌딩.

BiSeNet의 background mask를 이용하여:
- 얼굴 영역 → generated 사용
- 배경 영역 → 원본 유지
- 경계 → Gaussian blur로 부드럽게
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_face_mask(masks, blur_kernel=21, blur_sigma=5.0):
    """
    segmentation masks에서 얼굴 영역 mask 생성 + 경계 blur.

    Args:
        masks: {region_name: [B, 1, H, W]}  BiSeNet 출력
        blur_kernel: Gaussian blur 커널 크기
        blur_sigma: Gaussian blur sigma
    Returns:
        face_mask: [B, 1, H, W]  (얼굴=1, 배경=0, 경계=부드러운 전환)
    """
    bg = masks['background']
    face_mask = 1.0 - bg  # 배경=0, 얼굴=1

    # Gaussian blur로 경계 부드럽게
    if blur_kernel > 0:
        pad = blur_kernel // 2
        # 1D Gaussian kernel 생성
        x = torch.arange(blur_kernel, dtype=face_mask.dtype,
                         device=face_mask.device) - pad
        kernel_1d = torch.exp(-x.pow(2) / (2 * blur_sigma ** 2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = kernel_1d.unsqueeze(0) * kernel_1d.unsqueeze(1)  # [K, K]
        kernel_2d = kernel_2d.view(1, 1, blur_kernel, blur_kernel)

        face_mask = F.pad(face_mask, [pad, pad, pad, pad], mode='reflect')
        face_mask = F.conv2d(face_mask, kernel_2d)

    return face_mask.clamp(0, 1)


def make_swap_mask(masks_base, masks_donor, swap_regions,
                   blur_kernel=21, blur_sigma=5.0):
    """
    Swap 시 블렌딩 mask 생성.

    swap된 region의 합집합만 mask = 1 (base 위치 ∪ donor 위치).
    나머지 영역은 mask = 0 (원본 유지).
    """
    bg = masks_base['background']
    swap_mask = 1.0 - bg  # base 얼굴 전체

    for name in swap_regions:
        if name in masks_donor:
            swap_mask = swap_mask + masks_donor[name]

    swap_mask = swap_mask.clamp(0, 1)

    # Gaussian blur
    if blur_kernel > 0:
        pad = blur_kernel // 2
        x = torch.arange(blur_kernel, dtype=swap_mask.dtype,
                         device=swap_mask.device) - pad
        kernel_1d = torch.exp(-x.pow(2) / (2 * blur_sigma ** 2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = kernel_1d.unsqueeze(0) * kernel_1d.unsqueeze(1)
        kernel_2d = kernel_2d.view(1, 1, blur_kernel, blur_kernel)

        swap_mask = F.pad(swap_mask, [pad, pad, pad, pad], mode='reflect')
        swap_mask = F.conv2d(swap_mask, kernel_2d)

    return swap_mask.clamp(0, 1)


def blend(original, generated, mask):
    """단순 alpha blending."""
    return original * (1 - mask) + generated * mask
