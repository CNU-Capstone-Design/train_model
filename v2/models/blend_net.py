"""Seg mask 기반 blending. V1과 동일."""

import torch
import torch.nn.functional as F


def make_face_mask(masks, blur_kernel=21, blur_sigma=5.0):
    bg = masks['background']
    face_mask = 1.0 - bg

    if blur_kernel > 0:
        pad = blur_kernel // 2
        x = torch.arange(blur_kernel, dtype=face_mask.dtype,
                         device=face_mask.device) - pad
        kernel_1d = torch.exp(-x.pow(2) / (2 * blur_sigma ** 2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = kernel_1d.unsqueeze(0) * kernel_1d.unsqueeze(1)
        kernel_2d = kernel_2d.view(1, 1, blur_kernel, blur_kernel)
        face_mask = F.pad(face_mask, [pad, pad, pad, pad], mode='reflect')
        face_mask = F.conv2d(face_mask, kernel_2d)

    return face_mask.clamp(0, 1)


def make_swap_mask(masks_base, masks_donor, swap_regions,
                   blur_kernel=21, blur_sigma=5.0):
    bg = masks_base['background']
    swap_mask = 1.0 - bg  # base 얼굴 전체

    for name in swap_regions:
        if name in masks_donor:
            swap_mask = swap_mask + masks_donor[name]

    swap_mask = swap_mask.clamp(0, 1)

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
    return original * (1 - mask) + generated * mask
