"""
SF-GAN 학습 설정.
E4E 방법론을 기반으로, per-layer W+ delta → per-region W+ delta로 확장.
"""

import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)


class Config:
    # ── 데이터 ──────────────────────────────────────────────
    data_root       = '/home/jungbug/coding/capstone/data/celebahq_aligned'
    img_size        = 256
    batch_size      = 8
    num_workers     = 4

    # ── Region 정의 (BiSeNet 19-class → 9 region) ───────────
    REGIONS = {
        'skin':       [1],
        'brow':       [2, 3],
        'eye':        [4, 5],
        'nose':       [10],
        'mouth':      [11, 12, 13],
        'hair':       [17],
        'ear':        [7, 8],
        'neck':       [14],
        'background': [0, 6, 9, 15, 16, 18],
    }

    # ── 인코더 / 브랜치 ──────────────────────────────────────
    # ResNet34: layer1=64, layer2=128, layer3=256, layer4=512
    encoder_channels = [64, 128, 256, 512]
    branch_channels  = 64      # per-region branch 출력 채널
    branch_spatial   = 8       # 최종 branch feature 공간 크기

    # ── StyleGAN2 ───────────────────────────────────────────
    stylegan2_ckpt  = os.path.join(_ROOT, 'stylegan2-ffhq-256.pt')
    stylegan2_repo  = os.path.join(_ROOT, 'stylegan2-pytorch')
    stylegan2_size  = 256
    channel_multiplier = 1     # stylegan2-ffhq-256.pt는 Ada 변환 weight (multiplier=1)
    n_styles        = 14       # 256px StyleGAN2: 14 W 벡터
    style_dim       = 512
    stylegan_finetune_layers = 0   # 완전 동결

    # ── Pre-trained weights ─────────────────────────────────
    bisenet_weights = os.path.join(_ROOT, 'bisenet.pth')
    ir_se50_weights = os.path.join(_ROOT, 'pretrained', 'model_ir_se50.pth')

    # ── 손실 가중치 (E4E 스타일) ────────────────────────────
    lambda_l2       = 1.0      # L2 pixel loss
    lambda_lpips    = 0.8      # LPIPS perceptual loss
    lambda_id       = 0.1      # ArcFace identity loss
    lambda_w_norm   = 0.005    # W-norm regularization (editability 보존)
    lambda_adv      = 0.05     # Adversarial loss

    # ── Discriminator ───────────────────────────────────────
    r1_gamma        = 10.0
    d_reg_every     = 16

    # ── 학습 ────────────────────────────────────────────────
    lr_G            = 2e-4
    lr_D            = 2e-4
    beta1           = 0.0
    beta2           = 0.99
    n_epochs        = 100
    save_interval   = 1
    sample_interval = 5000     # step 단위

    # ── 경로 ────────────────────────────────────────────────
    checkpoint_dir  = os.path.join(_HERE, 'checkpoints')
    sample_dir      = os.path.join(_HERE, 'samples')
