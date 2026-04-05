class Config:
    # ── Data ──────────────────────────────────────────────
    data_root   = '/root/Public_Storage/ffhq'
    img_size    = 256
    batch_size  = 8
    num_workers = 4

    # ── BiSeNet region mapping (19-class) ─────────────────
    REGIONS = {
        'skin':       [1],
        'brow':       [2, 3],
        'eye':        [4, 5, 6],    # 6=glasses 포함
        'nose':       [10],
        'mouth':      [11, 12, 13],
        'hair':       [17],
        'ear':        [7, 8],
        'neck':       [14],
        'background': [0, 9, 15, 16, 18],     # 6(glasses)은 eye로 이동
    }
    num_regions = len(REGIONS)  # 9

    # ── Encoder ──────────────────────────────────────────
    # ResNet34 multi-scale: [64, 128, 256, 512]
    encoder_channels = [64, 128, 256, 512]
    branch_channels  = 64

    # ── StyleGAN2 (pretrained, rosinality) ────────────────
    stylegan2_repo    = '/home/jungbug/coding/capstone/stylegan2-pytorch'
    stylegan2_ckpt    = '/home/jungbug/coding/capstone/stylegan2-ffhq-256.pt'
    stylegan2_size    = 256
    n_styles          = 14       # 256×256 기준
    style_dim         = 512
    channel_multiplier = 1       # NVIDIA Ada 변환 weight 기준
    stylegan_finetune_layers = 0  # 완전 freeze

    # ── Training ─────────────────────────────────────────
    lr            = 2e-4
    beta1         = 0.0
    beta2         = 0.99
    lambda_l1     = 10.0
    lambda_percep = 5.0
    lambda_adv    = 1.0
    r1_gamma      = 10.0
    d_reg_every   = 16
    n_epochs      = 50
    save_interval = 5

    # ── Paths ────────────────────────────────────────────
    bisenet_weights  = '/home/jungbug/coding/capstone/bisenet.pth'
    checkpoint_dir   = '/home/jungbug/coding/capstone/region_inversion/checkpoints_v2_glasses'
    sample_dir       = '/home/jungbug/coding/capstone/region_inversion/samples_v2_glasses'
