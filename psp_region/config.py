class Config:
    # ── Data ──────────────────────────────────────────────
    data_root   = '/root/Public_Storage/ffhq'
    img_size    = 256          # pSp는 내부에서 1024로 처리
    batch_size  = 4
    num_workers = 4

    # ── BiSeNet region mapping (19-class) ─────────────────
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
    num_regions = len(REGIONS)  # 9

    # ── pSp pretrained ───────────────────────────────────
    psp_ckpt = '/root/jupyter/capstone/pixel2style2pixel/pretrained_models/psp_ffhq_inversion.pt'
    psp_repo = '/root/jupyter/capstone/pixel2style2pixel'
    output_size = 1024         # pSp StyleGAN2 출력 해상도
    n_styles    = 18           # 1024×1024 기준

    # ── Region Branch ────────────────────────────────────
    branch_channels = 64
    # pSp encoder 중간 feature 채널: c1=128, c2=256, c3=512
    encoder_feat_channels = [128, 256, 512]

    # ── Training ─────────────────────────────────────────
    lr            = 1e-4
    beta1         = 0.9
    beta2         = 0.999
    lambda_l1     = 1.0
    lambda_percep = 0.8
    lambda_id     = 0.1        # face identity loss (optional)
    n_epochs      = 50
    save_interval = 5

    # ── Paths ────────────────────────────────────────────
    bisenet_weights  = '/root/jupyter/capstone/pretrained/bisenet.pth'
    checkpoint_dir   = '/root/jupyter/capstone/psp_region/checkpoints'
    sample_dir       = '/root/jupyter/capstone/psp_region/samples'
