class Config:
    # ── Data ──────────────────────────────────────────────
    data_root   = '/root/Public_Storage/ffhq'
    img_size    = 256
    batch_size  = 8
    num_workers = 4

    # ── BiSeNet region mapping ────────────────────────────
    REGIONS = {
        'skin':       [1],
        'brow':       [2, 3],
        'eye':        [4, 5, 6],    # 6=glasses 포함
        'nose':       [10],
        'mouth':      [11, 12, 13],
        'hair':       [17],
        'ear':        [7, 8],
        'neck':       [14],
        'background': [0, 9, 15, 16, 18],
    }
    num_regions = len(REGIONS)  # 9

    # ── Encoder ──────────────────────────────────────────
    encoder_channels = [64, 128, 256, 512]
    branch_channels  = 64

    # ── StyleGAN2 (frozen) ───────────────────────────────
    stylegan2_repo     = '/root/jupyter/capstone/stylegan2-pytorch'
    stylegan2_ckpt     = '/root/jupyter/capstone/pretrained/stylegan2-ffhq-256.pt'
    stylegan2_size     = 256
    n_styles           = 14
    style_dim          = 512
    channel_multiplier = 1

    # ── Face Icon ────────────────────────────────────────
    face_icon_ch = 512    # ConstantInput과 동일

    # ── CAM ──────────────────────────────────────────────
    cam_hidden_dim = 128

    # ── Training ─────────────────────────────────────────
    lr            = 2e-4
    beta1         = 0.0
    beta2         = 0.99
    lambda_l1     = 10.0
    lambda_percep = 5.0
    lambda_adv    = 1.0
    lambda_id     = 0.1
    lambda_disent = 0.01
    r1_gamma      = 10.0
    d_reg_every   = 16
    n_epochs      = 50
    save_interval = 5

    # ── Paths ────────────────────────────────────────────
    bisenet_weights = '/root/jupyter/capstone/pretrained/bisenet.pth'
    checkpoint_dir  = '/root/jupyter/capstone/v2/checkpoints'
    sample_dir      = '/root/jupyter/capstone/v2/samples'
