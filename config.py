class Config:
    # ── Data ──────────────────────────────────────────────
    data_root   = '/root/Public_Storage/ffhq'
    img_size    = 256
    batch_size  = 8
    num_workers = 4

    # ── BiSeNet region label mapping (19-class) ───────────
    # 0:bg 1:skin 2:l_brow 3:r_brow 4:l_eye 5:r_eye
    # 6:glasses 7:l_ear 8:r_ear 9:ear_r 10:nose
    # 11:mouth 12:u_lip 13:l_lip 14:neck 15:neck_l
    # 16:cloth 17:hair 18:hat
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

    # ── Encoder / Branch ──────────────────────────────────
    enc_out_channels    = 256   # ResNet34 layer3 output ch
    branch_out_channels = 64    # each branch output ch
    # concat 후 채널 수 = branch_out_channels * num_regions = 576

    # ── StyleGAN2 ─────────────────────────────────────────
    # n_styles: StyleGAN2 레이어 수 (해상도별)
    #   256×256  → 14,  512×512 → 16,  1024×1024 → 18
    stylegan2_repo    = '/home/jungbug/coding/capstone/stylegan2-pytorch'
    stylegan2_ckpt    = '/home/jungbug/coding/capstone/stylegan2-ffhq-256.pt'
    n_styles          = 14      # 256×256 기준
    style_dim         = 512
    stylegan2_size    = 256     # 생성 해상도
    stylegan2_channel_multiplier = 1  # Ada-converted weights use cm=1

    # fine-tune 할 StyleGAN2 레이어 수 (뒤에서부터, 0=완전 frozen)
    stylegan_finetune_layers = 4

    # ── Training ──────────────────────────────────────────
    lr_G           = 2e-4
    lr_D           = 2e-4
    beta1          = 0.0    # StyleGAN2 권장값
    beta2          = 0.99
    lambda_l1      = 10.0
    lambda_percep  = 5.0
    lambda_adv     = 1.0
    r1_gamma       = 10.0   # StyleGAN2 R1 regularization 강도
    d_reg_every    = 16     # R1 regularization 주기 (step 단위)
    n_epochs       = 100
    save_interval  = 5

    # ── Paths ─────────────────────────────────────────────
    bisenet_weights  = '/home/jungbug/coding/capstone/bisenet.pth'
    checkpoint_dir   = '/home/jungbug/coding/capstone/checkpoints'
    sample_dir       = '/home/jungbug/coding/capstone/samples'
