"""
한국인 얼굴 데이터셋 추가학습 스크립트.
기존 FFHQ 학습 checkpoint에서 이어서 학습.

사용할 데이터셋:
    - 282.한국인 얼굴 합성을 위한 발화 모습 이미지 (1024×1024, 약 100만장)
    - (선택) 한국인 감정인식 복합영상 (주의: wide shot이라 얼굴 크롭 필요)

실행 예시:
    # 기본 (282 발화 이미지, GPU 0)
    PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 python train_korean.py \
        --resume checkpoints_v2_glasses/ckpt_epoch0050.pth

    # GPU 지정 + 에포크 수 변경
    PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=1 python train_korean.py \
        --resume checkpoints_v2_glasses/ckpt_epoch0050.pth \
        --n_epochs 30

    # 프리트레인 weight 경로 직접 지정
    PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 python train_korean.py \
        --resume checkpoints_v2_glasses/ckpt_epoch0050.pth \
        --bisenet_weights /path/to/bisenet.pth \
        --stylegan2_ckpt /path/to/stylegan2-ffhq-256.pt

저장 위치:
    checkpoints_korean/ckpt_epoch{NNNN}.pth
    samples_korean/step{NNNNNNN}.png
"""

import os
import sys
import argparse
import torch
import torchvision.utils as vutils
from torch.optim import Adam

# ── 경로 설정 ────────────────────────────────────────────
CAPSTONE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THIS_DIR      = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, CAPSTONE_ROOT)   # data.dataset 임포트용
sys.path.insert(0, THIS_DIR)        # config, losses, models 임포트용

from data.dataset import get_aligned_dataloader
from config import Config
from models.full_model import RegionInversionModel
from models.stylegan_wrapper import StyleGAN2Discriminator
from losses import ReconLoss, StyleGANLoss, r1_penalty


# ── 기본 경로 상수 ────────────────────────────────────────
KO_DATA_282 = (
    '/home/jungbug/data/korean_datasets/'
    '282.한국인 얼굴 합성을 위한 발화 모습 이미지/'
    '01-1.정식개방데이터/Training/01.원천데이터'
)
DEFAULT_BISENET    = os.path.join(CAPSTONE_ROOT, 'bisenet.pth')
DEFAULT_STYLEGAN   = os.path.join(CAPSTONE_ROOT, 'stylegan2-ffhq-256.pt')
DEFAULT_RESUME     = os.path.join(
    THIS_DIR, 'checkpoints_v2_glasses/ckpt_epoch0050.pth')


# ────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description='한국인 얼굴 데이터셋 추가학습')
    parser.add_argument('--resume', type=str, default=DEFAULT_RESUME,
                        help='이어서 학습할 checkpoint 경로')
    parser.add_argument('--data_root', type=str, default=KO_DATA_282,
                        help='학습 이미지 루트 (png/jpg 재귀 탐색)')
    parser.add_argument('--bisenet_weights', type=str, default=DEFAULT_BISENET,
                        help='bisenet.pth 경로')
    parser.add_argument('--stylegan2_ckpt', type=str, default=DEFAULT_STYLEGAN,
                        help='stylegan2-ffhq-256.pt 경로')
    parser.add_argument('--stylegan2_repo', type=str,
                        default=os.path.join(CAPSTONE_ROOT, 'stylegan2-pytorch'),
                        help='rosinality stylegan2-pytorch repo 경로')
    parser.add_argument('--checkpoint_dir', type=str,
                        default=os.path.join(THIS_DIR, 'checkpoints_korean_aligned'),
                        help='체크포인트 저장 폴더')
    parser.add_argument('--sample_dir', type=str,
                        default=os.path.join(THIS_DIR, 'samples_korean_aligned'),
                        help='샘플 이미지 저장 폴더')
    parser.add_argument('--n_epochs', type=int, default=50,
                        help='추가 학습 에포크 수 (기본 50)')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='배치 크기 (미지정 시 config 값 사용)')
    parser.add_argument('--lr', type=float, default=None,
                        help='학습률 (미지정 시 config 값 사용)')
    parser.add_argument('--save_interval', type=int, default=1,
                        help='체크포인트 저장 주기 (에포크 단위)')
    parser.add_argument('--vis_interval', type=int, default=3000,
                        help='시각화 저장 주기 (스텝 단위)')
    return parser.parse_args()


# ────────────────────────────────────────────────────────
def save_checkpoint(G, D, opt_G, opt_D, epoch, global_step, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'epoch':       epoch,
        'global_step': global_step,
        'encoder':     G.encoder.state_dict(),
        'branches':    G.branches.state_dict(),
        'mapper':      G.mapper.state_dict(),
        'harmonizer':  G.harmonizer.state_dict(),
        'D':           D.state_dict(),
        'opt_G':       opt_G.state_dict(),
        'opt_D':       opt_D.state_dict(),
    }, path)
    print(f'  → checkpoint saved: {path}')


def load_checkpoint(path, G, D, opt_G, opt_D, device):
    print(f'  → checkpoint loading: {path}')
    ckpt = torch.load(path, map_location=device, weights_only=False)
    G.encoder.load_state_dict(ckpt['encoder'])
    G.branches.load_state_dict(ckpt['branches'])
    G.mapper.load_state_dict(ckpt['mapper'])
    G.harmonizer.load_state_dict(ckpt['harmonizer'])
    D.load_state_dict(ckpt['D'])
    opt_G.load_state_dict(ckpt['opt_G'])
    opt_D.load_state_dict(ckpt['opt_D'])
    start_epoch = ckpt['epoch']
    global_step = ckpt.get('global_step', 0)
    print(f'  → loaded  epoch={start_epoch}, global_step={global_step}')
    return start_epoch, global_step


def save_visualization(real, harmonized, generated, face_mask, path):
    n = min(real.shape[0], 4)
    mask_vis = face_mask[:n].repeat(1, 3, 1, 1) * 2 - 1
    grid = vutils.make_grid(
        torch.cat([real[:n], harmonized[:n], generated[:n], mask_vis], dim=0),
        nrow=n, normalize=True, value_range=(-1, 1))
    vutils.save_image(grid, path)


# ────────────────────────────────────────────────────────
def train():
    args = parse_args()

    # ── Config 로드 및 경로 오버라이드 ────────────────────
    cfg = Config()
    cfg.stylegan2_repo  = args.stylegan2_repo
    cfg.bisenet_weights = args.bisenet_weights
    cfg.stylegan2_ckpt  = args.stylegan2_ckpt
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.lr:
        cfg.lr = args.lr
    cfg.n_epochs      = args.n_epochs
    cfg.save_interval = args.save_interval

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device:         {device}')
    print(f'Data root:      {args.data_root}')
    print(f'Resume from:    {args.resume}')
    print(f'Checkpoint dir: {args.checkpoint_dir}')
    print(f'Sample dir:     {args.sample_dir}')
    print(f'Batch size:     {cfg.batch_size}  LR: {cfg.lr}')
    print(f'Epochs to run:  {cfg.n_epochs}')

    # ── 데이터 ───────────────────────────────────────────
    loader = get_aligned_dataloader(
        args.data_root, cfg.img_size, cfg.batch_size, cfg.num_workers)
    print(f'Dataset size: {len(loader.dataset):,}  '
          f'steps/epoch: {len(loader)}')

    # ── 모델 ─────────────────────────────────────────────
    G = RegionInversionModel(cfg, device).to(device)
    D = StyleGAN2Discriminator(
        size=cfg.stylegan2_size,
        repo_path=cfg.stylegan2_repo,
        channel_multiplier=cfg.channel_multiplier,
    ).to(device)

    # ── 옵티마이저 ────────────────────────────────────────
    trainable_G = [p for p in G.parameters() if p.requires_grad]
    print(f'Trainable G params: {sum(p.numel() for p in trainable_G):,}')
    opt_G = Adam(trainable_G, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    opt_D = Adam(D.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))

    # ── 체크포인트 로드 ───────────────────────────────────
    start_epoch = 0
    global_step = 0
    if args.resume and os.path.isfile(args.resume):
        start_epoch, global_step = load_checkpoint(
            args.resume, G, D, opt_G, opt_D, device)
    elif args.resume:
        print(f'[WARNING] resume 파일 없음: {args.resume}  → 처음부터 학습')

    recon_loss = ReconLoss(device, cfg.lambda_l1, cfg.lambda_percep)
    gan_loss   = StyleGANLoss()

    os.makedirs(args.sample_dir, exist_ok=True)

    # ── 학습 루프 ─────────────────────────────────────────
    end_epoch = start_epoch + cfg.n_epochs
    for epoch in range(start_epoch + 1, end_epoch + 1):
        G.encoder.train()
        G.branches.train()
        G.mapper.train()
        G.harmonizer.train()
        D.train()

        for step, real in enumerate(loader):
            real = real.to(device)
            global_step += 1

            # 1. Discriminator
            with torch.no_grad():
                harmonized, generated, face_mask, _ = G(real)

            real_req  = real.detach().requires_grad_(True)
            real_pred = D(real_req)
            fake_pred = D(harmonized.detach())
            loss_D    = gan_loss.d_loss(real_pred, fake_pred)

            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

            # R1 penalty
            if global_step % cfg.d_reg_every == 0:
                real_req2  = real.detach().requires_grad_(True)
                real_pred2 = D(real_req2)
                r1         = r1_penalty(real_pred2, real_req2)
                r1_loss    = (cfg.r1_gamma / 2) * r1 * cfg.d_reg_every
                opt_D.zero_grad()
                r1_loss.backward()
                opt_D.step()

            # 2. Generator
            harmonized, generated, face_mask, _ = G(real)
            loss_gen_recon  = recon_loss(generated, real)
            loss_harm_recon = recon_loss(harmonized, real)
            fake_pred_g     = D(harmonized)
            loss_adv        = gan_loss.g_loss(fake_pred_g) * cfg.lambda_adv
            loss_G          = loss_gen_recon + loss_harm_recon + loss_adv

            opt_G.zero_grad()
            loss_G.backward()
            opt_G.step()

            # ── 로그 ─────────────────────────────────────
            if step % 100 == 0:
                print(
                    f'[ko][{epoch}/{end_epoch}] '
                    f'step {step}/{len(loader)} | '
                    f'D: {loss_D.item():.3f}  '
                    f'adv: {loss_adv.item():.3f}  '
                    f'gen: {loss_gen_recon.item():.3f}  '
                    f'harm: {loss_harm_recon.item():.3f}'
                )

            # ── 시각화 ────────────────────────────────────
            if global_step % args.vis_interval == 0:
                G.eval()
                with torch.no_grad():
                    h, gen, mask, _ = G(real[:4])
                    save_visualization(
                        real[:4], h, gen, mask,
                        f'{args.sample_dir}/step{global_step:07d}.png')
                    print(f'  → sample saved: step{global_step:07d}.png')
                G.encoder.train()
                G.branches.train()
                G.mapper.train()
                G.harmonizer.train()

        # ── 에포크 종료: 체크포인트 & 샘플 저장 ──────────
        if epoch % cfg.save_interval == 0:
            G.eval()
            with torch.no_grad():
                h, gen, mask, _ = G(real[:4])
                save_visualization(
                    real[:4], h, gen, mask,
                    f'{args.sample_dir}/epoch{epoch:04d}.png')
            save_checkpoint(G, D, opt_G, opt_D, epoch, global_step,
                f'{args.checkpoint_dir}/ckpt_epoch{epoch:04d}.pth')

    print('학습 완료.')


if __name__ == '__main__':
    train()
