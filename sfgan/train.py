"""
SF-GAN 학습 스크립트.

E4E 확장 모델: per-region W+ mapper on CelebA-256.
손실: L2 + LPIPS + ArcFace ID + W-norm (E4E 스타일) + Adversarial

실행:
    cd /home/jungbug/coding/capstone/sfgan
    python train.py
    python train.py --resume checkpoints/ckpt_epoch0050.pth
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore', message='.*upfirdn2d.*')
warnings.filterwarnings('ignore', message='.*Failed to build CUDA kernels.*')

import torch
import torch.nn as nn
import torchvision.utils as vutils
from torch.optim import Adam

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, _HERE)

from config import Config
from data.dataset import get_dataloader
from models.full_model import SFGANModel
from models.id_loss import IDLoss
from models.stylegan_wrapper import StyleGAN2DiscriminatorADA as StyleGAN2Discriminator
from losses import ReconLoss, StyleGANLoss, w_norm_loss, r1_penalty


# ── 시각화 ───────────────────────────────────────────────────────────────────

def save_samples(real, generated, path, n=4):
    n   = min(real.shape[0], n)
    row = torch.cat([real[:n], generated[:n]], dim=0)
    vutils.save_image(row, path, nrow=n, normalize=True, value_range=(-1, 1))


# ── 학습 루프 ────────────────────────────────────────────────────────────────

def train():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()

    cfg    = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.sample_dir,     exist_ok=True)

    print(f'Device:   {device}')
    print(f'Data:     {cfg.data_root}')
    print(f'Epochs:   {cfg.n_epochs}')

    # ── 모델 ────────────────────────────────────────────────
    G = SFGANModel(cfg, device).to(device)
    D = StyleGAN2Discriminator(
        ckpt_path=cfg.stylegan2_ckpt,
        ada_repo_path=cfg.stylegan2_ada_repo,
    ).to(device)

    # ── 손실 ────────────────────────────────────────────────
    recon_loss = ReconLoss(cfg.lambda_l2, cfg.lambda_lpips).to(device)
    id_loss    = IDLoss(cfg.ir_se50_weights).to(device)
    gan_loss   = StyleGANLoss()

    # ── 옵티마이저 ───────────────────────────────────────────
    G_params = (list(G.encoder.parameters()) +
                list(G.branches.parameters()) +
                list(G.mapper.parameters()))
    opt_G = Adam(G_params, lr=cfg.lr_G, betas=(cfg.beta1, cfg.beta2))
    opt_D = Adam(D.parameters(), lr=cfg.lr_D, betas=(cfg.beta1, cfg.beta2))

    # ── Resume ──────────────────────────────────────────────
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        G.encoder.load_state_dict(ckpt['encoder'])
        G.branches.load_state_dict(ckpt['branches'])
        G.mapper.load_state_dict(ckpt['mapper'])
        D.load_state_dict(ckpt['D'])
        opt_G.load_state_dict(ckpt['opt_G'])
        opt_D.load_state_dict(ckpt['opt_D'])
        start_epoch = ckpt['epoch'] + 1
        print(f'Resumed from epoch {start_epoch}')

    # ── 데이터 ──────────────────────────────────────────────
    loader = get_dataloader(cfg.data_root, cfg.img_size, cfg.batch_size, cfg.num_workers, train=True)
    total_steps = len(loader)
    global_step = start_epoch * total_steps

    # ── 학습 ────────────────────────────────────────────────
    for epoch in range(start_epoch, start_epoch + cfg.n_epochs):
        G.train()
        D.train()

        for step, real in enumerate(loader):
            real = real.to(device)
            global_step += 1

            # ── Discriminator ────────────────────────────────
            with torch.no_grad():
                generated, _, _ = G(real)

            real.requires_grad_(True)
            real_pred = D(real)
            fake_pred = D(generated.detach())
            loss_D = gan_loss.d_loss(real_pred, fake_pred)

            # R1 penalty (매 d_reg_every step)
            if global_step % cfg.d_reg_every == 0:
                r1 = r1_penalty(real_pred, real)
                loss_D = loss_D + (cfg.r1_gamma / 2) * r1 * cfg.d_reg_every

            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

            # ── Generator ────────────────────────────────────
            generated, total_w_plus, _ = G(real)
            fake_pred = D(generated)

            loss_recon, l2, lpips = recon_loss(generated, real)
            loss_id    = id_loss(generated, real)
            loss_wnorm = w_norm_loss(total_w_plus)
            loss_adv   = gan_loss.g_loss(fake_pred)

            loss_G = (loss_recon
                      + cfg.lambda_id     * loss_id
                      + cfg.lambda_w_norm * loss_wnorm
                      + cfg.lambda_adv    * loss_adv)

            opt_G.zero_grad()
            loss_G.backward()
            opt_G.step()

            # ── 로그 ─────────────────────────────────────────
            if global_step % 100 == 0:
                print(f'[{epoch}/{start_epoch + cfg.n_epochs - 1}] '
                      f'step {step}/{total_steps} | '
                      f'D: {loss_D.item():.3f}  '
                      f'G: {loss_G.item():.3f}  '
                      f'l2: {l2.item():.3f}  '
                      f'lpips: {lpips.item():.3f}  '
                      f'id: {loss_id.item():.3f}  '
                      f'wnorm: {loss_wnorm.item():.4f}',
                      flush=True)

            # ── 샘플 저장 ─────────────────────────────────────
            if global_step % cfg.sample_interval == 0:
                G.eval()
                with torch.no_grad():
                    gen, _, _ = G(real)
                save_samples(real, gen,
                             os.path.join(cfg.sample_dir, f'step{global_step:07d}.png'))
                G.train()

        # ── 체크포인트 ────────────────────────────────────────
        if (epoch + 1) % cfg.save_interval == 0:
            ckpt_path = os.path.join(cfg.checkpoint_dir, f'ckpt_epoch{epoch:04d}.pth')
            torch.save({
                'epoch':    epoch,
                'encoder':  G.encoder.state_dict(),
                'branches': G.branches.state_dict(),
                'mapper':   G.mapper.state_dict(),
                'D':        D.state_dict(),
                'opt_G':    opt_G.state_dict(),
                'opt_D':    opt_D.state_dict(),
            }, ckpt_path)
            print(f'[ckpt] saved → {ckpt_path}')


if __name__ == '__main__':
    train()
