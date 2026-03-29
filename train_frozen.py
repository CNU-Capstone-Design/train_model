"""
StyleGAN2 완전 freeze 학습 스크립트.
GPU 1번 사용, 시각화는 samples_frozen/ 에 저장.

실행:
    PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=1 python train_frozen.py
"""

import os
import torch
import torchvision.utils as vutils
from torch.optim import Adam

from config                      import Config
from data.dataset                import get_dataloader
from models.full_model           import FaceBranchGenerator
from models.stylegan_wrapper     import StyleGAN2Discriminator
from losses                      import ReconLoss, StyleGANLoss, r1_penalty


def save_checkpoint(G, D, opt_G, opt_D, epoch, ckpt_dir):
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save({
        'epoch': epoch,
        'G':     G.state_dict(),
        'D':     D.state_dict(),
        'opt_G': opt_G.state_dict(),
        'opt_D': opt_D.state_dict(),
    }, f'{ckpt_dir}/ckpt_epoch{epoch:04d}.pth')
    print(f'  → checkpoint saved (epoch {epoch})')


def train():
    cfg    = Config()
    # ── 오버라이드: StyleGAN2 완전 freeze ──────────────────
    cfg.stylegan_finetune_layers = 0
    sample_dir     = '/root/jupyter/capstone/samples_frozen'
    checkpoint_dir = '/root/jupyter/capstone/checkpoints_frozen'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'StyleGAN2 finetune layers: {cfg.stylegan_finetune_layers} (완전 freeze)')

    # ── 데이터 ───────────────────────────────────────────
    loader = get_dataloader(
        cfg.data_root, cfg.img_size, cfg.batch_size, cfg.num_workers
    )
    print(f'Dataset size: {len(loader.dataset)}')

    # ── 모델 ─────────────────────────────────────────────
    G = FaceBranchGenerator(cfg, device).to(device)
    D = StyleGAN2Discriminator(
        size               = cfg.stylegan2_size,
        repo_path          = cfg.stylegan2_repo,
        ckpt_path          = None,
        channel_multiplier = getattr(cfg, 'stylegan2_channel_multiplier', 2),
    ).to(device)

    # ── 옵티마이저 ────────────────────────────────────────
    trainable_G = [p for p in G.parameters() if p.requires_grad]
    print(f'Trainable G params: {sum(p.numel() for p in trainable_G):,}')
    opt_G = Adam(trainable_G,  lr=cfg.lr_G, betas=(cfg.beta1, cfg.beta2))
    opt_D = Adam(D.parameters(), lr=cfg.lr_D, betas=(cfg.beta1, cfg.beta2))

    recon_loss = ReconLoss(device, cfg.lambda_l1, cfg.lambda_percep)
    gan_loss   = StyleGANLoss()

    os.makedirs(sample_dir, exist_ok=True)

    global_step = 0

    for epoch in range(1, cfg.n_epochs + 1):
        G.train()
        D.train()

        for step, real in enumerate(loader):
            real = real.to(device)
            global_step += 1

            # 1. Discriminator
            with torch.no_grad():
                fake, _ = G(real)

            real_req = real.detach().requires_grad_(True)
            real_pred = D(real_req)
            fake_pred = D(fake.detach())

            loss_D = gan_loss.d_loss(real_pred, fake_pred)

            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

            if global_step % cfg.d_reg_every == 0:
                real_req2 = real.detach().requires_grad_(True)
                real_pred2 = D(real_req2)
                r1 = r1_penalty(real_pred2, real_req2)
                r1_loss = (cfg.r1_gamma / 2) * r1 * cfg.d_reg_every

                opt_D.zero_grad()
                r1_loss.backward()
                opt_D.step()

            # 2. Generator
            fake, _ = G(real)

            fake_pred_g = D(fake)
            loss_G_adv   = gan_loss.g_loss(fake_pred_g) * cfg.lambda_adv
            loss_G_recon = recon_loss(fake, real)
            loss_G       = loss_G_adv + loss_G_recon

            opt_G.zero_grad()
            loss_G.backward()
            opt_G.step()

            if step % 100 == 0:
                print(
                    f'[frozen][{epoch}/{cfg.n_epochs}] step {step}/{len(loader)} | '
                    f'D: {loss_D.item():.3f}  '
                    f'G_adv: {loss_G_adv.item():.3f}  '
                    f'G_recon: {loss_G_recon.item():.3f}'
                )

            # 5000 step마다 시각화
            if global_step % 5000 == 0:
                G.eval()
                with torch.no_grad():
                    s_real = real[:4]
                    s_fake, _ = G(s_real)
                    grid = vutils.make_grid(
                        torch.cat([s_real, s_fake], dim=0),
                        nrow=4, normalize=True, value_range=(-1, 1)
                    )
                    vutils.save_image(grid, f'{sample_dir}/step{global_step:06d}.png')
                    print(f'  → sample saved: {sample_dir}/step{global_step:06d}.png')
                G.train()

        if epoch % cfg.save_interval == 0:
            G.eval()
            with torch.no_grad():
                s_real = real[:4]
                s_fake, _ = G(s_real)
                grid = vutils.make_grid(
                    torch.cat([s_real, s_fake], dim=0),
                    nrow=4, normalize=True, value_range=(-1, 1)
                )
                vutils.save_image(grid, f'{sample_dir}/epoch{epoch:04d}.png')

            save_checkpoint(G, D, opt_G, opt_D, epoch, checkpoint_dir)


if __name__ == '__main__':
    train()
