"""
SF-GAN V2 학습 스크립트.

실행:
    PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=1 python train.py
    PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=1 python train.py --resume checkpoints/ckpt_epoch0005.pth
"""

import os
import sys
import argparse
import torch
import torchvision.utils as vutils
from torch.optim import Adam

sys.path.append('/root/jupyter/capstone')
from data.dataset import get_dataloader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import Config
from models.full_model_v2 import SFGANv2
from models.stylegan_wrapper_v2 import _add_repo
from losses import ReconLoss, DisentanglementLoss, StyleGANLoss, r1_penalty


def save_checkpoint(G, D, opt_G, opt_D, epoch, global_step, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'epoch': epoch,
        'global_step': global_step,
        'encoder': G.encoder.state_dict(),
        'face_icon': G.face_icon.state_dict(),
        'branches': G.branches.state_dict(),
        'mapper': G.mapper.state_dict(),
        'recoloring': G.recoloring.state_dict(),
        'cam_layers': G.stylegan.cam_layers.state_dict(),
        'D': D.state_dict(),
        'opt_G': opt_G.state_dict(),
        'opt_D': opt_D.state_dict(),
    }, path)
    print(f'  → checkpoint saved (epoch {epoch})')


def load_checkpoint(path, G, D, opt_G, opt_D, device):
    ckpt = torch.load(path, map_location=device)
    G.encoder.load_state_dict(ckpt['encoder'])
    G.face_icon.load_state_dict(ckpt['face_icon'])
    G.branches.load_state_dict(ckpt['branches'])
    G.mapper.load_state_dict(ckpt['mapper'])
    G.recoloring.load_state_dict(ckpt['recoloring'])
    G.stylegan.cam_layers.load_state_dict(ckpt['cam_layers'])
    D.load_state_dict(ckpt['D'])
    opt_G.load_state_dict(ckpt['opt_G'])
    opt_D.load_state_dict(ckpt['opt_D'])
    epoch = ckpt['epoch']
    global_step = ckpt.get('global_step', 0)
    print(f'  → checkpoint loaded (epoch {epoch}, step {global_step})')
    return epoch, global_step


def save_visualization(real, recolored, generated, face_mask, path):
    n = min(real.shape[0], 4)
    mask_vis = face_mask[:n].repeat(1, 3, 1, 1) * 2 - 1
    grid = vutils.make_grid(
        torch.cat([real[:n], recolored[:n], generated[:n], mask_vis], dim=0),
        nrow=n, normalize=True, value_range=(-1, 1))
    vutils.save_image(grid, path)


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()

    cfg = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    loader = get_dataloader(
        cfg.data_root, cfg.img_size, cfg.batch_size, cfg.num_workers)
    print(f'Dataset size: {len(loader.dataset)}, batch_size: {cfg.batch_size}')

    G = SFGANv2(cfg, device).to(device)

    _add_repo(cfg.stylegan2_repo)
    from model import Discriminator
    D = Discriminator(size=cfg.stylegan2_size,
                      channel_multiplier=cfg.channel_multiplier).to(device)

    trainable_G = [p for p in G.parameters() if p.requires_grad]
    print(f'Trainable G: {sum(p.numel() for p in trainable_G):,}')

    opt_G = Adam(trainable_G, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    opt_D = Adam(D.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))

    start_epoch = 0
    global_step = 0

    if args.resume:
        start_epoch, global_step = load_checkpoint(
            args.resume, G, D, opt_G, opt_D, device)

    recon_loss = ReconLoss(device, cfg.lambda_l1, cfg.lambda_percep)
    disent_loss = DisentanglementLoss()
    gan_loss = StyleGANLoss()

    os.makedirs(cfg.sample_dir, exist_ok=True)

    for epoch in range(start_epoch + 1, cfg.n_epochs + 1):
        G.encoder.train()
        G.face_icon.train()
        G.branches.train()
        G.mapper.train()
        G.recoloring.train()
        G.stylegan.cam_layers.train()
        D.train()

        for step, real in enumerate(loader):
            real = real.to(device)
            global_step += 1

            with torch.no_grad():
                recolored, generated, face_mask, region_w, cam_styles = G(real)

            real_req = real.detach().requires_grad_(True)
            real_pred = D(real_req)
            fake_pred = D(recolored.detach())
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

            recolored, generated, face_mask, region_w, cam_styles = G(real)
            loss_gen_recon = recon_loss(generated, real)
            loss_rcl_recon = recon_loss(recolored, real)

            fake_pred_g = D(recolored)
            loss_adv = gan_loss.g_loss(fake_pred_g) * cfg.lambda_adv
            loss_disent = disent_loss(region_w) * cfg.lambda_disent

            loss_G = loss_gen_recon + loss_rcl_recon + loss_adv + loss_disent

            opt_G.zero_grad()
            loss_G.backward()
            opt_G.step()

            if step % 100 == 0:
                print(
                    f'[{epoch}/{cfg.n_epochs}] step {step}/{len(loader)} | '
                    f'D: {loss_D.item():.3f}  '
                    f'adv: {loss_adv.item():.3f}  '
                    f'gen: {loss_gen_recon.item():.3f}  '
                    f'rcl: {loss_rcl_recon.item():.3f}  '
                    f'dis: {loss_disent.item():.4f}'
                )

            if global_step % 3000 == 0:
                G.eval()
                with torch.no_grad():
                    r, gen, mask, _, _ = G(real[:4])
                    save_visualization(real[:4], r, gen, mask,
                        f'{cfg.sample_dir}/step{global_step:06d}.png')
                    print(f'  → sample saved: step{global_step:06d}.png')
                G.encoder.train()
                G.face_icon.train()
                G.branches.train()
                G.mapper.train()
                G.recoloring.train()
                G.stylegan.cam_layers.train()

        if epoch % cfg.save_interval == 0:
            G.eval()
            with torch.no_grad():
                r, gen, mask, _, _ = G(real[:4])
                save_visualization(real[:4], r, gen, mask,
                    f'{cfg.sample_dir}/epoch{epoch:04d}.png')
            save_checkpoint(G, D, opt_G, opt_D, epoch, global_step,
                f'{cfg.checkpoint_dir}/ckpt_epoch{epoch:04d}.pth')


if __name__ == '__main__':
    train()
