"""
pSp + Region Branch 학습 스크립트.

pSp encoder/decoder는 frozen, region branches + mapper만 학습.

실행:
    PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 python train.py
"""

import os
import sys
import torch
import torchvision.utils as vutils
from torch.optim import Adam

# 상위 디렉토리의 data.dataset 재사용
sys.path.append('/root/jupyter/capstone')

from config import Config
from data.dataset import get_dataloader

# psp_region 자체 모듈
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.full_model import PSPRegionModel
from losses import ReconLoss


def save_checkpoint(model, optimizer, epoch, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # trainable 파라미터만 저장 (branches + mapper)
    torch.save({
        'epoch': epoch,
        'branches': model.branches.state_dict(),
        'mapper': model.mapper.state_dict(),
        'optimizer': optimizer.state_dict(),
    }, path)
    print(f'  → checkpoint saved (epoch {epoch})')


def train():
    cfg = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # ── 데이터 ───────────────────────────────────────────
    loader = get_dataloader(
        cfg.data_root, cfg.img_size, cfg.batch_size, cfg.num_workers
    )
    print(f'Dataset size: {len(loader.dataset)}')

    # ── 모델 ─────────────────────────────────────────────
    model = PSPRegionModel(cfg, device).to(device)

    # trainable 파라미터 확인
    trainable = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in trainable)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f'Trainable params: {total_params:,}')
    print(f'Frozen params:    {frozen_params:,}')

    optimizer = Adam(trainable, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    recon_loss = ReconLoss(device, cfg.lambda_l1, cfg.lambda_percep)

    os.makedirs(cfg.sample_dir, exist_ok=True)

    global_step = 0

    for epoch in range(1, cfg.n_epochs + 1):
        model.branches.train()
        model.mapper.train()

        for step, real in enumerate(loader):
            real = real.to(device)
            global_step += 1

            fake, _, _ = model(real)

            loss = recon_loss(fake, real)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step % 100 == 0:
                print(
                    f'[{epoch}/{cfg.n_epochs}] step {step}/{len(loader)} | '
                    f'loss: {loss.item():.4f}'
                )

            # 5000 step마다 시각화
            if global_step % 5000 == 0:
                model.eval()
                with torch.no_grad():
                    s_real = real[:4]
                    s_fake, _, _ = model(s_real)
                    grid = vutils.make_grid(
                        torch.cat([s_real, s_fake], dim=0),
                        nrow=4, normalize=True, value_range=(-1, 1)
                    )
                    vutils.save_image(grid, f'{cfg.sample_dir}/step{global_step:06d}.png')
                    print(f'  → sample saved: step{global_step:06d}.png')
                model.branches.train()
                model.mapper.train()

        # epoch 단위 저장
        if epoch % cfg.save_interval == 0:
            model.eval()
            with torch.no_grad():
                s_real = real[:4]
                s_fake, _, _ = model(s_real)
                grid = vutils.make_grid(
                    torch.cat([s_real, s_fake], dim=0),
                    nrow=4, normalize=True, value_range=(-1, 1)
                )
                vutils.save_image(grid, f'{cfg.sample_dir}/epoch{epoch:04d}.png')

            save_checkpoint(
                model, optimizer, epoch,
                f'{cfg.checkpoint_dir}/ckpt_epoch{epoch:04d}.pth'
            )


if __name__ == '__main__':
    train()
