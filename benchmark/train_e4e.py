"""
E4E Baseline 학습.
손실: L2 + LPIPS + W-norm + ArcFace ID
StyleGAN: CelebA-HQ 256 ADA (frozen)
데이터: CelebA-HQ 256 aligned

실행:
    cd /home/jungbug/coding/capstone/benchmark
    python train_e4e.py
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore', message='.*upfirdn2d.*')
warnings.filterwarnings('ignore', message='.*Failed to build CUDA kernels.*')

_HERE_TRAIN = os.path.dirname(os.path.abspath(__file__))
_SFGAN = os.path.join(_HERE_TRAIN, '..', 'sfgan')
sys.path.insert(0, _SFGAN)

import argparse
import torch
import torchvision.utils as vutils
from torch.optim import Adam

from config import Config
from data.dataset import get_dataloader
from losses import ReconLoss, w_norm_loss
from models.id_loss import IDLoss

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('e4e_baseline', os.path.join(_HERE_TRAIN, 'models', 'e4e_baseline.py'))
_mod = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_mod)
E4EModel = _mod.E4EModel

_HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(_HERE, 'checkpoints_e4e')
SAMPLE_DIR = os.path.join(_HERE, 'samples_e4e')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()

    cfg = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(SAMPLE_DIR, exist_ok=True)

    print(f'Device:  {device}')
    print(f'Data:    {cfg.data_root}')
    print(f'Epochs:  {cfg.n_epochs}')

    loader = get_dataloader(cfg.data_root, cfg.img_size, cfg.batch_size,
                            cfg.num_workers, train=True)
    print(f'Dataset: {len(loader.dataset)} images (train)')

    model = E4EModel(cfg, device).to(device)

    params = list(model.encoder.parameters()) + list(model.mapper.parameters())
    opt = Adam(params, lr=cfg.lr_G, betas=(cfg.beta1, cfg.beta2))

    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.encoder.load_state_dict(ckpt['encoder'])
        model.mapper.load_state_dict(ckpt['mapper'])
        opt.load_state_dict(ckpt['opt'])
        start_epoch = ckpt['epoch'] + 1
        print(f'  → resumed from epoch {ckpt["epoch"]}')

    recon_loss = ReconLoss(cfg.lambda_l2, cfg.lambda_lpips).to(device)
    id_loss    = IDLoss(cfg.ir_se50_weights).to(device)

    for epoch in range(start_epoch, cfg.n_epochs):
        model.train()
        for step, real in enumerate(loader):
            real = real.to(device)

            gen, delta_w = model(real)

            l_recon, l2, lpips = recon_loss(gen, real)
            l_id    = id_loss(gen, real) * cfg.lambda_id
            l_wnorm = w_norm_loss(delta_w) * cfg.lambda_w_norm
            loss    = l_recon + l_id + l_wnorm

            opt.zero_grad()
            loss.backward()
            opt.step()

            if step % 100 == 0:
                print(f'[{epoch}/{cfg.n_epochs-1}] step {step}/{len(loader)} '
                      f'| l2: {l2.item():.4f}  lpips: {lpips.item():.4f}  '
                      f'id: {l_id.item():.4f}  wnorm: {l_wnorm.item():.4f}')

        # 매 epoch 저장
        ckpt_path = os.path.join(CKPT_DIR, f'ckpt_epoch{epoch:04d}.pth')
        torch.save({
            'epoch': epoch,
            'encoder': model.encoder.state_dict(),
            'mapper': model.mapper.state_dict(),
            'opt': opt.state_dict(),
        }, ckpt_path)
        print(f'  → saved {ckpt_path}')

        # 샘플 저장
        model.eval()
        with torch.no_grad():
            s = real[:4]
            g, _ = model(s)
            grid = vutils.make_grid(
                torch.cat([s, g], dim=0), nrow=4,
                normalize=True, value_range=(-1, 1)
            )
            vutils.save_image(grid, os.path.join(SAMPLE_DIR, f'epoch{epoch:04d}.png'))


if __name__ == '__main__':
    main()
