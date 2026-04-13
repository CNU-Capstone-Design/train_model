"""
PSP Baseline 학습.
손실: L2 + LPIPS
StyleGAN: CelebA-HQ 256 ADA (frozen)
데이터: CelebA-HQ 256 aligned

실행:
    cd /home/jungbug/coding/capstone/benchmark
    python train_psp.py
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore', message='.*upfirdn2d.*')
warnings.filterwarnings('ignore', message='.*Failed to build CUDA kernels.*')

_HERE_TRAIN = os.path.dirname(os.path.abspath(__file__))
_SFGAN = os.path.join(_HERE_TRAIN, '..', 'sfgan')
sys.path.insert(0, _SFGAN)

import torch
import torchvision.utils as vutils
from torch.optim import Adam

from config import Config
from data.dataset import get_dataloader
from losses import ReconLoss

# benchmark/models/ 충돌 방지: importlib으로 직접 로드
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('psp_baseline', os.path.join(_HERE_TRAIN, 'models', 'psp_baseline.py'))
_mod = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_mod)
PSPModel = _mod.PSPModel

_HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(_HERE, 'checkpoints_psp')
SAMPLE_DIR = os.path.join(_HERE, 'samples_psp')


def main():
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

    model = PSPModel(cfg, device).to(device)

    params = list(model.encoder.parameters()) + list(model.mapper.parameters())
    opt = Adam(params, lr=cfg.lr_G, betas=(cfg.beta1, cfg.beta2))

    recon_loss = ReconLoss(cfg.lambda_l2, cfg.lambda_lpips).to(device)

    for epoch in range(cfg.n_epochs):
        model.train()
        for step, real in enumerate(loader):
            real = real.to(device)

            gen, _ = model(real)
            loss, l2, lpips = recon_loss(gen, real)

            opt.zero_grad()
            loss.backward()
            opt.step()

            if step % 100 == 0:
                print(f'[{epoch}/{cfg.n_epochs-1}] step {step}/{len(loader)} '
                      f'| loss: {loss.item():.4f}  l2: {l2.item():.4f}  lpips: {lpips.item():.4f}')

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
