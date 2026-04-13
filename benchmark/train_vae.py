"""
VAE Baseline 학습.
손실: L2 + LPIPS + β·KL divergence

실행:
    cd /home/jungbug/coding/capstone/benchmark
    python train_vae.py
"""

import os, sys, warnings, argparse
warnings.filterwarnings('ignore')

_HERE  = os.path.dirname(os.path.abspath(__file__))
_SFGAN = os.path.join(_HERE, '..', 'sfgan')
sys.path.insert(0, _SFGAN)

import torch
import torchvision.utils as vutils
from torch.optim import Adam

from config import Config
from data.dataset import get_dataloader
from losses import ReconLoss

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('vae_model', os.path.join(_HERE, 'models', 'vae_model.py'))
_mod  = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_mod)
VAEModel = _mod.VAEModel

CKPT_DIR   = os.path.join(_HERE, 'checkpoints_vae')
SAMPLE_DIR = os.path.join(_HERE, 'samples_vae')
BETA_KL    = 0.001   # KL 가중치 (β-VAE 스타일, 너무 크면 blurry해짐)


def kl_loss(mu, logvar):
    # -0.5 * Σ(1 + log(σ²) - μ² - σ²)
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()

    cfg    = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(SAMPLE_DIR, exist_ok=True)

    print(f'Device: {device}')
    loader = get_dataloader(cfg.data_root, cfg.img_size, cfg.batch_size,
                            cfg.num_workers, train=True)
    print(f'Dataset: {len(loader.dataset)} images')

    model = VAEModel(latent_dim=512).to(device)
    params = list(model.parameters())
    opt = Adam(params, lr=cfg.lr_G, betas=(cfg.beta1, cfg.beta2))

    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        opt.load_state_dict(ckpt['opt'])
        start_epoch = ckpt['epoch'] + 1
        print(f'  → resumed from epoch {ckpt["epoch"]}')

    recon_loss = ReconLoss(cfg.lambda_l2, cfg.lambda_lpips).to(device)

    for epoch in range(start_epoch, cfg.n_epochs):
        model.train()
        for step, real in enumerate(loader):
            real = real.to(device)
            gen, mu, logvar = model(real)

            l_recon, l2, lpips = recon_loss(gen, real)
            l_kl   = kl_loss(mu, logvar) * BETA_KL
            loss   = l_recon + l_kl

            opt.zero_grad(); loss.backward(); opt.step()

            if step % 100 == 0:
                print(f'[{epoch}/{cfg.n_epochs-1}] step {step}/{len(loader)} '
                      f'| l2: {l2.item():.4f}  lpips: {lpips.item():.4f}  '
                      f'kl: {l_kl.item():.4f}')

        ckpt_path = os.path.join(CKPT_DIR, f'ckpt_epoch{epoch:04d}.pth')
        torch.save({'epoch': epoch, 'model': model.state_dict(),
                    'opt': opt.state_dict()}, ckpt_path)
        print(f'  → saved {ckpt_path}')

        model.eval()
        with torch.no_grad():
            s = real[:4]
            g, _, _ = model(s)
            grid = vutils.make_grid(torch.cat([s, g], dim=0), nrow=4,
                                    normalize=True, value_range=(-1, 1))
            vutils.save_image(grid, os.path.join(SAMPLE_DIR, f'epoch{epoch:04d}.png'))

if __name__ == '__main__':
    main()
