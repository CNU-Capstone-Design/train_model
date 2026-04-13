"""
HierInv-Region v2 학습 스크립트.
손실: L2 + LPIPS + ArcFace ID + W-norm (global) + Region-norm (region, 작은 가중치)
StyleGAN: CelebA-HQ 256 ADA (frozen)
데이터:   CelebA-HQ 256 aligned

실행:
    cd /home/jungbug/coding/capstone/hierinv
    python train_region.py
    python train_region.py --resume checkpoints_region/ckpt_epoch0050.pth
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
from losses import ReconLoss, w_norm_loss
from models.id_loss import IDLoss

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    'hierinv_region', os.path.join(_HERE, 'models', 'hierinv_region.py'))
_mod  = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_mod)
HierInvRegionModel = _mod.HierInvRegionModel

CKPT_DIR   = os.path.join(_HERE, 'checkpoints_region')
SAMPLE_DIR = os.path.join(_HERE, 'samples_region')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()

    cfg    = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(SAMPLE_DIR, exist_ok=True)

    print(f'Device:  {device}')
    print(f'Data:    {cfg.data_root}')
    print(f'Epochs:  {cfg.n_epochs}')

    loader = get_dataloader(cfg.data_root, cfg.img_size, cfg.batch_size,
                            cfg.num_workers, train=True)
    print(f'Dataset: {len(loader.dataset)} images (train)\n')

    model = HierInvRegionModel(cfg, device).to(device)

    # encoder + global_mapper + 9개 region_mapper 학습
    params = list(model.encoder.parameters())
    params += list(model.global_mapper.parameters())
    for m in model.region_mappers.values():
        params += list(m.parameters())
    opt = Adam(params, lr=cfg.lr_G, betas=(cfg.beta1, cfg.beta2))

    n_train = sum(p.numel() for p in params)
    print(f'Trainable params: {n_train:,}\n')

    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.encoder.load_state_dict(ckpt['encoder'])
        model.global_mapper.load_state_dict(ckpt['global_mapper'])
        model.region_mappers.load_state_dict(ckpt['region_mappers'])
        opt.load_state_dict(ckpt['opt'])
        start_epoch = ckpt['epoch'] + 1
        print(f'  resumed from epoch {ckpt["epoch"]}')

    recon_loss = ReconLoss(cfg.lambda_l2, cfg.lambda_lpips).to(device)
    id_loss    = IDLoss(cfg.ir_se50_weights).to(device)

    for epoch in range(start_epoch, cfg.n_epochs):
        model.train()
        for step, real in enumerate(loader):
            real = real.to(device)

            # v2: returns (generated, global_delta, region_deltas)
            gen, global_delta, region_deltas = model(real)

            l_recon, l2, lpips = recon_loss(gen, real)
            l_id    = id_loss(gen, real) * cfg.lambda_id
            # global W-norm: 재구성 품질 유지
            l_wnorm = w_norm_loss(global_delta) * cfg.lambda_w_norm
            # region W-norm: 편집 delta를 작게 유지 (가중치 0.1배)
            l_region_norm = sum(w_norm_loss(rd) for rd in region_deltas.values()) \
                            * cfg.lambda_w_norm * 0.1
            loss = l_recon + l_id + l_wnorm + l_region_norm

            opt.zero_grad()
            loss.backward()
            opt.step()

            if step % 100 == 0:
                print(f'[{epoch}/{cfg.n_epochs-1}] step {step}/{len(loader)} '
                      f'| l2: {l2.item():.4f}  lpips: {lpips.item():.4f}  '
                      f'id: {l_id.item():.4f}  wnorm: {l_wnorm.item():.4f}  '
                      f'rnorm: {l_region_norm.item():.4f}', flush=True)

        # 체크포인트
        ckpt_path = os.path.join(CKPT_DIR, f'ckpt_epoch{epoch:04d}.pth')
        torch.save({
            'epoch':          epoch,
            'encoder':        model.encoder.state_dict(),
            'global_mapper':  model.global_mapper.state_dict(),
            'region_mappers': model.region_mappers.state_dict(),
            'opt':            opt.state_dict(),
        }, ckpt_path)
        print(f'  → saved {ckpt_path}', flush=True)

        # 샘플 저장
        model.eval()
        with torch.no_grad():
            s = real[:4]
            gen_s, _, _ = model(s)
            grid = vutils.make_grid(
                torch.cat([s, gen_s], dim=0), nrow=4,
                normalize=True, value_range=(-1, 1)
            )
            vutils.save_image(grid, os.path.join(SAMPLE_DIR, f'epoch{epoch:04d}.png'))


if __name__ == '__main__':
    main()
