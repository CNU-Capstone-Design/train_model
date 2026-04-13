"""
HierInv-Region 한국인 얼굴 데이터셋 추가학습 스크립트.
전처리된 korean_aligned 데이터로 3에포크 학습.
매 에포크마다 가중치 저장.

실행 (전처리 완료 후):
    cd /home/jungbug/coding/capstone/hierinv
    python train_korean.py

    # 에포크 수 변경
    python train_korean.py --n_epochs 5

    # resume 경로 직접 지정
    python train_korean.py --resume checkpoints_region/ckpt_epoch0004.pth

저장 위치:
    checkpoints_korean/ckpt_epoch{NNNN}.pth  (매 에포크)
    samples_korean/epoch{NNNN}.png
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
from losses import ReconLoss, w_norm_loss
from models.id_loss import IDLoss

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    'hierinv_region', os.path.join(_HERE, 'models', 'hierinv_region.py'))
_mod  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
HierInvRegionModel = _mod.HierInvRegionModel

# ── 경로 설정 ────────────────────────────────────────────
KOREAN_DATA  = '/home/jungbug/coding/capstone/data/korean_aligned'
DEFAULT_RESUME = os.path.join(_HERE, 'checkpoints_region', 'ckpt_epoch0099.pth')
CKPT_DIR     = os.path.join(_HERE, 'checkpoints_korean')
SAMPLE_DIR   = os.path.join(_HERE, 'samples_korean')


def parse_args():
    parser = argparse.ArgumentParser(description='HierInv-Region 한국인 추가학습')
    parser.add_argument('--resume', type=str, default=DEFAULT_RESUME,
                        help='이어서 학습할 checkpoint 경로')
    parser.add_argument('--data_root', type=str, default=KOREAN_DATA,
                        help='전처리된 한국인 얼굴 데이터 루트')
    parser.add_argument('--n_epochs', type=int, default=3,
                        help='학습 에포크 수 (기본 3)')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='배치 크기 (미지정 시 config 값 사용)')
    parser.add_argument('--lr', type=float, default=None,
                        help='학습률 (미지정 시 config 값 사용)')
    return parser.parse_args()


def save_checkpoint(model, opt, epoch, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'epoch':          epoch,
        'encoder':        model.encoder.state_dict(),
        'global_mapper':  model.global_mapper.state_dict(),
        'region_mappers': model.region_mappers.state_dict(),
        'opt':            opt.state_dict(),
    }, path)
    print(f'  → checkpoint saved: {path}', flush=True)


def load_checkpoint(path, model, opt, device):
    print(f'  → loading checkpoint: {path}')
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.encoder.load_state_dict(ckpt['encoder'])
    model.global_mapper.load_state_dict(ckpt['global_mapper'])
    model.region_mappers.load_state_dict(ckpt['region_mappers'])
    opt.load_state_dict(ckpt['opt'])
    start_epoch = ckpt['epoch'] + 1
    print(f'  → resumed from epoch {ckpt["epoch"]}', flush=True)
    return start_epoch


def main():
    args = parse_args()

    cfg = Config()
    # 한국인 데이터 경로로 오버라이드
    cfg.data_root = args.data_root
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.lr:
        cfg.lr_G = args.lr

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(SAMPLE_DIR, exist_ok=True)

    print(f'Device:        {device}')
    print(f'Data root:     {cfg.data_root}')
    print(f'Resume from:   {args.resume}')
    print(f'Checkpoint dir:{CKPT_DIR}')
    print(f'Sample dir:    {SAMPLE_DIR}')
    print(f'Batch size:    {cfg.batch_size}  LR: {cfg.lr_G}')
    print(f'Epochs:        {args.n_epochs}')

    # ── 데이터 ───────────────────────────────────────────
    import importlib.util as ilu
    spec = ilu.spec_from_file_location(
        'sfgan_dataset', os.path.join(_SFGAN, 'data', 'dataset.py'))
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    get_dataloader = mod.get_dataloader

    loader = get_dataloader(cfg.data_root, cfg.img_size,
                            cfg.batch_size, cfg.num_workers, train=True)
    print(f'Dataset size: {len(loader.dataset):,}  steps/epoch: {len(loader)}\n')

    # ── 모델 ─────────────────────────────────────────────
    model = HierInvRegionModel(cfg, device).to(device)

    params  = list(model.encoder.parameters())
    params += list(model.global_mapper.parameters())
    for m in model.region_mappers.values():
        params += list(m.parameters())
    opt = Adam(params, lr=cfg.lr_G, betas=(cfg.beta1, cfg.beta2))

    n_train = sum(p.numel() for p in params)
    print(f'Trainable params: {n_train:,}\n')

    # ── 체크포인트 로드 ───────────────────────────────────
    start_epoch = 0
    if args.resume and os.path.isfile(args.resume):
        start_epoch = load_checkpoint(args.resume, model, opt, device)
    elif args.resume:
        print(f'[WARNING] resume 파일 없음: {args.resume}  → 처음부터 학습')

    recon_loss = ReconLoss(cfg.lambda_l2, cfg.lambda_lpips).to(device)
    id_loss    = IDLoss(cfg.ir_se50_weights).to(device)

    # ── 학습 루프 ─────────────────────────────────────────
    end_epoch = start_epoch + args.n_epochs
    for epoch in range(start_epoch, end_epoch):
        model.train()

        for step, real in enumerate(loader):
            real = real.to(device)

            gen, global_delta, region_deltas = model(real)

            l_recon, l2, lpips = recon_loss(gen, real)
            l_id          = id_loss(gen, real) * cfg.lambda_id
            l_wnorm       = w_norm_loss(global_delta) * cfg.lambda_w_norm
            l_region_norm = sum(w_norm_loss(rd) for rd in region_deltas.values()) \
                            * cfg.lambda_w_norm * 0.1
            loss = l_recon + l_id + l_wnorm + l_region_norm

            opt.zero_grad()
            loss.backward()
            opt.step()

            if step % 100 == 0:
                print(
                    f'[ko][{epoch}/{end_epoch - 1}] step {step}/{len(loader)} '
                    f'| l2: {l2.item():.4f}  lpips: {lpips.item():.4f}  '
                    f'id: {l_id.item():.4f}  wnorm: {l_wnorm.item():.4f}  '
                    f'rnorm: {l_region_norm.item():.4f}',
                    flush=True
                )

            if step > 0 and step % 1000 == 0:
                model.eval()
                with torch.no_grad():
                    s = real[:4]
                    gen_s, _, _ = model(s)
                    grid = vutils.make_grid(
                        torch.cat([s, gen_s], dim=0), nrow=4,
                        normalize=True, value_range=(-1, 1)
                    )
                    fname = f'epoch{epoch:04d}_step{step:06d}.png'
                    vutils.save_image(grid, os.path.join(SAMPLE_DIR, fname))
                    print(f'  → sample saved: {fname}', flush=True)
                model.train()

        # ── 매 에포크마다 체크포인트 & 샘플 저장 ──────────
        save_checkpoint(
            model, opt, epoch,
            os.path.join(CKPT_DIR, f'ckpt_epoch{epoch:04d}.pth')
        )

        model.eval()
        with torch.no_grad():
            s = real[:4]
            gen_s, _, _ = model(s)
            grid = vutils.make_grid(
                torch.cat([s, gen_s], dim=0), nrow=4,
                normalize=True, value_range=(-1, 1)
            )
            vutils.save_image(
                grid, os.path.join(SAMPLE_DIR, f'epoch{epoch:04d}.png'))
            print(f'  → sample saved: epoch{epoch:04d}.png', flush=True)

    print('학습 완료.')


if __name__ == '__main__':
    main()
