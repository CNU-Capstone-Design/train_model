"""
SF-GAN (우리 모델) 재구성 추론.
입력: benchmark/test_images/*.png
출력: benchmark/results/ours/*.png
"""

import sys
import os
import argparse
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms

CAPSTONE = Path(__file__).resolve().parent.parent.parent
SFGAN    = CAPSTONE / 'sfgan'
sys.path.insert(0, str(CAPSTONE))
sys.path.insert(0, str(SFGAN))

from sfgan.config import Config
from sfgan.models.full_model import SFGANModel

DEFAULT_CKPT_DIR = SFGAN / 'checkpoints'
TEST_IMAGES      = CAPSTONE / 'benchmark/test_images'
OUT_DIR          = CAPSTONE / 'benchmark/results/ours'


def find_latest_checkpoint(ckpt_dir):
    ckpts = sorted(Path(ckpt_dir).glob('ckpt_epoch*.pth'))
    return str(ckpts[-1]) if ckpts else None


def get_transform():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])


@torch.no_grad()
def run(ckpt_path, test_dir, out_dir, batch_size=8, device='cuda'):
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    cfg   = Config()
    model = SFGANModel(cfg, device).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.encoder.load_state_dict(ckpt['encoder'])
    model.branches.load_state_dict(ckpt['branches'])
    model.mapper.load_state_dict(ckpt['mapper'])
    model.eval()
    print(f'[Ours] loaded: {ckpt_path}')

    transform  = get_transform()
    img_paths  = sorted(Path(test_dir).glob('*.png')) + sorted(Path(test_dir).glob('*.jpg'))
    print(f'[Ours] {len(img_paths)} images → {out_dir}')

    for i in range(0, len(img_paths), batch_size):
        batch   = img_paths[i:i + batch_size]
        imgs    = torch.stack([transform(Image.open(p).convert('RGB')) for p in batch]).to(device)
        gen, _, _ = model(imgs)
        gen     = (gen.clamp(-1, 1) + 1) / 2
        for j, p in enumerate(batch):
            transforms.ToPILImage()(gen[j].cpu()).save(Path(out_dir) / p.name)
        print(f'  [{i + len(batch)}/{len(img_paths)}]', end='\r')

    print(f'\n[Ours] done → {out_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt',     default=None)
    parser.add_argument('--ckpt_dir', default=str(DEFAULT_CKPT_DIR))
    parser.add_argument('--test_dir', default=str(TEST_IMAGES))
    parser.add_argument('--out_dir',  default=str(OUT_DIR))
    parser.add_argument('--batch_size', type=int, default=8)
    args = parser.parse_args()

    ckpt = args.ckpt or find_latest_checkpoint(args.ckpt_dir)
    if not ckpt:
        print(f'[ERROR] No checkpoint in {args.ckpt_dir}'); sys.exit(1)
    print(f'Using: {ckpt}')
    run(ckpt, args.test_dir, args.out_dir, args.batch_size)
