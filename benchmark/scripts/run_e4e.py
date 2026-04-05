"""
E4E (encoder4editing) FFHQ 재구성 추론.
입력: benchmark/test_images/*.png
출력: benchmark/results/e4e/*.png
"""

import sys
import os
import argparse
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from argparse import Namespace

CAPSTONE = Path(__file__).resolve().parent.parent.parent
E4E_ROOT = CAPSTONE / 'encoder4editing'
sys.path.insert(0, str(E4E_ROOT))

from models.psp import pSp  # e4e uses same pSp wrapper

DEFAULT_CKPT = CAPSTONE / 'benchmark/weights/e4e_ffhq_encode.pt'
TEST_IMAGES = CAPSTONE / 'benchmark/test_images'
OUT_DIR = CAPSTONE / 'benchmark/results/e4e'


def load_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    opts = ckpt['opts']
    opts['checkpoint_path'] = str(ckpt_path)
    opts = Namespace(**opts)
    net = pSp(opts)
    net.eval()
    net.cuda()
    print(f"[E4E] loaded from {ckpt_path}")
    return net


def get_transform():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])


@torch.no_grad()
def run(ckpt_path, test_dir, out_dir, batch_size=8):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    net = load_model(ckpt_path)
    transform = get_transform()

    img_paths = sorted(Path(test_dir).glob('*.png')) + sorted(Path(test_dir).glob('*.jpg'))
    print(f"[E4E] {len(img_paths)} images → {out_dir}")

    for i in range(0, len(img_paths), batch_size):
        batch_paths = img_paths[i:i + batch_size]
        imgs = torch.stack([transform(Image.open(p).convert('RGB')) for p in batch_paths]).cuda()

        out, _ = net(imgs, randomize_noise=False, return_latents=True)
        out = (out.clamp(-1, 1) + 1) / 2

        for j, p in enumerate(batch_paths):
            out_img = transforms.ToPILImage()(out[j].cpu())
            out_img.save(Path(out_dir) / p.name)

        print(f"  [{i + len(batch_paths)}/{len(img_paths)}]", end='\r')

    print(f"\n[E4E] done → {out_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', default=str(DEFAULT_CKPT))
    parser.add_argument('--test_dir', default=str(TEST_IMAGES))
    parser.add_argument('--out_dir', default=str(OUT_DIR))
    parser.add_argument('--batch_size', type=int, default=8)
    args = parser.parse_args()

    if not Path(args.ckpt).exists():
        print(f"[ERROR] checkpoint not found: {args.ckpt}")
        print("Download E4E FFHQ weight:")
        print("  gdown 1cUv_reLE6k3604or78EranS7XzuVMWeO -O", args.ckpt)
        sys.exit(1)

    run(args.ckpt, args.test_dir, args.out_dir, args.batch_size)
