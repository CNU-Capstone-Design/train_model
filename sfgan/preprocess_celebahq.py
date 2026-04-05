"""
CelebA-HQ 256 다운로드 + FFHQ-style alignment 전처리.
eurecom-ds/celeba-hq-256 (30,000장, 256x256 고화질)
저장 위치: /home/jungbug/coding/capstone/data/celebahq_aligned/
"""

import os
import sys
import numpy as np
from PIL import Image, ImageFilter
from pathlib import Path
import datasets as hf_datasets
import dlib

_ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANDMARKS  = os.path.join(_ROOT, 'reference/e4s/pretrained_ckpts/shape_predictor_68_face_landmarks.dat')
OUTPUT_DIR = Path(_ROOT) / 'data/celebahq_aligned'
IMG_SIZE   = 256

_detector  = None
_predictor = None


def init_dlib():
    global _detector, _predictor
    _detector  = dlib.get_frontal_face_detector()
    _predictor = dlib.shape_predictor(LANDMARKS)


def ffhq_align(img_pil, output_size=256, transform_size=1024):
    img_np = np.array(img_pil)
    dets   = _detector(img_np, 1)
    if len(dets) == 0:
        return None

    shape = _predictor(img_np, dets[0])
    lm    = np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)], dtype=np.float64)

    lm_eye_left   = lm[36:42].mean(0)
    lm_eye_right  = lm[42:48].mean(0)
    lm_mouth_left  = lm[48]
    lm_mouth_right = lm[54]

    eye_center   = (lm_eye_left + lm_eye_right) * 0.5
    eye_to_eye   = lm_eye_right - lm_eye_left
    mouth_center = (lm_mouth_left + lm_mouth_right) * 0.5
    eye_to_mouth = mouth_center - eye_center

    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y  = np.flipud(x) * [-1, 1]
    c  = eye_center + eye_to_mouth * 0.1

    quad  = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
    qsize = np.hypot(*x) * 2

    shrink = int(np.floor(qsize / output_size * 0.5))
    if shrink > 1:
        rsize  = (int(np.rint(img_pil.size[0] / shrink)),
                  int(np.rint(img_pil.size[1] / shrink)))
        img_pil = img_pil.resize(rsize, Image.LANCZOS)
        quad   /= shrink
        qsize  /= shrink

    border = max(int(np.rint(qsize * 0.1)), 3)
    crop   = (max(int(np.floor(min(quad[:,0]))) - border, 0),
              max(int(np.floor(min(quad[:,1]))) - border, 0),
              min(int(np.ceil(max(quad[:,0]))) + border, img_pil.size[0]),
              min(int(np.ceil(max(quad[:,1]))) + border, img_pil.size[1]))
    img_pil = img_pil.crop(crop)
    quad   -= crop[:2]

    img_pil = img_pil.transform(
        (transform_size, transform_size), Image.QUAD,
        (quad + 0.5).flatten(), Image.BILINEAR
    )
    return img_pil.resize((output_size, output_size), Image.LANCZOS)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(OUTPUT_DIR.glob('*.png'))

    print('Loading dlib...')
    init_dlib()

    print('Downloading eurecom-ds/celeba-hq-256...')
    ds = hf_datasets.load_dataset('eurecom-ds/celeba-hq-256', split='train')
    total = len(ds)
    print(f'Total: {total} images')

    saved, skipped = len(existing), 0
    start = saved  # 이어받기

    for i in range(start, total):
        out_path = OUTPUT_DIR / f'{i:05d}.png'
        if out_path.exists():
            continue

        img = ds[i]['image']
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img = img.convert('RGB')

        aligned = ffhq_align(img, output_size=IMG_SIZE)
        if aligned is None:
            # fallback: center crop
            w, h = img.size
            m = min(w, h)
            img = img.crop(((w-m)//2, (h-m)//2, (w+m)//2, (h+m)//2))
            aligned = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
            skipped += 1

        aligned.save(out_path)
        saved += 1

        if saved % 1000 == 0:
            print(f'  [{saved}/{total}] skipped(fallback)={skipped}', flush=True)

    print(f'Done! saved={saved}, fallback={skipped}')
    print(f'Output: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
