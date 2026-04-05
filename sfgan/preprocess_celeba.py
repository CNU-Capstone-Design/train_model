"""
CelebA-256 이미지 20,000장 FFHQ-style alignment 전처리.
저장 위치: /home/jungbug/coding/capstone/data/celeba_aligned/
"""

import os
import sys
import random
import numpy as np
import cv2
from PIL import Image
from pathlib import Path
import datasets as hf_datasets
import dlib

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANDMARKS_PATH = os.path.join(
    _ROOT, 'reference/e4s/pretrained_ckpts/shape_predictor_68_face_landmarks.dat'
)
DATA_ROOT  = os.path.join(_ROOT, 'data/celeba_256')
OUTPUT_DIR = Path(_ROOT) / 'data/celeba_aligned'
N_SAMPLES  = 20000
IMG_SIZE   = 256
SEED       = 42


def ffhq_align(img_pil, output_size=256, transform_size=1024):
    detector  = ffhq_align._detector
    predictor = ffhq_align._predictor

    img_np = np.array(img_pil)
    dets   = detector(img_np, 1)
    if len(dets) == 0:
        return None

    shape = predictor(img_np, dets[0])
    lm    = np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)], dtype=np.float64)

    lm_eye_left   = lm[36:42].mean(axis=0)
    lm_eye_right  = lm[42:48].mean(axis=0)
    lm_mouth_left  = lm[48]
    lm_mouth_right = lm[54]

    eye_center   = (lm_eye_left + lm_eye_right) * 0.5
    eye_to_eye   = lm_eye_right - lm_eye_left
    mouth_center = (lm_mouth_left + lm_mouth_right) * 0.5
    eye_to_mouth = mouth_center - eye_center

    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)

    scale  = 1.8
    y      = np.flipud(x) * [-1, 1]
    c      = eye_center + eye_to_mouth * 0.1
    quad   = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
    qsize  = np.hypot(*x) * 2

    shrink = int(np.floor(qsize / output_size * 0.5))
    if shrink > 1:
        rsize  = (int(np.rint(float(img_pil.size[0]) / shrink)),
                  int(np.rint(float(img_pil.size[1]) / shrink)))
        img_pil = img_pil.resize(rsize, Image.LANCZOS)
        quad   /= shrink
        qsize  /= shrink

    border = max(int(np.rint(qsize * 0.1)), 3)
    crop   = (int(np.floor(min(quad[:,0]))), int(np.floor(min(quad[:,1]))),
              int(np.ceil(max(quad[:,0]))),  int(np.ceil(max(quad[:,1]))))
    crop   = (max(crop[0] - border, 0),      max(crop[1] - border, 0),
              min(crop[2] + border, img_pil.size[0]), min(crop[3] + border, img_pil.size[1]))
    if crop[2] - crop[0] < img_pil.size[0] or crop[3] - crop[1] < img_pil.size[1]:
        img_pil = img_pil.crop(crop)
        quad   -= crop[:2]

    pad = (int(np.floor(min(quad[:,0]))), int(np.floor(min(quad[:,1]))),
           int(np.ceil(max(quad[:,0]))),  int(np.ceil(max(quad[:,1]))))
    pad = (max(-pad[0] + border, 0), max(-pad[1] + border, 0),
           max(pad[2] - img_pil.size[0] + border, 0), max(pad[3] - img_pil.size[1] + border, 0))
    if max(pad) > border - 4:
        pad    = np.maximum(pad, int(np.rint(qsize * 0.3)))
        img_pil = np.pad(np.float32(img_pil),
                         ((pad[1], pad[3]), (pad[0], pad[2]), (0, 0)), 'reflect')
        h, w, _ = img_pil.shape
        y_lin = np.linspace(0, h - 1, h)
        x_lin = np.linspace(0, w - 1, w)
        yy, xx = np.meshgrid(y_lin, x_lin, indexing='ij')
        mask   = np.maximum(1.0 - np.minimum(np.float32(yy) / pad[1],
                                              np.float32(h-1-yy) / pad[3]),
                            1.0 - np.minimum(np.float32(xx) / pad[0],
                                              np.float32(w-1-xx) / pad[2]))
        low    = img_pil[int(np.round(pad[1])):int(np.round(pad[1]+1.1)),
                         int(np.round(pad[0])):int(np.round(pad[0]+1.1))]
        blur   = qsize * 0.02
        from PIL import ImageFilter
        img_pil = Image.fromarray(np.uint8(np.clip(np.rint(img_pil), 0, 255)), 'RGB')
        img_pil = img_pil.filter(ImageFilter.GaussianBlur(blur))
        quad   += pad[:2]

    img_pil = img_pil if isinstance(img_pil, Image.Image) else Image.fromarray(np.uint8(img_pil))
    img_pil = img_pil.transform((transform_size, transform_size), Image.QUAD,
                                 (quad + 0.5).flatten(), Image.BILINEAR)
    img_pil = img_pil.resize((output_size, output_size), Image.LANCZOS)
    return img_pil


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 이미 완료된 경우 skip
    existing = list(OUTPUT_DIR.glob('*.png'))
    if len(existing) >= N_SAMPLES:
        print(f'[skip] {len(existing)} images already exist in {OUTPUT_DIR}')
        return

    print('Loading dlib models...')
    detector  = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(LANDMARKS_PATH)
    ffhq_align._detector  = detector
    ffhq_align._predictor = predictor

    print('Loading CelebA-256...')
    ds = hf_datasets.load_from_disk(DATA_ROOT)
    print(f'Total: {len(ds)} images, sampling {N_SAMPLES}')

    random.seed(SEED)
    indices = random.sample(range(len(ds)), N_SAMPLES)

    saved, skipped = 0, 0
    for i, idx in enumerate(indices):
        out_path = OUTPUT_DIR / f'{i:05d}.png'
        if out_path.exists():
            saved += 1
            continue

        img = ds[idx]['image']
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img = img.convert('RGB')

        aligned = ffhq_align(img, output_size=IMG_SIZE)
        if aligned is None:
            skipped += 1
            # 얼굴 미검출 시 center crop fallback
            w, h = img.size
            m = min(w, h)
            img = img.crop(((w-m)//2, (h-m)//2, (w+m)//2, (h+m)//2))
            aligned = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)

        aligned.save(out_path)
        saved += 1

        if (i + 1) % 500 == 0:
            print(f'  [{i+1}/{N_SAMPLES}] saved={saved} skipped={skipped}', flush=True)

    print(f'Done! saved={saved}, skipped(fallback)={skipped}')
    print(f'Output: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
