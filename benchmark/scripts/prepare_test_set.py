"""
CelebA-256 test split에서 200장 샘플링 → benchmark/test_images/ 저장.
학습에 사용되지 않은 뒤 5% (약 10,130장) 에서 200장 추출.
PSP / E4E / Ours 모두 동일 test set 사용.
"""

import os
import random
from pathlib import Path
import datasets as hf_datasets
from PIL import Image

DATA_ROOT  = '/home/jungbug/coding/capstone/data/celeba_256'
OUTPUT_DIR = Path(__file__).parent.parent / 'test_images'
N_SAMPLES  = 200
SEED       = 42


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    existing = list(OUTPUT_DIR.glob('*.png'))
    if len(existing) >= N_SAMPLES:
        print(f'[skip] {len(existing)} images already exist')
        return

    print('Loading CelebA-256 test split...')
    ds    = hf_datasets.load_from_disk(DATA_ROOT)
    n     = len(ds)
    split = int(n * 0.95)
    test  = ds.select(range(split, n))   # 학습에 사용 안 한 5%

    print(f'Test pool: {len(test)} → sampling {N_SAMPLES}')
    random.seed(SEED)
    indices = random.sample(range(len(test)), N_SAMPLES)

    for i, idx in enumerate(indices):
        img = test[idx]['image']
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img = img.convert('RGB').resize((256, 256), Image.LANCZOS)
        img.save(OUTPUT_DIR / f'{i:04d}.png')

    print(f'Saved {N_SAMPLES} test images → {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
