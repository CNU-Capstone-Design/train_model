"""
celebahq_aligned test split (뒤 5%) 에서 200장 샘플링.
"""
import random
import shutil
from pathlib import Path

DATA_ROOT  = Path('/home/jungbug/coding/capstone/data/celebahq_aligned')
OUTPUT_DIR = Path(__file__).parent.parent / 'test_images'
N_SAMPLES  = 200
SEED       = 42

OUTPUT_DIR.mkdir(exist_ok=True)
if len(list(OUTPUT_DIR.glob('*.png'))) >= N_SAMPLES:
    print(f'[skip] already exists')
else:
    all_imgs = sorted(DATA_ROOT.glob('*.png'))
    split    = int(len(all_imgs) * 0.95)
    test_pool = all_imgs[split:]            # 학습에 안 쓴 5% = 1500장
    random.seed(SEED)
    sampled = random.sample(test_pool, N_SAMPLES)
    for i, p in enumerate(sampled):
        shutil.copy(p, OUTPUT_DIR / f'{i:04d}.png')
    print(f'Saved {N_SAMPLES} test images → {OUTPUT_DIR}')
