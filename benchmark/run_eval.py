"""
PSP / E4E 추론 + LPIPS/PSNR/SSIM 메트릭 계산 통합 스크립트.

실행:
    cd /home/jungbug/coding/capstone/benchmark
    python run_eval.py
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

import random
import json
import numpy as np
import torch
import torchvision.transforms as T
from pathlib import Path
from PIL import Image

_HERE  = Path(__file__).resolve().parent
_SFGAN = _HERE.parent / 'sfgan'
sys.path.insert(0, str(_SFGAN))

from config import Config
import importlib.util as _ilu

def _load(name, path):
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

_psp_mod = _load('psp_baseline', str(_HERE / 'models' / 'psp_baseline.py'))
_e4e_mod = _load('e4e_baseline', str(_HERE / 'models' / 'e4e_baseline.py'))
PSPModel = _psp_mod.PSPModel
E4EModel = _e4e_mod.E4EModel

# ── 설정 ───────────────────────────────────────────────────
DATA_ROOT  = Path('/home/jungbug/coding/capstone/data/celebahq_aligned')
TEST_DIR   = _HERE / 'test_images'
RESULTS    = _HERE / 'results'
N_TEST     = 200
SEED       = 42

PSP_CKPT = _HERE / 'checkpoints_psp' / 'ckpt_epoch0099.pth'
E4E_CKPT = _HERE / 'checkpoints_e4e' / 'ckpt_epoch0099.pth'

to_tensor = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize([0.5]*3, [0.5]*3),
])

to_pil = T.Compose([
    T.Normalize([-1]*3, [2]*3),   # [-1,1] → [0,1]
    T.ToPILImage(),
])


# ── Step 1: 테스트셋 준비 ──────────────────────────────────
def prepare_test_images():
    TEST_DIR.mkdir(exist_ok=True)
    existing = sorted(TEST_DIR.glob('*.png'))
    if len(existing) >= N_TEST:
        print(f'[test] {len(existing)} images already exist, skip')
        return sorted(TEST_DIR.glob('*.png'))[:N_TEST]

    all_imgs = sorted(DATA_ROOT.glob('*.png'))
    split    = int(len(all_imgs) * 0.95)
    test_pool = all_imgs[split:]   # 학습에 사용 안 한 5% = 1500장

    random.seed(SEED)
    sampled = random.sample(test_pool, N_TEST)
    for i, src in enumerate(sampled):
        img = Image.open(src).convert('RGB')
        img.save(TEST_DIR / f'{i:04d}.png')

    print(f'[test] saved {N_TEST} test images → {TEST_DIR}')
    return sorted(TEST_DIR.glob('*.png'))


# ── Step 2: 모델 추론 ──────────────────────────────────────
@torch.no_grad()
def run_inference(model, test_paths, out_dir, device, batch_size=8):
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    for i in range(0, len(test_paths), batch_size):
        batch_paths = test_paths[i:i+batch_size]
        imgs = torch.stack([to_tensor(Image.open(p).convert('RGB'))
                            for p in batch_paths]).to(device)

        out = model(imgs)
        gen = out[0] if isinstance(out, tuple) else out

        for j, (path, g) in enumerate(zip(batch_paths, gen)):
            pil = to_pil(g.cpu())
            pil.save(out_dir / path.name)

        if (i // batch_size) % 5 == 0:
            print(f'  {i+len(batch_paths)}/{len(test_paths)} done')


# ── Step 3: 메트릭 계산 ────────────────────────────────────
def compute_metrics(gt_paths, pred_dir, lpips_fn, device):
    from skimage.metrics import structural_similarity as ssim_fn
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn

    lpips_scores, psnr_scores, ssim_scores = [], [], []

    norm = T.Compose([T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)])

    for p in gt_paths:
        pred_p = pred_dir / p.name
        if not pred_p.exists():
            continue

        gt_pil   = Image.open(p).convert('RGB').resize((256,256))
        pred_pil = Image.open(pred_p).convert('RGB').resize((256,256))

        gt_np   = np.array(gt_pil)
        pred_np = np.array(pred_pil)

        psnr_scores.append(psnr_fn(gt_np, pred_np, data_range=255))
        ssim_scores.append(ssim_fn(gt_np, pred_np, data_range=255, channel_axis=2))

        gt_t   = norm(gt_pil).unsqueeze(0).to(device)
        pred_t = norm(pred_pil).unsqueeze(0).to(device)
        with torch.no_grad():
            lpips_scores.append(lpips_fn(gt_t, pred_t).item())

    return {
        'LPIPS': round(float(np.mean(lpips_scores)), 4),
        'PSNR':  round(float(np.mean(psnr_scores)),  2),
        'SSIM':  round(float(np.mean(ssim_scores)),  4),
        'n':     len(psnr_scores),
    }


# ── Main ────────────────────────────────────────────────────
def main():
    import lpips as lpips_lib

    cfg    = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # 테스트셋
    test_paths = prepare_test_images()
    print(f'Test set: {len(test_paths)} images')

    # LPIPS 모델
    print('Loading LPIPS (VGG)...')
    lpips_fn = lpips_lib.LPIPS(net='vgg').to(device)

    results = []

    # ── PSP ──
    print('\n[PSP] loading model...')
    psp = PSPModel(cfg, device).to(device)
    ckpt = torch.load(PSP_CKPT, map_location=device)
    psp.encoder.load_state_dict(ckpt['encoder'])
    psp.mapper.load_state_dict(ckpt['mapper'])
    print('[PSP] running inference...')
    run_inference(psp, test_paths, RESULTS / 'psp', device)
    del psp; torch.cuda.empty_cache()

    print('[PSP] computing metrics...')
    r = compute_metrics(test_paths, RESULTS / 'psp', lpips_fn, device)
    r['model'] = 'PSP'
    results.append(r)
    print(f"  LPIPS={r['LPIPS']}  PSNR={r['PSNR']}  SSIM={r['SSIM']}")

    # ── E4E ──
    print('\n[E4E] loading model...')
    e4e = E4EModel(cfg, device).to(device)
    ckpt = torch.load(E4E_CKPT, map_location=device)
    e4e.encoder.load_state_dict(ckpt['encoder'])
    e4e.mapper.load_state_dict(ckpt['mapper'])
    print('[E4E] running inference...')
    run_inference(e4e, test_paths, RESULTS / 'e4e', device)
    del e4e; torch.cuda.empty_cache()

    print('[E4E] computing metrics...')
    r = compute_metrics(test_paths, RESULTS / 'e4e', lpips_fn, device)
    r['model'] = 'E4E'
    results.append(r)
    print(f"  LPIPS={r['LPIPS']}  PSNR={r['PSNR']}  SSIM={r['SSIM']}")

    # ── 결과 출력 ──
    print('\n' + '='*55)
    print(f"{'Model':<10} {'LPIPS↓':>8} {'PSNR↑':>8} {'SSIM↑':>8}  N")
    print('-'*55)
    for r in results:
        print(f"{r['model']:<10} {r['LPIPS']:>8.4f} {r['PSNR']:>8.2f} {r['SSIM']:>8.4f}  {r['n']}")
    print('='*55)

    out_path = _HERE / 'metrics_psp_e4e.json'
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nSaved → {out_path}')


if __name__ == '__main__':
    main()
