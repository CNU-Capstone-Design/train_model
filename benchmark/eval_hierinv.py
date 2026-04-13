"""
HierInv-Region v2 평가 + 기존 metrics_all.json 결과와 합쳐서 비교.

실행:
    cd /home/jungbug/coding/capstone/benchmark
    python eval_hierinv.py
"""

import os, sys, warnings, json
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torchvision.transforms as T
from pathlib import Path
from PIL import Image
import importlib.util as _ilu

_HERE   = Path(__file__).resolve().parent
_SFGAN  = _HERE.parent / 'sfgan'
_HIERINV = _HERE.parent / 'hierinv'
sys.path.insert(0, str(_SFGAN))
sys.path.insert(0, str(_HIERINV))

from config import Config

def _load_mod(name, path):
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

to_tensor = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize([0.5]*3, [0.5]*3),
])
denorm = T.Normalize([-1]*3, [2]*3)


@torch.no_grad()
def run_inference(model, test_paths, out_dir, device, batch_size=8):
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list(out_dir.glob('*.png'))
    if len(existing) >= len(test_paths):
        print(f'  [skip] already exists ({len(existing)} images)')
        return
    model.eval()
    to_pil = T.ToPILImage()
    for i in range(0, len(test_paths), batch_size):
        batch = test_paths[i:i+batch_size]
        imgs  = torch.stack([to_tensor(Image.open(p).convert('RGB')) for p in batch]).to(device)
        out   = model(imgs)
        gen   = out[0] if isinstance(out, tuple) else out
        for p, g in zip(batch, gen):
            to_pil(denorm(g.cpu()).clamp(0,1)).save(out_dir / p.name)
        print(f'  {i+len(batch)}/{len(test_paths)}', end='\r')
    print()


def compute_metrics(gt_paths, pred_dir, lpips_fn, device):
    from skimage.metrics import structural_similarity as ssim_fn
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn
    norm = T.Compose([T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)])
    lpips_s, psnr_s, ssim_s = [], [], []
    for p in gt_paths:
        pp = pred_dir / p.name
        if not pp.exists(): continue
        gt   = Image.open(p).convert('RGB').resize((256,256))
        pred = Image.open(pp).convert('RGB').resize((256,256))
        gt_np, pred_np = np.array(gt), np.array(pred)
        psnr_s.append(psnr_fn(gt_np, pred_np, data_range=255))
        ssim_s.append(ssim_fn(gt_np, pred_np, data_range=255, channel_axis=2))
        gt_t   = norm(gt).unsqueeze(0).to(device)
        pred_t = norm(pred).unsqueeze(0).to(device)
        with torch.no_grad():
            lpips_s.append(lpips_fn(gt_t, pred_t).item())
    return {
        'LPIPS': round(float(np.mean(lpips_s)), 4),
        'PSNR':  round(float(np.mean(psnr_s)),  2),
        'SSIM':  round(float(np.mean(ssim_s)),  4),
        'n':     len(psnr_s),
    }


def latest_ckpt(ckpt_dir):
    ckpts = sorted(Path(ckpt_dir).glob('ckpt_epoch*.pth'))
    if not ckpts:
        raise FileNotFoundError(f'No checkpoints in {ckpt_dir}')
    return ckpts[-1]


def main():
    import lpips as lpips_lib
    cfg    = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    test_paths = sorted((_HERE / 'test_images').glob('*.png'))
    print(f'Test images: {len(test_paths)}\n')

    print('Loading LPIPS (VGG)...')
    lpips_fn = lpips_lib.LPIPS(net='vgg').to(device)

    # ── HierInv-Region v2 ────────────────────────────────────
    print('='*40)
    print('[HierInv-Region v2]')
    hierinv_mod = _load_mod('hierinv_region', str(_HIERINV / 'models' / 'hierinv_region.py'))
    HierInvRegionModel = hierinv_mod.HierInvRegionModel

    model = HierInvRegionModel(cfg, device).to(device)
    ckpt_path = latest_ckpt(_HIERINV / 'checkpoints_region')
    print(f'  checkpoint: {ckpt_path.name}')
    ckpt = torch.load(ckpt_path, map_location=device)
    model.encoder.load_state_dict(ckpt['encoder'])
    model.global_mapper.load_state_dict(ckpt['global_mapper'])
    model.region_mappers.load_state_dict(ckpt['region_mappers'])

    run_inference(model, test_paths, _HERE / 'results' / 'hierinv_region', device)
    del model; torch.cuda.empty_cache()

    r = compute_metrics(test_paths, _HERE / 'results' / 'hierinv_region', lpips_fn, device)
    r['model'] = 'HierInv-Region v2'
    print(f"  → LPIPS={r['LPIPS']}  PSNR={r['PSNR']}  SSIM={r['SSIM']}")

    # ── 기존 결과 + v2 합쳐서 출력 ───────────────────────────
    prev_path = _HERE / 'metrics_all.json'
    if prev_path.exists():
        with open(prev_path) as f:
            prev = json.load(f)
    else:
        prev = []

    # 중복 제거 후 추가
    results = [x for x in prev if x['model'] != 'HierInv-Region v2'] + [r]

    print('\n' + '='*65)
    print(f"{'Model':<22} {'LPIPS↓':>8} {'PSNR↑':>8} {'SSIM↑':>8}  N")
    print('-'*65)
    for x in sorted(results, key=lambda x: x['LPIPS']):
        marker = ' ◀' if x['model'] == 'HierInv-Region v2' else ''
        print(f"{x['model']:<22} {x['LPIPS']:>8.4f} {x['PSNR']:>8.2f} {x['SSIM']:>8.4f}  {x['n']}{marker}")
    print('='*65)

    out = _HERE / 'metrics_final.json'
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nSaved → {out}')


if __name__ == '__main__':
    main()
