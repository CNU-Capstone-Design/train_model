"""
PSP / E4E / W-Encoder / SF-GAN 4개 모델 통합 평가.
각 모델의 최신 체크포인트로 test_images 200장 추론 후 LPIPS/PSNR/SSIM 계산.

실행:
    cd /home/jungbug/coding/capstone/benchmark
    python eval_all.py
"""

import os, sys, warnings, json
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torchvision.transforms as T
from pathlib import Path
from PIL import Image
import importlib.util as _ilu

_HERE  = Path(__file__).resolve().parent
_SFGAN = _HERE.parent / 'sfgan'
sys.path.insert(0, str(_SFGAN))

from config import Config

def _load_mod(name, path):
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# ── transforms ─────────────────────────────────────────────
to_tensor = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize([0.5]*3, [0.5]*3),
])
denorm = T.Normalize([-1]*3, [2]*3)   # [-1,1] → [0,1]


# ── 추론 ───────────────────────────────────────────────────
@torch.no_grad()
def run_inference(model, test_paths, out_dir, device, batch_size=8):
    out_dir.mkdir(parents=True, exist_ok=True)
    # 이미 결과 있으면 skip
    existing = list(out_dir.glob('*.png'))
    if len(existing) >= len(test_paths):
        print(f'  [skip] results already exist ({len(existing)} images)')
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


# ── 메트릭 ─────────────────────────────────────────────────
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
    print(f'Device: {device}\n')

    test_paths = sorted((_HERE / 'test_images').glob('*.png'))
    print(f'Test images: {len(test_paths)}\n')

    print('Loading LPIPS (VGG)...')
    lpips_fn = lpips_lib.LPIPS(net='vgg').to(device)

    results = []

    # ── PSP ─────────────────────────────────────────────────
    print('='*40)
    print('[1/4] PSP')
    psp_mod = _load_mod('psp_baseline', str(_HERE / 'models' / 'psp_baseline.py'))
    psp = psp_mod.PSPModel(cfg, device).to(device)
    ckpt = torch.load(latest_ckpt(_HERE / 'checkpoints_psp'), map_location=device)
    psp.encoder.load_state_dict(ckpt['encoder'])
    psp.mapper.load_state_dict(ckpt['mapper'])
    run_inference(psp, test_paths, _HERE / 'results' / 'psp', device)
    del psp; torch.cuda.empty_cache()
    r = compute_metrics(test_paths, _HERE / 'results' / 'psp', lpips_fn, device)
    r['model'] = 'PSP'; results.append(r)
    print(f"  → LPIPS={r['LPIPS']}  PSNR={r['PSNR']}  SSIM={r['SSIM']}")

    # ── E4E ─────────────────────────────────────────────────
    print('[2/4] E4E')
    e4e_mod = _load_mod('e4e_baseline', str(_HERE / 'models' / 'e4e_baseline.py'))
    e4e = e4e_mod.E4EModel(cfg, device).to(device)
    ckpt = torch.load(latest_ckpt(_HERE / 'checkpoints_e4e'), map_location=device)
    e4e.encoder.load_state_dict(ckpt['encoder'])
    e4e.mapper.load_state_dict(ckpt['mapper'])
    run_inference(e4e, test_paths, _HERE / 'results' / 'e4e', device)
    del e4e; torch.cuda.empty_cache()
    r = compute_metrics(test_paths, _HERE / 'results' / 'e4e', lpips_fn, device)
    r['model'] = 'E4E'; results.append(r)
    print(f"  → LPIPS={r['LPIPS']}  PSNR={r['PSNR']}  SSIM={r['SSIM']}")

    # ── W-Encoder ───────────────────────────────────────────
    print('[3/4] W-Encoder')
    wenc_mod = _load_mod('w_encoder', str(_HERE / 'models' / 'w_encoder.py'))
    wenc = wenc_mod.WEncoderModel(cfg, device).to(device)
    ckpt = torch.load(latest_ckpt(_HERE / 'checkpoints_wenc'), map_location=device)
    wenc.encoder.load_state_dict(ckpt['encoder'])
    wenc.mapper.load_state_dict(ckpt['mapper'])
    run_inference(wenc, test_paths, _HERE / 'results' / 'wenc', device)
    del wenc; torch.cuda.empty_cache()
    r = compute_metrics(test_paths, _HERE / 'results' / 'wenc', lpips_fn, device)
    r['model'] = 'W-Encoder'; results.append(r)
    print(f"  → LPIPS={r['LPIPS']}  PSNR={r['PSNR']}  SSIM={r['SSIM']}")

    # ── SF-GAN (Ours) ────────────────────────────────────────
    print('[4/4] SF-GAN (Ours)')
    # sfgan/models/ 는 상대 import 사용 → 패키지로 등록 필요
    import importlib, types
    pkg = types.ModuleType('models')
    pkg.__path__ = [str(_SFGAN / 'models')]
    pkg.__package__ = 'models'
    sys.modules['models'] = pkg
    for sub in ['encoder', 'parser', 'branches', 'region_mapper', 'stylegan_wrapper', 'id_loss', 'full_model']:
        m = _load_mod(f'models.{sub}', str(_SFGAN / 'models' / f'{sub}.py'))
        m.__package__ = 'models'
        sys.modules[f'models.{sub}'] = m
    from models.full_model import SFGANModel
    sfgan = SFGANModel(cfg, device).to(device)
    ckpt = torch.load(latest_ckpt(_SFGAN / 'checkpoints'), map_location=device)
    sfgan.encoder.load_state_dict(ckpt['encoder'])
    sfgan.branches.load_state_dict(ckpt['branches'])
    sfgan.mapper.load_state_dict(ckpt['mapper'])
    run_inference(sfgan, test_paths, _HERE / 'results' / 'ours', device)
    del sfgan; torch.cuda.empty_cache()
    r = compute_metrics(test_paths, _HERE / 'results' / 'ours', lpips_fn, device)
    r['model'] = 'SF-GAN (Ours)'; results.append(r)
    print(f"  → LPIPS={r['LPIPS']}  PSNR={r['PSNR']}  SSIM={r['SSIM']}")

    # ── 결과 테이블 ──────────────────────────────────────────
    print('\n' + '='*60)
    print(f"{'Model':<16} {'LPIPS↓':>8} {'PSNR↑':>8} {'SSIM↑':>8}  N")
    print('-'*60)
    for r in results:
        print(f"{r['model']:<16} {r['LPIPS']:>8.4f} {r['PSNR']:>8.2f} {r['SSIM']:>8.4f}  {r['n']}")
    print('='*60)

    out = _HERE / 'metrics_all.json'
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nSaved → {out}')


if __name__ == '__main__':
    main()
