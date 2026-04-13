"""
논문용 그림 생성 스크립트.

생성 내용:
  1. HierInv swap 결과 (eye / nose / mouth / eye+nose+mouth / brow+eye / hair)
  2. PSP / E4E / W-Enc W+ interpolation 결과 (동일 페어)
  3. 개별 이미지 + 비교 그리드 저장

실행:
    cd /home/jungbug/coding/capstone/benchmark
    python gen_figures.py
"""

import os, sys, warnings, types, random
warnings.filterwarnings('ignore')

import torch
import torchvision.transforms as T
import torchvision.utils as vutils
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import importlib.util as _ilu

_HERE    = Path(__file__).resolve().parent
_SFGAN   = _HERE.parent / 'sfgan'
_HIERINV = _HERE.parent / 'hierinv'
sys.path.insert(0, str(_SFGAN))
sys.path.insert(0, str(_HIERINV))

from config import Config

OUT_DIR = _HERE / 'paper_figures'
OUT_DIR.mkdir(exist_ok=True)
(OUT_DIR / 'pairs').mkdir(exist_ok=True)
(OUT_DIR / 'grids').mkdir(exist_ok=True)

to_tensor = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize([0.5]*3, [0.5]*3),
])

def denorm(t):
    return (t * 0.5 + 0.5).clamp(0, 1)

def to_pil(t):
    return T.ToPILImage()(denorm(t.detach().cpu()))

def _load_mod(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def latest_ckpt(d):
    ckpts = sorted(Path(d).glob('ckpt_epoch*.pth'))
    if not ckpts: raise FileNotFoundError(d)
    return ckpts[-1]

# ── 모델 로드 ────────────────────────────────────────────────────────────────
def load_hierinv(cfg, device):
    mod   = _load_mod('hierinv_region', str(_HIERINV / 'models' / 'hierinv_region.py'))
    model = mod.HierInvRegionModel(cfg, device).to(device)
    ckpt  = torch.load(latest_ckpt(_HIERINV / 'checkpoints_region'), map_location=device)
    model.encoder.load_state_dict(ckpt['encoder'])
    model.global_mapper.load_state_dict(ckpt['global_mapper'])
    model.region_mappers.load_state_dict(ckpt['region_mappers'])
    model.eval()
    return model

def load_psp(cfg, device):
    mod   = _load_mod('psp_baseline', str(_HERE / 'models' / 'psp_baseline.py'))
    model = mod.PSPModel(cfg, device).to(device)
    ckpt  = torch.load(latest_ckpt(_HERE / 'checkpoints_psp'), map_location=device)
    model.encoder.load_state_dict(ckpt['encoder'])
    model.mapper.load_state_dict(ckpt['mapper'])
    model.eval()
    return model

def load_e4e(cfg, device):
    mod   = _load_mod('e4e_baseline', str(_HERE / 'models' / 'e4e_baseline.py'))
    model = mod.E4EModel(cfg, device).to(device)
    ckpt  = torch.load(latest_ckpt(_HERE / 'checkpoints_e4e'), map_location=device)
    model.encoder.load_state_dict(ckpt['encoder'])
    model.mapper.load_state_dict(ckpt['mapper'])
    model.eval()
    return model

def load_wenc(cfg, device):
    mod   = _load_mod('w_encoder', str(_HERE / 'models' / 'w_encoder.py'))
    model = mod.WEncoderModel(cfg, device).to(device)
    ckpt  = torch.load(latest_ckpt(_HERE / 'checkpoints_wenc'), map_location=device)
    model.encoder.load_state_dict(ckpt['encoder'])
    model.mapper.load_state_dict(ckpt['mapper'])
    model.eval()
    return model

# ── W+ interpolation (PSP/E4E/W-Enc 편집) ───────────────────────────────────
@torch.no_grad()
def wplus_interp(model, x_base, x_donor, alpha=0.5):
    out_b = model.encode(x_base)
    out_d = model.encode(x_donor)
    w_b   = out_b[0] if isinstance(out_b, tuple) else out_b
    w_d   = out_d[0] if isinstance(out_d, tuple) else out_d
    return model.decode((1 - alpha) * w_b + alpha * w_d)

# ── 라벨 붙이기 ──────────────────────────────────────────────────────────────
def add_label(img_pil, text, font_size=16):
    w, h   = img_pil.size
    canvas = Image.new('RGB', (w, h + font_size + 6), (240, 240, 240))
    canvas.paste(img_pil, (0, 0))
    draw   = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', font_size)
    except:
        font = ImageFont.load_default()
    bbox  = draw.textbbox((0, 0), text, font=font)
    tw    = bbox[2] - bbox[0]
    draw.text(((w - tw) // 2, h + 2), text, fill=(30, 30, 30), font=font)
    return canvas

def hstack_pils(imgs):
    total_w = sum(i.width for i in imgs)
    h       = imgs[0].height
    canvas  = Image.new('RGB', (total_w, h), (255, 255, 255))
    x = 0
    for img in imgs:
        canvas.paste(img, (x, 0))
        x += img.width
    return canvas

def vstack_pils(imgs):
    w       = imgs[0].width
    total_h = sum(i.height for i in imgs)
    canvas  = Image.new('RGB', (w, total_h), (255, 255, 255))
    y = 0
    for img in imgs:
        canvas.paste(img, (0, y))
        y += img.height
    return canvas

# ── 메인 ────────────────────────────────────────────────────────────────────
def main():
    random.seed(0)
    cfg    = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # 테스트 이미지
    all_imgs = sorted((_HERE / 'test_images').glob('*.png'))
    random.shuffle(all_imgs := list(all_imgs))
    N_PAIRS  = 30
    pairs    = list(zip(all_imgs[:N_PAIRS], all_imgs[N_PAIRS:2*N_PAIRS]))
    print(f'Pairs: {len(pairs)}')

    print('Loading models...')
    hierinv = load_hierinv(cfg, device)
    psp     = load_psp(cfg, device)
    e4e     = load_e4e(cfg, device)
    wenc    = load_wenc(cfg, device)
    print('Done.\n')

    # swap 시나리오
    swap_scenarios = {
        'eye':             ['eye'],
        'nose':            ['nose'],
        'mouth':           ['mouth'],
        'eye+nose+mouth':  ['eye', 'nose', 'mouth'],
        'brow+eye':        ['brow', 'eye'],
        'hair':            ['hair'],
    }

    # ── 페어별 저장 ──────────────────────────────────────────────────────────
    for idx, (bp, dp) in enumerate(pairs):
        x_base  = to_tensor(Image.open(bp).convert('RGB')).unsqueeze(0).to(device)
        x_donor = to_tensor(Image.open(dp).convert('RGB')).unsqueeze(0).to(device)

        pair_dir = OUT_DIR / 'pairs' / f'pair{idx:02d}'
        pair_dir.mkdir(exist_ok=True)

        # 원본 저장
        to_pil(x_base[0] ).save(pair_dir / 'base.png')
        to_pil(x_donor[0]).save(pair_dir / 'donor.png')

        with torch.no_grad():
            # HierInv swap
            for label, regions in swap_scenarios.items():
                out = hierinv.swap(x_base, x_donor, swap_regions=regions)
                to_pil(out[0]).save(pair_dir / f'hierinv_{label}.png')

            # HierInv 재구성
            recon, _, _ = hierinv(x_base)
            to_pil(recon[0]).save(pair_dir / 'hierinv_recon.png')

            # PSP / E4E / W-Enc W+ interpolation
            for name, model in [('psp', psp), ('e4e', e4e), ('wenc', wenc)]:
                out = wplus_interp(model, x_base, x_donor)
                gen = out[0] if isinstance(out, tuple) else out
                to_pil(gen[0]).save(pair_dir / f'{name}_interp.png')

                # 재구성도 저장
                recon_out = model(x_base)
                recon_gen = recon_out[0] if isinstance(recon_out, tuple) else recon_out
                to_pil(recon_gen[0]).save(pair_dir / f'{name}_recon.png')

        print(f'  pair{idx:02d}: {bp.name} ← {dp.name}')

    print('\n페어 저장 완료. 그리드 생성 중...\n')

    # ── 그리드 1: HierInv swap 비교 (N쌍 × 여러 시나리오) ────────────────────
    # 컬럼: Base | Donor | eye | nose | mouth | eye+nose+mouth | hair
    col_keys  = ['base', 'donor', 'eye', 'nose', 'mouth', 'eye+nose+mouth', 'hair']
    col_labels = ['Base', 'Donor', 'Eye', 'Nose', 'Mouth', 'Eye+Nose\n+Mouth', 'Hair']
    FONT_SIZE  = 14

    for idx in range(N_PAIRS):
        pair_dir = OUT_DIR / 'pairs' / f'pair{idx:02d}'
        row_imgs = []
        for key, lbl in zip(col_keys, col_labels):
            fname = 'hierinv_' + key + '.png' if key not in ('base', 'donor') else key + '.png'
            p     = pair_dir / fname
            if not p.exists():
                continue
            img = Image.open(p).convert('RGB').resize((256, 256))
            row_imgs.append(add_label(img, lbl, FONT_SIZE))
        if row_imgs:
            hstack_pils(row_imgs).save(OUT_DIR / 'grids' / f'swap_row_{idx:02d}.png')

    # 대표 그리드: 10쌍 모아서 하나로
    rows = []
    for idx in range(min(10, N_PAIRS)):
        p = OUT_DIR / 'grids' / f'swap_row_{idx:02d}.png'
        if p.exists():
            rows.append(Image.open(p))
    if rows:
        vstack_pils(rows).save(OUT_DIR / 'grids' / 'hierinv_swap_grid.png')
        print('  → hierinv_swap_grid.png')

    # ── 그리드 2: 모델 간 편집 비교 (eye swap 기준) ──────────────────────────
    # 컬럼: Base | Donor | HierInv(eye) | PSP(interp) | E4E(interp) | W-Enc(interp)
    col2_files  = ['base.png', 'donor.png',
                   'hierinv_eye.png', 'psp_interp.png', 'e4e_interp.png', 'wenc_interp.png']
    col2_labels = ['Base', 'Donor', 'HierInv\n(eye swap)', 'PSP\n(W+ interp)', 'E4E\n(W+ interp)', 'W-Enc\n(W+ interp)']

    rows2 = []
    for idx in range(min(10, N_PAIRS)):
        pair_dir = OUT_DIR / 'pairs' / f'pair{idx:02d}'
        row_imgs = []
        for fname, lbl in zip(col2_files, col2_labels):
            p = pair_dir / fname
            if not p.exists(): continue
            img = Image.open(p).convert('RGB').resize((256, 256))
            row_imgs.append(add_label(img, lbl, FONT_SIZE))
        if row_imgs:
            rows2.append(hstack_pils(row_imgs))
    if rows2:
        vstack_pils(rows2).save(OUT_DIR / 'grids' / 'model_compare_eye.png')
        print('  → model_compare_eye.png')

    # ── 그리드 3: 재구성 비교 ────────────────────────────────────────────────
    col3_files  = ['base.png', 'hierinv_recon.png', 'e4e_recon.png', 'psp_recon.png', 'wenc_recon.png']
    col3_labels = ['Original', 'HierInv (ours)', 'E4E', 'PSP', 'W-Encoder']

    rows3 = []
    for idx in range(min(10, N_PAIRS)):
        pair_dir = OUT_DIR / 'pairs' / f'pair{idx:02d}'
        row_imgs = []
        for fname, lbl in zip(col3_files, col3_labels):
            p = pair_dir / fname
            if not p.exists(): continue
            img = Image.open(p).convert('RGB').resize((256, 256))
            row_imgs.append(add_label(img, lbl, FONT_SIZE))
        if row_imgs:
            rows3.append(hstack_pils(row_imgs))
    if rows3:
        vstack_pils(rows3).save(OUT_DIR / 'grids' / 'recon_compare.png')
        print('  → recon_compare.png')

    # ── 그리드 4: nose / mouth / hair 별도 ───────────────────────────────────
    for scenario in ['nose', 'mouth', 'hair']:
        col_s  = ['base.png', 'donor.png', f'hierinv_{scenario}.png',
                  'psp_interp.png', 'e4e_interp.png', 'wenc_interp.png']
        lbl_s  = ['Base', 'Donor', f'HierInv\n({scenario})',
                  'PSP\n(W+ interp)', 'E4E\n(W+ interp)', 'W-Enc\n(W+ interp)']
        rows_s = []
        for idx in range(min(10, N_PAIRS)):
            pair_dir = OUT_DIR / 'pairs' / f'pair{idx:02d}'
            row_imgs = []
            for fname, lbl in zip(col_s, lbl_s):
                p = pair_dir / fname
                if not p.exists(): continue
                img = Image.open(p).convert('RGB').resize((256, 256))
                row_imgs.append(add_label(img, lbl, FONT_SIZE))
            if row_imgs:
                rows_s.append(hstack_pils(row_imgs))
        if rows_s:
            vstack_pils(rows_s).save(OUT_DIR / 'grids' / f'model_compare_{scenario}.png')
            print(f'  → model_compare_{scenario}.png')

    print(f'\n전체 완료. 결과 위치: {OUT_DIR}')
    print('\n생성된 그리드:')
    for f in sorted((OUT_DIR / 'grids').glob('*.png')):
        size_kb = f.stat().st_size // 1024
        print(f'  {f.name:<40} {size_kb} KB')


if __name__ == '__main__':
    main()
