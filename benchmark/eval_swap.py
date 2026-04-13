"""
Face Region Swap 편집 품질 평가.

비교:
  HierInv-Region v2  → region swap (눈/코/입 등 특정 부위만 교체)
  PSP / E4E / W-Enc  → W+ interpolation α=0.5 (region swap 기능 없으므로
                        동등한 수준의 편집: base/donor latent 평균)

측정 메트릭:
  RTF  (Region Transfer Fidelity)  : 타깃 부위가 donor와 유사한가          ↓ LPIPS
  BGP  (Background Preservation)   : 비-타깃 부위가 base에서 얼마나 유지됐나  ↓ LPIPS
  IDP  (Identity Preservation)     : 전체 정체성이 base와 얼마나 유지됐나    ↑ ArcFace cos
  DS   (Disentanglement Score)      : 비-타깃 개별 region의 평균 변화량       ↓ LPIPS

핵심 포인트:
  HierInv는 타깃 부위만 바꿔 BGP·DS가 높고, 다른 모델은 전체 얼굴이 함께 바뀜.

실행:
    cd /home/jungbug/coding/capstone/benchmark
    python eval_swap.py
    python eval_swap.py --n_pairs 50   # 빠른 테스트
"""

import os, sys, warnings, json, argparse, types
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from pathlib import Path
from PIL import Image
import importlib.util as _ilu

_HERE    = Path(__file__).resolve().parent
_SFGAN   = _HERE.parent / 'sfgan'
_HIERINV = _HERE.parent / 'hierinv'
sys.path.insert(0, str(_SFGAN))
sys.path.insert(0, str(_HIERINV))

from config import Config

to_tensor = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize([0.5]*3, [0.5]*3),
])


def _load_mod(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def latest_ckpt(ckpt_dir):
    ckpts = sorted(Path(ckpt_dir).glob('ckpt_epoch*.pth'))
    if not ckpts:
        raise FileNotFoundError(f'No checkpoints in {ckpt_dir}')
    return ckpts[-1]


# ── sfgan.models 패키지 등록 (relative import 해결) ─────────────────────────
def _register_sfgan_models():
    """sfgan/models/를 'models' 패키지로 등록 → id_loss.py의 .irse 상대 import 가능."""
    if 'models' in sys.modules:
        return
    pkg = types.ModuleType('models')
    pkg.__path__ = [str(_SFGAN / 'models')]
    pkg.__package__ = 'models'
    sys.modules['models'] = pkg
    for sub in ['encoder', 'parser', 'branches', 'region_mapper',
                'stylegan_wrapper', 'id_loss']:
        m = _load_mod(f'models.{sub}', str(_SFGAN / 'models' / f'{sub}.py'))
        m.__package__ = 'models'
        sys.modules[f'models.{sub}'] = m


# ── ArcFace 유틸리티 ─────────────────────────────────────────────────────────
class ArcFaceExtractor:
    def __init__(self, ir_se50_path, device):
        _register_sfgan_models()
        from models.id_loss import IDLoss
        self.id_loss = IDLoss(ir_se50_path).to(device)

    @torch.no_grad()
    def similarity(self, img_a, img_b):
        """img_a, img_b: [B,3,256,256] [-1,1] → scalar cos-sim"""
        fa = self.id_loss._extract(img_a)
        fb = self.id_loss._extract(img_b)
        return torch.cosine_similarity(fa, fb, dim=1).mean().item()


# ── 마스킹 LPIPS ─────────────────────────────────────────────────────────────
def masked_lpips(lpips_fn, img_a, img_b, mask):
    """
    mask 영역에서만 LPIPS 비교.
    img_a, img_b: [B,3,H,W] [-1,1], mask: [B,1,H,W] [0,1]
    마스크 밖은 동일값(0)으로 채워 해당 영역만 비교.
    """
    a_m = img_a * mask
    b_m = img_b * mask
    with torch.no_grad():
        return lpips_fn(a_m, b_m).mean().item()


# ── 모델 래퍼: W+ interpolation 편집 ─────────────────────────────────────────
class WPlusInterpolationEditor:
    """
    PSP / E4E / W-Encoder용 편집 래퍼.
    region swap 기능이 없으므로 W+ interpolation으로 동등한 편집 시뮬레이션.
    W+_result = (1-α) * W+_base + α * W+_donor
    α=0.5: base와 donor의 중간 스타일 → 가장 공정한 비교
    """
    def __init__(self, model, alpha=0.5):
        self.model = model
        self.alpha = alpha

    @torch.no_grad()
    def swap(self, x_base, x_donor, swap_regions=None):
        # PSP: encode returns (w_plus,)  or  (w_plus, delta)
        out_base  = self.model.encode(x_base)
        out_donor = self.model.encode(x_donor)
        w_base  = out_base[0]  if isinstance(out_base,  tuple) else out_base
        w_donor = out_donor[0] if isinstance(out_donor, tuple) else out_donor
        w_interp = (1 - self.alpha) * w_base + self.alpha * w_donor
        return self.model.decode(w_interp)

    # parser/eval 코드에서 model.parser에 접근하는 경우를 위해 위임
    def __getattr__(self, name):
        return getattr(self.model, name)


# ── 평가 루프 ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate_swap(editor, parser_fn, pairs, swap_regions, all_region_names,
                  lpips_fn, arcface, device):
    """
    editor: .swap(x_base, x_donor, swap_regions) → generated tensor
    parser_fn: BiSeNet (returns {region_name: mask})
    """
    rtf_list = []
    bgp_list = []
    idp_list = []
    ds_lists = {r: [] for r in all_region_names if r not in swap_regions}

    for base_path, donor_path in pairs:
        x_base  = to_tensor(Image.open(base_path ).convert('RGB')).unsqueeze(0).to(device)
        x_donor = to_tensor(Image.open(donor_path).convert('RGB')).unsqueeze(0).to(device)

        result = editor.swap(x_base, x_donor, swap_regions=swap_regions)

        masks_base  = parser_fn(x_base)
        masks_donor = parser_fn(x_donor)

        # 타깃 region 마스크 (base + donor 합집합)
        swap_mask_base  = sum(masks_base [r] for r in swap_regions).clamp(0, 1)
        swap_mask_donor = sum(masks_donor[r] for r in swap_regions).clamp(0, 1)
        swap_mask       = ((swap_mask_base + swap_mask_donor) / 2).clamp(0, 1)
        non_swap_mask   = (1 - swap_mask_base).clamp(0, 1)

        # RTF: result의 타깃 부위 ↔ donor의 타깃 부위
        rtf_list.append(masked_lpips(lpips_fn, result, x_donor, swap_mask))

        # BGP: result의 비-타깃 부위 ↔ base의 비-타깃 부위
        bgp_list.append(masked_lpips(lpips_fn, result, x_base, non_swap_mask))

        # IDP: ArcFace(result) vs ArcFace(base)
        idp_list.append(arcface.similarity(result, x_base))

        # DS: 각 비-타깃 region별 변화량
        for rname in ds_lists:
            rm = masks_base[rname]
            if rm.sum() < 50:
                continue
            ds_lists[rname].append(masked_lpips(lpips_fn, result, x_base, rm))

    def safe_mean(lst):
        return round(float(np.mean(lst)), 4) if lst else None

    ds_per_region = {r: safe_mean(v) for r, v in ds_lists.items()}
    ds_mean = safe_mean([v for lst in ds_lists.values() for v in lst])

    return {
        'RTF':           safe_mean(rtf_list),
        'BGP':           safe_mean(bgp_list),
        'IDP':           safe_mean(idp_list),
        'DS':            ds_mean,
        'DS_per_region': ds_per_region,
        'n_pairs':       len(pairs),
    }


# ── 모델 로드 ─────────────────────────────────────────────────────────────────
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
    return WPlusInterpolationEditor(model)


def load_e4e(cfg, device):
    mod   = _load_mod('e4e_baseline', str(_HERE / 'models' / 'e4e_baseline.py'))
    model = mod.E4EModel(cfg, device).to(device)
    ckpt  = torch.load(latest_ckpt(_HERE / 'checkpoints_e4e'), map_location=device)
    model.encoder.load_state_dict(ckpt['encoder'])
    model.mapper.load_state_dict(ckpt['mapper'])
    model.eval()
    return WPlusInterpolationEditor(model)


def load_wenc(cfg, device):
    mod   = _load_mod('w_encoder', str(_HERE / 'models' / 'w_encoder.py'))
    model = mod.WEncoderModel(cfg, device).to(device)
    ckpt  = torch.load(latest_ckpt(_HERE / 'checkpoints_wenc'), map_location=device)
    model.encoder.load_state_dict(ckpt['encoder'])
    model.mapper.load_state_dict(ckpt['mapper'])
    model.eval()
    return WPlusInterpolationEditor(model)


# ── 출력 ─────────────────────────────────────────────────────────────────────
def print_table(results_dict, swap_label):
    print(f'\n{"="*72}')
    print(f'  편집 방식: {swap_label}')
    print(f'  (HierInv: region swap | PSP/E4E/W-Enc: W+ interpolation α=0.5)')
    print(f'{"="*72}')
    print(f"{'Model':<22} {'RTF↓':>8} {'BGP↓':>8} {'IDP↑':>8} {'DS↓':>8}  N")
    print(f"{'-'*72}")
    for name, r in results_dict.items():
        marker = ' ◀' if 'HierInv' in name else ''
        rtf = f"{r['RTF']:.4f}" if r['RTF'] is not None else '   N/A'
        bgp = f"{r['BGP']:.4f}" if r['BGP'] is not None else '   N/A'
        idp = f"{r['IDP']:.4f}" if r['IDP'] is not None else '   N/A'
        ds  = f"{r['DS']:.4f}"  if r['DS']  is not None else '   N/A'
        print(f"{name:<22} {rtf:>8} {bgp:>8} {idp:>8} {ds:>8}  {r['n_pairs']}{marker}")
    print(f'{"="*72}')


def print_ds_detail(results_dict, swap_label, model_name='HierInv-Region v2'):
    r = results_dict.get(model_name, {})
    ds_per = r.get('DS_per_region', {})
    if not ds_per:
        return
    print(f'\n[DS per-region 상세 — {swap_label} swap, {model_name}]')
    print(f"  {'Region':<14} {'LPIPS↓':>8}  (낮을수록 해당 region 보존 잘 됨)")
    print('  ' + '-'*28)
    for rname, val in ds_per.items():
        if val is not None:
            print(f"  {rname:<14} {val:>8.4f}")


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument('--n_pairs', type=int, default=100,
                            help='평가할 (base, donor) 쌍의 수')
    arg_parser.add_argument('--alpha', type=float, default=0.5,
                            help='PSP/E4E/W-Enc W+ interpolation 비율 (default 0.5)')
    arg_parser.add_argument('--seed', type=int, default=42)
    args = arg_parser.parse_args()

    import lpips as lpips_lib, random
    random.seed(args.seed)
    np.random.seed(args.seed)

    cfg    = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Alpha (W+ interp): {args.alpha}\n')

    # 테스트 이미지 페어 구성
    all_imgs = sorted((_HERE / 'test_images').glob('*.png'))
    random.shuffle(all_imgs := list(all_imgs))
    half  = len(all_imgs) // 2
    pairs = list(zip(all_imgs[:half], all_imgs[half:]))[:args.n_pairs]
    print(f'Test images: {len(all_imgs)}  |  Pairs: {len(pairs)}\n')

    print('Loading LPIPS...')
    lpips_fn = lpips_lib.LPIPS(net='vgg').to(device)

    print('Loading ArcFace...')
    arcface = ArcFaceExtractor(cfg.ir_se50_weights, device)

    print('Loading models...')
    hierinv = load_hierinv(cfg, device)
    psp     = load_psp(cfg, device)
    e4e     = load_e4e(cfg, device)
    wenc    = load_wenc(cfg, device)

    parser_fn        = hierinv.parser   # BiSeNet 공유
    all_region_names = list(cfg.REGIONS.keys())

    editors = {
        'HierInv-Region v2': hierinv,
        'PSP (W+ interp)':   psp,
        'E4E (W+ interp)':   e4e,
        'W-Enc (W+ interp)': wenc,
    }

    # 평가 시나리오
    swap_scenarios = [
        ['eye'],
        ['nose'],
        ['mouth'],
        ['eye', 'nose', 'mouth'],
        ['brow', 'eye'],
    ]

    all_results = {}

    for swap_regions in swap_scenarios:
        label = '+'.join(swap_regions)
        print(f'\n{"─"*50}')
        print(f'[Swap: {label}]')

        results = {}
        for name, editor in editors.items():
            print(f'  {name}...', end=' ', flush=True)
            results[name] = evaluate_swap(
                editor, parser_fn, pairs, swap_regions,
                all_region_names, lpips_fn, arcface, device
            )
            r = results[name]
            print(f"RTF={r['RTF']}  BGP={r['BGP']}  IDP={r['IDP']}  DS={r['DS']}")

        all_results[label] = results
        print_table(results, label)
        print_ds_detail(results, label, 'HierInv-Region v2')

    # 전체 평균 요약 테이블
    print(f'\n\n{"="*72}')
    print('  전체 시나리오 평균')
    print(f'{"="*72}')
    print(f"{'Model':<22} {'RTF↓':>8} {'BGP↓':>8} {'IDP↑':>8} {'DS↓':>8}")
    print(f"{'-'*72}")

    for name in editors:
        rtfs, bgps, idps, dss = [], [], [], []
        for label_data in all_results.values():
            r = label_data.get(name, {})
            if r.get('RTF') is not None: rtfs.append(r['RTF'])
            if r.get('BGP') is not None: bgps.append(r['BGP'])
            if r.get('IDP') is not None: idps.append(r['IDP'])
            if r.get('DS')  is not None: dss.append(r['DS'])
        marker = ' ◀' if 'HierInv' in name else ''
        rtf = f"{np.mean(rtfs):.4f}" if rtfs else '  N/A'
        bgp = f"{np.mean(bgps):.4f}" if bgps else '  N/A'
        idp = f"{np.mean(idps):.4f}" if idps else '  N/A'
        ds  = f"{np.mean(dss):.4f}"  if dss  else '  N/A'
        print(f"{name:<22} {rtf:>8} {bgp:>8} {idp:>8} {ds:>8}{marker}")

    print(f'{"="*72}')
    print('\n※ RTF↓: 타깃 부위가 donor에 가까울수록 좋음')
    print('※ BGP↓: 비타깃 부위가 base에 가까울수록 좋음 (핵심 지표)')
    print('※ IDP↑: ArcFace 정체성이 base에 가까울수록 좋음')
    print('※ DS↓:  비타깃 region들의 변화가 적을수록 좋음 (disentanglement)')

    # 저장
    out_path = _HERE / 'metrics_swap.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f'\nSaved → {out_path}')


if __name__ == '__main__':
    main()
