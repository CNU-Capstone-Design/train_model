"""
LPIPS, PSNR, SSIM 계산.
입력 이미지(GT) vs 재구성 이미지 비교.

사용법:
    python compute_metrics.py                       # 모든 모델 한번에
    python compute_metrics.py --model psp           # 특정 모델만
    python compute_metrics.py --model e4e ours      # 여러 모델
"""

import sys
import argparse
import json
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import lpips
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

CAPSTONE = Path(__file__).resolve().parent.parent.parent
BENCHMARK = Path(__file__).resolve().parent.parent
TEST_IMAGES = BENCHMARK / 'test_images'
RESULTS_DIR = BENCHMARK / 'results'

MODELS = ['psp', 'e4e', 'ours']


def load_images_as_tensor(paths, size=256):
    """[0,1] 범위 float tensor로 로드."""
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ])
    return torch.stack([transform(Image.open(p).convert('RGB')) for p in paths])


def compute_psnr_ssim(gt_paths, pred_paths):
    psnr_vals, ssim_vals = [], []
    for gt_p, pred_p in zip(gt_paths, pred_paths):
        gt = np.array(Image.open(gt_p).convert('RGB').resize((256, 256)))
        pred = np.array(Image.open(pred_p).convert('RGB').resize((256, 256)))
        psnr_vals.append(psnr(gt, pred, data_range=255))
        ssim_vals.append(ssim(gt, pred, data_range=255, channel_axis=2))
    return np.mean(psnr_vals), np.mean(ssim_vals)


def compute_lpips_batch(gt_paths, pred_paths, loss_fn, device, batch_size=32):
    """LPIPS [-1,1] 범위로 계산."""
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3),
    ])
    all_scores = []

    for i in range(0, len(gt_paths), batch_size):
        gts = torch.stack([transform(Image.open(p).convert('RGB'))
                           for p in gt_paths[i:i+batch_size]]).to(device)
        preds = torch.stack([transform(Image.open(p).convert('RGB'))
                             for p in pred_paths[i:i+batch_size]]).to(device)
        with torch.no_grad():
            scores = loss_fn(gts, preds)
        all_scores.append(scores.squeeze().cpu())

    return torch.cat(all_scores).mean().item()


def evaluate_model(model_name, test_dir, results_dir, loss_fn, device):
    pred_dir = Path(results_dir) / model_name
    if not pred_dir.exists():
        print(f"  [skip] {model_name}: results not found at {pred_dir}")
        return None

    gt_paths = sorted(Path(test_dir).glob('*.png')) + sorted(Path(test_dir).glob('*.jpg'))
    pred_paths = []
    missing = 0
    for p in gt_paths:
        pp = pred_dir / p.name
        if pp.exists():
            pred_paths.append(pp)
        else:
            missing += 1

    if missing > 0:
        print(f"  [warn] {model_name}: {missing} images missing in results")

    valid_gt = [p for p in gt_paths if (pred_dir / p.name).exists()]
    if not valid_gt:
        print(f"  [skip] {model_name}: no matching results")
        return None

    print(f"  [{model_name}] computing metrics for {len(valid_gt)} images...")
    lpips_score = compute_lpips_batch(valid_gt, pred_paths, loss_fn, device)
    psnr_score, ssim_score = compute_psnr_ssim(valid_gt, pred_paths)

    return {
        'model': model_name,
        'n_images': len(valid_gt),
        'LPIPS': round(lpips_score, 4),
        'PSNR': round(psnr_score, 2),
        'SSIM': round(ssim_score, 4),
    }


def print_table(results):
    print("\n" + "="*55)
    print(f"{'Model':<20} {'LPIPS↓':>8} {'PSNR↑':>8} {'SSIM↑':>8}  N")
    print("-"*55)
    for r in results:
        print(f"{r['model']:<20} {r['LPIPS']:>8.4f} {r['PSNR']:>8.2f} {r['SSIM']:>8.4f}  {r['n_images']}")
    print("="*55)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', nargs='+', default=MODELS,
                        help='평가할 모델 이름 (psp e4e ours)')
    parser.add_argument('--test_dir', default=str(TEST_IMAGES))
    parser.add_argument('--results_dir', default=str(RESULTS_DIR))
    parser.add_argument('--out_json', default=str(BENCHMARK / 'metrics.json'))
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    print("Loading LPIPS (VGG)...")
    loss_fn = lpips.LPIPS(net='vgg').to(device)

    all_results = []
    for model_name in args.model:
        result = evaluate_model(model_name, args.test_dir, args.results_dir, loss_fn, device)
        if result:
            all_results.append(result)

    if all_results:
        print_table(all_results)
        with open(args.out_json, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\nSaved to {args.out_json}")
    else:
        print("No results to report.")


if __name__ == '__main__':
    main()
