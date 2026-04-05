#!/bin/bash
# =================================================================
# run_all.sh  —  전체 벤치마크 파이프라인
# PSP / E4E / SF-GAN(Ours) 재구성 품질 비교
# =================================================================

set -e
PYTHON=/home/jungbug/miniconda3/envs/torch/bin/python
BENCH=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPTS=$BENCH/scripts
WEIGHTS=$BENCH/weights

echo "========================================"
echo " SF-GAN Benchmark"
echo " $(date)"
echo "========================================"

# 1. Test set (CelebA test split 200장)
echo ""
echo "[1/4] Preparing test set..."
$PYTHON $SCRIPTS/prepare_test_set.py

# 2. PSP
echo ""
echo "[2/4] PSP inference..."
PSP_CKPT=$WEIGHTS/psp_ffhq_encode.pt
if [ -f "$PSP_CKPT" ]; then
    $PYTHON $SCRIPTS/run_psp.py --ckpt "$PSP_CKPT"
else
    echo "  [SKIP] PSP weight not found: $PSP_CKPT"
    echo "  Run: gdown 1bMTNWkh5LArlaWSc_wa8VKyq2V42T2z0 -O $PSP_CKPT"
fi

# 3. E4E
echo ""
echo "[3/4] E4E inference..."
E4E_CKPT=$WEIGHTS/e4e_ffhq_encode.pt
if [ -f "$E4E_CKPT" ]; then
    $PYTHON $SCRIPTS/run_e4e.py --ckpt "$E4E_CKPT"
else
    echo "  [SKIP] E4E weight not found: $E4E_CKPT"
    echo "  Run: gdown 1cUv_reLE6k3604or78EranS7XzuVMWeO -O $E4E_CKPT"
fi

# 4. SF-GAN (Ours)
echo ""
echo "[4/4] SF-GAN (Ours) inference..."
$PYTHON $SCRIPTS/run_ours.py

# 5. 메트릭
echo ""
echo "[Metrics] Computing LPIPS / PSNR / SSIM..."
$PYTHON $SCRIPTS/compute_metrics.py

echo ""
echo "========================================"
echo " Done! → $BENCH/metrics.json"
echo "========================================"
