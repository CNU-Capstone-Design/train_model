# SF-GAN Benchmark

PSP / E4E / 우리 모델(V2 Korean) 재구성 품질 비교.  
메트릭: **LPIPS ↓ / PSNR ↑ / SSIM ↑**  
테스트셋: Korean face 200장 (282 데이터셋에서 랜덤 샘플링, seed=42)

## 디렉토리 구조

```
benchmark/
├── test_images/          ← prepare_test_set.py 실행 후 생성
├── results/
│   ├── psp/              ← PSP 출력
│   ├── e4e/              ← E4E 출력
│   ├── ours/             ← 우리 모델 (harmonized)
│   └── ours_generated/   ← 우리 모델 (raw StyleGAN2)
├── weights/              ← pretrained weights 여기에 넣기
│   ├── psp_ffhq_encode.pt
│   └── e4e_ffhq_encode.pt
├── metrics.json          ← 최종 결과
├── run_all.sh            ← 전체 파이프라인 한번에 실행
└── watch_training.sh     ← 학습 완료시 자동 실행
```

## Pretrained Weights 다운로드

```bash
mkdir -p benchmark/weights

# PSP FFHQ encode
gdown 1bMTNWkh5LArlaWSc_wa8VKyq2V42T2z0 -O benchmark/weights/psp_ffhq_encode.pt

# E4E FFHQ encode (백그라운드 다운로드 이미 시작됨)
gdown 1cUv_reLE6k3604or78EranS7XzuVMWeO -O benchmark/weights/e4e_ffhq_encode.pt
```

## 실행 방법

### 자동 (학습 완료 후 자동 실행)
```bash
nohup bash benchmark/watch_training.sh > benchmark/watch.log 2>&1 &
echo "Watcher PID: $!"
```

### 수동 (지금 당장 실행)
```bash
bash benchmark/run_all.sh
```

### 개별 실행
```bash
PYTHON=/home/jungbug/miniconda3/envs/torch/bin/python

# test set 준비
$PYTHON benchmark/scripts/prepare_test_set.py

# 각 모델 추론
$PYTHON benchmark/scripts/run_psp.py
$PYTHON benchmark/scripts/run_e4e.py
$PYTHON benchmark/scripts/run_ours.py

# 메트릭 계산
$PYTHON benchmark/scripts/compute_metrics.py
```

## 결과 해석 (KCC 논문용)

- **LPIPS** (Perceptual): 낮을수록 좋음. 사람이 느끼는 품질 차이 반영.
- **PSNR**: 높을수록 좋음. pixel-level 정확도.
- **SSIM**: 높을수록 좋음. 구조적 유사도.

**논문 포지셔닝:** PSP/E4E는 FFHQ(서양인) 학습 모델을 한국인 얼굴에 그대로 적용.  
우리 모델은 한국인 얼굴 fine-tuning → domain adaptation 효과 수치로 입증.
