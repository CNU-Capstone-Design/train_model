# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SF-GAN: Semantic-aware face inversion 프로젝트. 얼굴을 9개 semantic region으로 분리해 독립적으로 제어하고, StyleGAN2를 통해 특정 부위(눈, 코, 입 등)를 정밀하게 교환(swap)하는 파이프라인.

**두 가지 버전이 존재:**
- **V1 (루트):** Noise pathway를 통해 semantic 주입 — `train.py`, `models/`, `inference.py`
- **V2 (권장) (`region_inversion/`):** Per-region W+ mapper로 수학적으로 보장된 region 분리 — `region_inversion/train.py`, `region_inversion/models/`

## Setup

```bash
# 외부 repo clone (필수)
git clone https://github.com/zllrunning/face-parsing.PyTorch
git clone https://github.com/rosinality/stylegan2-pytorch

# Pretrained weights를 pretrained/ 디렉토리에 배치
# - pretrained/bisenet.pth          (CelebAMask-HQ BiSeNet)
# - pretrained/stylegan2-ffhq-256.pt (FFHQ 256×256 StyleGAN2)

pip install torch torchvision pillow dlib opencv-python ninja
```

## Commands

```bash
# V1 학습
python train.py

# V2 학습 (권장)
cd region_inversion && python train.py

# V2 Korean face 전이학습 (V2 체크포인트에서 resume)
cd region_inversion && python train_korean.py \
  --ckpt checkpoints_v2/ckpt_epoch0050.pth \
  --data_root /path/to/korean_faces \
  --epochs 50 --lr 2e-4

# V1 추론 - 2명 swap
python inference.py --ckpt checkpoints/ckpt_epoch0100.pth \
  swap2 --img_a a.jpg --img_b b.jpg --swap eye nose --out samples/result.png

# V1 추론 - N명 compose
python inference.py --ckpt checkpoints/ckpt_epoch0100.pth \
  composeN --base a.jpg --donors eye:b.jpg mouth:c.jpg --out samples/composed.png
```

## Architecture

### V1 (Noise Pathway)

1. 입력 이미지 `[B,3,256,256]` → **BiSeNet** (frozen) → 9개 region binary masks
2. 입력 이미지 → **ResNet34 encoder** → multi-scale features `[F1,F2,F3,F4]`
3. feature × mask → **9개 MultiScaleBranch** → `[B,64,8,8]` × 9 → concat `[B,576,8,8]`
4. concat → **NoiseDecoder** → 13개 noise 텐서 (각 레이어 해상도 매칭)
5. **StyleGAN2** (mean W 고정, noise pathway로만 semantic 주입, 뒤 4레이어 fine-tune) → 출력

### V2 (W+ Mapper, 권장)

1~3. V1과 동일 (encoder + region branches)
4. branch feats → **PerRegionWPlusMapper** (9개 독립 FC 매퍼) → `W+_region_i` 각 `[B, n_styles, 512]`
5. `final_W+ = mean_W + Σ(W+_region_i)` — StyleGAN2 완전 동결
6. **Blending:** face=generated, background=original (Gaussian blur 경계)
7. **HarmonizationNet:** naive blend → residual correction (`blend + residual × 0.1`) → harmonized

**V2 출력:** `(harmonized, generated, face_mask, region_w_plus)`

### Region 정의 (BiSeNet 19-class → 9 region)

| Region | BiSeNet IDs |
|--------|-------------|
| skin | [1] |
| brow | [2, 3] |
| eye | [4, 5] (V2: [4,5,6] glasses 포함) |
| nose | [10] |
| mouth | [11, 12, 13] |
| hair | [17] |
| ear | [7, 8] |
| neck | [14] |
| background | [0, 6, 9, 15, 16, 18] |

`config.py` / `region_inversion/config.py`의 `REGIONS` dict에서 관리.

## Key Files

**V1:**
- `config.py` — 하이퍼파라미터, 경로, REGIONS 정의
- `models/full_model.py` — `FaceBranchGenerator`: `forward`, `forward_with_swap`, `forward_compose_n`
- `models/decoder.py` — `NoiseDecoder`: branch concat → 13개 noise 텐서
- `models/stylegan_wrapper.py` — rosinality StyleGAN2를 sys.path로 import, mean_w 버퍼 사용

**V2 (`region_inversion/`):**
- `region_inversion/config.py` — V2 설정 (`stylegan_finetune_layers=0`, `channel_multiplier=1`)
- `region_inversion/models/region_mapper.py` — `PerRegionWPlusMapper`: 9개 독립 FC 매퍼
- `region_inversion/models/blend_net.py` — face/background 마스크 기반 alpha blending
- `region_inversion/models/harmonizer.py` — `HarmonizationNet`: [blend(3ch) + mask(1ch)] → residual

**공통:**
- `models/encoder.py` — ResNet34 multi-scale encoder (4개 스케일 출력)
- `models/branches.py` — `RegionBranches`: 9개 독립 `MultiScaleBranch`
- `models/parser.py` — `FaceParser`: BiSeNet wrapper (frozen, 512×512 내부 처리 후 원본 해상도 복원)
- `losses.py` — `ReconLoss` (L1+Perceptual), `StyleGANLoss` (non-saturating), `r1_penalty`
- `data/dataset.py` — `FFHQDataset`, `AlignedFaceDataset` (dlib 68-point landmark 정렬)

## V1 vs V2 핵심 차이

| | V1 (Noise) | V2 (W+ Mapper) |
|--|-----------|----------------|
| Semantic 주입 경로 | Noise pathway | W+ 공간 직접 |
| Region 분리 보장 | 통계적 | 수학적 (guaranteed) |
| StyleGAN2 | 뒤 4레이어 fine-tune | 완전 동결 |
| 출력 후처리 | 없음 | Blending + HarmonizationNet |

## External Dependencies

프로젝트 루트에 clone 필요 (sys.path로 import):
- `face-parsing.PyTorch/` — BiSeNet (`models/parser.py`, `region_inversion/models/parser.py`)
- `stylegan2-pytorch/` — rosinality StyleGAN2 (`models/stylegan_wrapper.py`)

데이터: FFHQ 이미지 (png/jpg), `config.py`의 `data_root` 경로.

## Design Notes

- Region swap은 `branch_feats` dict의 region key를 교체하는 방식 — 물리적 mask 분리로 disentanglement 보장
- BiSeNet 입력은 ImageNet normalization 필요 (parser.py 내부에서 처리)
- StyleGAN2 입력 이미지 범위: `[-1, 1]`, DataLoader normalize도 동일
- `IDEA.md`/`IDEA_v2.md`에 연구 방향(E4S, IA-FaceS 통합) 문서화
- `reference/` 디렉토리에 참고 논문(IA-FaceS repo) 및 발표자료 포함
