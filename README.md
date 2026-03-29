# SF-GAN: Semantic-Aware Face Inversion

얼굴 이미지를 시멘틱 region별 독립 feature branch로 인코딩하고, StyleGAN2를 통해 재구성하는 GAN Inversion 프레임워크.
핵심 목표는 두 사람 이상의 얼굴에서 특정 부위(눈, 코, 입 등)를 정밀하게 교환(swap)하는 것.

---

## 핵심 아이디어

기존 GAN Inversion은 W+ 공간에서 모든 얼굴 속성이 혼재(entangled)되어, 눈을 바꾸면 코와 피부까지 함께 변형되는 문제가 있다.

본 연구는 `feature × mask` 연산으로 각 region을 **수학적으로 완전히 분리**하고, region마다 독립된 mapper가 W+에 기여하도록 설계한다.

```
final W+ = mean_W + W+_eye + W+_nose + W+_mouth + W+_skin + ...
```

→ `W+_eye`만 교체하면 다른 region의 W+ 기여분은 **전혀 영향 없음**.

---

## 파이프라인

```
입력 이미지  [B, 3, 256, 256]
    │
    ├──→ BiSeNet (frozen) ──────────────────→ 9개 region masks
    │
    └──→ ResNet34 Encoder (학습) ──→ [F1, F2, F3, F4]  (multi-scale)
                │
          feature × mask  (region별)
                │
          9개 Multi-Scale Region Branch (학습)
                │
          9개 Per-Region W+ Mapper (학습)  ← 핵심
                │
          final W+ = mean_W + Σ W+_region_i
                │
          StyleGAN2 Generator (frozen) → generated
                │
          Seg Mask Blending  (얼굴=generated, 배경=원본)
                │
          HarmonizationNet (학습) → 최종 출력
```

### Region 정의 (BiSeNet 19-class → 9 region)

| Region | BiSeNet 클래스 |
|--------|---------------|
| skin | 1 |
| brow | 2, 3 |
| eye | 4, 5, 6 |
| nose | 10 |
| mouth | 11, 12, 13 |
| hair | 17 |
| ear | 7, 8 |
| neck | 14 |
| background | 0, 9, 15, 16, 18 |

---

## 디렉토리 구조

```
capstone/
├── config.py               # 공통 하이퍼파라미터 및 경로
├── train.py                # 루트 모델 학습 (noise pathway 방식)
├── train_frozen.py         # StyleGAN2 완전 freeze 학습
├── inference.py            # swap / composeN 추론
├── losses.py               # L1 + Perceptual + GAN + R1
│
├── models/                 # V1 (noise pathway)
│   ├── full_model.py       # FaceBranchGenerator
│   ├── encoder.py          # ResNet34 Multi-Scale Encoder
│   ├── branches.py         # Multi-Scale Region Branches
│   ├── decoder.py          # NoiseDecoder (→ 13개 noise tensor)
│   ├── parser.py           # BiSeNet FaceParser (frozen)
│   └── stylegan_wrapper.py # StyleGAN2 Generator / Discriminator
│
├── region_inversion/       # V2 (W+ 합산 방식, 권장)
│   ├── config.py
│   ├── losses.py
│   ├── train.py            # FFHQ 학습
│   ├── train_korean.py     # 한국인 얼굴 데이터셋 추가학습
│   └── models/
│       ├── full_model.py   # RegionInversionModel
│       ├── region_mapper.py# Per-Region W+ Mapper
│       ├── blend_net.py    # Seg mask blending
│       └── harmonizer.py   # HarmonizationNet
│
├── v2/                     # V3 (CAM + Face Icon)
│   ├── config.py
│   ├── train.py
│   └── models/
│       ├── full_model_v2.py # SFGANv2
│       ├── cam.py           # Cross-Attention Modulation
│       ├── face_icon.py     # Face Icon Branch
│       └── recoloring.py    # RecoloringNet
│
├── data/
│   └── dataset.py          # FFHQDataset (png/jpg 재귀 탐색)
└── utils/
```

---

## 설치

### 1. 외부 레포 클론

```bash
# 프로젝트 루트에서 실행
git clone https://github.com/zllrunning/face-parsing.PyTorch
git clone https://github.com/rosinality/stylegan2-pytorch
```

### 2. Pretrained weight 다운로드

```bash
pip install gdown

# BiSeNet (CelebAMask-HQ pretrained)
gdown "https://drive.google.com/uc?id=154JgKpcrhhBpBkIVBEOzp7v4fVp7pCO5" \
      -O bisenet.pth

# StyleGAN2 FFHQ 256×256
gdown "https://drive.google.com/uc?id=1PQoutRipjonzmCL8dx-bDnpCNaIzFf3E" \
      -O stylegan2-ffhq-256.pt
```

### 3. 패키지 설치

```bash
pip install torch torchvision pillow ninja
```

---

## 학습

### FFHQ 기반 초기 학습 (region_inversion V2)

```bash
cd region_inversion
PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 python train.py
```

### 한국인 얼굴 데이터셋 추가학습

```bash
cd region_inversion
PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 python train_korean.py \
    --resume checkpoints_v2_glasses/ckpt_epoch0050.pth
```

주요 인자:

| 인자 | 기본값 | 설명 |
|------|--------|------|
| `--resume` | `checkpoints_v2_glasses/ckpt_epoch0050.pth` | 이어서 학습할 체크포인트 |
| `--data_root` | 282 발화 이미지 경로 | 학습 데이터 루트 |
| `--n_epochs` | 50 | 추가 학습 에포크 수 |
| `--batch_size` | config 값 (8) | 배치 크기 |

---

## 추론

### 두 사람 간 region swap

```bash
python inference.py --ckpt checkpoints/ckpt_epoch0100.pth \
    swap2 \
    --img_a data/test/a.jpg \
    --img_b data/test/b.jpg \
    --swap eye nose \
    --out   samples/result.png
```

출력 순서: `[원본A | 원본B | A몸통+B의eye,nose | B몸통+A의eye,nose]`

### N명 합성

```bash
# A 얼굴에 B의 눈, C의 입 합성
python inference.py --ckpt checkpoints/ckpt_epoch0100.pth \
    composeN \
    --base   data/test/a.jpg \
    --donors eye:data/test/b.jpg mouth:data/test/c.jpg \
    --out    samples/composed.png
```

---

## 기존 방법과 비교

| 항목 | InterFaceGAN | StyleSpace | E4S | **본 연구** |
|------|-------------|------------|-----|-------------|
| 편집 단위 | W 방향 벡터 | Style channel | Style code per region | **W+ per region** |
| 분리 방식 | 통계적 (SVM) | 통계적 (channel) | 구조적 (region) | **물리적 (mask ⊙)** |
| Entanglement | 심각 | 부분적 | 낮음 | **없음 (수학적 보장)** |
| 두 사람 교환 | 불가능 | 불가능 | 가능 | **가능** |
| Generator 수정 | 불필요 | 불필요 | 필요 | **불필요 (frozen)** |

---

## 외부 의존성

- [face-parsing.PyTorch](https://github.com/zllrunning/face-parsing.PyTorch) — BiSeNet face parser
- [stylegan2-pytorch](https://github.com/rosinality/stylegan2-pytorch) — rosinality StyleGAN2
