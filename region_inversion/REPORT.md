# Region-Decomposed Face Inversion via Per-Region W+ Mapping

## 1. 연구 배경 및 문제 정의

### 1-1. 기존 GAN Inversion 방식의 한계

기존 GAN 기반 얼굴 편집은 W+ latent space에서 방향 벡터를 더하거나 빼는 방식으로 이루어진다.

```
입력 이미지 → Encoder → W+ → W+ + Δw → StyleGAN2 → 편집된 이미지
```

이 방식의 근본적 문제는 **Latent Space Entanglement**(잠재 공간 얽힘)이다. W+ 공간에는 얼굴의 모든 속성(눈, 코, 입, 피부, 나이 등)이 혼재되어 인코딩되어 있어, 하나의 속성을 변경하면 다른 속성도 함께 변형된다.

예를 들어:
- 눈 모양을 바꾸려 하면 → 피부색, 얼굴형이 함께 변형
- 코 높이를 조정하면 → 입 모양, 얼굴 윤곽이 영향을 받음
- 특정 속성만 독립적으로 제어하는 것이 불가능

### 1-2. 두 사람 간 특징 교환의 어려움

기존 방법으로는 "A의 얼굴에 B의 눈을 이식"하는 것이 매우 어렵다. W+ 벡터 전체가 하나의 얽힌 표현이므로, 특정 부위의 정보만을 분리하여 교환할 수 없다.

### 1-3. 배경 복원 문제

StyleGAN2는 FFHQ(정렬된 얼굴 크롭)로 학습되어 배경 표현 능력이 부족하다. Inversion 모델이 전체 이미지를 생성하려 하면 배경이 흐릿하거나 부자연스럽게 생성된다.

---

## 2. 핵심 아이디어

### 2-1. 시멘틱 마스크 기반 Feature 분리

얼굴 이미지를 시멘틱 영역(눈, 코, 입 등)별로 물리적으로 분리하여, 각 영역이 W+ 공간에 독립적으로 기여하도록 설계한다.

핵심 연산: **Feature Map × Region Mask**
```
F_eye = Feature_Map ⊙ Mask_eye    (눈 영역 외 feature를 수학적으로 0)
F_nose = Feature_Map ⊙ Mask_nose  (코 영역 외 feature를 수학적으로 0)
```

이 연산은 통계적 근사가 아닌 **수학적으로 완전한 분리**를 보장한다.

### 2-2. Per-Region W+ Mapping

각 region의 분리된 feature를 독립된 mapper가 W+ 기여분으로 변환한다. 최종 W+는 각 region의 기여분을 합산하여 구성된다.

```
final W+ = mean_W + W+_eye + W+_nose + W+_mouth + W+_skin + ...
```

이 구조에서 W+_eye를 다른 사람의 것으로 교체하면 눈만 변경되고, 나머지 region의 기여분에는 전혀 영향이 없다.

### 2-3. Segmentation-Guided Blending

StyleGAN2가 생성한 이미지에서 얼굴 영역만 사용하고, 배경은 원본 이미지에서 가져온다. BiSeNet의 segmentation mask를 이용하여 얼굴/배경 영역을 구분하고, Gaussian blur로 경계를 부드럽게 처리한다. 최종적으로 HarmonizationNet이 경계 부근의 색감/조명 차이를 보정한다.

---

## 3. 전체 모델 구조

### 3-0. 전체 파이프라인 개요

```
입력 이미지 [B, 3, 256, 256]
    │
    ├──→ BiSeNet (frozen) ──→ 9개 region masks
    │
    └──→ ResNet34 Encoder (학습) ──→ 4개 scale feature maps
                │
          feature × mask (region별)
                │
          9개 Multi-Scale Region Branch (학습)
                │
          9개 Per-Region W+ Mapper (학습)
                │
          final W+ = mean_W + Σ W+_region_i
                │
          StyleGAN2 Generator (frozen) → generated
                │
          Seg Mask Blending (얼굴=generated, 배경=원본)
                │
          HarmonizationNet (학습) → 최종 출력
```

### 3-1. BiSeNet Face Parser (Frozen)

사전학습된 BiSeNet(CelebAMask-HQ)을 사용하여 입력 이미지를 픽셀 단위로 시멘틱 영역으로 분류한다. 19개 클래스를 9개 region으로 그룹화한다.

| Region | BiSeNet 클래스 ID | 설명 |
|--------|------------------|------|
| skin | 1 | 피부 |
| brow | 2, 3 | 왼쪽/오른쪽 눈썹 |
| eye | 4, 5 | 왼쪽/오른쪽 눈 |
| nose | 10 | 코 |
| mouth | 11, 12, 13 | 입, 윗입술, 아랫입술 |
| hair | 17 | 머리카락 |
| ear | 7, 8 | 왼쪽/오른쪽 귀 |
| neck | 14 | 목 |
| background | 0, 6, 9, 15, 16, 18 | 배경, 안경, 귀걸이, 목걸이, 옷, 모자 |

각 region에 대해 binary mask `[B, 1, 256, 256]`을 생성한다. BiSeNet은 완전히 frozen 상태로, 학습 중 파라미터가 변경되지 않는다.

### 3-2. ResNet34 Multi-Scale Encoder (학습)

ImageNet pretrained ResNet34를 backbone으로 사용하며, layer1~layer4의 feature map을 모두 추출한다.

```
입력 [B, 3, 256, 256]
  → stem (conv1 + bn + relu + maxpool)
  → layer1 → F1 [B,  64, 64, 64]   ← 고해상도, 세밀한 텍스처 정보
  → layer2 → F2 [B, 128, 32, 32]   ← 중간 해상도
  → layer3 → F3 [B, 256, 16, 16]   ← 구조적 정보
  → layer4 → F4 [B, 512,  8,  8]   ← 저해상도, 전체 구조/의미 정보
```

4개 scale의 feature를 모두 사용하는 이유:
- **고해상도 feature (F1)**: 눈동자 색, 피부 텍스처 등 세밀한 디테일
- **저해상도 feature (F4)**: 얼굴 전체 구조, 포즈, 표정 등 글로벌 정보
- 단일 scale만 사용하면 세밀한 텍스처 또는 전체 구조 중 하나를 잃게 됨

### 3-3. Multi-Scale Region Branch (학습)

9개 region마다 독립된 branch가 존재하며, 각 branch는 4개 scale의 feature를 점진적으로 합친다.

**단일 branch의 내부 구조 (예: eye branch):**

```
F1 × mask_eye (64×64에서 mask 적용)
  → ConvBlock(64ch → 64ch)
      Conv3×3 + BN + ReLU + Conv3×3 + BN + ReLU
  → bilinear downsample (32×32)
  → concat with F2 × mask_eye → [B, 64+128=192, 32, 32]
  → ConvBlock(192ch → 64ch)
  → bilinear downsample (16×16)
  → concat with F3 × mask_eye → [B, 64+256=320, 16, 16]
  → ConvBlock(320ch → 64ch)
  → bilinear downsample (8×8)
  → concat with F4 × mask_eye → [B, 64+512=576, 8, 8]
  → ConvBlock(576ch → 64ch)
  → output [B, 64, 8, 8]
```

**mask 적용의 의미:**

각 scale에서 `feature × mask` 연산을 수행한다. mask의 값이 0인 픽셀의 feature는 정확히 0이 되므로, 해당 region 외의 정보가 **수학적으로 완전히 제거**된다. 이는 통계적 방법(PCA, 방향 벡터 등)과 달리 완벽한 분리를 보장한다.

**점진적 fusion의 장점:**

고해상도에서 시작하여 저해상도 feature를 점진적으로 합치므로, 각 branch는 세밀한 텍스처부터 전체 구조까지 해당 region의 완전한 정보를 가진다. 단일 scale feature만 사용하는 것 대비 재구성 품질이 향상된다.

### 3-4. Per-Region W+ Mapper (학습)

**이 모듈이 본 연구의 핵심 기여이다.**

9개 region마다 독립된 mapper가 자신의 branch feature를 W+ 기여분으로 변환한다.

**단일 mapper 구조:**
```
branch output [B, 64, 8, 8]
  → Conv2d(64 → 128) + BN + ReLU
  → AdaptiveAvgPool2d(1) → [B, 128]
  → FC(128 → 256) + LeakyReLU(0.2)
  → FC(256 → 14×512 = 7168)
  → reshape → W+_region [B, 14, 512]
```

**최종 W+ 합성:**
```
total_W+ = W+_skin + W+_brow + W+_eye + W+_nose + W+_mouth
         + W+_hair + W+_ear + W+_neck + W+_background

final_W+ = mean_W + total_W+
```

여기서 `mean_W`는 StyleGAN2의 평균 latent vector로, 학습되지 않는 고정 값이다. 모델이 학습하는 것은 mean_W 대비 **얼마나 벗어나야 하는지(delta)**를 각 region별로 예측하는 것이다.

**Per-Region Mapper가 독립적이어야 하는 이유:**

모든 branch를 concat한 후 하나의 mapper로 처리하면, mapper 내부에서 region 정보가 다시 섞인다. 독립된 mapper를 사용하면 각 region의 W+ 기여분이 완전히 분리되어, swap 시 해당 부위만 변경되고 다른 부위에는 영향이 없다.

```
[concat mapper — 문제]
eye + nose + mouth → 하나의 Mapper → W+ (내부에서 섞임)
→ eye 교체 시 nose, mouth도 영향 받음

[per-region mapper — 해결]
eye  → Mapper_eye  → W+_eye   (독립)
nose → Mapper_nose → W+_nose  (독립)
mouth→ Mapper_mouth→ W+_mouth (독립)
→ eye 교체 시 nose, mouth 전혀 영향 없음
```

### 3-5. StyleGAN2 Generator (Frozen)

FFHQ pretrained StyleGAN2를 사용하며, 완전히 frozen 상태이다. Generator 자체를 수정하지 않으므로, StyleGAN2의 강력한 이미지 생성 능력(image prior)을 그대로 활용할 수 있다.

```
final_W+ [B, 14, 512]
  → StyleGAN2 synthesis network
  → generated image [B, 3, 256, 256]  range [-1, 1]
```

W+ 공간의 14개 style vector는 StyleGAN2의 각 해상도 레이어를 제어한다:
- **style 0~2 (coarse)**: 4×4 ~ 8×8 — 얼굴 전체 구조, 포즈
- **style 3~6 (medium)**: 16×16 ~ 32×32 — 얼굴 형태, 눈/코/입 배치
- **style 7~13 (fine)**: 64×64 ~ 256×256 — 텍스처, 피부, 머리카락 디테일

### 3-6. Segmentation-Guided Blending (학습 X)

StyleGAN2가 생성한 이미지는 배경 품질이 낮으므로, BiSeNet의 segmentation mask를 이용하여 얼굴 영역만 generated에서 가져오고 배경은 원본을 유지한다.

**학습 시 (자기 재구성):**
```
face_mask = 1 - background_mask   (배경 제외 모든 region의 합)
face_mask = GaussianBlur(face_mask, kernel=21, sigma=5)  (경계 부드럽게)

blended = original × (1 - face_mask) + generated × face_mask
```

**Swap 시 (예: A에 B의 코를 이식):**
```
swap_mask = A의 얼굴 전체 mask ∪ B의 nose mask 위치
swap_mask = GaussianBlur(swap_mask)

blended = original_A × (1 - swap_mask) + generated × swap_mask
```

두 사람의 코 위치와 크기가 다를 수 있으므로, **합집합**을 사용하여 양쪽 모두를 커버한다.

Gaussian blur를 적용하는 이유:
- Binary mask의 경계가 딱딱하면 합성 결과에 눈에 띄는 경계선이 생김
- Blur로 경계를 부드럽게 하여 자연스러운 전환을 만듦

### 3-7. HarmonizationNet (학습)

Segmentation mask 기반 blending 후에도 생성된 얼굴과 원본 배경 사이에 **색감, 조명, 텍스처 차이**로 인한 이질감이 남을 수 있다. HarmonizationNet은 이를 보정한다.

**구조:**
```
입력: blended(3ch) + face_mask(1ch) = 4ch
  → Conv 4→32 (kernel=7) + InstanceNorm + ReLU     [256×256]
  → Conv 32→64 (stride=2) + InstanceNorm + ReLU    [128×128]
  → Conv 64→128 (stride=2) + InstanceNorm + ReLU   [64×64]
  → ResBlock × 4                                    [64×64]
      각 ResBlock: Conv→IN→ReLU→Conv→IN + skip connection
  → Upsample + Conv 128→64 + InstanceNorm + ReLU   [128×128]
  → Upsample + Conv 64→32 + InstanceNorm + ReLU    [256×256]
  → Conv 32→3 (kernel=7) + Tanh                     [256×256]
  → residual [B, 3, 256, 256]

harmonized = blended + residual × 0.1
```

설계 결정:
- **잔차 학습 (residual learning)**: 대부분의 픽셀은 그대로 두고, 이질감이 있는 부분만 수정. `residual × 0.1`로 변화량을 제한하여 과도한 수정 방지
- **InstanceNorm 사용**: 조명/색감 정규화에 효과적 (style transfer 분야에서 검증)
- **mask를 입력으로 제공**: 경계 부근에 집중하여 보정해야 하므로, 어디가 경계인지 네트워크에 알려줌

---

## 4. 학습 전략

### 4-1. 학습/고정 파라미터

| 컴포넌트 | 파라미터 수 | 상태 | 역할 |
|----------|-----------|------|------|
| BiSeNet | ~13.4M | Frozen | 얼굴 영역 파싱 |
| StyleGAN2 Generator | ~24.7M | Frozen | W+로부터 이미지 생성 |
| ResNet34 Encoder | ~21.3M | **학습** | Multi-scale feature 추출 |
| 9× Region Branch | ~13.5M | **학습** | Region별 feature 분리 및 처리 |
| 9× Per-Region Mapper | ~9.5M | **학습** | Region별 W+ 기여분 생성 |
| HarmonizationNet | ~1.1M | **학습** | 경계 색감/조명 보정 |
| Discriminator | ~2.1M | **학습** | 생성 이미지 사실성 판별 |
| **합계** | | 학습 47.5M / 고정 38.1M | |

### 4-2. 손실 함수 (Loss Functions)

#### Generator Loss

```
L_total = L_gen_recon + L_harm_recon + L_adv
```

**(1) Generated Reconstruction Loss (`L_gen_recon`)**
```
L_gen_recon = λ_L1 × |generated - original|₁ + λ_percep × |VGG(generated) - VGG(original)|₁
```
- StyleGAN2의 raw 출력이 원본과 유사하도록 강제
- generated에 직접 loss를 걸어 StyleGAN2 출력 품질을 보장
- λ_L1 = 10.0, λ_percep = 5.0

**(2) Harmonized Reconstruction Loss (`L_harm_recon`)**
```
L_harm_recon = λ_L1 × |harmonized - original|₁ + λ_percep × |VGG(harmonized) - VGG(original)|₁
```
- 최종 출력(harmonized)도 원본과 유사하도록 강제
- HarmonizationNet이 blending 결과를 개선하도록 유도

**(3) Adversarial Loss (`L_adv`)**
```
L_adv = λ_adv × softplus(-D(harmonized))
```
- Non-saturating GAN loss (StyleGAN2 표준)
- harmonized 이미지가 사실적으로 보이도록 유도
- λ_adv = 1.0

#### Discriminator Loss

```
L_D = softplus(D(harmonized)) + softplus(-D(original))
```

16 step마다 R1 gradient penalty를 적용하여 Discriminator 학습을 안정화:
```
L_R1 = (γ/2) × |∇D(real)|² × d_reg_every
```
- γ = 10.0, d_reg_every = 16

#### Perceptual Loss 상세

VGG16의 relu2_2 (layer index 10)까지의 feature를 사용한다.

```python
# 이미지를 [-1,1] → [0,1] → ImageNet 정규화
pred_norm = (pred * 0.5 + 0.5 - mean) / std
target_norm = (target * 0.5 + 0.5 - mean) / std

L_percep = |VGG_relu2_2(pred_norm) - VGG_relu2_2(target_norm)|₁
```

VGG feature 공간에서의 L1 거리를 사용하며, 픽셀 단위 L1보다 인간의 지각적 유사도와 더 높은 상관관계를 가진다.

### 4-3. 학습 하이퍼파라미터

| 파라미터 | 값 | 설명 |
|----------|------|------|
| Learning Rate | 2e-4 | Generator, Discriminator 동일 |
| Optimizer | Adam | β₁=0.0, β₂=0.99 (StyleGAN2 권장) |
| Batch Size | 4 | GPU 메모리 제약 |
| Image Size | 256×256 | |
| Epochs | 100 | |
| λ_L1 | 10.0 | L1 reconstruction weight |
| λ_percep | 5.0 | Perceptual loss weight |
| λ_adv | 1.0 | Adversarial loss weight |
| R1 γ | 10.0 | R1 penalty strength |
| d_reg_every | 16 | R1 적용 주기 |

---

## 5. 추론: 두 사람 간 특징 교환 (Feature Swap)

### 5-1. 기본 흐름

```
사람 A 이미지 → Encode → region_w_plus_A
  {eye: W+_A_eye, nose: W+_A_nose, mouth: W+_A_mouth, skin: W+_A_skin, ...}

사람 B 이미지 → Encode → region_w_plus_B
  {eye: W+_B_eye, nose: W+_B_nose, mouth: W+_B_mouth, skin: W+_B_skin, ...}
```

### 5-2. 코 교환 예시

A의 얼굴에 B의 코를 이식:

```
total_W+ = W+_A_eye + W+_B_nose + W+_A_mouth + W+_A_skin + ...
                      ↑ B에서 교체

final_W+ = mean_W + total_W+

→ StyleGAN2 → generated (A인데 B의 코를 가진 얼굴)

→ swap_mask = A 얼굴 전체 ∪ B의 nose 위치
→ blended = original_A × (1 - swap_mask) + generated × swap_mask
→ HarmonizationNet → 최종 결과
```

### 5-3. N명 합성

여러 사람에서 각 부위를 가져올 수도 있다:

```
A 얼굴 + B의 눈 + C의 입:

total_W+ = W+_B_eye + W+_A_nose + W+_C_mouth + W+_A_skin + ...
```

### 5-4. 독립적 교환이 보장되는 이유

Per-Region Mapper가 독립적이므로:
- W+_eye를 교체해도 W+_nose, W+_mouth 등 다른 기여분은 변하지 않음
- 각 region의 W+ 기여분은 다른 region의 feature에 의존하지 않음
- 이는 기존 W+ 조작 방식(InterFaceGAN, StyleSpace 등)에서 불가능했던 완전한 disentanglement를 제공

---

## 6. 배경 보존 메커니즘

### 6-1. 문제

StyleGAN2는 FFHQ(정렬된 얼굴 크롭)로 학습되어 배경 생성 능력이 부족하다. W+ 공간의 표현 용량 대부분이 얼굴에 할당되어 있으며, 배경은 다양성이 극도로 높아 하나의 W+ 벡터로 표현하기 어렵다.

### 6-2. 해결: Segmentation Mask 기반 합성

StyleGAN2에게 배경까지 잘 만들라고 요구하는 대신, 배경은 원본에서 가져온다.

```
BiSeNet → background_mask
face_mask = 1 - background_mask
face_mask = GaussianBlur(face_mask)  (경계 부드럽게)

최종 = 원본 × (1 - face_mask) + generated × face_mask
     = 배경은 원본 그대로 + 얼굴은 생성 결과
```

### 6-3. Swap 시 마스크 합성

두 사람 간 swap 시에는 두 사람의 segmentation mask를 모두 고려한다:

```
swap_mask = A의 얼굴 전체 mask
          ∪ B의 swap_region mask

이유: A와 B의 눈/코 위치와 크기가 다를 수 있으므로,
     양쪽 위치를 모두 포함하는 합집합을 사용
```

### 6-4. HarmonizationNet의 역할

Mask 기반 alpha blending만으로는 경계 부근에서 색감, 조명 차이로 이질감이 발생할 수 있다. HarmonizationNet은:

- 잔차 학습(residual learning)으로 경계 부근만 미세하게 보정
- InstanceNorm으로 색감/조명 정규화
- 변화량을 `× 0.1`로 제한하여 과도한 수정 방지

---

## 7. 기존 방법과의 비교

| 항목 | InterFaceGAN | StyleSpace | E4S | **본 연구** |
|------|-------------|------------|-----|-------------|
| 편집 단위 | W 방향 벡터 | Style channel | Style code per region | **W+ per region** |
| 분리 방식 | 통계적 (SVM) | 통계적 (channel) | 구조적 (region) | **물리적 (mask ⊙)** |
| Entanglement | 심각 | 부분적 | 낮음 | **없음 (수학적 보장)** |
| 두 사람 교환 | 불가능 | 불가능 | 가능 | **가능** |
| Generator 수정 | 불필요 | 불필요 | 필요 | **불필요 (frozen)** |
| 배경 보존 | 해당 없음 | 해당 없음 | Inpainting | **Seg mask blending** |
| 해석 가능성 | 낮음 | 중간 | 높음 | **높음 (branch=부위)** |

---

## 8. 모델 파일 구조

```
region_inversion/
├── config.py                    # 모든 하이퍼파라미터 및 경로 설정
├── losses.py                    # L1, Perceptual, GAN loss, R1 penalty
├── train.py                     # 학습 스크립트
│
└── models/
    ├── encoder.py               # ResNet34 Multi-Scale Encoder
    ├── parser.py                # BiSeNet Face Parser (frozen)
    ├── branches.py              # Multi-Scale Region Branches
    ├── region_mapper.py         # Per-Region W+ Mapper
    ├── stylegan_wrapper.py      # StyleGAN2 Generator/Discriminator (frozen)
    ├── blend_net.py             # Segmentation mask 기반 blending 함수
    ├── harmonizer.py            # HarmonizationNet
    └── full_model.py            # 전체 모델 조립 (RegionInversionModel)
```

---

## 9. 기대 효과 및 의의

1. **완전한 Disentanglement 보장**: mask ⊙ 연산과 독립 mapper로 수학적으로 완전한 region별 분리를 달성
2. **직관적 편집**: 사용자가 바꾸고 싶은 부위(눈, 코, 입...)를 명시적으로 선택 가능
3. **두 사람 간 특징 이식**: 기존 W+ 조작 방법으로는 불가능했던 cross-identity feature transfer 실현
4. **배경 보존**: Segmentation mask 기반 blending으로 배경 품질 저하 없이 얼굴만 편집
5. **Generator 비의존적**: StyleGAN2를 수정하지 않으므로, 다른 pretrained generator에도 적용 가능
6. **확장성**: 더 세밀한 파싱(속눈썹, 눈꺼풀 등)으로 더 정밀한 편집이 가능
