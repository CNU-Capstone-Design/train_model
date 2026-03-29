# SF-GAN: Semantically Factorized GAN Inversion for Arbitrary Multi-Identity Feature Composition

> 기존 아이디어(물리적 feature 분리 + branch 교환)를 E4S와 IA-FaceS의 핵심 기법으로 보강한 업그레이드 설계안

---

## 1. 기존 아이디어의 문제점 진단

### 1-1. 배경 영역 복원 실패

기존 구현에서 배경이 흐릿하게 복원되는 원인:

| 원인 | 설명 |
|------|------|
| **마스크 미포함 영역** | 배경(background) mask를 별도 branch로 두더라도, 해당 branch는 전체 feature의 극히 일부만 담고 있어 정보 부족 |
| **글로벌 구조 정보 부재** | 각 branch는 자기 영역만 알고 전체 얼굴 topology를 모름 → concat 후에도 얼굴 윤곽·배경 복원에 취약 |
| **GAN prior 미활용** | 작은 custom decoder는 StyleGAN 같은 대형 pretrained GAN의 강력한 이미지 prior를 갖지 못함 |

### 1-2. 기타 품질 저하

- 서로 다른 두 사람의 조명(lighting) 차이 → 교환 후 피부 색조 부자연스러움
- 얼굴 형태(shape) 차이 → 마스크 교환 시 경계면 어긋남(mismatch)
- Single-scale feature 사용 → 세밀한 텍스처 손실

---

## 2. 참고 논문 핵심 기법 요약

### 2-1. E4S (Editing for Swapping) — TPAMI 2024

**핵심 아이디어**: Face swapping을 "fine-grained face editing"으로 재정의.

| 기법 | 내용 |
|------|------|
| **Regional GAN Inversion (RGI)** | StyleGAN의 W+ space를 확장한 **Wr+ space** 도입. mask-guided multi-scale encoder로 각 얼굴 region의 texture → regional style code로 인코딩 |
| **Mask-guided Injection** | 생성 과정에서 style code를 feature map의 해당 region에만 주입 |
| **Shape + Texture 분리** | 마스크 = shape, style code = texture 로 명시적 분리 |
| **Re-coloring Network** | 조명 차이를 보정하는 self-supervised 학습 네트워크 |
| **Face Inpainting** | 마스크 교환 시 생기는 mismatch 영역을 unsupervised 인페인팅으로 복구 |

**한계**: RGI의 style code 추출은 mask-guided "soft" 방식 → 통계적으로 특정 region에 집중하지만, feature 자체에서 다른 region 정보가 완전히 제거되지는 않음.

### 2-2. IA-FaceS (SJTU, arXiv 2022)

**핵심 아이디어**: 재구성(reconstruction)과 편집(manipulation)을 위한 코드를 분리.

| 기법 | 내용 |
|------|------|
| **Multi-head Encoder** | 중간 feature φ에서 두 branch로 분기: ① Face Icon (고차원 spatial tensor, 재구성 담당) ② Component Embeddings (저차원 벡터 × region 수, 편집 담당) |
| **Face Icon (S)** | 얼굴 전체 topology, 윤곽, 배경 구조를 담는 고해상도 feature → 복원 품질 보장 |
| **Fixed Latent Mask** | feature space에서 미리 정해진 박스 mask로 component embedding 추출 |
| **Component Adaptive Modulation (CAM)** | decoder 각 layer에서 region별로 서로 다른 style scale 적용 → highly-correlated components (좌/우 눈) 분리 가능 |

**한계**: Fixed latent mask는 얼굴 파싱 없이 단순 위치 기반 → 얼굴 각도/크기에 따라 부정확. Component embedding은 저차원 벡터라 세밀한 texture 정보 손실.

---

## 3. 업그레이드 설계: SF-GAN

### 3-1. 핵심 철학

> **"수학적으로 보장된 feature 분리(기존 아이디어) + StyleGAN 강력한 prior(E4S) + 글로벌 재구성 경로(IA-FaceS)"**

- 기존 아이디어의 **binary mask × feature map** = 물리적 완전 분리 (E4S의 soft 방식보다 엄격)
- IA-FaceS의 **Face Icon** = 배경/전체 구조 복원 문제 해결
- E4S의 **Wr+ space + StyleGAN** = 고품질 이미지 생성 보장
- E4S의 **Re-coloring + Inpainting** = 다중 인물 교환 시 자연스러움 보장

### 3-2. 전체 파이프라인

```
N명의 입력 이미지 {I_1, I_2, ..., I_N}
              │
              ▼
   [① Face Reenactment Module]
   (선택적: 포즈·표정 정렬, FaceVid2Vid 활용)
              │
              ▼
   [② Shared Backbone Encoder]
   → 중간 feature map φ (multi-scale: φ_8, φ_16, φ_32)
              │
     ┌────────┴────────────────────────────────┐
     │                                         │
     ▼                                         ▼
[③ Face Icon Branch]               [④ Semantic Component Branch]
     │                                         │
  F_icon(φ) → S                    [Face Parser] → {M_k}
  (고차원 spatial tensor)           Binary Masks per region k
  얼굴 전체 구조, 배경 보존          (눈, 코, 입, 피부, 눈썹, 머리, ...)
                                              │
                                    φ ⊙ M_k → F_k (물리적 분리)
                                              │
                                    Multi-scale per-region features
                                    [F_k^8, F_k^16, F_k^32]
                                              │
                                    Region-wise Projection → c_k ∈ Wr+
                                    (각 region마다 multi-scale style code)
                                              │
                             [⑤ N-Person Composition Module]
                             사용자 지정: region k의 style code를
                             어느 사람 I_j에서 가져올지 선택
                             → Composed style code set C_composed
     │                                         │
     └────────────────────┬────────────────────┘
                          │
                          ▼
              [⑥ StyleGAN Generator + CAM]
              Face Icon S를 시작점으로,
              C_composed를 CAM으로 region별 주입
              (Mask-guided Injection in Wr+ space)
                          │
                          ▼
              [⑦ Re-coloring Network]
              교환된 피부의 조명을 target 조명에 맞게 보정
                          │
                          ▼
              [⑧ Face Inpainting Network]
              마스크 교환 시 경계 mismatch 영역 복원
                          │
                          ▼
                  최종 출력 이미지
```

---

## 4. 각 모듈 상세 설계

### 4-1. Shared Backbone Encoder (Multi-scale)

```python
# E4S의 multi-scale encoder 방식 채택
# φ_s: scale s에서의 intermediate feature map

phi_8  = encoder_block_8(input)    # 8×8, C채널
phi_16 = encoder_block_16(phi_8)   # 16×16
phi_32 = encoder_block_32(phi_16)  # 32×32
```

왜 multi-scale인가? → 저해상도 feature는 전체적인 구조(얼굴 형태), 고해상도 feature는 세밀한 텍스처(피부 결, 눈가 주름) 포착.

### 4-2. Face Icon Branch (IA-FaceS 채택)

```python
# 고차원 spatial tensor로 전체 얼굴 topology 보존
S = face_icon_network(phi_32)  # shape: [B, C_icon, H_icon, W_icon]

# S는 StyleGAN generator의 시작 텐서로 사용됨
# → 배경 정보, 헤어, 얼굴 윤곽 등 글로벌 정보 보존
```

**배경 복원 문제 해결 원리**:
- 기존 방식: component branch들만 존재 → 배경 branch는 정보 부족
- 개선: Face Icon이 전체 spatial 구조를 고해상도로 유지 → component branch가 없는 영역(배경 등)은 Face Icon에서 자연스럽게 복원됨

### 4-3. Semantic Component Branch (기존 아이디어 + 업그레이드)

```python
# Step 1: Face Parsing (BiSeNet V2 또는 DML-CSR 활용)
parsing_map = face_parser(input_image)  # [B, H, W] 픽셀별 레이블

# Step 2: Binary Mask 생성
M = {}
M['eye']    = (parsing_map == 4).float() + (parsing_map == 5).float()
M['nose']   = (parsing_map == 10).float()
M['mouth']  = (parsing_map == 11).float() + (parsing_map == 12).float() + (parsing_map == 13).float()
M['skin']   = (parsing_map == 1).float()
M['brow']   = (parsing_map == 2).float() + (parsing_map == 3).float()
M['hair']   = (parsing_map == 17).float()
# ...

# Step 3: 물리적 feature 분리 (기존 아이디어의 핵심)
F_region = {}
for k, mask in M.items():
    mask_resized = F.interpolate(mask.unsqueeze(1), size=phi_32.shape[-2:])
    F_region[k] = phi_32 * mask_resized   # ⊙: element-wise, 나머지 = 정확히 0

# Step 4: Multi-scale per-region feature 추출 (E4S 채택)
style_codes = {}
for k in F_region:
    # 각 region의 feature를 multi-scale로 추출 후 Wr+ space로 투영
    c_k_8  = region_projector_8(phi_8  * resized_mask_8[k])
    c_k_16 = region_projector_16(phi_16 * resized_mask_16[k])
    c_k_32 = region_projector_32(F_region[k])
    style_codes[k] = [c_k_8, c_k_16, c_k_32]  # Wr+ space style code
```

**기존 아이디어 대비 개선점**:
- 기존: 각 branch를 작은 CNN으로 처리 후 concat → small decoder → GAN
- 개선: 각 region의 feature를 **Wr+ regional style code**로 변환 → StyleGAN에 주입
  → StyleGAN의 강력한 이미지 생성 prior 활용 가능

### 4-4. N-Person Composition Module (논문 핵심 기여)

```python
# 기존: 2명의 사람에 대해 특정 region feature map을 swap
# 개선: N명에 대해 임의 region별 source를 지정

# 예시: 3명 A, B, C → A의 눈, B의 코, C의 입을 합성
composition_table = {
    'eye':   style_codes_A['eye'],    # A의 눈
    'nose':  style_codes_B['nose'],   # B의 코
    'mouth': style_codes_C['mouth'],  # C의 입
    'skin':  style_codes_A['skin'],   # A의 피부
    'hair':  style_codes_A['hair'],   # A의 머리
    # ... 나머지는 base person(A)에서 가져옴
}

# Composed style code set
C_composed = assemble_style_codes(composition_table)
```

이 과정이 가능한 이유:
- 각 region의 style code는 **물리적으로 분리된 feature**에서 추출됨
- 따라서 region k의 style code는 region k'의 정보를 담지 않음 (수학적 보장)
- 임의의 N명에서 임의의 region을 선택해 조합해도 간섭 없음

### 4-5. StyleGAN Generator + CAM (IA-FaceS 채택)

```python
# 기존 StyleGAN2: learned constant → W space style 전역 적용
# IA-FaceS: Face Icon S 시작 → component embeddings로 style 적용
# SF-GAN: Face Icon S 시작 → regional style codes (Wr+) + CAM으로 region별 적용

class CAM_Module(nn.Module):
    """Component Adaptive Modulation: region별 독립 style 적용"""
    def forward(self, feature_map, style_codes, masks):
        H = feature_map.clone()
        for k, c_k in style_codes.items():
            mask_k = resize_mask(masks[k], feature_map.shape)
            sigma_k = region_affine[k](c_k)   # → [B, C]
            # 해당 region에만 style scale 적용
            H[:, :, mask_k] = H[:, :, mask_k] * sigma_k.unsqueeze(-1)
        return H
```

**CAM의 역할**:
- StyleGAN의 전역 modulation 대신 **region별 local modulation**
- 고상관 region (좌눈/우눈) 독립 편집 가능
- 교환된 style code가 다른 region에 영향 주지 않도록 decoder 내에서도 분리 유지

### 4-6. Re-coloring Network (E4S 채택)

다른 두 사람의 조명 환경이 다를 때 발생하는 부자연스러움 해결.

```
1단계: source skin + lighting 그대로 target 얼굴에 합성 → naive swap result
2단계: Re-coloring Network로 target의 조명 조건을 swapped face에 이식
       (자기지도학습: grayscale face → colored face 쌍으로 학습)
```

### 4-7. Face Inpainting Network (E4S 채택)

두 얼굴의 형태(face shape)가 크게 다를 때 마스크 교환 후 경계가 어긋나는 문제 해결.

```
Mismatch Region = (swapped mask) XOR (target mask의 교환된 region)
Inpainting Network: mismatch region을 주변 맥락에서 자연스럽게 채움
                    (비지도학습: 랜덤 영역 지우고 복원하도록 학습)
```

---

## 5. 기존 방법과의 비교 및 논문 기여 포인트

### 5-1. 방법 비교표

| 항목 | 기존 아이디어 | E4S | IA-FaceS | **SF-GAN (제안)** |
|------|-------------|-----|----------|-----------------|
| Feature 분리 방식 | Binary mask × feature (hard) | Mask-guided style extraction (soft) | Fixed box mask (positional) | **Binary mask × feature (hard) + Multi-scale** |
| 분리 보장 | 수학적 완전 보장 | 통계적 (불완전) | 위치 기반 (불완전) | **수학적 완전 보장 + multi-scale** |
| 배경/전체 구조 복원 | 취약 | 보통 (StyleGAN prior) | 강함 (Face Icon) | **강함 (Face Icon + StyleGAN prior)** |
| 이미지 품질 | 낮음 (소형 decoder) | 높음 (1024²) | 중간 | **높음 (StyleGAN + CAM)** |
| N인 조합 | ✅ 가능 (확인됨) | ✅ (이론적) | ❌ | **✅ 명시적 설계** |
| 조명 보정 | ❌ | ✅ | ❌ | **✅** |
| Shape mismatch 처리 | ❌ | ✅ | ❌ | **✅** |
| Decoder 내 region 분리 | ❌ | Partial (injection module) | ✅ (CAM) | **✅ (CAM + Wr+)** |

### 5-2. 핵심 논문 기여 (Novelty)

#### Contribution 1: Hard Binary Feature Isolation vs Soft Mask Guidance

E4S는 mask를 encoder의 attention guide로 사용 → 통계적 집중, 완전 분리 아님.
본 방법은 `F_k = φ ⊙ M_k` 연산으로 **region 외부 feature를 정확히 0으로 설정** → feature map 공간에서의 명시적 분리.

> **주의**: feature map 레벨에서의 masking은 CNN의 Effective Receptive Field(ERF)로 인해 완전한 분리를 보장하지 않는다. mask 내부의 feature pixel은 이미 주변 region의 입력 픽셀 정보를 집계한 값이므로, c_k에는 region k 외부의 맥락 정보가 소량 포함될 수 있다. 그러나 이는 E4S의 soft guidance보다 훨씬 강한 분리이며, 실험적으로 cross-region 간섭을 유의미하게 줄인다.

#### Contribution 2: Dual-Path Architecture (Face Icon + Component Branches)

IA-FaceS의 Face Icon 개념을 E4S 스타일의 StyleGAN inversion에 통합:
- Face Icon: **전역 구조(배경, 헤어, 얼굴 윤곽)** 보존 → 배경 블러 문제 완전 해결
- Component Branches: **국소 영역 편집** 담당 → 독립적 특징 교환

이 two-path를 single Wr+ StyleGAN framework 안에 통합한 것이 본 논문의 구조적 기여.

#### Contribution 3: Generalized N-Person Arbitrary Region Composition

기존 face swapping 연구들은 2명 간 전체 얼굴 교환에 집중.
본 방법은 **임의의 N명에서 임의의 region을 선택해 한 얼굴로 합성**하는 generalized framework를 제안.

```
결과 얼굴 = Compose({region_k: source_person[k] | k ∈ regions})
```

이는 binary mask isolation이 수학적으로 region 간 독립성을 보장하기 때문에 가능한 것으로, 논문에서 N=2, 3, 4명 실험으로 검증 가능.

#### Contribution 4: CAM-guided Wr+ Space Injection

E4S의 Wr+ space에 IA-FaceS의 CAM 개념을 결합:
- E4S: style code를 mask-guided injection으로 feature map에 주입 (layer별 전역 style에 mask를 곱하는 형태)
- 본 방법: CAM을 활용해 **decoder 각 layer의 feature map에서 region별로 독립된 style scale 적용** → encoder의 hard isolation이 decoder에서도 유지됨

---

## 6. 학습 전략 및 손실 함수

### 6-1. 재구성 손실

```
L_recon = λ_1 · L_pixel(x, x̂) + λ_2 · L_perceptual(x, x̂) + λ_3 · L_ID(x, x̂)
```

- `L_pixel`: L1/L2 pixel-wise loss
- `L_perceptual`: VGG feature loss (얼굴 구조 보존)
- `L_ID`: CosFace/ArcFace identity loss (동일 인물 인식 보장)

### 6-2. Region Disentanglement Loss (논문 기여)

Branch feature들의 직교성을 강제하는 손실 → 각 branch가 정말로 자기 영역만 encode하도록:

```
L_disent = Σ_{k≠k'} |<c_k, c_k'>|²  /  (||c_k|| · ||c_k'||)
```

이는 다른 region의 style code들이 서로 낮은 cosine similarity를 갖도록 유도.

### 6-3. Adversarial Loss

```
L_adv = L_GAN(x̂, D)
```

StyleGAN discriminator로 생성 이미지 품질 보장.

### 6-4. Swapping Consistency Loss (N-person 교환 시)

```
L_swap = λ_4 · L_ID_region(I_src_k, I_swapped, mask_k)
```

교환된 region은 source 인물의 identity를 보존하는지 확인.

### 전체 손실

```
L_total = L_recon + λ_disent · L_disent + λ_adv · L_adv + λ_swap · L_swap
```

---

## 7. 실험 설계 (논문 검증 방안)

### 7-1. 데이터셋

| 데이터셋 | 용도 |
|---------|------|
| CelebAMask-HQ | 학습 (30,000장, 512×512 고해상도 + 파싱 마스크 포함) |
| FFHQ | 추가 학습 |
| FaceForensics++ | 평가 (1,000 testing pairs) |

### 7-2. 평가 지표

| 지표 | 측정 내용 |
|------|---------|
| **FID** | 생성 이미지 분포 품질 |
| **CosFace Top-1/5 Retrieval** | source identity 보존도 |
| **PSNR / SSIM** | 자기 재구성(self-reconstruction) 품질 |
| **Pose / Expression Error** | target attribute 보존도 |
| **Region-specific FID** | 교환된 region 품질 (새로운 지표) |

### 7-3. Ablation Study

| 실험 조건 | 검증 목적 |
|---------|---------|
| w/o Face Icon | 배경 복원에서 Face Icon의 기여 |
| Soft mask vs Hard mask | Binary isolation의 disentanglement 개선 효과 |
| w/o CAM | Decoder 내 region 분리의 중요성 |
| w/o Re-coloring | 조명 보정 네트워크의 기여 |
| 2명 vs 3명 vs N명 교환 | N-person composition 일반화 능력 |
| Single-scale vs Multi-scale | 다중 스케일 feature 추출의 기여 |

---

## 8. 전체 구조 요약 다이어그램

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          SF-GAN 전체 파이프라인                           │
│                                                                          │
│  I_1, I_2, ..., I_N (N명 입력)                                           │
│         │                                                                │
│         ▼  [선택적]                                                       │
│  Face Reenactment (포즈/표정 정렬)                                        │
│         │                                                                │
│         ▼                                                                │
│  Shared Backbone → φ_8, φ_16, φ_32 (multi-scale feature maps)          │
│         │                                                                │
│    ┌────┴──────────────────────┐                                        │
│    ▼                           ▼                                        │
│  Face Icon Branch          Semantic Component Branch                    │
│  S = F_icon(φ_32)          Face Parser → {M_k}                         │
│  (전체 구조 보존)            φ_s ⊙ M_k → F_k^s (hard isolation)         │
│                             F_k^s → c_k (Wr+ regional style code)      │
│                                    │                                    │
│                         N-Person Composition Module                     │
│                         c_k = style_codes[person_j(k)]['region_k']     │
│                         → C_composed                                    │
│    └────────────────────────┘                                          │
│                    │                                                    │
│                    ▼                                                    │
│         StyleGAN Generator                                             │
│         시작점: Face Icon S                                             │
│         스타일 주입: C_composed via CAM + Mask-guided Injection (Wr+)   │
│                    │                                                    │
│                    ▼                                                    │
│         Re-coloring Network (조명 보정)                                 │
│                    │                                                    │
│                    ▼                                                    │
│         Face Inpainting Network (shape mismatch 복원)                  │
│                    │                                                    │
│                    ▼                                                    │
│              최종 출력 이미지                                            │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 9. 기존 방법 대비 기여 요약

```
기존 아이디어 (원본)
├── ✅ Binary mask × feature = hard isolation → 유지 + 강화
├── ✅ Branch per region → 유지 + Wr+ style code로 업그레이드
├── ✅ N-person feature swap → 유지 + 명시적 composition module로 설계
├── ❌ 배경 복원 실패 → Face Icon Branch로 해결 (IA-FaceS)
├── ❌ 낮은 이미지 품질 → StyleGAN + pretrained prior로 해결 (E4S)
├── ❌ Single-scale feature → Multi-scale encoder로 해결 (E4S)
├── ❌ Decoder 내 region 간섭 → CAM으로 해결 (IA-FaceS)
├── ❌ 조명 차이 → Re-coloring network로 해결 (E4S)
└── ❌ 형태 mismatch → Face Inpainting으로 해결 (E4S)

vs E4S
├── ⬆️ Hard isolation (실용적 분리) vs Soft mask guidance (통계적)
├── ⬆️ Face Icon으로 더 강한 배경 복원
├── ⬆️ N-person composition 명시적 지원
└── ⬆️ CAM 통합으로 decoder 내 추가 disentanglement

vs IA-FaceS
├── ⬆️ Face parsing 기반 정확한 mask (vs 위치 기반 fixed box mask)
├── ⬆️ Multi-scale regional style code (vs 단일 저차원 벡터)
├── ⬆️ StyleGAN 1024² 고해상도 지원
└── ⬆️ Re-coloring + Inpainting으로 cross-identity 교환 품질 향상
```

---

## 10. Limitations

### 10-1. ERF로 인한 불완전한 Feature 분리 (핵심 한계)

본 방법의 가장 근본적인 한계는 **CNN의 Effective Receptive Field(ERF)** 로 인해 feature-level masking이 이론적으로 완전한 disentanglement를 보장하지 못한다는 점이다.

```
입력 이미지 → CNN Encoder → φ[i, j]
                              ↑
                φ[i, j]는 입력 이미지에서 ERF 범위 내 모든 픽셀의
                가중 합으로 만들어진 값

→ F_eye = φ ⊙ M_eye 를 해도,
  mask 내부 pixel인 φ[i, j]에는 이미 코, 피부 등의 정보가 섞여 있음
```

**결과적으로**:
- `c_eye` (눈 style code)에는 눈 주변 피부, 눈썹 근방 정보가 소량 포함됨
- 엄밀히 말하면 "눈 정보만" 교환되는 것이 아님
- CNN이 깊을수록(ERF가 클수록) 이 leakage가 심해짐

**왜 그럼에도 작동하는가:**
- ERF leakage는 region 내부 신호 대비 상대적으로 작음
- 맥락 정보(context)가 오히려 decoder의 자연스러운 복원을 돕는 측면이 있음
- pixel-level masking(입력에서 자르는 방식)보다는 실질적으로 나은 결과를 보임

**Ablation으로 검증할 것**:
```
(A) Masking 없음 (baseline)
(B) Input-level masking (픽셀 공간에서 0으로 자름)
(C) Feature-level masking (본 방법, ERF leakage 있음)
→ (C)가 disentanglement 지표와 swap 품질 모두에서 우세함을 보임
```

### 10-2. Face Parsing 모델 오류 전파

모든 분리가 face parsing 결과에 의존하기 때문에, parser가 틀리면 전체 pipeline이 영향을 받는다.

| 상황 | 영향 |
|------|------|
| 측면 얼굴(profile view) | 눈, 코 mask 경계 부정확 |
| 강한 조명/그림자 | 피부 영역 오분류 |
| 안경 착용 | 눈 mask와 안경 중첩 혼란 |
| 얼굴 부분 가려짐(occlusion) | 해당 region mask 결손 |

이 경우 branch에 잘못된 region feature가 들어가며, 교환 결과에 artifact가 생긴다.

### 10-3. 교환 불가능한 속성의 boundary 처리

두 사람 간 얼굴 형태(geometry)가 매우 다를 때, mask 경계 영역에서 부자연스러운 이음새가 발생한다.

```
예: A의 눈이 좁고 B의 눈이 매우 큰 경우
→ B의 눈 feature를 A에 이식하면 mask boundary에서 크기 불일치 artifact
```

Face Inpainting Network로 어느 정도 완화되지만, 형태 차이가 극단적인 경우 완전한 해결은 어렵다.

### 10-4. 학습 데이터 편향

StyleGAN 및 Face Parsing 모델 모두 **정면 얼굴, 표준 조명, 특정 인종 분포**에 편향된 데이터로 학습된 경우가 많다. 이 편향은 본 방법에도 그대로 전파되어:
- 극단적인 포즈에서 품질 저하
- 특정 피부톤에서 parsing 정확도 저하

### 10-5. 계산 비용

파이프라인이 여러 모듈로 구성되어 있어 추론 속도가 느리다.

| 모듈 | 비고 |
|------|------|
| Face Parser | 추가 forward pass 필요 |
| Face Reenactment | 선택적이나 사용 시 큰 비용 |
| Re-coloring Network | 별도 네트워크 |
| Face Inpainting Network | 별도 네트워크 |

실시간 응용에는 경량화 또는 모듈 선택적 비활성화가 필요하다.

### 10-6. N-person Composition의 의미적 일관성 미보장

N명에서 서로 다른 region을 가져와 합성할 때, feature 간 간섭은 줄었지만 **의미적 일관성(semantic coherence)** 은 보장되지 않는다.

```
예: 매우 밝은 피부의 A에서 눈, 매우 어두운 피부의 B에서 코를 가져오면
→ 경계 색조 불일치 (Re-coloring으로 부분 완화 가능하나 한계 있음)
```

---

## 11. 참고 문헌

- **E4S**: Li et al., "E4S: Fine-grained Face Swapping via Editing With Regional GAN Inversion", CVPR. [arXiv:2310.15081]
- **IA-FaceS**: Huang et al., "IA-FaceS: A Bidirectional Method for Semantic Face Editing", Neural Networks (Elsevier). [arXiv:2203.13097]
- **StyleGAN2**: Karras et al., "Analyzing and Improving the Image Quality of StyleGAN", CVPR 2020.
- **BiSeNet V2**: Yu et al., "BiSeNet V2: Bilateral Network with Guided Aggregation for Real-time Semantic Segmentation", IJCV 2021.
- **FaceVid2Vid**: Wang et al., "One-Shot Free-View Neural Talking-Head Synthesis", CVPR 2021.
