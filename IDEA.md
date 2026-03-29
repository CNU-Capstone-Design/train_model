# Semantic-Aware Face Inversion via Region-Separated Feature Branches

## 1. 배경 및 문제 정의

### 기존 방법의 한계

기존 GAN 기반 얼굴 이미지 편집은 **w-space latent 조작** 방식에 의존한다.

```
입력 이미지 → Encoder → w (latent vector) → w + Δw → GAN Decoder → 편집된 이미지
```

이 방식에서 편집은 latent 벡터 `w`에 특정 방향 벡터 `Δw`를 더하거나 빼는 형태로 이루어진다.

#### 핵심 문제: Latent Space Entanglement (잠재 공간 얽힘)

w-space는 얼굴의 모든 속성(눈, 코, 입, 피부, 나이 등)이 **혼재**되어 인코딩되어 있다. 따라서:

- 눈 모양만 바꾸려 해도 → 피부색, 얼굴형, 나이감 등이 함께 변형됨
- 특정 특징만 선택적으로 완벽하게 분리하는 것이 불가능함
- 방향 벡터 `Δw`는 통계적으로 학습된 것이므로, 해당 속성과 **상관관계가 있는 다른 속성들까지 함께 바뀜**

> **이 문제는 마치 양자 얽힘(quantum entanglement)처럼, 하나를 건드리면 다른 것도 영향을 받는 구조적 한계다.**

---

## 2. 핵심 아이디어: 시멘틱 마스크 기반 Feature Branch 분리

### 전체 구조 개요

본 연구는 latent space를 조작하는 대신, **feature map 레벨에서 얼굴 영역을 물리적으로 분리**하는 방식을 제안한다.

```
입력 이미지
    │
    ▼
[Encoder (CNN Backbone)]
    │
    ▼
Feature Map F  (H × W × C)
    │
    ├─────────────────────────────────────────────────┐
    │                                                 │
    ▼                                                 ▼
[Face Parsing Model]                          Feature Map F
    │
    ▼
Semantic Mask (눈, 코, 입, 피부, 눈썹, 배경, ...)
    │
    ▼
Binary Mask per Region
  M_eye, M_nose, M_mouth, M_skin, M_brow, ...
    │
    ▼
Region-wise Feature 분리
  F_eye   = F ⊙ M_eye      (눈 영역만 남김)
  F_nose  = F ⊙ M_nose     (코 영역만 남김)
  F_mouth = F ⊙ M_mouth    (입 영역만 남김)
  F_skin  = F ⊙ M_skin     (피부 영역만 남김)
  ...
    │
    ▼
각 Branch가 독립적으로 처리됨
  [Branch_eye]  [Branch_nose]  [Branch_mouth]  [Branch_skin]  ...
    │                │                │               │
    └────────────────┴────────────────┴───────────────┘
                          │
                          ▼
                      Concat (채널 방향 결합)
                          │
                          ▼
                  [Small Decoder (경량 CNN)]
                          │
                          ▼
                  [GAN Decoder / Inversion]
                          │
                          ▼
                    재구성된 얼굴 이미지
```

---

## 3. 핵심 컴포넌트 상세 설명

### 3-1. Face Parsing을 통한 Semantic Mask 생성

Face Parsing 모델은 입력 얼굴 이미지를 픽셀 단위로 의미론적 영역으로 분류한다.

| 레이블 | 영역 |
|--------|------|
| 1 | 피부 (skin) |
| 2 | 왼쪽 눈썹 |
| 3 | 오른쪽 눈썹 |
| 4 | 왼쪽 눈 |
| 5 | 오른쪽 눈 |
| 6 | 코 |
| 7 | 윗입술 |
| 8 | 아랫입술 |
| 9 | 입 내부 |
| 10 | 머리카락 |
| 11 | 배경 |
| ... | ... |

각 레이블에 대해 Binary Mask를 생성한다:

```python
# 예시: 눈 영역 binary mask 생성
M_eye = (parsing_map == 4).float() + (parsing_map == 5).float()
M_eye = M_eye.clamp(0, 1)  # [0, 1] 범위로 정규화
```

### 3-2. Feature Map과 Mask의 Element-wise 곱 (물리적 분리)

```python
# Feature Map F: shape [B, C, H, W]
# Binary Mask M: shape [B, 1, H, W] → feature map 해상도로 resize 필요

M_eye_resized = F.interpolate(M_eye, size=feature_map.shape[-2:])
F_eye = feature_map * M_eye_resized   # Element-wise multiplication (⊙)
```

이 연산의 의미:
- 눈 영역이 아닌 픽셀의 feature 값이 **정확히 0이 됨**
- 통계적 근사가 아닌 **수학적으로 완전한 분리**
- 각 branch는 자신이 담당하는 영역의 정보만 보유함

### 3-3. Region Branch 처리

분리된 각 Feature Map은 독립적인 branch를 통해 처리된다:

```python
F_eye_processed   = branch_eye(F_eye)
F_nose_processed  = branch_nose(F_nose)
F_mouth_processed = branch_mouth(F_mouth)
F_skin_processed  = branch_skin(F_skin)
# ...
```

각 branch는 동일한 영역의 특징만을 처리하므로, **자연스럽게 해당 영역의 전문가(specialist)** 가 된다.

### 3-4. Concat → Small Decoder → GAN Inversion

```python
# 모든 branch 결과를 채널 방향으로 합침
F_concat = torch.cat([F_eye_processed, F_nose_processed,
                      F_mouth_processed, F_skin_processed, ...], dim=1)

# 경량 디코더로 feature 통합
F_merged = small_decoder(F_concat)

# GAN 디코더를 통해 최종 이미지 생성
output_image = gan_decoder(F_merged)
```

---

## 4. 응용: 두 얼굴 간의 특징 교환 (Feature Swapping)

### 시나리오: 사람 A의 눈을 사람 B의 눈으로 교체

이 구조의 가장 강력한 응용은 두 사람 간에 특정 얼굴 부위를 **정밀하게 교환**하는 것이다.

```
Person A                          Person B
    │                                 │
    ▼                                 ▼
[Encoder]                         [Encoder]
    │                                 │
    ▼                                 ▼
  F_A                               F_B
    │                                 │
    ├─ F_A_eye  ←──────────swap──────→ F_B_eye  ─┐
    ├─ F_A_nose                         F_B_nose  │
    ├─ F_A_mouth                       F_B_mouth  │
    └─ F_A_skin                        F_B_skin   │
                                                  │
[A의 body + B의 eye로 재구성]    [B의 body + A의 eye로 재구성]
         │                                        │
         ▼                                        ▼
  Concat → Decoder → GAN           Concat → Decoder → GAN
         │                                        │
         ▼                                        ▼
  결과: A의 얼굴에 B의 눈            결과: B의 얼굴에 A의 눈
```

### 왜 이것이 작동하는가?

- `F_A_eye`는 오직 A의 눈 영역 feature만을 담고 있음 (mask ⊙ 연산으로 나머지는 0)
- `F_B_nose`, `F_B_mouth` 등은 B 자신의 나머지 부위 feature를 그대로 유지
- 각 branch가 완전히 분리되어 있으므로, **교환이 다른 부위에 전혀 영향을 주지 않음**
- 기존 w-space 방식에서는 불가능했던 **외과적(surgical) 편집**이 실현됨

### 다양한 활용 예시

```
눈 교환:     A의 눈 크기/형태/색을 B에게 이식
코 교환:     A의 코 높이/폭을 B에게 이식
입 교환:     A의 입술 두께/형태를 B에게 이식
피부 교환:   A의 피부톤/텍스처를 B에게 이식
```

---

## 5. 기존 방법과의 비교

| 항목 | 기존 w-space 조작 | 본 연구 (Semantic Branch) |
|------|-------------------|--------------------------|
| 편집 단위 | latent vector 전체 | 시멘틱 region별 feature |
| 분리 방식 | 통계적 방향 벡터 | 수학적 mask 곱 (완전 분리) |
| Entanglement | 심각 (타 속성 변형) | 없음 (물리적 분리) |
| 편집 정밀도 | 낮음 | 높음 (픽셀 단위) |
| 두 사람 간 교환 | 불가능 | 가능 |
| 해석 가능성 | 낮음 | 높음 (branch = 부위) |

---

## 6. 모델 구조 요약

```
┌─────────────────────────────────────────────────────────────────┐
│                         전체 파이프라인                           │
│                                                                  │
│  Input Image                                                     │
│      │                                                           │
│      ├──→ [Face Parser] ──→ Semantic Mask (per region)          │
│      │                           │                              │
│      └──→ [Encoder] ──→ Feature Map F                           │
│                                  │                              │
│                         F ⊙ M_region (per region)               │
│                                  │                              │
│         ┌────────┬───────────────┼──────────────┬────────┐      │
│         ▼        ▼               ▼              ▼        ▼      │
│      Branch   Branch          Branch         Branch   Branch    │
│      (eye)   (nose)          (mouth)        (skin)   (brow)    │
│         └────────┴───────────────┴──────────────┴────────┘      │
│                                  │                              │
│                              Concat                             │
│                                  │                              │
│                          [Small Decoder]                        │
│                                  │                              │
│                          [GAN Decoder]                          │
│                                  │                              │
│                          Output Image                           │
└─────────────────────────────────────────────────────────────────┘
```

---

## 7. 기대 효과 및 의의

1. **Disentanglement 보장**: mask 곱 연산으로 수학적으로 완전한 feature 분리 달성
2. **직관적 편집**: 사용자가 바꾸고 싶은 부위(눈, 코, 입...)를 명시적으로 선택 가능
3. **두 사람 간 특징 이식**: 기존 방법으로는 불가능했던 cross-identity feature transfer 실현
4. **확장성**: 더 세밀한 파싱(속눈썹, 눈꺼풀 등)으로 더 정밀한 편집 가능
5. **해석 가능성**: 각 branch가 어떤 부위를 담당하는지 명확히 알 수 있음

---

## 8. 참고 자료

- `reference/IA-FaceS.pdf` — 관련 선행 연구: Image Adaptive Face Swapping
- `reference/e4s.pdf` — 관련 선행 연구: Edit Everything with Semantics
- `reference/Face_inversion.pptx` — 본 아이디어 발표 자료
