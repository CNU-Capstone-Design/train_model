# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Semantic-aware face inversion 프로젝트 (SF-GAN). 얼굴 이미지를 시멘틱 region별로 분리된 feature branch로 인코딩하고, StyleGAN2를 통해 재구성하는 파이프라인. 핵심 목표는 두 사람 이상의 얼굴에서 특정 부위(눈, 코, 입 등)를 정밀하게 교환(swap)하는 것.

## Commands

```bash
# 학습
python train.py

# 추론 - 2명 swap
python inference.py --ckpt checkpoints/ckpt_epoch0100.pth \
  swap2 --img_a a.jpg --img_b b.jpg --swap eye nose --out samples/result.png

# 추론 - N명 compose
python inference.py --ckpt checkpoints/ckpt_epoch0100.pth \
  composeN --base a.jpg --donors eye:b.jpg mouth:c.jpg --out samples/composed.png
```

## Architecture

**파이프라인 흐름:**
1. 입력 이미지 `[B,3,256,256]` → **BiSeNet** (frozen face parser) → 9개 region binary masks
2. 입력 이미지 → **ResNet34 encoder** (layer3까지) → feature map `[B,256,32,32]`
3. feature map × region masks → **9개 독립 ConvBlock branches** → branch feats `[B,64,32,32]` × 9
4. branch feats concat `[B,576,32,32]` → **NoiseDecoder** → 13개 noise 텐서 (레이어별 해상도)
5. **StyleGAN2** (mean W 고정, noise pathway로만 semantic 주입, 뒤 4레이어만 fine-tune) → 출력 이미지

**핵심 설계 결정:** W 공간은 건드리지 않고 mean W를 고정 사용. semantic 정보는 오직 noise pathway를 통해서만 StyleGAN2에 전달됨.

**Region 정의 (BiSeNet 19-class → 9 region):**
skin, brow, eye, nose, mouth, hair, ear, neck, background — `config.py`의 `REGIONS` dict에서 BiSeNet label ID 매핑 관리.

## Key Files

- `config.py` — 모든 하이퍼파라미터와 경로 (data_root, pretrained weight, region 정의)
- `models/full_model.py` — `FaceBranchGenerator`: forward (재구성), forward_with_swap (2인 swap), forward_compose_n (N인 합성) 세 가지 inference 모드
- `models/stylegan_wrapper.py` — rosinality/stylegan2-pytorch를 sys.path로 import. Generator는 noise_list만 받고 W는 mean_w 버퍼 사용
- `models/decoder.py` — `NoiseDecoder`: concat feature → 13개 해상도별 noise 텐서 생성
- `losses.py` — L1 + VGG16 perceptual + non-saturating GAN loss + R1 penalty

## External Dependencies

프로젝트 루트에 두 개의 외부 repo가 clone되어야 함 (sys.path로 import):
- `face-parsing.PyTorch/` — BiSeNet face parser (`models/parser.py`에서 사용)
- `stylegan2-pytorch/` — rosinality StyleGAN2 (`models/stylegan_wrapper.py`에서 사용)

Pretrained weights는 `pretrained/` 디렉토리:
- `bisenet.pth` — CelebAMask-HQ pretrained BiSeNet
- `stylegan2-ffhq-256.pt` — FFHQ 256×256 StyleGAN2

데이터셋: FFHQ 이미지 (png/jpg), `config.py`의 `data_root` 경로에 위치.

## Design Notes

- `IDEA.md`/`IDEA_v2.md`에 연구 아이디어와 개선 방향(E4S, IA-FaceS 기법 통합) 문서화됨
- `reference/` 디렉토리에 참고 논문(IA-FaceS repo clone)과 발표자료 포함
- Feature swap은 branch_feats dict의 region key를 교체하는 방식으로 동작 — 물리적 mask 분리로 disentanglement 보장
