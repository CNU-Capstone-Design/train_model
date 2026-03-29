# 실행 전 준비 사항

## 1. 레포 클론

```bash
cd /root/jupyter/capstone

# BiSeNet (face parser)
git clone https://github.com/zllrunning/face-parsing.PyTorch

# StyleGAN2
git clone https://github.com/rosinality/stylegan2-pytorch
```

## 2. Pretrained weight 다운로드

```bash
pip install gdown
mkdir -p pretrained

# BiSeNet (CelebAMask-HQ pretrained)
gdown "https://drive.google.com/uc?id=154JgKpcrhhBpBkIVBEOzp7v4fVp7pCO5" \
      -O pretrained/bisenet.pth

# StyleGAN2 FFHQ 256×256
# rosinality Google Drive:
gdown "https://drive.google.com/uc?id=1PQoutRipjonzmCL8dx-bDnpCNaIzFf3E" \
      -O pretrained/stylegan2-ffhq-256.pt
```

> StyleGAN2 256 weight ID가 바뀌었을 경우:
> https://github.com/rosinality/stylegan2-pytorch 의 README에서 최신 링크 확인

## 3. FFHQ 데이터셋

```bash
# 간단한 방법: HuggingFace에서 subset 다운로드
pip install datasets
python - <<'EOF'
from datasets import load_dataset
import os
from PIL import Image

ds = load_dataset("trimkadessa/ffhq", split="train[:10000]")
os.makedirs("data/ffhq", exist_ok=True)
for i, item in enumerate(ds):
    item['image'].save(f"data/ffhq/{i:05d}.png")
    if i % 1000 == 0:
        print(f"{i}/10000")
EOF
```

## 4. 패키지 설치

```bash
pip install torch torchvision pillow ninja
# ninja: StyleGAN2 custom CUDA op 컴파일에 필요
```

## 5. 전체 파이프라인 흐름 확인

```
이미지 [B,3,256,256]
  ↓ BiSeNet (frozen)
masks {region: [B,1,256,256]}
  ↓ ResNet34 encoder
feature map [B,256,32,32]
  ↓ × mask (region별)  →  9개 branch Conv
branch feats [B,64,32,32] × 9
  ↓ concat
[B,576,32,32]
  ↓ WPlusMapper
W+ codes [B,14,512]
  ↓ StyleGAN2 (뒤 4레이어만 fine-tune)
출력 이미지 [B,3,256,256]
```

## 6. 학습 실행

```bash
cd /root/jupyter/capstone
python train.py
```

## 7. 추론 — 2명 swap

```bash
python inference.py --ckpt checkpoints/ckpt_epoch0100.pth \
  swap2 \
  --img_a data/test/a.jpg \
  --img_b data/test/b.jpg \
  --swap eye \
  --out samples/result.png
```

## 8. 추론 — N명 compose

```bash
# A 얼굴에 B의 눈, C의 입 합성
python inference.py --ckpt checkpoints/ckpt_epoch0100.pth \
  composeN \
  --base  data/test/a.jpg \
  --donors eye:data/test/b.jpg mouth:data/test/c.jpg \
  --out samples/composed.png
```
