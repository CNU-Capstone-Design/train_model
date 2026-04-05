"""
임의 얼굴 이미지 → FFHQ alignment → Region Inversion

사용법:
    python align_and_invert.py --img face.jpg --ckpt checkpoints_korean/ckpt_epoch0055.pth
    python align_and_invert.py --img a.jpg --img_b b.jpg --swap eye nose --ckpt checkpoints_korean/ckpt_epoch0055.pth
"""

import os
import sys
import argparse
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)
sys.path.insert(0, THIS_DIR)
sys.path.insert(0, ROOT_DIR)

LANDMARKS_PATH = '/home/jungbug/coding/capstone/reference/e4s/pretrained_ckpts/shape_predictor_68_face_landmarks.dat'


# ── FFHQ Alignment ────────────────────────────────────────────────────────────

def get_landmarks(img_np, detector, predictor):
    """dlib으로 68점 랜드마크 검출. 얼굴이 없으면 None 반환."""
    dets = detector(img_np, 1)
    if len(dets) == 0:
        return None
    shape = predictor(img_np, dets[0])
    pts = np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)], dtype=np.float64)
    return pts


def ffhq_align(img_pil, landmarks, output_size=256, transform_size=1024):
    """
    FFHQ 논문 방식 얼굴 정렬.
    landmarks: [68, 2] float64 array (dlib 68-point)
    """
    lm = landmarks

    # 눈 중심, 입 중심, 코 위치
    lm_eye_left  = lm[36:42].mean(axis=0)   # 왼쪽 눈
    lm_eye_right = lm[42:48].mean(axis=0)   # 오른쪽 눈
    lm_mouth_left  = lm[48]
    lm_mouth_right = lm[54]

    eye_center = (lm_eye_left + lm_eye_right) * 0.5
    eye_to_eye = lm_eye_right - lm_eye_left
    mouth_center = (lm_mouth_left + lm_mouth_right) * 0.5
    eye_to_mouth = mouth_center - eye_center

    # 정렬 기준 벡터
    x = eye_to_eye - np.array([-eye_to_mouth[1], eye_to_mouth[0]])
    x /= np.hypot(*x)
    y = np.array([-x[1], x[0]])

    # 크롭 크기 결정
    c = eye_center + eye_to_mouth * 0.1
    quad_size = max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    quad_size *= 1.8  # 여백 포함

    # 쿼드 4점
    q = np.stack([
        c - (x + y) * quad_size * 0.5,
        c + (x - y) * quad_size * 0.5,
        c + (x + y) * quad_size * 0.5,
        c - (x - y) * quad_size * 0.5,
    ])

    # 패딩
    img = img_pil.copy()
    pad = int(np.ceil(max(
        -q[:, 0].min(), q[:, 0].max() - img.width,
        -q[:, 1].min(), q[:, 1].max() - img.height,
        0
    )))
    if pad > 0:
        img = np.pad(np.array(img), [(pad, pad), (pad, pad), (0, 0)], mode='reflect')
        img = Image.fromarray(img)
        q += pad

    # perspective transform → transform_size x transform_size
    dst = np.array([[0, 0], [transform_size, 0],
                    [transform_size, transform_size], [0, transform_size]], dtype=np.float32)
    import cv2
    M = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    img_np = cv2.warpPerspective(np.array(img), M, (transform_size, transform_size),
                                 flags=cv2.INTER_LANCZOS4)
    aligned = Image.fromarray(img_np)

    if output_size < transform_size:
        aligned = aligned.resize((output_size, output_size), Image.LANCZOS)

    return aligned


def align_face(img_pil, detector, predictor, output_size=256):
    """얼굴 검출 + FFHQ 정렬. 정렬된 PIL Image 반환. 실패 시 None."""
    img_np = np.array(img_pil.convert('RGB'))
    lm = get_landmarks(img_np, detector, predictor)
    if lm is None:
        return None
    return ffhq_align(img_pil.convert('RGB'), lm, output_size=output_size)


# ── 모델 유틸 ─────────────────────────────────────────────────────────────────

def build_transform():
    return T.Compose([
        T.Resize((256, 256)),
        T.ToTensor(),
        T.Normalize([0.5]*3, [0.5]*3),
    ])


def tensor_to_pil(t):
    arr = (t.squeeze(0).cpu().clamp(-1, 1) * 0.5 + 0.5).permute(1, 2, 0).numpy()
    return Image.fromarray((arr * 255).astype(np.uint8))


def load_model(ckpt_path, cfg, device):
    from models.full_model import RegionInversionModel
    G = RegionInversionModel(cfg, device).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    G.encoder.load_state_dict(ckpt['encoder'])
    G.branches.load_state_dict(ckpt['branches'])
    G.mapper.load_state_dict(ckpt['mapper'])
    G.harmonizer.load_state_dict(ckpt['harmonizer'])
    G.eval()
    print(f'Checkpoint loaded: epoch {ckpt["epoch"]}, step {ckpt["global_step"]}')
    return G


# ── 메인 ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--img',   required=True, help='입력 이미지 (사람 A)')
    parser.add_argument('--img_b', default=None,  help='swap 대상 이미지 (사람 B)')
    parser.add_argument('--swap',  nargs='+', default=None,
                        help='교환할 region 목록 (예: eye nose mouth)')
    parser.add_argument('--ckpt',  default='checkpoints_korean/ckpt_epoch0055.pth')
    parser.add_argument('--out',   default='output_inversion.png')
    parser.add_argument('--landmarks', default=LANDMARKS_PATH)
    args = parser.parse_args()

    from config import Config
    cfg = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # dlib 초기화
    import dlib
    detector  = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(args.landmarks)

    transform = build_transform()

    def process(img_path):
        img = Image.open(img_path).convert('RGB')
        aligned = align_face(img, detector, predictor)
        if aligned is None:
            raise RuntimeError(f'얼굴을 찾지 못했습니다: {img_path}')
        print(f'Aligned: {img_path} → {aligned.size}')
        x = transform(aligned).unsqueeze(0).to(device)
        return aligned, x

    G = load_model(args.ckpt, cfg, device)

    aligned_a, x_a = process(args.img)

    with torch.no_grad():
        recon_a, gen_a, mask_a, rw_a = G(x_a)

    if args.img_b and args.swap:
        # swap 모드
        aligned_b, x_b = process(args.img_b)
        with torch.no_grad():
            _, _, _, rw_b = G(x_b)
            swapped, gen_swap, swap_mask = G.forward_with_swap(x_a, x_b, rw_b, args.swap)

        # 6장 그리드: 정렬A | recon A | 정렬B | swap 결과
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 6, figsize=(21, 4))
        for ax, img, title in zip(axes, [
            aligned_a, tensor_to_pil(gen_a), tensor_to_pil(recon_a),
            aligned_b, tensor_to_pil(gen_swap), tensor_to_pil(swapped),
        ], [
            'A (정렬)', 'A Generated', 'A Recon',
            'B (정렬)', f'Swap Generated\n({", ".join(args.swap)})', f'Swap Result\n({", ".join(args.swap)})',
        ]):
            ax.imshow(img)
            ax.set_title(title, fontsize=10)
            ax.axis('off')
        plt.tight_layout()
        plt.savefig(args.out, dpi=150, bbox_inches='tight')
        print(f'Saved: {args.out}')
        plt.show()

    else:
        # reconstruction 모드
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(10, 4))
        for ax, img, title in zip(axes,
            [aligned_a, tensor_to_pil(gen_a), tensor_to_pil(recon_a)],
            ['입력 (FFHQ 정렬)', 'StyleGAN 생성', 'Harmonized']):
            ax.imshow(img)
            ax.set_title(title, fontsize=11)
            ax.axis('off')
        plt.tight_layout()
        plt.savefig(args.out, dpi=150, bbox_inches='tight')
        print(f'Saved: {args.out}')
        plt.show()


if __name__ == '__main__':
    main()
