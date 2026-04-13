"""
한국인 발화 이미지 데이터셋 FFHQ-style 전처리.

입력: 282.한국인 얼굴 합성을 위한 발화 모습 이미지 (TS_A ~ TS_G, 1024×1024 PNG)
출력: /home/jungbug/coding/capstone/data/korean_aligned/ (256×256 정렬 PNG)

실행:
    cd /home/jungbug/coding/capstone/hierinv
    python preprocess_korean.py

    # 개수 제한 (빠른 테스트용)
    python preprocess_korean.py --max_images 10000

    # 출력 폴더 지정
    python preprocess_korean.py --output_dir /path/to/output
"""

import os
import sys
import argparse
import numpy as np
from PIL import Image
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

_ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANDMARKS  = os.path.join(_ROOT, 'reference/e4s/pretrained_ckpts/shape_predictor_68_face_landmarks.dat')

INPUT_DIR  = (
    '/home/jungbug/data/korean_datasets/'
    '282.한국인 얼굴 합성을 위한 발화 모습 이미지/'
    '01-1.정식개방데이터/Training/01.원천데이터'
)
OUTPUT_DIR = Path(_ROOT) / 'data/korean_aligned'
IMG_SIZE   = 256

_detector  = None
_predictor = None


def init_dlib():
    global _detector, _predictor
    import dlib
    _detector  = dlib.get_frontal_face_detector()
    _predictor = dlib.shape_predictor(LANDMARKS)


def ffhq_align(img_pil, output_size=256, transform_size=1024):
    img_np = np.array(img_pil)
    dets   = _detector(img_np, 1)
    if len(dets) == 0:
        return None

    shape = _predictor(img_np, dets[0])
    lm    = np.array([[shape.part(i).x, shape.part(i).y]
                       for i in range(68)], dtype=np.float64)

    lm_eye_left    = lm[36:42].mean(0)
    lm_eye_right   = lm[42:48].mean(0)
    lm_mouth_left  = lm[48]
    lm_mouth_right = lm[54]

    eye_center   = (lm_eye_left + lm_eye_right) * 0.5
    eye_to_eye   = lm_eye_right - lm_eye_left
    mouth_center = (lm_mouth_left + lm_mouth_right) * 0.5
    eye_to_mouth = mouth_center - eye_center

    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y  = np.flipud(x) * [-1, 1]
    c  = eye_center + eye_to_mouth * 0.1

    quad  = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
    qsize = np.hypot(*x) * 2

    shrink = int(np.floor(qsize / output_size * 0.5))
    if shrink > 1:
        rsize   = (int(np.rint(img_pil.size[0] / shrink)),
                   int(np.rint(img_pil.size[1] / shrink)))
        img_pil = img_pil.resize(rsize, Image.LANCZOS)
        quad   /= shrink
        qsize  /= shrink

    border  = max(int(np.rint(qsize * 0.1)), 3)
    crop    = (max(int(np.floor(min(quad[:, 0]))) - border, 0),
               max(int(np.floor(min(quad[:, 1]))) - border, 0),
               min(int(np.ceil(max(quad[:, 0]))) + border, img_pil.size[0]),
               min(int(np.ceil(max(quad[:, 1]))) + border, img_pil.size[1]))
    img_pil = img_pil.crop(crop)
    quad   -= crop[:2]

    img_pil = img_pil.transform(
        (transform_size, transform_size), Image.QUAD,
        (quad + 0.5).flatten(), Image.BILINEAR
    )
    return img_pil.resize((output_size, output_size), Image.LANCZOS)


def process_one(src_path, out_path):
    """단일 이미지 처리. 반환값: ('ok'|'fallback'|'error')"""
    try:
        img = Image.open(src_path).convert('RGB')
        aligned = ffhq_align(img, output_size=IMG_SIZE)

        if aligned is None:
            # 얼굴 미검출 → center crop fallback
            w, h = img.size
            m = min(w, h)
            img = img.crop(((w - m) // 2, (h - m) // 2,
                             (w + m) // 2, (h + m) // 2))
            aligned = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
            aligned.save(out_path)
            return 'fallback'

        aligned.save(out_path)
        return 'ok'
    except Exception as e:
        return f'error: {e}'


def main():
    parser = argparse.ArgumentParser(description='한국인 얼굴 데이터셋 FFHQ 전처리')
    parser.add_argument('--input_dir',  type=str, default=INPUT_DIR)
    parser.add_argument('--output_dir', type=str, default=str(OUTPUT_DIR))
    parser.add_argument('--max_images', type=int, default=None,
                        help='처리할 최대 이미지 수 (기본: 전체)')
    parser.add_argument('--workers',    type=int, default=8,
                        help='병렬 처리 worker 수 (기본: 8)')
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print('dlib 초기화...')
    init_dlib()

    # 전체 이미지 경로 수집
    all_src = sorted(Path(args.input_dir).rglob('*.png'))
    if args.max_images:
        all_src = all_src[:args.max_images]

    # 이미 처리된 파일 스킵
    tasks = []
    for i, src in enumerate(all_src):
        out = out_dir / f'{i:07d}.png'
        if not out.exists():
            tasks.append((src, out))

    already_done = len(all_src) - len(tasks)
    print(f'전체: {len(all_src):,}  이미 완료: {already_done:,}  남은 작업: {len(tasks):,}')
    if not tasks:
        print('모두 처리 완료.')
        return

    # 병렬 처리
    ok = fallback = errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as exe:
        futures = {exe.submit(process_one, src, out): i
                   for i, (src, out) in enumerate(tasks)}
        for i, fut in enumerate(as_completed(futures), 1):
            result = fut.result()
            if result == 'ok':
                ok += 1
            elif result == 'fallback':
                fallback += 1
            else:
                errors += 1

            if i % 1000 == 0 or i == len(tasks):
                total_done = already_done + i
                print(f'  [{total_done:,}/{len(all_src):,}] '
                      f'ok={ok}  fallback={fallback}  errors={errors}',
                      flush=True)

    print(f'\n완료! 저장 위치: {out_dir}')
    print(f'정렬 성공: {ok:,}  fallback: {fallback:,}  오류: {errors:,}')
    print(f'총 파일 수: {len(list(out_dir.glob("*.png"))):,}')


if __name__ == '__main__':
    main()
