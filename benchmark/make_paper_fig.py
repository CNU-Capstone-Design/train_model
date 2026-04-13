"""
논문 최종 그림 구성 스크립트.

Figure 1: HierInv Region Swap 쇼케이스
  - 선정 페어: 01, 08, 13, 20, 21, 25
  - 컬럼: Base | Donor | Eye | Nose | Mouth | Eye+Nose+Mouth | Hair

Figure 2: 모델 간 편집 비교 (Eye swap 기준)
  - 선정 페어: 01, 08, 13, 16, 20
  - 컬럼: Base | Donor | HierInv(eye) | PSP | E4E | W-Enc

Figure 3: 재구성 품질 비교
  - 선정 페어: 01, 08, 13, 20, 21
  - 컬럼: Original | HierInv | E4E | PSP | W-Enc

실행:
    cd /home/jungbug/coding/capstone/benchmark
    python make_paper_fig.py
"""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

_HERE   = Path(__file__).resolve().parent
SRC_DIR = _HERE / 'paper_figures' / 'pairs'
OUT_DIR = _HERE / 'paper_figures' / 'final'
OUT_DIR.mkdir(exist_ok=True)

CELL   = 224   # 개별 이미지 크기 (논문 인쇄 기준)
GAP    = 3     # 셀 간 간격
FS     = 13    # 라벨 폰트 크기
LABEL_H = FS + 6

try:
    FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', FS)
except:
    FONT = ImageFont.load_default()

BG_LIGHT = (245, 245, 245)
BG_SEP   = (180, 180, 180)   # 구분선 색


def load(pair_idx, filename):
    p = SRC_DIR / f'pair{pair_idx:02d}' / filename
    if not p.exists():
        img = Image.new('RGB', (CELL, CELL), (200, 200, 200))
        return img
    return Image.open(p).convert('RGB').resize((CELL, CELL), Image.LANCZOS)


def labeled(img, text, bg=BG_LIGHT):
    canvas = Image.new('RGB', (img.width, img.height + LABEL_H), bg)
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    lines = text.split('\n')
    y = img.height + 1
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=FONT)
        tw = bbox[2] - bbox[0]
        draw.text(((img.width - tw) // 2, y), line, fill=(20, 20, 20), font=FONT)
        y += FS + 1
    return canvas


def sep_col(h):
    """세로 구분선"""
    return Image.new('RGB', (GAP * 2, h), BG_SEP)


def make_grid(rows_data, col_labels, title_label=None):
    """
    rows_data: list of list of PIL images (미리 load된 것)
    col_labels: list of str
    """
    n_rows = len(rows_data)
    n_cols = len(col_labels)
    cell_h = CELL + LABEL_H

    # 헤더 행 (첫 행만 라벨 붙임 — 나머지는 라벨 없이)
    # 실제로는 각 이미지에 라벨 없이, 컬럼 헤더만 맨 위에
    col_w = CELL
    # 총 너비: 첫 2열 | 구분선 | 나머지
    total_w = n_cols * col_w + (n_cols - 1) * GAP + 2 * GAP  # 2열 뒤 구분선
    total_h = cell_h * n_rows + (n_rows - 1) * GAP

    canvas = Image.new('RGB', (total_w, total_h), BG_LIGHT)

    for r, row in enumerate(rows_data):
        y = r * (cell_h + GAP)
        x = 0
        for c, img in enumerate(row):
            # 첫 행: 라벨 포함
            if r == 0:
                cell = labeled(img, col_labels[c])
            else:
                # 나머지 행: 라벨 없이 (높이 맞추기 위해 빈 라벨)
                cell = labeled(img, '')
            canvas.paste(cell, (x, y))
            x += col_w
            if c < len(row) - 1:
                # 2열 뒤에 굵은 구분선
                if c == 1:
                    canvas.paste(Image.new('RGB', (GAP * 2, cell_h), BG_SEP), (x, y))
                    x += GAP * 2
                else:
                    canvas.paste(Image.new('RGB', (GAP, cell_h), BG_LIGHT), (x, y))
                    x += GAP

    return canvas


# ── Figure 1: HierInv Swap 쇼케이스 ─────────────────────────────────────────
print('Figure 1: HierInv Swap 쇼케이스...')

FIG1_PAIRS = [1, 26, 13, 20, 21, 25]
FIG1_COLS  = [
    ('base.png',              'Base'),
    ('donor.png',             'Donor'),
    ('hierinv_eye.png',       'Eye'),
    ('hierinv_nose.png',      'Nose'),
    ('hierinv_mouth.png',     'Mouth'),
    ('hierinv_eye+nose+mouth.png', 'Eye+Nose\n+Mouth'),
    ('hierinv_hair.png',      'Hair'),
]

rows = []
for pidx in FIG1_PAIRS:
    row = [load(pidx, fname) for fname, _ in FIG1_COLS]
    rows.append(row)

col_labels = [lbl for _, lbl in FIG1_COLS]
fig1 = make_grid(rows, col_labels)
fig1.save(OUT_DIR / 'fig1_swap_showcase.png', dpi=(300, 300))
print(f'  → fig1_swap_showcase.png  ({fig1.width}×{fig1.height})')


# ── Figure 2: 모델 간 편집 비교 ──────────────────────────────────────────────
print('Figure 2: 모델 간 비교 (Eye swap)...')

FIG2_PAIRS = [1, 27, 13, 16, 20]
FIG2_COLS  = [
    ('base.png',           'Base'),
    ('donor.png',          'Donor'),
    ('hierinv_eye.png',    'HierInv\n(eye only)'),
    ('psp_interp.png',     'PSP\n(W+ interp)'),
    ('e4e_interp.png',     'E4E\n(W+ interp)'),
    ('wenc_interp.png',    'W-Enc\n(W+ interp)'),
]

rows2 = []
for pidx in FIG2_PAIRS:
    row = [load(pidx, fname) for fname, _ in FIG2_COLS]
    rows2.append(row)

col2_labels = [lbl for _, lbl in FIG2_COLS]
fig2 = make_grid(rows2, col2_labels)
fig2.save(OUT_DIR / 'fig2_model_compare_eye.png', dpi=(300, 300))
print(f'  → fig2_model_compare_eye.png  ({fig2.width}×{fig2.height})')


# ── Figure 2b: nose 비교 ─────────────────────────────────────────────────────
print('Figure 2b: 모델 간 비교 (Nose swap)...')

FIG2B_COLS = [
    ('base.png',           'Base'),
    ('donor.png',          'Donor'),
    ('hierinv_nose.png',   'HierInv\n(nose only)'),
    ('psp_interp.png',     'PSP\n(W+ interp)'),
    ('e4e_interp.png',     'E4E\n(W+ interp)'),
    ('wenc_interp.png',    'W-Enc\n(W+ interp)'),
]

rows2b = []
for pidx in FIG2_PAIRS:
    row = [load(pidx, fname) for fname, _ in FIG2B_COLS]
    rows2b.append(row)

col2b_labels = [lbl for _, lbl in FIG2B_COLS]
fig2b = make_grid(rows2b, col2b_labels)
fig2b.save(OUT_DIR / 'fig2b_model_compare_nose.png', dpi=(300, 300))
print(f'  → fig2b_model_compare_nose.png')


# ── Figure 3: 재구성 품질 비교 ───────────────────────────────────────────────
print('Figure 3: 재구성 품질 비교...')

FIG3_PAIRS = [1, 27, 13, 20, 21]
FIG3_COLS  = [
    ('base.png',           'Original'),
    ('hierinv_recon.png',  'HierInv (ours)'),
    ('e4e_recon.png',      'E4E'),
    ('psp_recon.png',      'PSP'),
    ('wenc_recon.png',     'W-Encoder'),
]

rows3 = []
for pidx in FIG3_PAIRS:
    row = [load(pidx, fname) for fname, _ in FIG3_COLS]
    rows3.append(row)

col3_labels = [lbl for _, lbl in FIG3_COLS]
fig3 = make_grid(rows3, col3_labels)
fig3.save(OUT_DIR / 'fig3_recon_compare.png', dpi=(300, 300))
print(f'  → fig3_recon_compare.png  ({fig3.width}×{fig3.height})')


# ── Figure 4: multi-region swap (eye+nose+mouth) 상세 ────────────────────────
print('Figure 4: Multi-region swap 상세...')

FIG4_PAIRS = [1, 26, 13, 20, 21, 25]
FIG4_COLS  = [
    ('base.png',                   'Base'),
    ('donor.png',                  'Donor'),
    ('hierinv_eye.png',            'Eye'),
    ('hierinv_nose.png',           'Nose'),
    ('hierinv_mouth.png',          'Mouth'),
    ('hierinv_brow+eye.png',       'Brow+Eye'),
    ('hierinv_eye+nose+mouth.png', 'Eye+Nose\n+Mouth'),
]

rows4 = []
for pidx in FIG4_PAIRS:
    row = [load(pidx, fname) for fname, _ in FIG4_COLS]
    rows4.append(row)

col4_labels = [lbl for _, lbl in FIG4_COLS]
fig4 = make_grid(rows4, col4_labels)
fig4.save(OUT_DIR / 'fig4_multi_region.png', dpi=(300, 300))
print(f'  → fig4_multi_region.png  ({fig4.width}×{fig4.height})')


print(f'\n완료. 저장 위치: {OUT_DIR}')
for f in sorted(OUT_DIR.glob('*.png')):
    kb = f.stat().st_size // 1024
    print(f'  {f.name:<45} {kb} KB')
