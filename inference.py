"""
Feature Swap 추론 스크립트.

사용 예:
    python inference.py \
        --ckpt checkpoints/ckpt_epoch0100.pth \
        --img_a data/test/person_a.jpg \
        --img_b data/test/person_b.jpg \
        --swap eye nose \
        --out   samples/swapped.png

    # 3명 예시 (A 눈, B 코, C 입 → A 얼굴에 합성)
    python inference.py \
        --ckpt checkpoints/ckpt_epoch0100.pth \
        --base  data/test/a.jpg \
        --donors eye:data/test/b.jpg nose:data/test/b.jpg mouth:data/test/c.jpg \
        --out   samples/composed.png
"""

import argparse
import torch
import torchvision.transforms as T
import torchvision.utils as vutils
from PIL import Image

from config            import Config
from models.full_model import FaceBranchGenerator


def load_image(path: str, img_size: int) -> torch.Tensor:
    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize([0.5]*3, [0.5]*3),
    ])
    img = Image.open(path).convert('RGB')
    return transform(img).unsqueeze(0)   # [1, 3, H, W]


def two_person_swap(args, G, cfg, device):
    """A와 B 사이에서 지정 region을 교환한 결과 이미지 생성."""
    img_a = load_image(args.img_a, cfg.img_size).to(device)
    img_b = load_image(args.img_b, cfg.img_size).to(device)

    with torch.no_grad():
        # 두 사람 각각 forward
        recon_a, feats_a = G(img_a)
        recon_b, feats_b = G(img_b)

        # A 몸통 + B의 swap_regions
        swapped_a = G.forward_with_swap(img_a, feats_b, args.swap)
        # B 몸통 + A의 swap_regions
        swapped_b = G.forward_with_swap(img_b, feats_a, args.swap)

    grid = vutils.make_grid(
        torch.cat([img_a, img_b, swapped_a, swapped_b], dim=0),
        nrow=4, normalize=True, value_range=(-1, 1)
    )
    vutils.save_image(grid, args.out)
    print(f'저장 완료: {args.out}')
    print('순서: [원본A | 원본B | A몸통+B눈 | B몸통+A눈]')


def n_person_compose(args, G, cfg, device):
    """
    N명에서 region별로 가져와 base 얼굴에 합성.

    --donors 형식: region:image_path  (여러 개 가능)
    예) eye:b.jpg nose:b.jpg mouth:c.jpg
    """
    img_base = load_image(args.base, cfg.img_size).to(device)

    # donor 이미지 로드 & forward (중복 제거)
    donor_map = {}  # path → branch_feats
    region_to_donor = {}

    for item in args.donors:
        region, path = item.split(':', 1)
        region_to_donor[region] = path
        if path not in donor_map:
            img = load_image(path, cfg.img_size).to(device)
            with torch.no_grad():
                _, feats = G(img)
            donor_map[path] = feats

    # base forward
    with torch.no_grad():
        _, base_feats = G(img_base)

    # 지정 region마다 donor feature로 교체
    swap_regions = list(region_to_donor.keys())

    # donor_branch_feats 조합 (region마다 다른 donor 허용)
    composed_feats = {}
    for name in cfg.REGIONS:
        if name in region_to_donor:
            composed_feats[name] = donor_map[region_to_donor[name]][name]
        else:
            composed_feats[name] = base_feats[name]

    with torch.no_grad():
        concat = torch.cat(
            [composed_feats[n] for n in cfg.REGIONS], dim=1
        )
        result = G.decoder(concat)

    vutils.save_image(result, args.out, normalize=True, value_range=(-1, 1))
    print(f'저장 완료: {args.out}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', required=True)

    sub = parser.add_subparsers(dest='mode')

    # 2명 swap 모드
    p2 = sub.add_parser('swap2')
    p2.add_argument('--img_a', required=True)
    p2.add_argument('--img_b', required=True)
    p2.add_argument('--swap', nargs='+', default=['eye'],
                    help='교환할 region 이름들  예) eye nose')
    p2.add_argument('--out', default='samples/swap2_result.png')

    # N명 compose 모드
    pn = sub.add_parser('composeN')
    pn.add_argument('--base', required=True, help='기준 인물 이미지')
    pn.add_argument('--donors', nargs='+', required=True,
                    help='region:image_path 형식  예) eye:b.jpg mouth:c.jpg')
    pn.add_argument('--out', default='samples/composeN_result.png')

    args = parser.parse_args()

    cfg    = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    G = FaceBranchGenerator(cfg, device).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    G.load_state_dict(ckpt['G'])
    G.eval()
    print(f'Checkpoint loaded: {args.ckpt}')

    if args.mode == 'swap2':
        two_person_swap(args, G, cfg, device)
    elif args.mode == 'composeN':
        n_person_compose(args, G, cfg, device)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
