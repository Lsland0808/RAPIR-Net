import argparse
import os
import random
import shutil
from multiprocessing import Pool, cpu_count
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

IMG_EXTENSIONS = {
    '.jpg', '.JPG', '.jpeg', '.JPEG', '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP'
}

def is_image_file(filename: str) -> bool:
    return any(filename.endswith(ext) for ext in IMG_EXTENSIONS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Synthesize reflection test datasets')
    parser.add_argument('--test-root', type=str, required=True, help='original TestDataset root')
    parser.add_argument('--output-root', type=str, required=True, help='output root to store synthesized datasets')
    parser.add_argument('--reflection-dir', type=str, required=True, help='directory containing reflection_layer images')
    parser.add_argument('--datasets', nargs='*', default=['CAMO', 'CHAMELEON', 'COD10K', 'NC4K'], help='datasets to process')
    parser.add_argument('--sigma-range', type=float, nargs=2, default=[0.5, 6.5], help='gaussian blur sigma range')
    parser.add_argument('--alpha-range', type=float, nargs=2, default=[0.4, 0.6], help='alpha range when blending')
    parser.add_argument('--num-workers', type=int, default=cpu_count(), help='multiprocessing workers (default=CPU count)')
    return parser.parse_args()


def gaussian_mask(height: int, width: int) -> np.ndarray:
    cy, cx = height // 2, width // 2
    sigma = max(height, width) / 2.0
    yy, xx = np.ogrid[:height, :width]
    dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
    mask = np.exp(-dist2 / (2 * sigma * sigma))
    mask = cv2.normalize(mask, None, 0, 1, cv2.NORM_MINMAX)
    return mask.astype(np.float32)


def blend_image(T: np.ndarray, R: np.ndarray, sigma_blur: float, alpha_att: float) -> np.ndarray:
    if T is None or R is None:
        raise ValueError('Failed to load inputs for blending')
    if T.shape != R.shape:
        R = cv2.resize(R, (T.shape[1], T.shape[0]))
    R_blur = cv2.GaussianBlur(R, (21, 21), sigma_blur)
    g_mask = gaussian_mask(T.shape[0], T.shape[1])
    g_mask_3d = np.dstack([g_mask, g_mask, g_mask])
    R_transparent = cv2.convertScaleAbs(R_blur * g_mask_3d)
    result = cv2.addWeighted(T, 1.2 - alpha_att, R_transparent, alpha_att, 0)
    return result


def prepare_lists(img_dir: Path, reflection_dir: Path):
    t_photos = sorted([f for f in os.listdir(img_dir) if is_image_file(f)])
    r_photos = sorted([f for f in os.listdir(reflection_dir) if is_image_file(f)])
    if not t_photos:
        raise RuntimeError(f'No transmission images found under {img_dir}')
    if not r_photos:
        raise RuntimeError(f'No reflection images found under {reflection_dir}')
    return t_photos, r_photos


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def copy_static_file(src: Path, dst: Path):
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)


def process_item(args):
    (img_name, dataset_cfg, r_photos, sigma_range, alpha_range) = args
    img_path = dataset_cfg['img_dir'] / img_name
    reflection_name = random.choice(r_photos)
    reflection_path = dataset_cfg['reflection_dir'] / reflection_name
    sigma_blur = random.uniform(*sigma_range)
    alpha_att = random.uniform(*alpha_range)

    T = cv2.imread(str(img_path))
    R = cv2.imread(str(reflection_path))
    result = blend_image(T, R, sigma_blur, alpha_att)

    ensure_dir(dataset_cfg['out_img_dir'])
    cv2.imwrite(str(dataset_cfg['out_img_dir'] / img_name), result)

    base = os.path.splitext(img_name)[0] + '.png'
    gt_src = dataset_cfg['gt_dir'] / base
    edge_src = dataset_cfg['edge_dir'] / base
    copy_static_file(gt_src, dataset_cfg['out_gt_dir'] / base)
    copy_static_file(edge_src, dataset_cfg['out_edge_dir'] / base)


def find_edge_dir(dataset_dir: Path) -> Path:
    for name in ['Edge', 'Instance']:
        cand = dataset_dir / name
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f'Edge/Instance folder not found under {dataset_dir}')


def process_dataset(dataset: str, args: argparse.Namespace):
    dataset_dir = Path(args.test_root) / dataset
    out_dir = Path(args.output_root) / dataset
    img_dir = dataset_dir / 'Imgs'
    gt_dir = dataset_dir / 'GT'
    edge_dir = find_edge_dir(dataset_dir)
    reflection_dir = Path(args.reflection_dir)
    cfg = {
        'img_dir': img_dir,
        'gt_dir': gt_dir,
        'edge_dir': edge_dir,
        'reflection_dir': reflection_dir,
        'out_img_dir': out_dir / 'Imgs',
        'out_gt_dir': out_dir / 'GT',
        'out_edge_dir': out_dir / edge_dir.name,
    }
    t_photos, r_photos = prepare_lists(img_dir, reflection_dir)
    print(f'Processing {dataset}: {len(t_photos)} images, {len(r_photos)} reflection layers')
    tasks = [(img_name, cfg, r_photos, tuple(args.sigma_range), tuple(args.alpha_range)) for img_name in t_photos]
    workers = max(1, args.num_workers)
    with Pool(workers) as pool:
        list(tqdm(pool.imap_unordered(process_item, tasks), total=len(tasks), desc=f'Synth {dataset}'))
    print(f'{dataset} synthesis completed -> {out_dir}')


def main():
    args = parse_args()
    if not os.path.isdir(args.reflection_dir):
        raise FileNotFoundError(f'Reflection directory not found: {args.reflection_dir}')
    for dataset in args.datasets:
        process_dataset(dataset, args)
    print('All datasets processed.')


if __name__ == '__main__':
    main()
