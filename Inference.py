import argparse
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from lib.pvt import RAPIRNet
from utils.dataloader import My_test_dataset
from utils.eva_funcs import DEFAULT_NUM_THRESHOLDS, evaluate_onekey_metrics, normalize_to_unit_interval

try:
    import pandas as pd  # type: ignore
except ImportError:
    pd = None

DEFAULT_DATASETS = ['CAMO', 'COD10K', 'CHAMELEON', 'NC4K']


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='RAPIR-Net testing & evaluation')
    parser.add_argument('--testsize', type=int, default=704, help='resize for testing inputs')
    parser.add_argument('--pth_path', type=str,
                        default='./model_pth/Net_epoch_best.pth',
                        help='path to trained RAPIR-Net weights')
    parser.add_argument('--data-root', type=str,
                        default='PATH_TO_TEST_DATASET',
                        help='root directory that contains <dataset>/Imgs and GT')
    parser.add_argument('--datasets', nargs='*', default=DEFAULT_DATASETS,
                        help='datasets to evaluate, default: CAMO COD10K CHAMELEON NC4K')
    parser.add_argument('--save-dir', type=str, default='./res', help='directory to store prediction maps')
    parser.add_argument('--num-thresholds', type=int, default=DEFAULT_NUM_THRESHOLDS,
                        help='threshold count for E-measure curve (set 256 to match OnekeyEvaluationCode)')
    return parser.parse_args()


def prepare_model(weights_path: str, device: torch.device) -> RAPIRNet:
    model = RAPIRNet()
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


def _save_results_table(results_dict: Dict[str, Dict[str, float]], save_dir: Path, ckpt_name: str) -> None:
    if not results_dict:
        print('No evaluation results to save.')
        return
    save_dir.mkdir(parents=True, exist_ok=True)
    metrics = ['Smeasure', 'wFmeasure', 'MAE', 'adpEm', 'meanEm', 'maxEm']
    ordered_datasets = [ds for ds in DEFAULT_DATASETS if ds in results_dict]
    ordered_datasets.extend([ds for ds in results_dict.keys() if ds not in ordered_datasets])
    table_data = [[
        results_dict[ds]['Smeasure'],
        results_dict[ds]['wFmeasure'],
        results_dict[ds]['MAE'],
        results_dict[ds]['adpEm'],
        results_dict[ds]['meanEm'],
        results_dict[ds]['maxEm'],
    ] for ds in ordered_datasets]
    base_name = f'{ckpt_name}_evaluation_results'
    csv_path = save_dir / f'{base_name}.csv'

    if pd is not None:
        df = pd.DataFrame(table_data, columns=metrics)
        df.insert(0, 'Dataset', ordered_datasets)
        df.to_csv(csv_path, float_format='%.6f', index=False)
        print('\n' + '=' * 60)
        print('Evaluation Summary:')
        print('=' * 60)
        print(df.to_string(index=False, float_format='%.6f'))
        print('=' * 60)
    else:
        with open(csv_path, 'w', encoding='utf-8') as f:
            header = ','.join(['Dataset'] + metrics)
            f.write(header + '\n')
            for ds, row in zip(ordered_datasets, table_data):
                line = ','.join([ds] + [f'{value:.6f}' for value in row])
                f.write(line + '\n')
        print(f'[Info] pandas not installed. Only CSV saved at {csv_path}.')

    print(f'Evaluation tables stored in {save_dir}.')


def evaluate_dataset(
    model: RAPIRNet,
    device: torch.device,
    dataset_name: str,
    dataset_root: Path,
    save_root: Path,
    testsize: int,
    num_thresholds: int,
) -> Dict[str, float]:
    image_root = dataset_root / 'Imgs'
    gt_root = dataset_root / 'GT'
    if not image_root.is_dir() or not gt_root.is_dir():
        print(f'[Warning] Missing Imgs/GT under {dataset_root}, skip {dataset_name}.')
        return {}

    loader = My_test_dataset(str(image_root) + '/', str(gt_root) + '/', testsize)
    dataset_s: List[float] = []
    dataset_wf: List[float] = []
    dataset_m: List[float] = []
    dataset_adp_e: List[float] = []
    dataset_threshold_e: List[np.ndarray] = []

    save_path = save_root / dataset_name
    save_path.mkdir(parents=True, exist_ok=True)

    for _ in range(loader.size):
        image, gt, name = loader.load_data()
        gt_np = np.asarray(gt, np.uint8)
        image = image.to(device)

        with torch.no_grad():
            P1, P2 = model(image)
        res = F.interpolate(P1[-1] + P2, size=gt_np.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = normalize_to_unit_interval(res)
        sal_u8 = np.clip(np.round(res * 255.0), 0, 255).astype(np.uint8)

        metrics = evaluate_onekey_metrics(sal_u8, gt_np, num_thresholds=num_thresholds)
        dataset_s.append(float(metrics['Smeasure']))
        dataset_wf.append(float(metrics['wFmeasure']))
        dataset_m.append(float(metrics['MAE']))
        dataset_adp_e.append(float(metrics['adpEm']))
        dataset_threshold_e.append(np.asarray(metrics['threshold_E'], dtype=np.float64))

        cv2.imwrite(str(save_path / name), sal_u8)
        print(f'> {dataset_name} - {name}')

    if not dataset_s:
        print(f'[Warning] No valid samples for {dataset_name}.')
        return {}

    column_e = np.mean(np.stack(dataset_threshold_e, axis=0), axis=0)
    summary = {
        'Smeasure': float(np.mean(dataset_s)),
        'wFmeasure': float(np.mean(dataset_wf)),
        'MAE': float(np.mean(dataset_m)),
        'adpEm': float(np.mean(dataset_adp_e)),
        'meanEm': float(np.mean(column_e)),
        'maxEm': float(np.max(column_e)),
    }
    print('Finished {}: Smeasure={:.4f}, wFmeasure={:.4f}, MAE={:.4f}, adpEm={:.4f}, meanEm={:.4f}, maxEm={:.4f}'.format(
        dataset_name,
        summary['Smeasure'],
        summary['wFmeasure'],
        summary['MAE'],
        summary['adpEm'],
        summary['meanEm'],
        summary['maxEm'],
    ))
    return summary


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = prepare_model(args.pth_path, device)

    datasets = args.datasets if args.datasets else DEFAULT_DATASETS
    ckpt_name = Path(args.pth_path).stem
    save_root = Path(args.save_dir) / ckpt_name
    results: Dict[str, Dict[str, float]] = {}

    for dataset in datasets:
        dataset_root = Path(args.data_root) / dataset
        metrics = evaluate_dataset(
            model,
            device,
            dataset,
            dataset_root,
            save_root,
            args.testsize,
            args.num_thresholds,
        )
        if metrics:
            results[dataset] = metrics

    eval_dir = save_root / 'evaluation_results'
    _save_results_table(results, eval_dir, ckpt_name)
    print('Evaluation completed. Results saved to:', eval_dir)


if __name__ == '__main__':
    main()
