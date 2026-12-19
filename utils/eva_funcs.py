"""MATLAB-aligned evaluation metrics used by OnekeyEvaluationCode.

This module mirrors the logic from:
- StructureMeasure.m
- S_object.m / S_region.m
- original_WFb.m
- Fmeasure_calu.m
- Enhancedmeasure.m
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import convolve, distance_transform_edt

EPS = np.finfo(np.float64).eps
DEFAULT_NUM_THRESHOLDS = 256


def _as_numpy_2d(arr) -> np.ndarray:
    if hasattr(arr, 'detach'):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f'Expected 2D array after squeeze, got shape {arr.shape}')
    return arr


def normalize_to_unit_interval(saliency_map: np.ndarray) -> np.ndarray:
    saliency_map = np.asarray(saliency_map, dtype=np.float64)
    min_value = saliency_map.min()
    max_value = saliency_map.max()
    if max_value > min_value:
        return (saliency_map - min_value) / (max_value - min_value)
    return np.zeros_like(saliency_map, dtype=np.float64)


def _to_double_saliency(saliency_map: np.ndarray) -> np.ndarray:
    saliency_map = _as_numpy_2d(saliency_map)
    if np.issubdtype(saliency_map.dtype, np.integer):
        saliency_map = saliency_map.astype(np.float64) / 255.0
    else:
        saliency_map = saliency_map.astype(np.float64)
    return saliency_map


def _to_logical_gt(gt_map: np.ndarray) -> np.ndarray:
    gt_map = _as_numpy_2d(gt_map)
    if gt_map.dtype == np.bool_:
        return gt_map
    if np.issubdtype(gt_map.dtype, np.floating):
        return gt_map > 0.5
    if gt_map.max() <= 1:
        return gt_map > 0
    return gt_map > 128


def prepare_sal_gt(saliency_map: np.ndarray, gt_map: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sal = _to_double_saliency(saliency_map)
    gt = _to_logical_gt(gt_map)
    if sal.shape != gt.shape:
        raise ValueError(f'Shape mismatch: {sal.shape} vs {gt.shape}')
    sal = normalize_to_unit_interval(sal)
    return sal, gt


def _matlab_round_positive(x: float) -> int:
    # MATLAB round uses ties-away-from-zero, and all inputs here are non-negative.
    return int(np.floor(x + 0.5))


def _fspecial_gaussian(size: int = 7, sigma: float = 5.0) -> np.ndarray:
    coords = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    yy, xx = np.meshgrid(coords, coords, indexing='ij')
    kernel = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    kernel_sum = kernel.sum()
    if kernel_sum != 0:
        kernel = kernel / kernel_sum
    return kernel


def structure_measure(prediction: np.ndarray, gt: np.ndarray) -> float:
    y = gt.mean()
    if y == 0:
        return float(1.0 - prediction.mean())
    if y == 1:
        return float(prediction.mean())
    alpha = 0.5
    q = alpha * _s_object(prediction, gt) + (1.0 - alpha) * _s_region(prediction, gt)
    return float(max(q, 0.0))


def _s_object(prediction: np.ndarray, gt: np.ndarray) -> float:
    prediction_fg = prediction.copy()
    prediction_fg[~gt] = 0.0
    o_fg = _object(prediction_fg, gt)

    prediction_bg = 1.0 - prediction
    prediction_bg[gt] = 0.0
    o_bg = _object(prediction_bg, ~gt)

    u = gt.mean()
    return float(u * o_fg + (1.0 - u) * o_bg)


def _object(prediction: np.ndarray, gt: np.ndarray) -> float:
    values = prediction[gt]
    x = values.mean()
    sigma_x = values.std(ddof=1) if values.size > 1 else 0.0
    return float(2.0 * x / (x * x + 1.0 + sigma_x + EPS))


def _centroid(gt: np.ndarray) -> Tuple[int, int]:
    rows, cols = gt.shape
    if gt.sum() == 0:
        x = _matlab_round_positive(cols / 2.0)
        y = _matlab_round_positive(rows / 2.0)
    else:
        total = gt.sum()
        i = np.arange(1, cols + 1, dtype=np.float64)
        j = np.arange(1, rows + 1, dtype=np.float64)
        x = _matlab_round_positive((gt.sum(axis=0) * i).sum() / total)
        y = _matlab_round_positive((gt.sum(axis=1) * j).sum() / total)
    return x, y


def _divide_gt(gt: np.ndarray, x: int, y: int):
    hei, wid = gt.shape
    area = wid * hei
    lt = gt[:y, :x]
    rt = gt[:y, x:wid]
    lb = gt[y:hei, :x]
    rb = gt[y:hei, x:wid]
    w1 = (x * y) / area
    w2 = ((wid - x) * y) / area
    w3 = (x * (hei - y)) / area
    w4 = 1.0 - w1 - w2 - w3
    return lt, rt, lb, rb, w1, w2, w3, w4


def _divide_prediction(prediction: np.ndarray, x: int, y: int):
    hei, wid = prediction.shape
    lt = prediction[:y, :x]
    rt = prediction[:y, x:wid]
    lb = prediction[y:hei, :x]
    rb = prediction[y:hei, x:wid]
    return lt, rt, lb, rb


def _ssim(prediction: np.ndarray, gt: np.ndarray) -> float:
    d_gt = gt.astype(np.float64)
    hei, wid = prediction.shape
    n = wid * hei

    x = prediction.mean()
    y = d_gt.mean()
    sigma_x2 = np.sum((prediction - x) ** 2) / (n - 1 + EPS)
    sigma_y2 = np.sum((d_gt - y) ** 2) / (n - 1 + EPS)
    sigma_xy = np.sum((prediction - x) * (d_gt - y)) / (n - 1 + EPS)

    alpha = 4.0 * x * y * sigma_xy
    beta = (x * x + y * y) * (sigma_x2 + sigma_y2)

    if alpha != 0:
        return float(alpha / (beta + EPS))
    if alpha == 0 and beta == 0:
        return 1.0
    return 0.0


def _s_region(prediction: np.ndarray, gt: np.ndarray) -> float:
    x, y = _centroid(gt)
    gt_1, gt_2, gt_3, gt_4, w1, w2, w3, w4 = _divide_gt(gt, x, y)
    pred_1, pred_2, pred_3, pred_4 = _divide_prediction(prediction, x, y)
    q1 = _ssim(pred_1, gt_1)
    q2 = _ssim(pred_2, gt_2)
    q3 = _ssim(pred_3, gt_3)
    q4 = _ssim(pred_4, gt_4)
    return float(w1 * q1 + w2 * q2 + w3 * q3 + w4 * q4)


def weighted_fmeasure(prediction: np.ndarray, gt: np.ndarray) -> float:
    d_gt = gt.astype(np.float64)
    error = np.abs(prediction - d_gt)

    dst, idxt = distance_transform_edt(~gt, return_distances=True, return_indices=True)

    kernel = _fspecial_gaussian(7, 5)
    et = error.copy()
    bg = ~gt
    et[bg] = et[idxt[0][bg], idxt[1][bg]]
    ea = convolve(et, kernel, mode='constant', cval=0.0)

    min_e_ea = error.copy()
    mask = gt & (ea < error)
    min_e_ea[mask] = ea[mask]

    b = np.ones_like(d_gt)
    b[bg] = 2.0 - np.exp(np.log(1.0 - 0.5) / 5.0 * dst[bg])
    ew = min_e_ea * b

    tpw = d_gt.sum() - ew[gt].sum()
    fpw = ew[bg].sum()
    r = 1.0 - ew[gt].mean()
    p = tpw / (EPS + tpw + fpw)
    q = (2.0 * r * p) / (EPS + r + p)
    return float(q)


def fmeasure_calu(s_map: np.ndarray, gt_map: np.ndarray, threshold: float) -> Tuple[float, float, float]:
    if threshold > 1:
        threshold = 1.0

    label3 = np.zeros_like(s_map, dtype=np.uint8)
    label3[s_map >= threshold] = 1

    num_rec = np.count_nonzero(label3 == 1)
    label_and = (label3 == 1) & (gt_map == 1)
    num_and = np.count_nonzero(label_and == 1)
    num_obj = np.sum(gt_map)

    if num_and == 0:
        return 0.0, 0.0, 0.0

    pre = num_and / num_rec
    rec = num_and / num_obj
    f_measure = (1.3 * pre * rec) / (0.3 * pre + rec)
    return float(pre), float(rec), float(f_measure)


def enhanced_measure(binary_saliency: np.ndarray, gt: np.ndarray) -> float:
    fm = binary_saliency.astype(bool)
    gt = gt.astype(bool)

    d_fm = fm.astype(np.float64)
    d_gt = gt.astype(np.float64)

    if d_gt.sum() == 0:
        enhanced_matrix = 1.0 - d_fm
    elif np.sum(~gt) == 0:
        enhanced_matrix = d_fm
    else:
        mu_fm = d_fm.mean()
        mu_gt = d_gt.mean()
        align_fm = d_fm - mu_fm
        align_gt = d_gt - mu_gt
        align_matrix = 2.0 * (align_gt * align_fm) / (align_gt * align_gt + align_fm * align_fm + EPS)
        enhanced_matrix = ((align_matrix + 1.0) ** 2) / 4.0

    h, w = gt.shape
    return float(np.sum(enhanced_matrix) / (h * w - 1 + EPS))


def mae(prediction: np.ndarray, gt: np.ndarray) -> float:
    d_gt = gt.astype(np.float64)
    return float(np.mean(np.abs(d_gt - prediction)))


def evaluate_onekey_metrics(
    saliency_map: np.ndarray,
    gt_map: np.ndarray,
    num_thresholds: int = DEFAULT_NUM_THRESHOLDS,
) -> Dict[str, np.ndarray | float]:
    sal, gt = prepare_sal_gt(saliency_map, gt_map)
    gt_double = gt.astype(np.float64)

    thresholds = np.linspace(1.0, 0.0, num_thresholds, dtype=np.float64)
    threshold_e = np.zeros(num_thresholds, dtype=np.float64)

    adp_threshold = min(2.0 * np.mean(sal), 1.0)
    adp_binary_sal = np.zeros_like(sal, dtype=np.uint8)
    adp_binary_sal[sal > adp_threshold] = 1
    adp_em = enhanced_measure(adp_binary_sal, gt)

    for i, threshold in enumerate(thresholds):
        binary_sal = np.zeros_like(sal, dtype=np.uint8)
        binary_sal[sal > threshold] = 1
        threshold_e[i] = enhanced_measure(binary_sal, gt)

    return {
        'Smeasure': structure_measure(sal, gt),
        'wFmeasure': weighted_fmeasure(sal, gt),
        'MAE': mae(sal, gt_double),
        'adpEm': adp_em,
        'threshold_E': threshold_e,
        'meanEm': float(threshold_e.mean()),
        'maxEm': float(threshold_e.max()),
    }


def eval_mae(pred, gt) -> float:
    pred_np = _as_numpy_2d(pred).astype(np.float64)
    gt_np = _as_numpy_2d(gt).astype(np.float64)
    return float(np.mean(np.abs(pred_np - gt_np)))


def eval_Smeasure(pred, gt) -> float:
    pred_np = _as_numpy_2d(pred).astype(np.float64)
    gt_np = _as_numpy_2d(gt).astype(np.float64) > 0.5
    return structure_measure(pred_np, gt_np)


def eval_wFmeasure(pred, gt) -> float:
    pred_np = _as_numpy_2d(pred).astype(np.float64)
    gt_np = _as_numpy_2d(gt).astype(np.float64) > 0.5
    return weighted_fmeasure(pred_np, gt_np)


def fun_eval_pr(pred, gt, num: int = 255):
    pred_np = _as_numpy_2d(pred).astype(np.float64)
    gt_np = (_as_numpy_2d(gt).astype(np.float64) > 0.5).astype(np.float64)
    thresholds = np.linspace(1.0, 0.0, num, dtype=np.float64)
    precision = np.zeros(num, dtype=np.float64)
    recall = np.zeros(num, dtype=np.float64)
    for i, threshold in enumerate(thresholds):
        p, r, _ = fmeasure_calu(pred_np, gt_np, threshold)
        precision[i] = p
        recall[i] = r
    return precision, recall


def fun_eval_e(pred, gt, num: int = DEFAULT_NUM_THRESHOLDS) -> float:
    pred_np = _as_numpy_2d(pred).astype(np.float64)
    gt_np = _as_numpy_2d(gt).astype(np.float64) > 0.5
    thresholds = np.linspace(1.0, 0.0, num, dtype=np.float64)
    scores = np.zeros(num, dtype=np.float64)
    for i, threshold in enumerate(thresholds):
        scores[i] = enhanced_measure(pred_np > threshold, gt_np)
    return float(scores.mean())


__all__ = [
    'DEFAULT_NUM_THRESHOLDS',
    'enhanced_measure',
    'eval_Smeasure',
    'eval_mae',
    'eval_wFmeasure',
    'evaluate_onekey_metrics',
    'fmeasure_calu',
    'fun_eval_e',
    'fun_eval_pr',
    'mae',
    'normalize_to_unit_interval',
    'prepare_sal_gt',
    'structure_measure',
    'weighted_fmeasure',
]
