"""Reflection augmentation utilities for RAPIR-Net training."""
from __future__ import annotations

import os
import random
from typing import Iterable, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _to_device_mean_std(device):
    return IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)


def denormalize_image(x: torch.Tensor) -> torch.Tensor:
    device = x.device
    mean, std = _to_device_mean_std(device)
    return (x * std + mean).clamp(0.0, 1.0)


def normalize_image(x: torch.Tensor) -> torch.Tensor:
    device = x.device
    mean, std = _to_device_mean_std(device)
    return (x - mean) / std


def gaussian_kernel_2d(kernel_size: int, sigma: float, device) -> torch.Tensor:
    coords = torch.arange(kernel_size, dtype=torch.float32, device=device)
    coords = coords - (kernel_size - 1) / 2.0
    g1d = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    weight = g2d.view(1, 1, kernel_size, kernel_size).repeat(3, 1, 1, 1)
    return weight


def apply_gaussian_blur(img: torch.Tensor, sigma: float, kernel_size: int = 21) -> torch.Tensor:
    device = img.device
    weight = gaussian_kernel_2d(kernel_size, sigma, device)
    padding = kernel_size // 2
    return F.conv2d(img, weight, padding=padding, groups=3)


def radial_mask(height: int, width: int, device) -> torch.Tensor:
    yy = torch.arange(height, device=device, dtype=torch.float32).view(-1, 1)
    xx = torch.arange(width, device=device, dtype=torch.float32).view(1, -1)
    cy = height // 2
    cx = width // 2
    sigma_g = float(max(height, width)) / 2.0
    dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
    g = torch.exp(-dist2 / (2.0 * sigma_g * sigma_g))
    g = (g - g.min()) / (g.max() - g.min() + 1e-8)
    return g.view(1, 1, height, width)


def blend_with_reflection(T_rgb01: torch.Tensor, R_rgb01: torch.Tensor, sigma_blur: float, alpha_att: float) -> torch.Tensor:
    assert T_rgb01.shape == R_rgb01.shape
    N, _, H, W = T_rgb01.shape
    R_blur = apply_gaussian_blur(R_rgb01, sigma=sigma_blur, kernel_size=21)
    g = radial_mask(H, W, T_rgb01.device).expand(N, 1, H, W).repeat(1, 3, 1, 1)
    R_transparent = R_blur * g
    result = T_rgb01 * (1.2 - alpha_att) + R_transparent * alpha_att
    return result.clamp(0.0, 1.0)


def derive_reflection_dir(train_path: str, explicit_reflection_dir: str | None = None) -> str:
    if explicit_reflection_dir:
        return explicit_reflection_dir
    parent = os.path.dirname(train_path.rstrip('/\\'))
    return os.path.join(parent, 'reflection_layer')


def list_reflection_files(reflection_dir: str) -> List[str]:
    if not os.path.isdir(reflection_dir):
        raise FileNotFoundError(f'Reflection directory not found: {reflection_dir}')
    allowed = {'.jpg', '.jpeg', '.png', '.bmp', '.ppm', '.JPG', '.JPEG', '.PNG', '.BMP', '.PPM'}
    files = [os.path.join(reflection_dir, f) for f in os.listdir(reflection_dir)
             if os.path.splitext(f)[1] in allowed]
    if not files:
        raise RuntimeError(f'No reflection images found in {reflection_dir}')
    return files


def load_reflection_image(path: str, target_h: int, target_w: int, device) -> torch.Tensor:
    with Image.open(path) as im:
        im = im.convert('RGB')
        tensor = TF.to_tensor(im).unsqueeze(0)
    tensor = F.interpolate(tensor, size=(target_h, target_w), mode='bilinear', align_corners=False)
    return tensor.to(device)


def sample_reflection_tensor(reflection_files: Sequence[str], size: Tuple[int, int], device) -> torch.Tensor:
    path = random.choice(reflection_files)
    h, w = size
    return load_reflection_image(path, h, w, device)


def apply_gpu_reflection(
    inputs: torch.Tensor,
    reflection_files: Sequence[str],
    sigma_range: Tuple[float, float],
    alpha_range: Tuple[float, float],
    microbatch: int = 0,
) -> torch.Tensor:
    if not reflection_files:
        return inputs
    device = inputs.device
    rgb_inputs = denormalize_image(inputs)
    batch, _, h, w = rgb_inputs.shape
    results: List[torch.Tensor] = []
    step = microbatch if microbatch and microbatch > 0 else batch
    for start in range(0, batch, step):
        end = min(start + step, batch)
        chunk = rgb_inputs[start:end]
        blended_list: List[torch.Tensor] = []
        for img in chunk:
            img = img.unsqueeze(0)
            reflection = sample_reflection_tensor(reflection_files, (h, w), device)
            sigma = random.uniform(*sigma_range)
            alpha = random.uniform(*alpha_range)
            blended = blend_with_reflection(img, reflection, sigma, alpha)
            blended_list.append(blended)
        blended_chunk = torch.cat(blended_list, dim=0)
        results.append(blended_chunk)
    blended_rgb = torch.cat(results, dim=0)
    return normalize_image(blended_rgb)


def parse_range(values: Iterable[float], default: Tuple[float, float]) -> Tuple[float, float]:
    vals = list(values)
    if len(vals) == 0:
        return default
    if len(vals) == 1:
        return (vals[0], vals[0])
    return (vals[0], vals[1])

__all__ = [
    'apply_gpu_reflection',
    'derive_reflection_dir',
    'list_reflection_files',
    'parse_range',
]
