"""Nodule-preservation metrics + Vanishing-Threshold detector."""
from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
from skimage.metrics import structural_similarity as ssim


def contrast_retention(clean_hu, denoised_hu, nodule_roi, bg_roi):
    m = nodule_roi > 0.5
    b = bg_roi > 0.5
    c_clean = float(clean_hu[m].mean() - clean_hu[b].mean())
    c_den = float(denoised_hu[m].mean() - denoised_hu[b].mean())
    if abs(c_clean) < 1e-6:
        return float("nan")
    return 100.0 * c_den / c_clean


def cnr(image_hu, nodule_roi, bg_roi):
    m = nodule_roi > 0.5
    b = bg_roi > 0.5
    contrast = abs(float(image_hu[m].mean() - image_hu[b].mean()))
    noise = float(image_hu[b].std())
    return contrast / (noise + 1e-8)


def psnr(clean_hu, denoised_hu):
    a = np.clip((clean_hu + 1000.0) / 2000.0, 0, 1)
    b = np.clip((denoised_hu + 1000.0) / 2000.0, 0, 1)
    mse = float(np.mean((a - b) ** 2))
    if mse < 1e-10:
        return float("inf")
    return float(10.0 * np.log10(1.0 / mse))


def ssim_hu(clean_hu, denoised_hu):
    a = np.clip((clean_hu + 1000.0) / 2000.0, 0, 1).astype(np.float32)
    b = np.clip((denoised_hu + 1000.0) / 2000.0, 0, 1).astype(np.float32)
    return float(ssim(a, b, data_range=1.0))


def find_vanishing_threshold(doses, retentions, cutoff=50.0) -> Optional[float]:
    order = np.argsort(doses)
    d = np.asarray(doses, dtype=float)[order]
    r = np.asarray(retentions, dtype=float)[order]
    for i in range(1, len(d)):
        if r[i - 1] < cutoff <= r[i]:
            return float(d[i - 1] + (cutoff - r[i - 1]) /
                         (r[i] - r[i - 1]) * (d[i] - d[i - 1]))
    return None
