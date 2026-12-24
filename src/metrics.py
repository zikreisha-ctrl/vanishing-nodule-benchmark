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


def classify_vanishing_threshold(
    doses: Sequence[float],
    retentions: Sequence[float],
    cutoff: float = 50.0,
) -> tuple[Optional[float], str]:
    """Return ``(vanishing_dose_mas, status)`` where retention stays >= cutoff above threshold.

    - ``status == "n/a"``: retention >= cutoff at every tested dose (never vanished).
    - ``status == ">{max_dose}"``: retention < cutoff at the highest tested dose
      (never sustainably recovers within the tested mAs range).
    - ``status == "crossed"``: interpolated dose after the last sub-cutoff point,
      above which all higher tested doses maintain retention >= cutoff.
    """
    order = np.argsort(doses)
    d = np.asarray(doses, dtype=float)[order]
    r = np.asarray(retentions, dtype=float)[order]
    below = np.where(r < cutoff)[0]
    if len(below) == 0:
        return None, "n/a"
    last_below = int(below[-1])
    if last_below == len(d) - 1:
        return None, f">{d[-1]:.0f}"
    vt = float(
        d[last_below]
        + (cutoff - r[last_below]) / (r[last_below + 1] - r[last_below])
        * (d[last_below + 1] - d[last_below])
    )
    return vt, "crossed"


def find_vanishing_threshold(doses, retentions, cutoff=50.0) -> Optional[float]:
    vt, _ = classify_vanishing_threshold(doses, retentions, cutoff=cutoff)
    return vt
