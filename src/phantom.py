"""2D calibrated lung CT digital phantom + nodule masks."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np


@dataclass
class PhantomConfig:
    size: int = 512
    pixel_spacing_mm: float = 0.7
    lung_hu: float = -850.0
    tissue_hu: float = 40.0
    air_hu: float = -1000.0
    bone_hu: float = 500.0
    vessel_hu: float = 60.0
    nodule_hu: float = 30.0
    vessel_seed: int = 42


def _ellipse(size, cx, cy, rx, ry):
    yy, xx = np.mgrid[:size, :size]
    return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0


def _disc(size, cx, cy, radius_px):
    yy, xx = np.mgrid[:size, :size]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= radius_px ** 2


def _lung_mask(cfg):
    S = cfg.size
    cx, cy = S // 2, S // 2
    left = _ellipse(S, cx - S * 0.18, cy, rx=S * 0.16, ry=S * 0.30)
    right = _ellipse(S, cx + S * 0.18, cy, rx=S * 0.16, ry=S * 0.30)
    return left | right


def build_phantom(cfg, nodule_size_mm, nodule_position=None):
    S = cfg.size
    cx, cy = S // 2, S // 2

    img = np.full((S, S), cfg.air_hu, dtype=np.float32)
    body = _ellipse(S, cx, cy, rx=S * 0.42, ry=S * 0.38)
    img[body] = cfg.tissue_hu
    lung = _lung_mask(cfg)
    img[lung] = cfg.lung_hu
    spine = _ellipse(S, cx, cy + S * 0.32, rx=S * 0.04, ry=S * 0.04)
    img[spine] = cfg.bone_hu

    rng = np.random.default_rng(cfg.vessel_seed)
    lung_ys, lung_xs = np.where(lung)
    for _ in range(20):
        idx = rng.integers(0, len(lung_ys))
        vy, vx = int(lung_ys[idx]), int(lung_xs[idx])
        r = int(rng.integers(2, 5))
        v = _disc(S, vx, vy, r)
        img[v & lung] = cfg.vessel_hu

    if nodule_position is None:
        nodule_position = (cx + 92, cy)
    nx, ny = nodule_position
    radius_px = (nodule_size_mm / 2.0) / cfg.pixel_spacing_mm

    yy, xx = np.mgrid[:S, :S]
    dist = np.sqrt((xx - nx) ** 2 + (yy - ny) ** 2)
    soft = np.clip(1.0 - (dist - (radius_px - 1.0)) / 2.0, 0.0, 1.0)
    soft *= lung.astype(np.float32)
    img = img + (cfg.nodule_hu - cfg.lung_hu) * soft

    nodule_mask = _disc(S, nx, ny, radius_px).astype(np.float32) * lung
    roi_radius = max(radius_px - 1.5, 0.5)
    nodule_roi = _disc(S, nx, ny, roi_radius).astype(np.float32) * lung

    return img.astype(np.float32), nodule_mask, nodule_roi, lung


def background_ring_mask(size, nodule_position, inner_px, outer_px, lung_mask):
    yy, xx = np.mgrid[:size, :size]
    nx, ny = nodule_position
    dist = np.sqrt((xx - nx) ** 2 + (yy - ny) ** 2)
    ring = (dist >= inner_px) & (dist <= outer_px) & lung_mask
    return ring.astype(np.float32)
