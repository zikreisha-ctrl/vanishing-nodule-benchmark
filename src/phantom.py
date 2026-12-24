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
    nodule_hu: float = 0.0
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


def _base_thorax(cfg):
    S = cfg.size
    cx, cy = S // 2, S // 2
    img = np.full((S, S), cfg.air_hu, dtype=np.float32)
    body = _ellipse(S, cx, cy, rx=S * 0.42, ry=S * 0.38)
    img[body] = cfg.tissue_hu
    lung = _lung_mask(cfg)
    img[lung] = cfg.lung_hu
    spine = _ellipse(S, cx, cy + S * 0.32, rx=S * 0.04, ry=S * 0.04)
    img[spine] = cfg.bone_hu
    return img, lung


def _insert_nodule(img, lung, nx, ny, nodule_size_mm, nodule_hu, cfg):
    S = cfg.size
    radius_px = (nodule_size_mm / 2.0) / cfg.pixel_spacing_mm
    yy, xx = np.mgrid[:S, :S]
    dist = np.sqrt((xx - nx) ** 2 + (yy - ny) ** 2)
    # 1-pixel anti-aliased boundary centered at radius_px, using convex partial-volume blending
    soft = np.clip(0.5 - (dist - radius_px), 0.0, 1.0)
    soft *= lung.astype(np.float32)
    out = img * (1.0 - soft) + float(nodule_hu) * soft
    return out, radius_px


def build_phantom(
    cfg: PhantomConfig,
    nodule_size_mm: float,
    nodule_position: Optional[Tuple[int, int]] = None,
    nodule_hu: Optional[float] = None,
    clearance_px: float = 48.0,
):
    """Build deterministic held-out evaluation phantom with a single isolated nodule.

    Vessels are kept outside ``clearance_px`` of ``nodule_position`` so the
    background annulus measures pure lung parenchyma noise rather than vessel
    variance.
    """
    S = cfg.size
    cx, cy = S // 2, S // 2
    img, lung = _base_thorax(cfg)

    if nodule_position is None:
        nodule_position = (cx + 92, cy)
    nx, ny = nodule_position
    target_hu = cfg.nodule_hu if nodule_hu is None else float(nodule_hu)

    rng = np.random.default_rng(cfg.vessel_seed)
    lung_ys, lung_xs = np.where(lung)
    placed = 0
    attempts = 0
    while placed < 20 and attempts < 400:
        attempts += 1
        idx = int(rng.integers(0, len(lung_ys)))
        vy, vx = int(lung_ys[idx]), int(lung_xs[idx])
        r = int(rng.integers(2, 5))
        if np.hypot(vx - nx, vy - ny) < clearance_px + r:
            continue
        v = _disc(S, vx, vy, r)
        img[v & lung] = cfg.vessel_hu
        placed += 1

    img, radius_px = _insert_nodule(img, lung, nx, ny, nodule_size_mm, target_hu, cfg)

    nodule_mask = _disc(S, nx, ny, radius_px).astype(np.float32) * lung
    roi_radius = max(radius_px - 1.0, 1.0)
    nodule_roi = _disc(S, nx, ny, roi_radius).astype(np.float32) * lung

    return img.astype(np.float32), nodule_mask, nodule_roi, lung


def build_random_training_phantom(
    cfg: PhantomConfig,
    rng: np.random.Generator,
    excluded_position: Optional[Tuple[int, int]] = None,
    exclude_radius_px: float = 48.0,
    return_nodules: bool = False,
):
    """Build a randomized lung CT phantom for leak-free deep denoiser training.

    Randomizes vessel layout, number of nodules (3-6), nodule positions across
    both lungs (avoiding ``excluded_position`` and existing vessels/nodules),
    sizes (2.5-12 mm), and balanced HU contrasts (50% ground-glass [-720, -450] HU,
    50% part-solid/solid [-450, +80] HU).
    """
    S = cfg.size
    img, lung = _base_thorax(cfg)
    lung_ys, lung_xs = np.where(lung)

    vessels = []
    n_vessels = int(rng.integers(15, 28))
    attempts = 0
    while len(vessels) < n_vessels and attempts < 400:
        attempts += 1
        idx = int(rng.integers(0, len(lung_ys)))
        vy, vx = int(lung_ys[idx]), int(lung_xs[idx])
        r = int(rng.integers(2, 5))
        if excluded_position is not None:
            if np.hypot(vx - excluded_position[0], vy - excluded_position[1]) < exclude_radius_px + r:
                continue
        v = _disc(S, vx, vy, r)
        img[v & lung] = cfg.vessel_hu
        vessels.append((vx, vy, r))

    nodules = []
    n_nodules = int(rng.integers(3, 7))
    for k in range(n_nodules):
        is_ggn = (k % 2 == 0) if k < 2 else bool(rng.integers(0, 2))
        nod_hu = float(rng.uniform(-720.0, -450.0) if is_ggn else rng.uniform(-450.0, 80.0))
        size_mm = float(rng.uniform(2.5, 12.0))
        radius_px = (size_mm / 2.0) / cfg.pixel_spacing_mm
        for _try in range(80):
            idx = int(rng.integers(0, len(lung_ys)))
            ny, nx = int(lung_ys[idx]), int(lung_xs[idx])
            if excluded_position is not None:
                if np.hypot(nx - excluded_position[0], ny - excluded_position[1]) < exclude_radius_px + radius_px:
                    continue
            if any(np.hypot(nx - vx, ny - vy) < radius_px + vr + 3.0 for vx, vy, vr in vessels):
                continue
            if any(np.hypot(nx - ox, ny - oy) < radius_px + orad + 4.0 for ox, oy, orad, _ in nodules):
                continue
            img, _ = _insert_nodule(img, lung, nx, ny, size_mm, nod_hu, cfg)
            nodules.append((nx, ny, radius_px, nod_hu))
            break

    out = img.astype(np.float32)
    if return_nodules:
        return out, nodules
    return out


def background_ring_mask(size, nodule_position, inner_px, outer_px, lung_mask):
    yy, xx = np.mgrid[:size, :size]
    nx, ny = nodule_position
    dist = np.sqrt((xx - nx) ** 2 + (yy - ny) ** 2)
    ring = (dist >= inner_px) & (dist <= outer_px) & lung_mask
    return ring.astype(np.float32)
