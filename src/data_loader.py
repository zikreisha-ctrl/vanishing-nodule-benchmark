"""Real LIDC-IDRI 2D slice loader via medmnist.NoduleMNIST3D (optional)."""
from __future__ import annotations
from typing import List, Tuple
import numpy as np

_HU_MIN, _HU_MAX = -1000.0, 400.0


def _to_hu(x):
    return (x.astype(np.float32) / 255.0) * (_HU_MAX - _HU_MIN) + _HU_MIN


def _resize_to(img, size=512):
    if img.shape[0] == size and img.shape[1] == size:
        return img
    idx = np.linspace(0, img.shape[0] - 1, size).astype(int)
    idy = np.linspace(0, img.shape[1] - 1, size).astype(int)
    return img[np.ix_(idy, idx)]


def load_lidc_slices(split="test", max_volumes=20, upsize=512) -> List[Tuple[np.ndarray, np.ndarray]]:
    try:
        from medmnist import NoduleMNIST3D
    except ImportError as e:
        raise ImportError(
            "medmnist not installed. `pip install medmnist`. "
            "Phantom pipeline does not need it."
        ) from e

    ds = NoduleMNIST3D(split=split, download=True, as_rgb=False)
    out = []
    for i in range(min(max_volumes, len(ds))):
        vol, label = ds[i]
        vol = np.asarray(vol)[0]
        lbl = int(np.asarray(label).ravel()[0])
        for axis in range(3):
            for k in range(vol.shape[axis]):
                sl = np.take(vol, k, axis=axis).astype(np.float32)
                if sl.std() < 1.0:
                    continue
                mask = (sl > np.percentile(sl, 99)).astype(np.float32) if lbl else np.zeros_like(sl)
                img_hu = _resize_to(_to_hu(sl), upsize)
                mask = _resize_to(mask, upsize)
                out.append((img_hu, mask))
    return out
