"""Real LIDC-IDRI 2D slice loader via medmnist.NoduleMNIST3D (optional)."""
from __future__ import annotations
from typing import List, Tuple
import numpy as np

_HU_MIN, _HU_MAX = -1000.0, 400.0


def _to_hu(x):
    return (x.astype(np.float32) / 255.0) * (_HU_MAX - _HU_MIN) + _HU_MIN


def _resize_to(img, size=512, order=1):
    if img.shape[0] == size and img.shape[1] == size:
        return img.astype(np.float32)
    from scipy.ndimage import zoom
    zy = size / float(img.shape[0])
    zx = size / float(img.shape[1])
    return zoom(img.astype(np.float32), (zy, zx), order=order).astype(np.float32)


def _center_disc_mask(h: int, w: int, radius_frac: float = 0.22) -> np.ndarray:
    yy, xx = np.mgrid[:h, :w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = radius_frac * min(h, w)
    return (((yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2).astype(np.float32)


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
            mid = vol.shape[axis] // 2
            for k in (mid - 1, mid, mid + 1):
                if k < 0 or k >= vol.shape[axis]:
                    continue
                sl = np.take(vol, k, axis=axis).astype(np.float32)
                if sl.std() < 1.0:
                    continue
                mask = _center_disc_mask(sl.shape[0], sl.shape[1]) if lbl else np.zeros_like(sl)
                img_hu = _resize_to(_to_hu(sl), upsize, order=1)
                mask = _resize_to(mask, upsize, order=0)
                out.append((img_hu, mask))
    return out


# ---------------------------------------------------------------------------
# Real-CT validation loader (NoduleMNIST3D, native 28x28, normalized [0, 1]).
#
# NOTE on the legacy ``load_lidc_slices`` above: it rescales uint8 values to a
# nominal HU range and treats ``label`` as nodule presence. NoduleMNIST3D
# crops are pre-windowed uint8 and EVERY sample contains a nodule (label =
# benign vs. malignant), so the real-CT benchmark below uses normalized
# intensity only and ignores the label.
# ---------------------------------------------------------------------------
def load_nodulemnist_volumes(split: str = "test", max_volumes: int | None = None):
    """Return a float32 array ``(N, 28, 28, 28)`` in [0, 1] for one official split."""
    if split not in ("train", "val", "test"):
        raise ValueError("split must be 'train', 'val' or 'test'")
    try:
        from medmnist import NoduleMNIST3D
    except ImportError as e:
        raise ImportError("medmnist not installed. `pip install medmnist`.") from e
    ds = NoduleMNIST3D(split=split, download=True, as_rgb=False)
    n = len(ds) if max_volumes is None else min(max_volumes, len(ds))
    vols = np.stack([np.asarray(ds[i][0])[0] for i in range(n)]).astype(np.float32)
    if vols.max() > 1.5:
        vols = vols / 255.0
    return vols
