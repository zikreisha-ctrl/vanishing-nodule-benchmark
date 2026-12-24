"""Unified denoising interface: classical (NLM, TV) + PyTorch (DnCNN, U-Net)."""
from __future__ import annotations
from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn

from skimage.restoration import denoise_nl_means, denoise_tv_chambolle


def _hu_to_unit(img_hu):
    return np.clip((img_hu + 1000.0) / 2000.0, 0.0, 1.0).astype(np.float32)


def _unit_to_hu(img_u):
    return (img_u.astype(np.float32) * 2000.0 - 1000.0)


def _estimate_unit_sigma(u: np.ndarray) -> float:
    """Blind 2D Haar-detail MAD noise estimator in normalized [0, 1] units.

    Excludes clipped air pixels (u <= 0.01) so zero-clipped background outside
    the body does not bias the median downward.
    """
    hh = 0.5 * (u[:-1, :-1] - u[:-1, 1:] - u[1:, :-1] + u[1:, 1:])
    valid = (u[:-1, :-1] > 0.01) & (u[1:, 1:] > 0.01)
    vals = np.abs(hh[valid]) if np.any(valid) else np.abs(hh)
    sig = float(np.median(vals) / 0.67448975)
    return max(sig, 1e-4)


def nlm_denoise(image_hu, h: Optional[float] = None, h_factor: float = 1.15,
                patch_size: int = 5, patch_distance: int = 6, **_):
    u = _hu_to_unit(image_hu)
    sigma_est = _estimate_unit_sigma(u)
    h_eff = float(h) if h is not None else float(h_factor * sigma_est)
    out = denoise_nl_means(
        u, h=h_eff, sigma=sigma_est,
        patch_size=patch_size, patch_distance=patch_distance, fast_mode=True,
    )
    return _unit_to_hu(out)


def tv_denoise(image_hu, weight: Optional[float] = None, weight_factor: float = 2.0, **_):
    u = _hu_to_unit(image_hu)
    if weight is not None:
        w_eff = float(weight)
    else:
        w_eff = float(weight_factor * _estimate_unit_sigma(u))
    out = denoise_tv_chambolle(u, weight=w_eff)
    return _unit_to_hu(out)


class DnCNN(nn.Module):
    def __init__(self, depth=17, channels=64):
        super().__init__()
        layers = [nn.Conv2d(1, channels, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(channels, channels, 3, padding=1),
                       nn.BatchNorm2d(channels), nn.ReLU(inplace=True)]
        layers.append(nn.Conv2d(channels, 1, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return x - self.net(x)


class LightUNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.down1 = nn.Sequential(_conv(1, base), _conv(base, base))
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = nn.Sequential(_conv(base, base * 2), _conv(base * 2, base * 2))
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = nn.Sequential(_conv(base * 2, base), _conv(base, base))
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(self.pool1(d1))
        u1 = self.up1(d2)
        if u1.shape[-2:] != d1.shape[-2:]:
            u1 = nn.functional.interpolate(u1, size=d1.shape[-2:], mode="nearest")
        merged = torch.cat([u1, d1], dim=1)
        return x - self.out(self.dec1(merged))


def _conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True))


_MODEL_CACHE: Dict[str, nn.Module] = {}


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_tensor(img_hu):
    return torch.from_numpy((img_hu / 1000.0).astype(np.float32))[None, None]


def _from_tensor(t):
    return (t.detach().cpu().numpy()[0, 0] * 1000.0).astype(np.float32)


def _extract_patches(cleans, noisys, patch_size, patches_per_image, gen):
    """Extract matched random (clean, noisy) spatial patches for efficient training."""
    n, _, h, w = cleans.shape
    if patch_size is None or patch_size >= min(h, w):
        return cleans, noisys
    c_patches, n_patches = [], []
    for i in range(n):
        ys = torch.randint(0, h - patch_size + 1, (patches_per_image,), generator=gen)
        xs = torch.randint(0, w - patch_size + 1, (patches_per_image,), generator=gen)
        for y0, x0 in zip(ys.tolist(), xs.tolist()):
            c_patches.append(cleans[i:i + 1, :, y0:y0 + patch_size, x0:x0 + patch_size])
            n_patches.append(noisys[i:i + 1, :, y0:y0 + patch_size, x0:x0 + patch_size])
    return torch.cat(c_patches, dim=0), torch.cat(n_patches, dim=0)


def train_deep_denoiser(kind, clean_noisy_pairs, epochs=40, lr=1e-3,
                        batch=16, patch_size=128, patches_per_image=8,
                        seed=0, **arch_kwargs):
    torch.manual_seed(seed)
    if kind == "dncnn":
        model = DnCNN(depth=arch_kwargs.get("depth", 17),
                      channels=arch_kwargs.get("channels", 64))
    elif kind == "unet":
        model = LightUNet(base=arch_kwargs.get("base_channels", 32))
    else:
        raise ValueError(f"unknown deep model: {kind}")

    dev = _device()
    model = model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    loss_fn = nn.MSELoss()

    cleans_full = torch.cat([_to_tensor(c) for c, _ in clean_noisy_pairs], dim=0)
    noisys_full = torch.cat([_to_tensor(n) for _, n in clean_noisy_pairs], dim=0)

    gen = torch.Generator()
    gen.manual_seed(seed)
    cleans, noisys = _extract_patches(
        cleans_full, noisys_full, patch_size, patches_per_image, gen,
    )
    n = cleans.shape[0]

    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    micro = min(batch, 8) if use_amp else min(batch, 4)

    for _ep in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch):
            batch_idx = perm[i:i + batch]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(batch_idx), micro):
                idx = batch_idx[j:j + micro]
                x = noisys[idx].to(dev)
                y = cleans[idx].to(dev)
                weight = len(idx) / len(batch_idx)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss = loss_fn(model(x), y) * weight
                scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
    model.eval()
    if use_amp:
        torch.cuda.empty_cache()
    return model


def deep_denoise(image_hu, model):
    dev = _device()
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
        y = model(_to_tensor(image_hu).to(dev))
    return _from_tensor(y)


def denoise(image_hu, method, **kwargs):
    if method == "none":
        return image_hu.copy()
    if method == "nlm":
        return nlm_denoise(image_hu, **kwargs)
    if method == "tv":
        return tv_denoise(image_hu, **kwargs)
    if method in ("dncnn", "unet"):
        return deep_denoise(image_hu, kwargs["model"])
    raise ValueError(f"unknown denoiser: {method}")
