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


def _estimate_tensor_sigma(x: torch.Tensor) -> torch.Tensor:
    """Blind 2D Haar-detail MAD noise std estimator in tensor units (HU / 1000).

    Excludes exterior air (x <= -0.98, i.e. <= -980 HU) when body/lung pixels
    are present so low-attenuation air outside the body does not bias sigma low.
    Returns shape ``(B, 1, 1, 1)``.
    """
    hh = 0.5 * (x[:, :, :-1, :-1] - x[:, :, :-1, 1:] - x[:, :, 1:, :-1] + x[:, :, 1:, 1:])
    valid = (x[:, :, :-1, :-1] > -0.98) & (x[:, :, 1:, 1:] > -0.98)
    out = []
    for b in range(x.shape[0]):
        vb = hh[b][valid[b]].abs()
        if vb.numel() < 64:
            vb = hh[b].abs().reshape(-1)
        sig = torch.median(vb) / 0.67448975
        out.append(sig.clamp(min=1e-3))
    return torch.stack(out, dim=0).view(x.shape[0], 1, 1, 1)


def _init_denoiser_weights(module: nn.Module, tail_layer: nn.Conv2d) -> None:
    """He-normal init for ReLU convs + 0.1x output scaling for fast, stable residual learning."""
    for mod in module.modules():
        if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(mod.weight, nonlinearity="relu")
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
    tail_layer.weight.data.mul_(0.1)


def _conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True))


class _ResBlock(nn.Module):
    """Crop-size-invariant local residual block avoiding cross-dose BatchNorm drift."""
    def __init__(self, channels: int):
        super().__init__()
        self.c1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.act = nn.ReLU(inplace=True)
        self.c2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        return x + 0.2 * self.c2(self.act(self.c1(x)))


class DnCNN(nn.Module):
    """Noise-adaptive residual DnCNN conditioned on a blind noise-level map (FFDNet/DRUNet style).

    Uses residual blocks with He initialization instead of BatchNorm so mixed-dose
    mini-batches (5-200 mAs) neither suffer 17-layer activation decay nor corrupt
    running variance statistics across noise regimes.
    """
    def __init__(self, depth=17, channels=64):
        super().__init__()
        self.head = _conv(2, channels)
        n_blocks = max((depth - 2) // 2, 1)
        self.body = nn.Sequential(*[_ResBlock(channels) for _ in range(n_blocks)])
        self.tail = nn.Conv2d(channels, 1, 3, padding=1)
        _init_denoiser_weights(self, self.tail)

    def forward(self, x, sigma: Optional[torch.Tensor] = None):
        if sigma is None:
            sigma = _estimate_tensor_sigma(x)
        smap = sigma.to(dtype=x.dtype, device=x.device).expand_as(x)
        h = self.head(torch.cat([x, smap], dim=1))
        h = self.body(h)
        return x - smap * self.tail(h)


class LightUNet(nn.Module):
    """Noise-adaptive 2-level residual U-Net conditioned on a blind noise-level map."""
    def __init__(self, base=32):
        super().__init__()
        self.down1 = nn.Sequential(_conv(2, base), _conv(base, base))
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = nn.Sequential(_conv(base, base * 2), _conv(base * 2, base * 2))
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = nn.Sequential(_conv(base * 2, base), _conv(base, base))
        self.out = nn.Conv2d(base, 1, 1)
        _init_denoiser_weights(self, self.out)

    def forward(self, x, sigma: Optional[torch.Tensor] = None):
        if sigma is None:
            sigma = _estimate_tensor_sigma(x)
        smap = sigma.to(dtype=x.dtype, device=x.device).expand_as(x)
        inp = torch.cat([x, smap], dim=1)
        d1 = self.down1(inp)
        d2 = self.down2(self.pool1(d1))
        u1 = self.up1(d2)
        if u1.shape[-2:] != d1.shape[-2:]:
            u1 = nn.functional.interpolate(u1, size=d1.shape[-2:], mode="nearest")
        merged = torch.cat([u1, d1], dim=1)
        return x - smap * self.out(self.dec1(merged))


_MODEL_CACHE: Dict[str, nn.Module] = {}


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_tensor(img_hu):
    return torch.from_numpy((img_hu / 1000.0).astype(np.float32))[None, None]


def _from_tensor(t):
    return (t.detach().cpu().numpy()[0, 0] * 1000.0).astype(np.float32)


def _sample_epoch_patches(cleans, noisys, sigmas, nodules_per_image,
                          patch_size, patches_per_image, gen):
    """Sample fresh (clean, noisy, sigma) patches per epoch with 50% nodule-centered crops."""
    n, _, h, w = cleans.shape
    if patch_size is None or patch_size >= min(h, w):
        return cleans, noisys, sigmas
    c_patches, n_patches, s_patches = [], [], []
    jitter = max(patch_size // 3, 4)
    for i in range(n):
        nods = nodules_per_image[i] if nodules_per_image is not None else []
        n_nod_crops = (patches_per_image + 1) // 2 if nods else 0
        for p in range(patches_per_image):
            if p < n_nod_crops:
                nod_idx = int(torch.randint(0, len(nods), (1,), generator=gen).item())
                nx, ny = int(round(nods[nod_idx][0])), int(round(nods[nod_idx][1]))
                dx = int(torch.randint(-jitter, jitter + 1, (1,), generator=gen).item())
                dy = int(torch.randint(-jitter, jitter + 1, (1,), generator=gen).item())
                x0 = min(max(nx - patch_size // 2 + dx, 0), w - patch_size)
                y0 = min(max(ny - patch_size // 2 + dy, 0), h - patch_size)
            else:
                y0 = int(torch.randint(0, h - patch_size + 1, (1,), generator=gen).item())
                x0 = int(torch.randint(0, w - patch_size + 1, (1,), generator=gen).item())
            c_patches.append(cleans[i:i + 1, :, y0:y0 + patch_size, x0:x0 + patch_size])
            n_patches.append(noisys[i:i + 1, :, y0:y0 + patch_size, x0:x0 + patch_size])
            s_patches.append(sigmas[i:i + 1])
    return (
        torch.cat(c_patches, dim=0),
        torch.cat(n_patches, dim=0),
        torch.cat(s_patches, dim=0),
    )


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

    cleans_list, noisys_list, nods_list = [], [], []
    for item in clean_noisy_pairs:
        cleans_list.append(_to_tensor(item[0]))
        noisys_list.append(_to_tensor(item[1]))
        nods_list.append(item[2] if len(item) >= 3 else [])

    cleans_full = torch.cat(cleans_list, dim=0)
    noisys_full = torch.cat(noisys_list, dim=0)
    sigmas_full = _estimate_tensor_sigma(noisys_full)

    gen = torch.Generator()
    gen.manual_seed(seed)

    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    micro = min(batch, 8) if use_amp else min(batch, 4)

    for _ep in range(epochs):
        cleans, noisys, sigmas = _sample_epoch_patches(
            cleans_full, noisys_full, sigmas_full, nods_list,
            patch_size, patches_per_image, gen,
        )
        n = cleans.shape[0]
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch):
            batch_idx = perm[i:i + batch]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(batch_idx), micro):
                idx = batch_idx[j:j + micro]
                x = noisys[idx].to(dev)
                y = cleans[idx].to(dev)
                s = sigmas[idx].to(dev)
                weight = len(idx) / len(batch_idx)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred = model(x, sigma=s)
                    # Noise-standardized MSE balances gradients equally from 5 to 200 mAs
                    loss = torch.mean(((pred - y) / s) ** 2) * weight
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
        x = _to_tensor(image_hu).to(dev)
        s = _estimate_tensor_sigma(x)
        y = model(x, sigma=s)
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
