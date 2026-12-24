"""Real-CT validation on NoduleMNIST3D (LIDC-IDRI crops), mirroring the phantom study.

Intensities are the dataset's pre-windowed values normalised to [0, 1]; no
Hounsfield units are claimed. For reuse of the phantom denoisers/metrics the
unit image ``u`` is mapped to a nominal ``u*2000-1000`` scale, which is exactly
the inverse of the denoisers' internal ``(x+1000)/2000`` normalisation (a
transport convention only). Noise ``sigma`` is in normalised units.
"""
from __future__ import annotations
from typing import Dict, List, Sequence
import numpy as np
import pandas as pd

from src import metrics as M
from src import denoisers as D

CENTER_RADIUS = 4.0          # px, central nodule ROI (native 28x28)
BG_INNER, BG_OUTER = 8.0, 12.0  # px, surrounding background ring
MIN_CONTRAST = 0.02          # drop near-zero-contrast crops (CR denominator unstable)
METHODS = ("none", "nlm", "tv", "dncnn", "unet")


def to_nominal(u):
    return (np.asarray(u, dtype=np.float32) * 2000.0 - 1000.0)


def from_nominal(x):
    return (np.asarray(x, dtype=np.float32) + 1000.0) / 2000.0


def roi_bg_masks(h: int = 28, w: int = 28, r_roi=CENTER_RADIUS,
                 r_in=BG_INNER, r_out=BG_OUTER):
    """Central disc ROI and a non-overlapping surrounding ring (float32 0/1)."""
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(yy - (h - 1) / 2.0, xx - (w - 1) / 2.0)
    return (r <= r_roi).astype(np.float32), ((r >= r_in) & (r <= r_out)).astype(np.float32)


def clean_contrast(u, roi, bg) -> float:
    return float(u[roi > 0.5].mean() - u[bg > 0.5].mean())


def stratify_by_contrast(contrasts: Sequence[float], min_contrast: float = MIN_CONTRAST,
                         frac: float = 1.0 / 3.0) -> Dict[str, np.ndarray]:
    """Indices of Low (bottom ``frac``) / High (top ``frac``) positive-contrast nodules."""
    c = np.asarray(contrasts, dtype=float)
    keep = np.where(c >= min_contrast)[0]
    if len(keep) < 2:
        return {"low": np.array([], dtype=int), "high": np.array([], dtype=int)}
    order = keep[np.argsort(c[keep], kind="stable")]
    k = max(int(round(frac * len(order))), 1)
    return {"low": order[:k], "high": order[-k:]}


def central_slices(vols: np.ndarray, offsets=(0,)) -> np.ndarray:
    """Axial-like slices (axis 1 of N,D,H,W after batch) at centre+offset -> (N*len, H, W)."""
    mid = vols.shape[1] // 2
    return np.concatenate([vols[:, mid + o] for o in offsets], axis=0)


def add_noise(u, sigma: float, seed: int):
    rng = np.random.default_rng(seed)
    return (u + rng.normal(0.0, sigma, size=u.shape)).astype(np.float32)


def train_deep_models(train_vols, sigmas, epochs=30, copies=2, seed=0,
                      kinds=("dncnn", "unet"), verbose=True):
    """Train ONLY on the official train split (slices at centre-1/0/+1)."""
    clean = central_slices(train_vols, offsets=(-1, 0, 1))
    rng = np.random.default_rng(seed)
    lo, hi = min(sigmas) * 0.5, max(sigmas) * 1.1
    pairs = []
    for i, c in enumerate(clean):
        for j in range(copies):
            s = rng.uniform(lo, hi)
            pairs.append((to_nominal(c), to_nominal(add_noise(c, s, seed * 7919 + i * 31 + j)), []))
    models = {}
    for k in kinds:
        if verbose:
            print(f"training {k} on {len(pairs)} train-split slices ({epochs} epochs)")
        models[k] = D.train_deep_denoiser(k, pairs, epochs=epochs, patch_size=None,
                                          batch=32, seed=seed)
    return models


def _denoise(method, noisy_nom, models):
    if method in ("dncnn", "unet"):
        return D.denoise(noisy_nom, method, model=models[method])
    return D.denoise(noisy_nom, method)


def evaluate(test_vols, sigmas, models, seed=123):
    """Per-nodule metrics (long DataFrame) on the held-out test slices."""
    roi, bg = roi_bg_masks(*test_vols.shape[2:])
    clean = central_slices(test_vols)
    contrasts = np.array([clean_contrast(c, roi, bg) for c in clean])
    strata = stratify_by_contrast(contrasts)
    rows = []
    for name, idx in strata.items():
        for i in idx:
            cu = clean[i]; cn = to_nominal(cu)
            for s in sigmas:
                noisy = add_noise(cu, s, seed + int(i) * 1009 + int(round(s * 1000)))
                nn_ = to_nominal(noisy)
                for m in METHODS:
                    den = _denoise(m, nn_, models)
                    rows.append(dict(
                        stratum=name, nodule=int(i), sigma=s, denoiser=m,
                        clean_contrast=float(contrasts[i]),
                        retention=M.contrast_retention(cn, den, roi, bg),
                        cnr=M.cnr(den, roi, bg),
                        bg_std=float(den[bg > 0.5].std()),
                        psnr=M.psnr(cn, den), ssim=M.ssim_hu(cn, den)))
    return pd.DataFrame(rows), strata, contrasts


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.replace([np.inf, -np.inf], np.nan)
    g = df.groupby(["stratum", "sigma", "denoiser"])
    out = g[["retention", "cnr", "psnr", "ssim"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["n"] = g.size()
    return out.reset_index()


def to_markdown(summary: pd.DataFrame) -> str:
    s = summary.copy()
    f = lambda a, b, d: s[a].map(lambda v: f"{v:.{d}f}") + " ± " + s[b].map(lambda v: f"{v:.{d}f}")
    t = pd.DataFrame({"Stratum": s.stratum, "σ": s.sigma, "Denoiser": s.denoiser, "n": s.n,
                      "Retention (%)": f("retention_mean", "retention_std", 1),
                      "CNR": f("cnr_mean", "cnr_std", 2),
                      "PSNR (dB)": f("psnr_mean", "psnr_std", 1),
                      "SSIM": f("ssim_mean", "ssim_std", 2)})
    return t.to_markdown(index=False)


def phenomena_report(summary: pd.DataFrame, rose: float = 3.0) -> List[str]:
    """Data-driven checks of the two phantom phenomena (no forced outcomes)."""
    lines = []
    s = summary
    for st in ("low", "high"):
        for sg in sorted(s.sigma.unique()):
            sub = s[(s.stratum == st) & (s.sigma == sg)].set_index("denoiser")
            if "none" not in sub.index:
                continue
            for d in ("nlm", "tv", "dncnn", "unet"):
                r = sub.loc[d]
                gl = r.psnr_mean > sub.loc["none"].psnr_mean and r.ssim_mean > sub.loc["none"].ssim_mean
                if gl and r.retention_mean < 50:
                    lines.append(f"[global-vs-local] {st} σ={sg}: {d} improves PSNR/SSIM "
                                 f"but retention={r.retention_mean:.1f}%")
                if r.retention_mean < 50 and r.cnr_mean > rose:
                    lines.append(f"[CNR trap] {st} σ={sg}: {d} retention={r.retention_mean:.1f}% "
                                 f"yet CNR={r.cnr_mean:.2f} > {rose}")
    return lines or ["No global-vs-local or CNR-trap cases found at these noise levels."]


def make_figure(df, summary, test_vols, strata, models, sigma_demo, path, seed=123):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    roi, bg = roi_bg_masks(*test_vols.shape[2:])
    clean = central_slices(test_vols)
    low = strata["low"]
    cons = np.array([clean_contrast(clean[i], roi, bg) for i in low])
    i = int(low[np.argsort(cons)[len(cons) // 2]])  # median low-contrast nodule
    cu = clean[i]; cn = to_nominal(cu)
    noisy = add_noise(cu, sigma_demo, seed + i * 1009 + int(round(sigma_demo * 1000)))
    panels = [("Clean", cu, None), ("Noisy", noisy, "none")]
    for m, lab in (("nlm", "NLM"), ("tv", "TV"), ("dncnn", "DnCNN"), ("unet", "U-Net")):
        panels.append((lab, from_nominal(_denoise(m, to_nominal(noisy), models)), m))
    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.25], hspace=0.35, wspace=0.15)
    for j, (lab, img, _) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.contour(roi, levels=[0.5], colors="r", linewidths=0.6)
        if lab == "Clean":
            t = f"{lab}\nreference"
        else:
            cr = M.contrast_retention(cn, to_nominal(img), roi, bg)
            t = f"{lab}\nCR {cr:.0f}% | PSNR {M.psnr(cn, to_nominal(img)):.1f} dB"
        ax.set_title(t, fontsize=9); ax.axis("off")
    fig.suptitle(f"Real LIDC-IDRI low-contrast nodule (NoduleMNIST3D test), σ={sigma_demo}", y=0.97)
    cols = dict(none="gray", nlm="tab:blue", tv="tab:green", dncnn="tab:red", unet="tab:purple")
    for k, (key, ttl) in enumerate((("retention", "Local contrast retention (%)"),
                                    ("psnr", "Global PSNR (dB)"), ("ssim", "Global SSIM"))):
        ax = fig.add_subplot(gs[1, 2 * k:2 * k + 2])
        for st, ls in (("low", "-"), ("high", "--")):
            for m in METHODS:
                d = summary[(summary.stratum == st) & (summary.denoiser == m)].sort_values("sigma")
                ax.plot(d.sigma, d[f"{key}_mean"], ls, color=cols[m], marker="o", ms=3,
                        label=f"{m} ({st})")
                if key == "retention":
                    ax.fill_between(d.sigma, d.retention_mean - d.retention_std,
                                    d.retention_mean + d.retention_std, color=cols[m],
                                    alpha=0.06 if st == "low" else 0.0)
        if key == "retention":
            ax.axhline(50, color="k", lw=0.7, ls=":")
        ax.set_xlabel("noise σ (normalized units)"); ax.set_title(ttl, fontsize=10)
        ax.grid(alpha=0.3)
        if k == 0:
            ax.legend(fontsize=6, ncol=2)
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
