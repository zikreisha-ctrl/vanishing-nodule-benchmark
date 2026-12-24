"""Publication-grade figures from results/tables/*.csv."""
from __future__ import annotations
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from .phantom import PhantomConfig, build_phantom, background_ring_mask
from .noise import add_ldct_noise
from . import denoisers as D
from . import metrics as M


COLORS = {"none": "#666666", "nlm": "#1f77b4",
          "tv": "#2ca02c", "dncnn": "#d62728", "unet": "#9467bd"}
MARKERS = {"none": "o", "nlm": "s", "tv": "^", "dncnn": "D", "unet": "P"}
TYPE_ORDER = ["solid", "ggn"]
TYPE_TITLES = {
    "solid": "Solid Nodule (0 HU)",
    "ggn": "Ground-Glass Nodule (-650 HU)",
}


def _ensure_type(df: pd.DataFrame) -> pd.DataFrame:
    if "nodule_type" not in df.columns:
        df = df.copy()
        df["nodule_type"] = "solid"
    return df


def _ordered_types(df: pd.DataFrame):
    present = list(df["nodule_type"].unique())
    ordered = [t for t in TYPE_ORDER if t in present]
    ordered += sorted(t for t in present if t not in ordered)
    return ordered


def _load_tables(root):
    raw = _ensure_type(pd.read_csv(os.path.join(root, "tables", "raw_metrics.csv")))
    v = _ensure_type(pd.read_csv(os.path.join(root, "tables", "vanishing.csv")))
    return raw, v


def plot_retention_curves(raw, out_path, cutoff=50.0):
    types = _ordered_types(raw)
    sizes = sorted(raw["nodule_size_mm"].unique())
    nrows, ncols = len(types), len(sizes)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.6 * ncols, 3.6 * nrows),
        sharex=True, sharey=True, squeeze=False,
    )
    for r, ntype in enumerate(types):
        for c, sz in enumerate(sizes):
            ax = axes[r][c]
            sub = raw[(raw["nodule_type"] == ntype) & (raw["nodule_size_mm"] == sz)]
            for dname, g in sub.groupby("denoiser"):
                g = g.sort_values("dose_mas")
                ax.plot(g["dose_mas"], g["contrast_retention_pct"],
                        color=COLORS.get(dname, "k"),
                        marker=MARKERS.get(dname, "o"),
                        lw=1.8, ms=5, label=dname)
            ax.axhline(cutoff, ls="--", color="#c0392b", alpha=0.65, lw=1.1,
                       label=f"Vanishing ({cutoff:.0f}%)" if (r == 0 and c == ncols - 1) else None)
            ax.set_xscale("log")
            ax.set_ylim(-5, 118)
            ax.grid(alpha=0.3)
            if r == 0:
                ax.set_title(f"Nodule {sz:.0f} mm", fontsize=11, fontweight="bold")
            if r == nrows - 1:
                ax.set_xlabel("Effective mAs (log)")
            if c == 0:
                ax.set_ylabel(f"{TYPE_TITLES.get(ntype, ntype)}\nContrast Retention (%)")
    axes[0][-1].legend(loc="lower right", fontsize=8, frameon=True)
    fig.suptitle("Local Nodule Contrast Retention vs. CT Dose (Solid vs. GGN)", fontsize=13, y=0.995)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_cnr_curves(raw, rose, out_path):
    types = _ordered_types(raw)
    sizes = sorted(raw["nodule_size_mm"].unique())
    nrows, ncols = len(types), len(sizes)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.6 * ncols, 3.6 * nrows),
        sharex=True, sharey="row", squeeze=False,
    )
    for r, ntype in enumerate(types):
        for c, sz in enumerate(sizes):
            ax = axes[r][c]
            sub = raw[(raw["nodule_type"] == ntype) & (raw["nodule_size_mm"] == sz)]
            for dname, g in sub.groupby("denoiser"):
                g = g.sort_values("dose_mas")
                ax.plot(g["dose_mas"], g["cnr"],
                        color=COLORS.get(dname, "k"),
                        marker=MARKERS.get(dname, "o"),
                        lw=1.8, ms=5, label=dname)
            ax.axhline(rose, ls="--", color="#c0392b", alpha=0.7, lw=1.1,
                       label=f"Rose={rose:.0f}" if (r == 0 and c == ncols - 1) else None)
            ax.set_xscale("log")
            ax.grid(alpha=0.3)
            if r == 0:
                ax.set_title(f"Nodule {sz:.0f} mm", fontsize=11, fontweight="bold")
            if r == nrows - 1:
                ax.set_xlabel("Effective mAs (log)")
            if c == 0:
                ax.set_ylabel(f"{TYPE_TITLES.get(ntype, ntype)}\nCNR")
    axes[0][-1].legend(loc="upper left", fontsize=8, frameon=True)
    fig.suptitle("Contrast-to-Noise Ratio (CNR) vs. CT Dose (Solid vs. GGN)", fontsize=13, y=0.995)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_vanishing_summary(v, out_path):
    types = _ordered_types(v)
    fig, axes = plt.subplots(1, len(types), figsize=(5.2 * len(types), 3.6), squeeze=False)
    vmax = float(np.nanmax(v["vanishing_dose_mas"].values)) if v["vanishing_dose_mas"].notna().any() else 200.0
    for idx, ntype in enumerate(types):
        ax = axes[0][idx]
        sub = v[v["nodule_type"] == ntype]
        piv = sub.pivot(index="nodule_size_mm", columns="denoiser",
                        values="vanishing_dose_mas").sort_index()
        im = ax.imshow(piv.values, cmap="viridis", aspect="auto", vmin=0, vmax=max(vmax, 1.0))
        ax.set_xticks(range(piv.shape[1]))
        ax.set_xticklabels(piv.columns)
        ax.set_yticks(range(piv.shape[0]))
        ax.set_yticklabels([f"{s:.0f} mm" for s in piv.index])
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                val = piv.values[i, j]
                txt = "n/a" if pd.isna(val) else f"{val:.1f}"
                dark_bg = pd.isna(val) or val < vmax * 0.6
                ax.text(j, i, txt, ha="center", va="center",
                        color="w" if dark_bg else "k", fontsize=10, fontweight="bold")
        ax.set_title(TYPE_TITLES.get(ntype, ntype))
        fig.colorbar(im, ax=ax, label="Vanishing dose (mAs)")
    fig.suptitle("Vanishing Threshold (mAs at 50% Contrast Retention)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_global_vs_local(raw, out_path, size_mm=3.0, cutoff=50.0):
    """Headline plot: Global PSNR & SSIM vs. Local Contrast Retention for 3 mm Solid vs. GGN."""
    types = _ordered_types(raw)
    fig, axes = plt.subplots(len(types), 3, figsize=(13.5, 3.6 * len(types)),
                             sharex=True, squeeze=False)
    metrics_spec = [
        ("contrast_retention_pct", "Local Contrast Retention (%)", cutoff),
        ("psnr_db", "Global PSNR (dB)", None),
        ("ssim", "Global SSIM", None),
    ]
    for r, ntype in enumerate(types):
        sub = raw[(raw["nodule_type"] == ntype) & (raw["nodule_size_mm"] == size_mm)]
        for c, (col, ylabel, hline) in enumerate(metrics_spec):
            ax = axes[r][c]
            for dname, g in sub.groupby("denoiser"):
                g = g.sort_values("dose_mas")
                ax.plot(g["dose_mas"], g[col],
                        color=COLORS.get(dname, "k"),
                        marker=MARKERS.get(dname, "o"),
                        lw=1.8, ms=5, label=dname)
            if hline is not None:
                ax.axhline(hline, ls="--", color="#c0392b", alpha=0.7, lw=1.1)
                ax.set_ylim(-5, 118)
            ax.set_xscale("log")
            ax.grid(alpha=0.3)
            if r == 0:
                ax.set_title(ylabel, fontsize=11, fontweight="bold")
            if r == len(types) - 1:
                ax.set_xlabel("Effective mAs (log)")
            if c == 0:
                ax.set_ylabel(f"{TYPE_TITLES.get(ntype, ntype)}\n{ylabel}")
            else:
                ax.set_ylabel(ylabel)
    axes[0][-1].legend(loc="lower right", fontsize=8, frameon=True)
    fig.suptitle(f"Global Image Quality vs. Local {size_mm:.0f} mm Nodule Preservation", fontsize=13, y=0.995)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_comparison_grid(cfg, size_mm, mas, out_path):
    """2-row zoom-in comparison: Solid (top) vs. GGN (bottom) across Clean / Noisy / NLM / TV."""
    pcfg = PhantomConfig(**cfg["phantom"])
    pos = (pcfg.size // 2 + cfg["nodule"]["position_offset_px"][0],
           pcfg.size // 2 + cfg["nodule"]["position_offset_px"][1])
    outer_px = cfg["metrics"]["background_ring_outer_px"]
    types = cfg.get("nodule", {}).get("types", {"solid": pcfg.nodule_hu})
    ordered = [t for t in TYPE_ORDER if t in types] + [t for t in types if t not in TYPE_ORDER]

    hw = 32
    x0, x1 = pos[0] - hw, pos[0] + hw
    y0, y1 = pos[1] - hw, pos[1] + hw

    fig, axes = plt.subplots(len(ordered), 4, figsize=(13.0, 3.4 * len(ordered)), squeeze=False)
    for r, ntype in enumerate(ordered):
        nod_hu = float(types[ntype])
        clean, _, roi, lung = build_phantom(
            pcfg, size_mm, pos, nodule_hu=nod_hu, clearance_px=outer_px + 4.0,
        )
        bg = background_ring_mask(
            pcfg.size, pos, cfg["metrics"]["background_ring_inner_px"], outer_px, lung,
        )
        noisy = add_ldct_noise(
            clean, mas,
            photons_per_mas=cfg["dose"]["photons_per_mas"],
            path_length_factor=cfg["dose"]["path_length_factor"],
            electronic_noise_hu=cfg["dose"]["electronic_noise_hu"],
            seed=cfg["evaluation"]["seed"] + r * 10_000 + int(mas) + int(size_mm * 10),
        )
        nlm = D.nlm_denoise(noisy, **cfg["denoisers"]["classical"]["nlm"])
        tv = D.tv_denoise(noisy, **cfg["denoisers"]["classical"]["tv"])
        panels = [
            ("Clean", clean),
            (f"Noisy ({mas:.0f} mAs)", noisy),
            ("NLM", nlm),
            ("TV", tv),
        ]
        # Lung window tailored so GGNs (-650 HU in -850 HU lung) are clearly visible
        vmin, vmax = (-1000, -200) if ntype == "ggn" else (-1000, 200)
        for c, (title, img) in enumerate(panels):
            ax = axes[r][c]
            ax.imshow(img[y0:y1, x0:x1], cmap="gray", vmin=vmin, vmax=vmax)
            if c == 0:
                sub_title = f"{title}"
                ax.set_ylabel(TYPE_TITLES.get(ntype, ntype), fontsize=10, fontweight="bold")
            else:
                ret = M.contrast_retention(clean, img, roi, bg)
                psnr_val = M.psnr(clean, img)
                sub_title = f"{title}\nCR={ret:.0f}% | PSNR={psnr_val:.1f} dB"
            ax.set_title(sub_title, fontsize=9.5)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(
        f"Zoom-In Comparison: {size_mm:.0f} mm Nodule @ {mas:.0f} mAs (Solid vs. GGN)",
        fontsize=12.5, y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=1.8)
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    raw, v = _load_tables(args.results)
    fig_dir = os.path.join(args.results, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    cutoff = float(cfg["metrics"]["vanishing_contrast_threshold"])

    plot_comparison_grid(cfg, size_mm=3.0, mas=10.0,
                         out_path=os.path.join(fig_dir, "01_comparison_grid.png"))
    plot_retention_curves(raw, os.path.join(fig_dir, "02_retention_curves.png"), cutoff=cutoff)
    plot_cnr_curves(raw, cfg["metrics"]["rose_cnr_threshold"],
                    os.path.join(fig_dir, "03_cnr_curves.png"))
    plot_vanishing_summary(v, os.path.join(fig_dir, "04_vanishing_summary.png"))
    plot_global_vs_local(raw, os.path.join(fig_dir, "05_global_vs_local_tradeoff.png"),
                         size_mm=3.0, cutoff=cutoff)
    print(f"[visualize] wrote figures to {fig_dir}")


if __name__ == "__main__":
    main()
