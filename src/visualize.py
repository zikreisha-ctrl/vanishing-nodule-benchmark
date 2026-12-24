"""Publication-grade figures from results/tables/*.csv."""
from __future__ import annotations
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from .phantom import PhantomConfig, build_phantom
from .noise import add_ldct_noise
from . import denoisers as D


COLORS = {"none": "#888888", "nlm": "#1f77b4",
          "tv": "#2ca02c", "dncnn": "#d62728", "unet": "#9467bd"}
MARKERS = {"none": "o", "nlm": "s", "tv": "^", "dncnn": "D", "unet": "P"}


def _load_tables(root):
    raw = pd.read_csv(os.path.join(root, "tables", "raw_metrics.csv"))
    v = pd.read_csv(os.path.join(root, "tables", "vanishing.csv"))
    return raw, v


def plot_retention_curves(raw, out_path):
    sizes = sorted(raw["nodule_size_mm"].unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 4), sharey=True)
    if len(sizes) == 1:
        axes = [axes]
    for ax, sz in zip(axes, sizes):
        sub = raw[raw["nodule_size_mm"] == sz]
        for dname, g in sub.groupby("denoiser"):
            g = g.sort_values("dose_mas")
            ax.plot(g["dose_mas"], g["contrast_retention_pct"],
                    color=COLORS.get(dname, "k"),
                    marker=MARKERS.get(dname, "o"), label=dname)
        ax.axhline(50, ls="--", color="k", alpha=0.5, lw=1)
        ax.set_xscale("log")
        ax.set_xlabel("Effective mAs (log)")
        ax.set_title(f"Nodule {sz:.0f} mm")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Contrast Retention (%)")
    axes[-1].legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_cnr_curves(raw, rose, out_path):
    sizes = sorted(raw["nodule_size_mm"].unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 4), sharey=True)
    if len(sizes) == 1:
        axes = [axes]
    for ax, sz in zip(axes, sizes):
        sub = raw[raw["nodule_size_mm"] == sz]
        for dname, g in sub.groupby("denoiser"):
            g = g.sort_values("dose_mas")
            ax.plot(g["dose_mas"], g["cnr"],
                    color=COLORS.get(dname, "k"),
                    marker=MARKERS.get(dname, "o"), label=dname)
        ax.axhline(rose, ls="--", color="r", alpha=0.7, lw=1, label=f"Rose={rose}")
        ax.set_xscale("log")
        ax.set_xlabel("Effective mAs (log)")
        ax.set_title(f"Nodule {sz:.0f} mm")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("CNR")
    axes[-1].legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_vanishing_summary(v, out_path):
    piv = v.pivot(index="nodule_size_mm", columns="denoiser",
                  values="vanishing_dose_mas")
    fig, ax = plt.subplots(figsize=(1.4 * piv.shape[1] + 2, 1.2 * piv.shape[0] + 1.5))
    im = ax.imshow(piv.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns)
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels([f"{s:.0f} mm" for s in piv.index])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.values[i, j]
            txt = "n/a" if pd.isna(val) else f"{val:.1f}"
            ax.text(j, i, txt, ha="center", va="center",
                    color="w" if np.isnan(val) or val < np.nanmax(piv.values) * 0.6 else "k",
                    fontsize=10)
    ax.set_title("Vanishing threshold (mAs)")
    fig.colorbar(im, ax=ax, label="mAs")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_comparison_grid(cfg, size_mm, mas, out_path):
    pcfg = PhantomConfig(**cfg["phantom"])
    pos = (pcfg.size // 2 + cfg["nodule"]["position_offset_px"][0],
           pcfg.size // 2 + cfg["nodule"]["position_offset_px"][1])
    clean, _, roi, lung = build_phantom(pcfg, size_mm, pos)
    noisy = add_ldct_noise(
        clean, mas,
        photons_per_mas=cfg["dose"]["photons_per_mas"],
        path_length_factor=cfg["dose"]["path_length_factor"],
        electronic_noise_hu=cfg["dose"]["electronic_noise_hu"],
        seed=cfg["evaluation"]["seed"] + int(mas),
    )
    panels = [("clean", clean), (f"noisy {mas:.0f} mAs", noisy),
              ("NLM", D.nlm_denoise(noisy, **cfg["denoisers"]["classical"]["nlm"])),
              ("TV", D.tv_denoise(noisy, **cfg["denoisers"]["classical"]["tv"]))]
    hw = 40
    x0, x1 = pos[0] - hw, pos[0] + hw
    y0, y1 = pos[1] - hw, pos[1] + hw
    fig, axes = plt.subplots(1, len(panels), figsize=(3.5 * len(panels), 3.7))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img[y0:y1, x0:x1], cmap="gray", vmin=-1000, vmax=200)
        ax.set_title(title); ax.axis("off")
    plt.suptitle(f"Nodule {size_mm:.0f} mm @ {mas:.0f} mAs — zoom")
    plt.tight_layout()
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

    plot_retention_curves(raw, os.path.join(fig_dir, "02_retention_curves.png"))
    plot_cnr_curves(raw, cfg["metrics"]["rose_cnr_threshold"],
                    os.path.join(fig_dir, "03_cnr_curves.png"))
    plot_vanishing_summary(v, os.path.join(fig_dir, "04_vanishing_summary.png"))
    plot_comparison_grid(cfg, size_mm=3.0, mas=20.0,
                         out_path=os.path.join(fig_dir, "01_comparison_grid.png"))
    plot_comparison_grid(cfg, size_mm=3.0, mas=5.0,
                         out_path=os.path.join(fig_dir, "05_nodule_zoomins.png"))
    print(f"[visualize] wrote figures to {fig_dir}")


if __name__ == "__main__":
    main()
