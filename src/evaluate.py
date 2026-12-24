"""CLI: full dose × nodule-size × denoiser sweep → CSV tables."""
from __future__ import annotations
import argparse, os, time
from typing import List
import numpy as np
import pandas as pd
import yaml

from .phantom import PhantomConfig, build_phantom, background_ring_mask
from .noise import add_ldct_noise
from . import denoisers as D
from . import metrics as M


def _build_phantom_and_meta(cfg, size_mm):
    pcfg = PhantomConfig(**cfg["phantom"])
    pos = (pcfg.size // 2 + cfg["nodule"]["position_offset_px"][0],
           pcfg.size // 2 + cfg["nodule"]["position_offset_px"][1])
    clean, nod_mask, nod_roi, lung = build_phantom(pcfg, size_mm, pos)
    bg_roi = background_ring_mask(
        pcfg.size, pos,
        cfg["metrics"]["background_ring_inner_px"],
        cfg["metrics"]["background_ring_outer_px"],
        lung,
    )
    return pcfg, clean, nod_roi, bg_roi


def _train_pairs(cfg, size_mm, n_pairs, seed):
    pcfg, clean, _, _ = _build_phantom_and_meta(cfg, size_mm)
    train_dose = float(np.median(cfg["dose"]["mas_levels"]))
    pairs = []
    for i in range(n_pairs):
        noisy = add_ldct_noise(
            clean, train_dose,
            photons_per_mas=cfg["dose"]["photons_per_mas"],
            path_length_factor=cfg["dose"]["path_length_factor"],
            electronic_noise_hu=cfg["dose"]["electronic_noise_hu"],
            seed=seed + i,
        )
        pairs.append((clean, noisy))
    return pairs


def run_sweep(cfg, denoiser_list, out_dir):
    os.makedirs(os.path.join(out_dir, "tables"), exist_ok=True)
    rows = []
    seed = cfg["evaluation"]["seed"]

    deep_models = {}
    for dname in denoiser_list:
        if dname in ("dncnn", "unet"):
            arch = cfg["denoisers"]["deep"][dname]
            for size_mm in cfg["nodule"]["sizes_mm"]:
                pairs = _train_pairs(cfg, size_mm,
                                     cfg["evaluation"]["deep_train_pairs"], seed)
                model = D.train_deep_denoiser(
                    dname, pairs,
                    epochs=arch["epochs"], lr=arch["lr"],
                    batch=arch["batch"], seed=seed, **arch,
                )
                deep_models[(dname, size_mm)] = model

    for size_mm in cfg["nodule"]["sizes_mm"]:
        pcfg, clean, nod_roi, bg_roi = _build_phantom_and_meta(cfg, size_mm)
        for mas in cfg["dose"]["mas_levels"]:
            noisy = add_ldct_noise(
                clean, mas,
                photons_per_mas=cfg["dose"]["photons_per_mas"],
                path_length_factor=cfg["dose"]["path_length_factor"],
                electronic_noise_hu=cfg["dose"]["electronic_noise_hu"],
                seed=seed + int(mas) + int(size_mm * 10),
            )
            for dname in denoiser_list:
                if dname == "none":
                    pred = noisy
                elif dname == "nlm":
                    pred = D.denoise(noisy, "nlm", **cfg["denoisers"]["classical"]["nlm"])
                elif dname == "tv":
                    pred = D.denoise(noisy, "tv", **cfg["denoisers"]["classical"]["tv"])
                elif dname in ("dncnn", "unet"):
                    pred = D.deep_denoise(noisy, deep_models[(dname, size_mm)])
                else:
                    raise ValueError(dname)

                rows.append(dict(
                    nodule_size_mm=size_mm, dose_mas=mas, denoiser=dname,
                    contrast_retention_pct=M.contrast_retention(clean, pred, nod_roi, bg_roi),
                    cnr=M.cnr(pred, nod_roi, bg_roi),
                    psnr_db=M.psnr(clean, pred),
                    ssim=M.ssim_hu(clean, pred),
                ))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "tables", "raw_metrics.csv"), index=False)
    print(f"[evaluate] wrote {len(df)} rows → results/tables/raw_metrics.csv")
    return df


def summarise_vanishing(df, cutoff, out_dir):
    rows = []
    for (size_mm, dname), g in df.groupby(["nodule_size_mm", "denoiser"]):
        doses = g["dose_mas"].tolist()
        rets = g["contrast_retention_pct"].tolist()
        vt = M.find_vanishing_threshold(doses, rets, cutoff=cutoff)
        rows.append(dict(
            nodule_size_mm=size_mm, denoiser=dname,
            vanishing_dose_mas=vt,
            min_retention_pct=min(rets),
            max_retention_pct=max(rets),
        ))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(out_dir, "tables", "vanishing.csv"), index=False)
    print(f"[evaluate] vanishing thresholds → results/tables/vanishing.csv")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--denoisers", default="none,nlm,tv")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_dir = args.out or cfg["evaluation"]["output_dir"]
    denoiser_list = [d.strip() for d in args.denoisers.split(",")]

    t0 = time.time()
    df = run_sweep(cfg, denoiser_list, out_dir)
    summarise_vanishing(df, cfg["metrics"]["vanishing_contrast_threshold"], out_dir)
    print(f"[evaluate] done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
