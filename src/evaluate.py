"""CLI: full nodule-type × dose × nodule-size × denoiser sweep → CSV tables."""
from __future__ import annotations
import argparse, os, time
from typing import Dict, List
import numpy as np
import pandas as pd
import yaml

from .phantom import (
    PhantomConfig,
    build_phantom,
    build_random_training_phantom,
    background_ring_mask,
)
from .noise import add_ldct_noise
from . import denoisers as D
from . import metrics as M


def _nodule_types(cfg) -> Dict[str, float]:
    types = cfg.get("nodule", {}).get("types")
    if types:
        return {str(k): float(v) for k, v in types.items()}
    return {"solid": float(cfg["phantom"].get("nodule_hu", 0.0))}


def _test_position(cfg, pcfg: PhantomConfig):
    return (
        pcfg.size // 2 + cfg["nodule"]["position_offset_px"][0],
        pcfg.size // 2 + cfg["nodule"]["position_offset_px"][1],
    )


def _build_phantom_and_meta(cfg, size_mm, nodule_hu=None):
    pcfg = PhantomConfig(**cfg["phantom"])
    pos = _test_position(cfg, pcfg)
    outer_px = cfg["metrics"]["background_ring_outer_px"]
    clean, nod_mask, nod_roi, lung = build_phantom(
        pcfg, size_mm, pos, nodule_hu=nodule_hu, clearance_px=outer_px + 4.0,
    )
    bg_roi = background_ring_mask(
        pcfg.size, pos,
        cfg["metrics"]["background_ring_inner_px"],
        outer_px,
        lung,
    )
    return pcfg, clean, nod_roi, bg_roi


def _train_pairs(cfg, n_pairs, seed):
    """Generate leak-free (clean, noisy) training pairs with randomized anatomy and doses."""
    pcfg = PhantomConfig(**cfg["phantom"])
    test_pos = _test_position(cfg, pcfg)
    mas_levels = cfg["dose"]["mas_levels"]
    min_mas, max_mas = float(min(mas_levels)), float(max(mas_levels))

    # Dedicated RNG disjoint from evaluation noise seeds
    rng = np.random.default_rng(seed + 100_000)
    pairs = []
    for i in range(n_pairs):
        clean = build_random_training_phantom(
            pcfg, rng, excluded_position=test_pos, exclude_radius_px=40.0,
        )
        # Log-uniform dose sampling across the clinical mAs range
        train_mas = float(np.exp(rng.uniform(np.log(min_mas), np.log(max_mas))))
        noisy = add_ldct_noise(
            clean, train_mas,
            photons_per_mas=cfg["dose"]["photons_per_mas"],
            path_length_factor=cfg["dose"]["path_length_factor"],
            electronic_noise_hu=cfg["dose"]["electronic_noise_hu"],
            seed=seed + 200_000 + i,
        )
        pairs.append((clean, noisy))
    return pairs


def run_sweep(cfg, denoiser_list, out_dir):
    os.makedirs(os.path.join(out_dir, "tables"), exist_ok=True)
    rows = []
    seed = cfg["evaluation"]["seed"]
    ntypes = _nodule_types(cfg)

    deep_models = {}
    need_deep = [d for d in denoiser_list if d in ("dncnn", "unet")]
    if need_deep:
        pairs = _train_pairs(cfg, cfg["evaluation"]["deep_train_pairs"], seed)
        for dname in need_deep:
            arch = cfg["denoisers"]["deep"][dname]
            deep_models[dname] = D.train_deep_denoiser(
                dname, pairs, seed=seed, **arch,
            )

    for type_idx, (ntype, nod_hu) in enumerate(ntypes.items()):
        for size_mm in cfg["nodule"]["sizes_mm"]:
            pcfg, clean, nod_roi, bg_roi = _build_phantom_and_meta(
                cfg, size_mm, nodule_hu=nod_hu,
            )
            for mas in cfg["dose"]["mas_levels"]:
                noisy = add_ldct_noise(
                    clean, mas,
                    photons_per_mas=cfg["dose"]["photons_per_mas"],
                    path_length_factor=cfg["dose"]["path_length_factor"],
                    electronic_noise_hu=cfg["dose"]["electronic_noise_hu"],
                    seed=seed + type_idx * 10_000 + int(mas) + int(size_mm * 10),
                )
                for dname in denoiser_list:
                    if dname == "none":
                        pred = noisy
                    elif dname == "nlm":
                        pred = D.denoise(noisy, "nlm", **cfg["denoisers"]["classical"]["nlm"])
                    elif dname == "tv":
                        pred = D.denoise(noisy, "tv", **cfg["denoisers"]["classical"]["tv"])
                    elif dname in ("dncnn", "unet"):
                        pred = D.deep_denoise(noisy, deep_models[dname])
                    else:
                        raise ValueError(dname)

                    rows.append(dict(
                        nodule_type=ntype,
                        nodule_hu=nod_hu,
                        nodule_size_mm=size_mm,
                        dose_mas=mas,
                        denoiser=dname,
                        contrast_retention_pct=M.contrast_retention(clean, pred, nod_roi, bg_roi),
                        cnr=M.cnr(pred, nod_roi, bg_roi),
                        psnr_db=M.psnr(clean, pred),
                        ssim=M.ssim_hu(clean, pred),
                    ))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "tables", "raw_metrics.csv"), index=False)
    print(f"[evaluate] wrote {len(df)} rows → {os.path.join(out_dir, 'tables', 'raw_metrics.csv')}")
    return df


def summarise_vanishing(df, cutoff, out_dir):
    rows = []
    group_cols = ["nodule_type", "nodule_size_mm", "denoiser"] if "nodule_type" in df.columns else ["nodule_size_mm", "denoiser"]
    for keys, g in df.groupby(group_cols):
        if len(group_cols) == 3:
            ntype, size_mm, dname = keys
        else:
            ntype, (size_mm, dname) = "solid", keys
        doses = g["dose_mas"].tolist()
        rets = g["contrast_retention_pct"].tolist()
        vt = M.find_vanishing_threshold(doses, rets, cutoff=cutoff)
        rows.append(dict(
            nodule_type=ntype,
            nodule_size_mm=size_mm,
            denoiser=dname,
            vanishing_dose_mas=vt,
            min_retention_pct=min(rets),
            max_retention_pct=max(rets),
        ))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(out_dir, "tables", "vanishing.csv"), index=False)
    print(f"[evaluate] vanishing thresholds → {os.path.join(out_dir, 'tables', 'vanishing.csv')}")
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
