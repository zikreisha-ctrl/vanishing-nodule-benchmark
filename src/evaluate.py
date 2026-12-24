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
    """Generate leak-free (clean, noisy, nodules) training tuples with randomized anatomy and doses."""
    pcfg = PhantomConfig(**cfg["phantom"])
    test_pos = _test_position(cfg, pcfg)
    outer_px = float(cfg["metrics"]["background_ring_outer_px"])
    mas_levels = cfg["dose"]["mas_levels"]
    min_mas, max_mas = float(min(mas_levels)), float(max(mas_levels))

    # Dedicated RNG disjoint from evaluation noise seeds
    rng = np.random.default_rng(seed + 100_000)
    pairs = []
    for i in range(n_pairs):
        clean, nodules = build_random_training_phantom(
            pcfg, rng,
            excluded_position=test_pos,
            exclude_radius_px=outer_px + 4.0,
            return_nodules=True,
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
        pairs.append((clean, noisy, nodules))
    return pairs


def _denoise_one(noisy, dname, cfg, deep_models):
    if dname == "none":
        return noisy
    if dname == "nlm":
        return D.denoise(noisy, "nlm", **cfg["denoisers"]["classical"]["nlm"])
    if dname == "tv":
        return D.denoise(noisy, "tv", **cfg["denoisers"]["classical"]["tv"])
    if dname in ("dncnn", "unet"):
        return D.deep_denoise(noisy, deep_models[dname])
    raise ValueError(dname)


def run_sweep(cfg, denoiser_list, out_dir):
    tbl_dir = os.path.join(out_dir, "tables")
    os.makedirs(tbl_dir, exist_ok=True)
    rows = []
    seed = int(cfg["evaluation"]["seed"])
    n_repeats = int(cfg["evaluation"].get("n_repeats", 1))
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

    # Cache 64x64 zoom-in crops at (3 mm, 10 mAs) across all active denoisers for Figure 1
    comp_size_mm = float(cfg["nodule"]["sizes_mm"][0])
    comp_mas = 10.0 if 10 in cfg["dose"]["mas_levels"] or 10.0 in cfg["dose"]["mas_levels"] else float(cfg["dose"]["mas_levels"][0])
    comp_arrays = {
        "denoisers": np.array(denoiser_list, dtype=object),
        "size_mm": np.array(comp_size_mm, dtype=np.float32),
        "mas": np.array(comp_mas, dtype=np.float32),
    }
    hw = 32

    for type_idx, (ntype, nod_hu) in enumerate(ntypes.items()):
        for size_mm in cfg["nodule"]["sizes_mm"]:
            pcfg, clean, nod_roi, bg_roi = _build_phantom_and_meta(
                cfg, size_mm, nodule_hu=nod_hu,
            )
            pos = _test_position(cfg, pcfg)
            x0, x1 = pos[0] - hw, pos[0] + hw
            y0, y1 = pos[1] - hw, pos[1] + hw

            for mas in cfg["dose"]["mas_levels"]:
                per_den = {d: {"cr": [], "cnr": [], "psnr": [], "ssim": []} for d in denoiser_list}
                for rep in range(n_repeats):
                    rep_seed = (
                        seed
                        + rep * 1_000_000
                        + type_idx * 10_000
                        + int(mas)
                        + int(round(size_mm * 10))
                    )
                    noisy = add_ldct_noise(
                        clean, mas,
                        photons_per_mas=cfg["dose"]["photons_per_mas"],
                        path_length_factor=cfg["dose"]["path_length_factor"],
                        electronic_noise_hu=cfg["dose"]["electronic_noise_hu"],
                        seed=rep_seed,
                    )
                    for dname in denoiser_list:
                        pred = _denoise_one(noisy, dname, cfg, deep_models)
                        cr_val = M.contrast_retention(clean, pred, nod_roi, bg_roi)
                        psnr_val = M.psnr(clean, pred)
                        per_den[dname]["cr"].append(cr_val)
                        per_den[dname]["cnr"].append(M.cnr(pred, nod_roi, bg_roi))
                        per_den[dname]["psnr"].append(psnr_val)
                        per_den[dname]["ssim"].append(M.ssim_hu(clean, pred))

                        if rep == 0 and abs(float(size_mm) - comp_size_mm) < 1e-6 and abs(float(mas) - comp_mas) < 1e-6:
                            comp_arrays[f"{ntype}__clean"] = clean[y0:y1, x0:x1].astype(np.float32)
                            comp_arrays[f"{ntype}__{dname}__crop"] = pred[y0:y1, x0:x1].astype(np.float32)
                            comp_arrays[f"{ntype}__{dname}__cr"] = np.array(cr_val, dtype=np.float32)
                            comp_arrays[f"{ntype}__{dname}__psnr"] = np.array(psnr_val, dtype=np.float32)

                for dname in denoiser_list:
                    vals = per_den[dname]
                    rows.append(dict(
                        nodule_type=ntype,
                        nodule_hu=nod_hu,
                        nodule_size_mm=size_mm,
                        dose_mas=mas,
                        denoiser=dname,
                        contrast_retention_pct=float(np.mean(vals["cr"])),
                        contrast_retention_std=float(np.std(vals["cr"])),
                        cnr=float(np.mean(vals["cnr"])),
                        psnr_db=float(np.mean(vals["psnr"])),
                        ssim=float(np.mean(vals["ssim"])),
                    ))

    np.savez_compressed(os.path.join(tbl_dir, "comparison_panels.npz"), **comp_arrays)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(tbl_dir, "raw_metrics.csv"), index=False)
    print(f"[evaluate] wrote {len(df)} rows (n_repeats={n_repeats}) → {os.path.join(tbl_dir, 'raw_metrics.csv')}")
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
        vt, status = M.classify_vanishing_threshold(doses, rets, cutoff=cutoff)
        rows.append(dict(
            nodule_type=ntype,
            nodule_size_mm=size_mm,
            denoiser=dname,
            vanishing_dose_mas=vt,
            status=status,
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
