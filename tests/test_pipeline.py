"""Pytest checks for geometry, reproducibility, metric math, and leak-free training."""
import numpy as np
import pytest

from src.phantom import (
    PhantomConfig,
    build_phantom,
    build_random_training_phantom,
    background_ring_mask,
)
from src.noise import add_ldct_noise
from src import metrics as M
from src import denoisers as D


@pytest.fixture(scope="module")
def phantom():
    cfg = PhantomConfig()
    clean, nod_mask, roi, lung = build_phantom(
        cfg, 6.0, (cfg.size // 2 + 92, cfg.size // 2), nodule_hu=0.0,
    )
    return cfg, clean, nod_mask, roi, lung


def test_nodule_size_geometry():
    cfg = PhantomConfig()
    _, nod_mask, roi, _ = build_phantom(cfg, 6.0, (cfg.size // 2 + 92, cfg.size // 2))
    area = int(nod_mask.sum())
    assert 30 < area < 90, f"unexpected nodule mask area: {area}"
    # measurement ROI is deliberately eroded, so it must be smaller than full disc
    assert 0 < int(roi.sum()) < area


def test_small_nodule_roi_has_multiple_pixels():
    cfg = PhantomConfig()
    _, nod_mask, roi, _ = build_phantom(cfg, 3.0, (cfg.size // 2 + 92, cfg.size // 2))
    assert int(roi.sum()) >= 4, f"3 mm ROI too small: {int(roi.sum())} px"
    assert int(roi.sum()) < int(nod_mask.sum())


def test_solid_vs_ggn_contrast():
    cfg = PhantomConfig()
    pos = (cfg.size // 2 + 92, cfg.size // 2)
    clean_s, _, roi_s, lung = build_phantom(cfg, 6.0, pos, nodule_hu=0.0)
    clean_g, _, roi_g, _ = build_phantom(cfg, 6.0, pos, nodule_hu=-650.0)
    bg = background_ring_mask(cfg.size, pos, 22, 44, lung)

    # Background ring should be pure lung parenchyma (no vessels inside clearance zone)
    assert float(clean_s[bg > 0.5].std()) < 1e-3

    c_solid = float(clean_s[roi_s > 0.5].mean() - clean_s[bg > 0.5].mean())
    c_ggn = float(clean_g[roi_g > 0.5].mean() - clean_g[bg > 0.5].mean())
    assert c_solid == pytest.approx(850.0, abs=1.0)
    assert c_ggn == pytest.approx(200.0, abs=1.0)
    assert c_solid > c_ggn > 0


def test_nodule_contrast_is_positive(phantom):
    _, clean, _, roi, lung = phantom
    bg = background_ring_mask(
        clean.shape[0], (clean.shape[0] // 2 + 92, clean.shape[1] // 2), 22, 44, lung,
    )
    assert clean[roi > 0.5].mean() > clean[bg > 0.5].mean()


def test_noise_reproducibility(phantom):
    _, clean, *_ = phantom
    a = add_ldct_noise(clean, 20, seed=7)
    b = add_ldct_noise(clean, 20, seed=7)
    c = add_ldct_noise(clean, 20, seed=8)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_noise_scales_with_dose(phantom):
    _, clean, *_ = phantom
    lo = add_ldct_noise(clean, 5, seed=0).std()
    hi = add_ldct_noise(clean, 200, seed=0).std()
    assert hi < lo


def test_contrast_retention_identity(phantom):
    _, clean, _, roi, lung = phantom
    bg = background_ring_mask(
        clean.shape[0], (clean.shape[0] // 2 + 92, clean.shape[1] // 2), 22, 44, lung,
    )
    assert abs(M.contrast_retention(clean, clean, roi, bg) - 100.0) < 1e-6


def test_psnr_identity(phantom):
    _, clean, *_ = phantom
    assert M.psnr(clean, clean) == float("inf")


def test_vanishing_threshold_interpolation():
    vt = M.find_vanishing_threshold([5, 10, 20, 50, 100], [20, 40, 60, 80, 100], cutoff=50.0)
    assert vt == pytest.approx(15.0)


def test_vanishing_threshold_no_crossing():
    assert M.find_vanishing_threshold([5, 10, 20], [90, 95, 99], cutoff=50.0) is None
    assert M.classify_vanishing_threshold([5, 10, 20], [90, 95, 99], cutoff=50.0) == (None, "n/a")


def test_vanishing_threshold_non_monotonic_regressions():
    doses = [5, 10, 20, 40, 80, 150, 200]
    # High-dose collapse below cutoff must NOT be classified as 'n/a'
    vt1, st1 = M.classify_vanishing_threshold(
        doses, [71.8, 46.4, 39.7, 45.3, 47.5, 44.0, 46.2], cutoff=50.0,
    )
    assert vt1 is None and st1 == ">200"

    # Transient low-dose bump that drops back below cutoff at higher doses must NOT be 'crossed'
    vt2, st2 = M.classify_vanishing_threshold(
        doses, [16.1, 31.4, 18.3, 14.1, 22.8, 18.0, 12.3], cutoff=30.0,
    )
    assert vt2 is None and st2 == ">200"

    # Low-dose wiggle followed by sustained recovery interpolates after the last sub-cutoff dose
    vt3, st3 = M.classify_vanishing_threshold(
        [5, 10, 20, 40, 80], [55.0, 40.0, 60.0, 85.0, 95.0], cutoff=50.0,
    )
    assert st3 == "crossed" and vt3 == pytest.approx(15.0)


def test_denoise_none_is_identity(phantom):
    _, clean, *_ = phantom
    assert np.array_equal(D.denoise(clean, "none"), clean)


def test_nlm_and_tv_preserve_solid_nodule(phantom):
    _, clean, _, roi, lung = phantom
    noisy = add_ldct_noise(clean, 40, seed=42)
    bg = background_ring_mask(
        clean.shape[0], (clean.shape[0] // 2 + 92, clean.shape[1] // 2), 22, 44, lung,
    )
    den_nlm = D.denoise(noisy, "nlm", h_factor=1.15, patch_size=5, patch_distance=6)
    den_tv = D.denoise(noisy, "tv", weight_factor=2.0)
    r_nlm = M.contrast_retention(clean, den_nlm, roi, bg)
    r_tv = M.contrast_retention(clean, den_tv, roi, bg)
    assert 60 < r_nlm <= 105, r_nlm
    assert 60 < r_tv <= 105, r_tv


def test_random_training_phantom_is_diverse_bounded_and_leak_free():
    cfg = PhantomConfig()
    test_pos = (cfg.size // 2 + 92, cfg.size // 2)
    rng = np.random.default_rng(1234)
    p1, nods1 = build_random_training_phantom(
        cfg, rng, excluded_position=test_pos, exclude_radius_px=48.0, return_nodules=True,
    )
    p2 = build_random_training_phantom(cfg, rng, excluded_position=test_pos, exclude_radius_px=48.0)
    assert p1.shape == (cfg.size, cfg.size)
    assert not np.array_equal(p1, p2)
    assert len(nods1) >= 2
    # Must never produce unphysical vessel+nodule additive HU spikes above bone_hu
    assert float(p1.max()) <= cfg.bone_hu + 1e-3
    assert float(p1.min()) >= cfg.air_hu - 1e-3
    # Held-out test background zone around test_pos must remain pure -850 HU lung
    _, _, _, lung = build_phantom(cfg, 6.0, test_pos)
    bg = background_ring_mask(cfg.size, test_pos, 0, 44, lung)
    assert float(p1[bg > 0.5].std()) < 1e-3


def test_deep_patch_training_preserves_high_dose_ggn():
    cfg = PhantomConfig()
    test_pos = (cfg.size // 2 + 92, cfg.size // 2)
    rng = np.random.default_rng(99)
    pairs = []
    for i, mas in enumerate([5.0, 10.0, 20.0, 40.0, 80.0, 200.0] * 2):
        c, nods = build_random_training_phantom(
            cfg, rng, excluded_position=test_pos, exclude_radius_px=48.0, return_nodules=True,
        )
        n = add_ldct_noise(c, mas, seed=500 + i)
        pairs.append((c, n, nods))

    model = D.train_deep_denoiser(
        "unet", pairs,
        epochs=8, lr=2e-3, batch=6, patch_size=64, patches_per_image=4,
        seed=0, base_channels=12,
    )
    clean_ggn, _, roi_ggn, lung = build_phantom(cfg, 6.0, test_pos, nodule_hu=-650.0)
    bg = background_ring_mask(cfg.size, test_pos, 22, 44, lung)

    noisy_20 = add_ldct_noise(clean_ggn, 20.0, seed=776)
    out_20 = D.deep_denoise(noisy_20, model)
    assert M.psnr(clean_ggn, out_20) > M.psnr(clean_ggn, noisy_20) + 2.0

    noisy_200 = add_ldct_noise(clean_ggn, 200.0, seed=777)
    out_200 = D.deep_denoise(noisy_200, model)
    assert out_200.shape == clean_ggn.shape
    assert np.isfinite(out_200).all()
    cr_200 = M.contrast_retention(clean_ggn, out_200, roi_ggn, bg)
    assert cr_200 > 75.0, f"high-dose 6 mm GGN unexpectedly attenuated: {cr_200:.1f}%"


def test_data_loader_resize_non_square():
    from src.data_loader import _resize_to
    arr = np.zeros((20, 36), dtype=np.float32)
    arr[2, 30] = 10.0
    out = _resize_to(arr, size=64, order=1)
    assert out.shape == (64, 64)
    # Peak should remain in top-right quadrant (not transposed to bottom-left)
    peak_r, peak_c = np.unravel_index(int(np.argmax(out)), out.shape)
    assert peak_r < 20 and peak_c > 40


def test_latex_table_escapes_gt_symbol():
    import pandas as pd
    from src.analysis import multi_threshold_table, table_latex
    df = pd.DataFrame([
        dict(nodule_type="ggn", nodule_size_mm=3.0, dose_mas=d, denoiser="tv", contrast_retention_pct=r)
        for d, r in [(5, 10.0), (20, 25.0), (200, 42.0)]
    ])
    sens = multi_threshold_table(df, [50.0])
    tex = table_latex(sens, 50.0)
    assert "$>200$" in tex


def test_lidc_roi_bg_masks_geometry_and_stratification():
    from src.lidc_benchmark import roi_bg_masks, clean_contrast, stratify_by_contrast
    roi, bg = roi_bg_masks(28, 28)
    assert roi.shape == (28, 28) and roi[13, 13] == 1 and roi[13, 14] == 1
    assert roi.sum() > 20 and bg.sum() > 50
    assert (roi * bg).sum() == 0          # disjoint
    assert bg[13, 13] == 0 and bg[0, 0] == 0  # ring excludes centre and far corners
    # synthetic crops: centre brightness b over background 0.2
    contrasts = []
    for b in (0.21, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        img = np.full((28, 28), 0.2, np.float32)
        img[roi > 0.5] = b
        contrasts.append(clean_contrast(img, roi, bg))
    assert np.allclose(contrasts[3], 0.2, atol=1e-6)
    st = stratify_by_contrast(contrasts, min_contrast=0.02)
    # 0.21 -> contrast 0.01 is below min and excluded; 8 left, tertile k=3
    assert 0 not in st["low"] and len(st["low"]) == len(st["high"]) == 3
    assert max(np.take(contrasts, st["low"])) < min(np.take(contrasts, st["high"]))
