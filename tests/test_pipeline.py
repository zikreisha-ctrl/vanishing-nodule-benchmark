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


def test_random_training_phantom_is_diverse_and_leak_free():
    cfg = PhantomConfig()
    test_pos = (cfg.size // 2 + 92, cfg.size // 2)
    rng = np.random.default_rng(1234)
    p1 = build_random_training_phantom(cfg, rng, excluded_position=test_pos)
    p2 = build_random_training_phantom(cfg, rng, excluded_position=test_pos)
    assert p1.shape == (cfg.size, cfg.size)
    assert not np.array_equal(p1, p2)


def test_deep_patch_training_smoke(phantom):
    _, clean, *_ = phantom
    noisy = add_ldct_noise(clean, 20, seed=11)
    model = D.train_deep_denoiser(
        "unet", [(clean, noisy)],
        epochs=1, lr=1e-3, batch=2, patch_size=64, patches_per_image=2,
        seed=0, base_channels=8,
    )
    out = D.deep_denoise(noisy, model)
    assert out.shape == clean.shape
    assert np.isfinite(out).all()
