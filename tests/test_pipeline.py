"""Pytest checks for geometry, reproducibility, metric math."""
import numpy as np
import pytest

from src.phantom import PhantomConfig, build_phantom, background_ring_mask
from src.noise import add_ldct_noise
from src import metrics as M
from src import denoisers as D


@pytest.fixture(scope="module")
def phantom():
    cfg = PhantomConfig()
    clean, nod_mask, roi, lung = build_phantom(cfg, 6.0, (cfg.size // 2 + 92, cfg.size // 2))
    return cfg, clean, nod_mask, roi, lung


def test_nodule_size_geometry():
    cfg = PhantomConfig()
    _, nod_mask, roi, _ = build_phantom(cfg, 6.0, (cfg.size // 2 + 92, cfg.size // 2))
    area = int(nod_mask.sum())
    assert 30 < area < 90, f"unexpected nodule mask area: {area}"
    # measurement ROI is deliberately eroded by 1.5 px, so it must be smaller
    assert 0 < int(roi.sum()) < area


def test_nodule_contrast_is_positive(phantom):
    _, clean, _, roi, _ = phantom
    bg = background_ring_mask(clean.shape[0],
                              (clean.shape[0] // 2 + 92, clean.shape[1] // 2),
                              22, 44, clean < -500)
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
    hi = add_ldct_noise(clean, 100, seed=0).std()
    assert hi < lo


def test_contrast_retention_identity(phantom):
    _, clean, _, roi, _ = phantom
    bg = background_ring_mask(clean.shape[0],
                              (clean.shape[0] // 2 + 92, clean.shape[1] // 2),
                              22, 44, clean < -500)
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


def test_nlm_preserves_nodule(phantom):
    _, clean, _, roi, _ = phantom
    noisy = add_ldct_noise(clean, 20, seed=42)
    den = D.denoise(noisy, "nlm", h=5.0, patch_size=5, patch_distance=6)
    bg = background_ring_mask(clean.shape[0],
                              (clean.shape[0] // 2 + 92, clean.shape[1] // 2),
                              22, 44, clean < -500)
    r = M.contrast_retention(clean, den, roi, bg)
    assert 30 < r <= 105, r
