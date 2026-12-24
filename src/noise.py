"""Reproducible low-dose CT noise simulator (Poisson quantum + Gaussian floor)."""
from __future__ import annotations
import numpy as np


def add_ldct_noise(clean_hu, mas, photons_per_mas=20.0,
                   path_length_factor=2.0, electronic_noise_hu=10.0, seed=0):
    rng = np.random.default_rng(seed)
    mu = np.clip((clean_hu + 1000.0) / 2000.0, 0.0, 1.0)
    i0 = photons_per_mas * mas
    counts_mean = i0 * np.exp(-path_length_factor * mu)
    counts_mean = np.maximum(counts_mean, 1.0)
    counts = rng.poisson(counts_mean).astype(np.float32)
    mu_hat = -np.log(np.maximum(counts, 1.0) / i0) / path_length_factor
    hu_noisy = mu_hat * 2000.0 - 1000.0
    if electronic_noise_hu > 0:
        hu_noisy += rng.normal(0.0, electronic_noise_hu, clean_hu.shape).astype(np.float32)
    return hu_noisy.astype(np.float32)


def noise_std_estimate(clean_hu, mas, photons_per_mas=20.0,
                       path_length_factor=2.0, electronic_noise_hu=10.0):
    mu = np.clip((clean_hu + 1000.0) / 2000.0, 0.0, 1.0).mean()
    n = max(photons_per_mas * mas * np.exp(-path_length_factor * mu), 1.0)
    q_std = 2000.0 / (path_length_factor * np.sqrt(n))
    return float(np.hypot(q_std, electronic_noise_hu))
