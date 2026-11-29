"""Iteration 6: fidelity and diversity metrics."""

import numpy as np
import pytest

from src.evaluation.fidelity import (
    diversity_ratio,
    dtw_pairs,
    fidelity_report,
    knn_precision_recall,
    mean_dtw,
    mean_log_psd,
    psd_l1,
)

FS = 360


def bumps(n, centre=128, width=8.0, L=256, jitter=10, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(L)
    c = centre + rng.integers(-jitter, jitter + 1, n)
    amp = rng.uniform(0.7, 1.0, n)
    return (amp[:, None] * np.exp(-0.5 * ((t[None] - c[:, None]) / width) ** 2)).astype(np.float32)


# --- DTW ------------------------------------------------------------------------

def naive_dtw(a, b):
    n, m = len(a), len(b)
    R = np.full((n + 1, m + 1), np.inf)
    R[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            R[i, j] = abs(a[i - 1] - b[j - 1]) + min(R[i - 1, j], R[i, j - 1], R[i - 1, j - 1])
    return R[n, m]


def test_dtw_matches_naive_implementation():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(5, 30)), rng.normal(size=(5, 30))
    np.testing.assert_allclose(dtw_pairs(A, B, chunk=2), [naive_dtw(a, b) for a, b in zip(A, B)])


def test_dtw_matches_fastdtw_with_full_radius():
    from fastdtw import fastdtw

    rng = np.random.default_rng(1)
    a, b = rng.normal(size=40), rng.normal(size=40)
    exact, _ = fastdtw(a, b, radius=40, dist=lambda x, y: abs(x - y))
    assert dtw_pairs(a[None], b[None])[0] == pytest.approx(exact)


def test_dtw_identity_and_time_shift_tolerance():
    x = bumps(1, centre=100, jitter=0)[0]
    shifted = bumps(1, centre=110, jitter=0)[0]
    assert dtw_pairs(x[None], x[None])[0] == pytest.approx(0)
    euclid = np.abs(x - shifted).sum()
    assert dtw_pairs(x[None], shifted[None])[0] < 0.2 * euclid  # warping absorbs the shift


def test_dtw_rejects_mismatched_counts():
    with pytest.raises(ValueError):
        dtw_pairs(np.zeros((2, 5)), np.zeros((3, 5)))


def test_mean_dtw_lower_for_similar_sets():
    rng = np.random.default_rng(0)
    real = bumps(100, seed=1)
    similar = bumps(100, seed=2)
    different = bumps(100, centre=128, width=30, seed=3) * 0.3
    assert mean_dtw(similar, real, 100, rng) < mean_dtw(different, real, 100, rng)


# --- spectra --------------------------------------------------------------------

def test_psd_peak_at_sine_frequency():
    t = np.arange(256) / FS
    X = np.sin(2 * np.pi * 20 * t)[None].repeat(4, 0)
    f, p = mean_log_psd(X, FS)
    assert abs(f[p.argmax()] - 20) <= FS / 128  # within one frequency bin


def test_psd_l1_zero_for_identical_and_positive_for_different():
    real = bumps(50)
    assert psd_l1(real, real, FS) == pytest.approx(0)
    noisy = real + 0.2 * np.random.default_rng(0).standard_normal(real.shape)
    assert psd_l1(noisy, real, FS) > 0.5


# --- diversity / coverage --------------------------------------------------------

def test_diversity_ratio_detects_collapse():
    real = bumps(200, seed=0)
    assert diversity_ratio(bumps(200, seed=5), real) == pytest.approx(1, abs=0.15)
    collapsed = real[:1].repeat(200, 0) + 1e-3 * np.random.default_rng(0).standard_normal((200, 256))
    assert diversity_ratio(collapsed, real) < 0.1


def test_knn_precision_recall():
    real = bumps(300, seed=0)
    p, r = knn_precision_recall(real, real.copy(), k=3)
    assert p == 1.0 and r == 1.0
    # mode collapse: realistic samples (high precision) that cover little (low recall)
    collapsed = real[:3].repeat(100, 0)
    p, r = knn_precision_recall(real, collapsed, k=3)
    assert p == 1.0 and r < 0.2
    # unrealistic samples: low precision
    junk = np.random.default_rng(0).normal(size=(300, 256)).astype(np.float32)
    p, _ = knn_precision_recall(real, junk, k=3)
    assert p < 0.05


def test_fidelity_report_keys_and_ordering():
    real = bumps(200, seed=0)
    good = fidelity_report(bumps(200, seed=7), real, FS, n_dtw_pairs=50)
    bad = fidelity_report(real[:2].repeat(100, 0), real, FS, n_dtw_pairs=50)
    assert set(good) == {"mmd2", "dtw", "psd_l1", "diversity", "precision", "recall"}
    assert good["mmd2"] < bad["mmd2"]
    assert good["recall"] > bad["recall"]
    assert good["diversity"] > bad["diversity"]
