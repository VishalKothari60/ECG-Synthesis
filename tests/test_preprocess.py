"""Iteration 2: filtering, segmentation, RR features and normalisation (synthetic data)."""

import numpy as np
import pytest

from src.data.preprocess import (
    CLASS_TO_INDEX,
    bandpass,
    normalize_beats,
    rr_features,
    segment_beats,
)

FS = 360
WB, WA = 90, 166


def spike_train(n=5000, peaks=(200, 600, 1000, 1400, 4950)):
    sig = np.zeros(n, dtype=np.float32)
    for p in peaks:
        sig[p] = 1.0
    return sig, np.array(peaks)


def test_windows_centred_on_r_peak():
    sig, peaks = spike_train(peaks=(200, 600, 1000, 1400))
    b = segment_beats(sig, peaks, np.array(["N", "A", "V", "N"]), FS, WB, WA)
    assert b.X.shape == (4, WB + WA)
    assert (b.X.argmax(axis=1) == WB).all()
    assert b.y.tolist() == [CLASS_TO_INDEX[c] for c in "NSVN"]
    assert b.sample.tolist() == peaks.tolist()


def test_beats_near_edges_are_dropped_and_counted():
    sig, peaks = spike_train(peaks=(50, 600, 4950))  # 50 < WB, 4950 + WA > 5000
    b = segment_beats(sig, peaks, np.array(["N", "N", "N"]), FS, WB, WA)
    assert b.sample.tolist() == [600]
    assert b.n_dropped_edge == 2


def test_non_target_and_non_beat_annotations_excluded():
    sig, peaks = spike_train(peaks=(200, 600, 1000, 1400))
    b = segment_beats(sig, peaks, np.array(["N", "F", "+", "/"]), FS, WB, WA)
    assert b.sample.tolist() == [200]
    assert b.n_dropped_edge == 0


def test_rr_uses_all_beats_and_ignores_non_beat_annotations():
    sig, _ = spike_train()
    samples = np.array([360, 500, 720, 1080, 1440])
    symbols = np.array(["N", "+", "F", "A", "N"])  # '+' is a rhythm label, not a beat
    b = segment_beats(sig, samples, symbols, FS, WB, WA)
    # target beats: 360 (N), 1080 (A), 1440 (N); F at 720 still counts for RR
    assert b.sample.tolist() == [360, 1080, 1440]
    np.testing.assert_allclose(b.rr_pre, [1.0, 1.0, 1.0])
    np.testing.assert_allclose(b.rr_post, [1.0, 1.0, 1.0])


def test_rr_features_values():
    rr = rr_features(np.array([0, 360, 540, 900]), FS, local_window=2)
    np.testing.assert_allclose(rr["rr_pre"], [1.0, 1.0, 0.5, 1.0])
    np.testing.assert_allclose(rr["rr_post"], [1.0, 0.5, 1.0, 1.0])
    np.testing.assert_allclose(rr["rr_local"], [1.0, 1.0, 0.75, 0.75])


def test_bandpass_removes_baseline_wander_keeps_qrs_band():
    t = np.arange(20 * FS) / FS
    wander = 2.0 * np.sin(2 * np.pi * 0.1 * t)   # 0.1 Hz drift
    qrs_band = np.sin(2 * np.pi * 10 * t)          # 10 Hz content
    out = bandpass((wander + qrs_band).astype(np.float32), FS)
    core = slice(2 * FS, -2 * FS)                   # ignore filter edge effects
    assert out.dtype == np.float32 and out.shape == t.shape
    assert np.abs(out[core] - qrs_band[core]).max() < 0.05


def test_bandpass_is_zero_phase():
    sig, _ = spike_train(n=4000, peaks=(2000,))
    out = bandpass(sig, FS)
    assert out.argmax() == 2000


def test_zscore():
    X = np.random.default_rng(0).normal(3, 5, size=(10, 256))
    Z = normalize_beats(X, "zscore")
    np.testing.assert_allclose(Z.mean(1), 0, atol=1e-5)
    np.testing.assert_allclose(Z.std(1), 1, atol=1e-4)


def test_minmax():
    X = np.random.default_rng(0).normal(3, 5, size=(10, 256))
    M = normalize_beats(X, "minmax")
    np.testing.assert_allclose(M.min(1), -1, atol=1e-5)
    np.testing.assert_allclose(M.max(1), 1, atol=1e-5)


@pytest.mark.parametrize("method", ["zscore", "minmax"])
def test_constant_beat_does_not_produce_nan(method):
    assert np.isfinite(normalize_beats(np.ones((2, 256)), method)).all()


def test_unknown_normalisation_raises():
    with pytest.raises(ValueError):
        normalize_beats(np.ones((1, 4)), "bogus")
