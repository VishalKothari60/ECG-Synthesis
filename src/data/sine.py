"""Synthetic sine-wave data for the GAN sanity check (paper Section 4.2.1).

Paper: amplitudes in [0.1, 0.9], frequencies in [2, 6] rad, random phase in
[-pi, pi], length 40. To test *conditioning* we split the frequency range into
three disjoint bands, one per class.
"""

from __future__ import annotations

import numpy as np

SINE_BANDS = ((2.0, 3.0), (3.5, 4.5), (5.0, 6.0))
SINE_LEN = 40


def make_sines(n_per_class: int, length: int = SINE_LEN, bands=SINE_BANDS, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, length, endpoint=False)
    X, y = [], []
    for c, (lo, hi) in enumerate(bands):
        amp = rng.uniform(0.1, 0.9, (n_per_class, 1))
        freq = rng.uniform(lo, hi, (n_per_class, 1))
        phase = rng.uniform(-np.pi, np.pi, (n_per_class, 1))
        X.append(amp * np.sin(freq * t + phase))
        y.append(np.full(n_per_class, c))
    return np.concatenate(X).astype(np.float32), np.concatenate(y)


def dominant_frequency(X: np.ndarray, pad: int = 16) -> np.ndarray:
    """Dominant frequency (cycles per window, = rad in make_sines' units) via zero-padded FFT."""
    X = np.asarray(X) - np.asarray(X).mean(axis=1, keepdims=True)
    n = X.shape[1] * pad
    spec = np.abs(np.fft.rfft(X, n=n, axis=1))
    freqs = np.fft.rfftfreq(n, d=1.0 / X.shape[1])
    return freqs[spec.argmax(axis=1)]
