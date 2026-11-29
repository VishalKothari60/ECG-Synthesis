"""Fidelity and diversity metrics for generated beats.

Metrics (all computed per class, generated set vs a real reference set):

  mmd2           unbiased squared MMD, multi-scale RBF kernel (paper Eq. 11).
                 Distribution-level distance; 0 = same distribution.
  dtw            mean dynamic-time-warping distance between random
                 (generated, real) pairs (paper Section 3.7; exact DTW with
                 |x - y| local cost instead of the FastDTW approximation).
  psd_l1         mean absolute difference between the class-average log10
                 Welch power spectra (proposal: power spectrum comparison).
  diversity      mean pairwise Euclidean distance within the generated set
                 divided by the same quantity within the real set
                 (~1 = as varied as real data, << 1 = mode collapse).
  precision /    k-NN precision and recall (Kynkaenniemi et al. 2019):
  recall         precision = share of generated beats inside the real data
                 manifold (realism), recall = share of real beats inside the
                 generated manifold (coverage; low = mode collapse).
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.signal import welch


# --- MMD ------------------------------------------------------------------------

def _pairwise_sq(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.cdist(a, b).pow(2)


def mmd2(x, y, scales=(0.25, 0.5, 1.0, 2.0, 4.0)) -> float:
    """Unbiased squared MMD (paper Eq. 11) with a sum of Gaussian RBF kernels.

    Bandwidths are multiples of the median pairwise distance of the pooled
    samples ("bandwidth equal to the pairwise distance between the joint data").
    """
    x = torch.as_tensor(np.asarray(x), dtype=torch.float64).flatten(1)
    y = torch.as_tensor(np.asarray(y), dtype=torch.float64).flatten(1)
    n, m = len(x), len(y)
    if n < 2 or m < 2:
        raise ValueError("MMD needs at least two samples per set")
    dxx, dyy, dxy = _pairwise_sq(x, x), _pairwise_sq(y, y), _pairwise_sq(x, y)
    pooled = torch.cat([dxx[~torch.eye(n, dtype=bool)], dyy[~torch.eye(m, dtype=bool)], dxy.flatten()])
    sigma2 = pooled.median().clamp_min(1e-12)

    def k(d):
        return sum(torch.exp(-d / (2 * s * s * sigma2)) for s in scales)

    kxx, kyy, kxy = k(dxx), k(dyy), k(dxy)
    term_x = (kxx.sum() - kxx.diagonal().sum()) / (n * (n - 1))
    term_y = (kyy.sum() - kyy.diagonal().sum()) / (m * (m - 1))
    return float(term_x + term_y - 2 * kxy.mean())


# --- DTW ------------------------------------------------------------------------

def dtw_pairs(A: np.ndarray, B: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Exact DTW distance for each pair (A[i], B[i]) with local cost |a - b|.

    Vectorised over pairs and computed along anti-diagonals of the cost matrix.
    """
    A, B = np.atleast_2d(np.asarray(A, np.float64)), np.atleast_2d(np.asarray(B, np.float64))
    if len(A) != len(B):
        raise ValueError("A and B must hold the same number of series")
    n, m = A.shape[1], B.shape[1]
    out = np.empty(len(A))
    for s in range(0, len(A), chunk):
        a, b = A[s:s + chunk], B[s:s + chunk]
        P = len(a)
        cost = np.abs(a[:, :, None] - b[:, None, :])                    # (P, n, m)
        R = np.full((P, n + 1, m + 1), np.inf)
        R[:, 0, 0] = 0.0
        for d in range(2, n + m + 1):                                   # i + j = d (1-based)
            i = np.arange(max(1, d - m), min(n, d - 1) + 1)
            j = d - i
            best = np.minimum(np.minimum(R[:, i - 1, j], R[:, i, j - 1]), R[:, i - 1, j - 1])
            R[:, i, j] = cost[:, i - 1, j - 1] + best
        out[s:s + chunk] = R[:, n, m]
    return out


def mean_dtw(gen: np.ndarray, real: np.ndarray, n_pairs: int, rng: np.random.Generator) -> float:
    """Average DTW over random (generated, real) pairs (paper: random subsets of both sets)."""
    gi = rng.integers(0, len(gen), n_pairs)
    ri = rng.integers(0, len(real), n_pairs)
    return float(dtw_pairs(gen[gi], real[ri]).mean())


# --- spectra --------------------------------------------------------------------

def mean_log_psd(X: np.ndarray, fs: float, nperseg: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies and the average log10 Welch power spectrum of a set of beats."""
    f, P = welch(np.asarray(X), fs=fs, nperseg=min(nperseg, X.shape[1]), axis=-1)
    return f, np.log10(P + 1e-12).mean(axis=0)


def psd_l1(gen: np.ndarray, real: np.ndarray, fs: float, fmax: float | None = 40.0) -> float:
    """Mean |difference| between average log-PSDs (up to ``fmax`` Hz, the band-pass edge)."""
    f, pg = mean_log_psd(gen, fs)
    _, pr = mean_log_psd(real, fs)
    keep = f <= fmax if fmax else slice(None)
    return float(np.abs(pg[keep] - pr[keep]).mean())


# --- diversity / coverage --------------------------------------------------------

def mean_pairwise_distance(X: np.ndarray) -> float:
    X = torch.as_tensor(np.asarray(X), dtype=torch.float64)
    d = torch.cdist(X, X)
    n = len(X)
    return float(d.sum() / (n * (n - 1)))


def diversity_ratio(gen: np.ndarray, real: np.ndarray) -> float:
    return mean_pairwise_distance(gen) / mean_pairwise_distance(real)


def knn_precision_recall(real: np.ndarray, gen: np.ndarray, k: int = 5) -> tuple[float, float]:
    """k-NN precision/recall (Kynkaenniemi et al. 2019) in signal space.

    Each sample's manifold ball has the radius of its k-th nearest neighbour
    within its own set. precision = fraction of generated samples inside at
    least one real ball; recall = fraction of real samples inside at least one
    generated ball.
    """
    R = torch.as_tensor(np.asarray(real), dtype=torch.float64)
    G = torch.as_tensor(np.asarray(gen), dtype=torch.float64)

    def radii(X):
        d = torch.cdist(X, X)
        return d.kthvalue(k + 1, dim=1).values  # +1 skips the zero self-distance

    r_real, r_gen = radii(R), radii(G)
    d_gr = torch.cdist(G, R)                                  # (n_gen, n_real)
    precision = (d_gr <= r_real[None, :]).any(dim=1).double().mean()
    recall = (d_gr.T <= r_gen[None, :]).any(dim=1).double().mean()
    return float(precision), float(recall)


# --- combined -------------------------------------------------------------------

def fidelity_report(gen: np.ndarray, real: np.ndarray, fs: float, n_dtw_pairs: int = 300,
                    k: int = 5, seed: int = 0) -> dict:
    """All metrics for one class: ``gen`` vs ``real`` (same normalisation)."""
    rng = np.random.default_rng(seed)
    return {
        "mmd2": mmd2(gen, real),
        "dtw": mean_dtw(gen, real, n_dtw_pairs, rng),
        "psd_l1": psd_l1(gen, real, fs),
        "diversity": diversity_ratio(gen, real),
        **dict(zip(("precision", "recall"), knn_precision_recall(real, gen, k))),
    }
