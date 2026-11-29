"""Signal filtering, beat segmentation, RR features and per-beat normalisation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from src.data.aami import to_aami

CLASS_TO_INDEX = {"N": 0, "S": 1, "V": 2}
INDEX_TO_CLASS = {v: k for k, v in CLASS_TO_INDEX.items()}


def bandpass(signal: np.ndarray, fs: int, low: float = 0.5, high: float = 40.0, order: int = 3) -> np.ndarray:
    """Zero-phase Butterworth band-pass: removes baseline wander (<low Hz) and
    high-frequency/mains noise (>high Hz) without shifting the R-peak."""
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal).astype(np.float32)


def rr_features(beat_samples: np.ndarray, fs: int, local_window: int = 10) -> dict[str, np.ndarray]:
    """RR intervals (seconds) for every beat in a record.

    rr_pre   distance to the previous beat (first beat: copy of the next one)
    rr_post  distance to the next beat (last beat: copy of the previous one)
    rr_local mean of the ``local_window`` preceding rr_pre values (incl. current)

    Note: intervals are taken between consecutive *annotated* beats, so a stretch
    with no beat annotations (e.g. the ventricular-flutter episode in record 207)
    yields one very long interval (~100 s). Clip or mask before using as features.
    """
    s = np.asarray(beat_samples, dtype=np.float64)
    if len(s) < 2:
        nan = np.full(len(s), np.nan, dtype=np.float32)
        return {"rr_pre": nan, "rr_post": nan.copy(), "rr_local": nan.copy()}
    d = np.diff(s) / fs
    rr_pre = np.concatenate([[d[0]], d])
    rr_post = np.concatenate([d, [d[-1]]])
    csum = np.concatenate([[0.0], np.cumsum(rr_pre)])
    idx = np.arange(len(s))
    start = np.maximum(0, idx - local_window + 1)
    rr_local = (csum[idx + 1] - csum[start]) / (idx + 1 - start)
    return {k: v.astype(np.float32) for k, v in
            {"rr_pre": rr_pre, "rr_post": rr_post, "rr_local": rr_local}.items()}


@dataclass
class Beats:
    X: np.ndarray        # (n, window_before + window_after) float32, mV
    y: np.ndarray        # (n,) int64 class index (see CLASS_TO_INDEX)
    sample: np.ndarray   # (n,) R-peak sample index in the record
    symbol: np.ndarray   # (n,) original MIT-BIH symbol
    rr_pre: np.ndarray
    rr_post: np.ndarray
    rr_local: np.ndarray
    n_dropped_edge: int  # target beats skipped because the window left the signal


def segment_beats(
    signal: np.ndarray,
    ann_samples: np.ndarray,
    ann_symbols: np.ndarray,
    fs: int,
    window_before: int,
    window_after: int,
    classes=("N", "S", "V"),
) -> Beats:
    """Cut a fixed window around every annotated beat of the requested AAMI classes.

    The R-peak sits at index ``window_before`` of every window. RR features are
    computed from *all* beat annotations (any AAMI class), so a target beat next
    to an F or Q beat still gets correct intervals.
    """
    ann_samples = np.asarray(ann_samples)
    ann_symbols = np.asarray(ann_symbols)
    aami = np.array([to_aami(s) for s in ann_symbols], dtype=object)
    is_beat = aami != None  # noqa: E711  (elementwise comparison)
    beat_samples, beat_symbols, beat_aami = ann_samples[is_beat], ann_symbols[is_beat], aami[is_beat]
    rr = rr_features(beat_samples, fs)

    keep = np.isin(beat_aami, list(classes))
    in_bounds = (beat_samples - window_before >= 0) & (beat_samples + window_after <= len(signal))
    sel = keep & in_bounds

    starts = beat_samples[sel] - window_before
    offsets = np.arange(window_before + window_after)
    X = signal[starts[:, None] + offsets[None, :]] if len(starts) else np.empty((0, len(offsets)), np.float32)

    return Beats(
        X=X.astype(np.float32),
        y=np.array([CLASS_TO_INDEX[c] for c in beat_aami[sel]], dtype=np.int64),
        sample=beat_samples[sel].astype(np.int64),
        symbol=beat_symbols[sel].astype(str),
        rr_pre=rr["rr_pre"][sel],
        rr_post=rr["rr_post"][sel],
        rr_local=rr["rr_local"][sel],
        n_dropped_edge=int((keep & ~in_bounds).sum()),
    )


def normalize_beats(X: np.ndarray, method: str = "zscore", eps: float = 1e-8) -> np.ndarray:
    """Per-beat normalisation.

    zscore  zero mean, unit variance per beat (classifier input)
    minmax  scaled to [-1, 1] per beat (bounded range for a tanh generator output)
    none    unchanged
    """
    X = np.asarray(X, dtype=np.float32)
    if method == "zscore":
        mu = X.mean(axis=-1, keepdims=True)
        sd = X.std(axis=-1, keepdims=True)
        return (X - mu) / (sd + eps)
    if method == "minmax":
        lo = X.min(axis=-1, keepdims=True)
        hi = X.max(axis=-1, keepdims=True)
        return 2.0 * (X - lo) / (hi - lo + eps) - 1.0
    if method == "none":
        return X
    raise ValueError(f"Unknown normalisation method: {method}")
