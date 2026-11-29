"""Building and loading the processed beat datasets (one .npz per split)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data.mitbih import read_annotations, read_signal
from src.data.preprocess import bandpass, normalize_beats, segment_beats

FIELDS = ("X", "y", "sample", "symbol", "rr_pre", "rr_post", "rr_local")


def build_record(raw_dir, record: str, data_cfg: dict) -> dict:
    """Filter one record and cut its N/S/V beats. Returns a dict of arrays."""
    sig, fs = read_signal(raw_dir, record, data_cfg["lead"])
    assert fs == data_cfg["sampling_rate"], f"{record}: fs={fs}"
    band = data_cfg.get("bandpass")
    if band:
        sig = bandpass(sig, fs, band[0], band[1])
    samples, symbols = read_annotations(raw_dir, record)
    b = segment_beats(sig, samples, symbols, fs,
                      data_cfg["window_before"], data_cfg["window_after"],
                      tuple(data_cfg["classes"]))
    out = {f: getattr(b, f) for f in FIELDS}
    out["record"] = np.full(len(b.y), record)
    out["n_dropped_edge"] = b.n_dropped_edge
    return out


def build_split(raw_dir, records, data_cfg: dict) -> dict:
    """Concatenate the beats of several records into one split."""
    parts = [build_record(raw_dir, r, data_cfg) for r in records]
    out = {f: np.concatenate([p[f] for p in parts]) for f in (*FIELDS, "record")}
    out["n_dropped_edge"] = np.array(sum(p["n_dropped_edge"] for p in parts))
    return out


def split_path(processed_dir, split: str) -> Path:
    return Path(processed_dir) / f"beats_{split}.npz"


def save_split(arrays: dict, processed_dir, split: str) -> Path:
    path = split_path(processed_dir, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def load_split_beats(processed_dir, split: str, normalization: str | None = "zscore") -> dict:
    """Load a processed split; X is normalised per beat with ``normalization``."""
    with np.load(split_path(processed_dir, split), allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    if normalization:
        data["X"] = normalize_beats(data["X"], normalization)
    return data
