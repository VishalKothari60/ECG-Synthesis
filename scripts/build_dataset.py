"""Segment MIT-BIH into labelled N/S/V beats for each patient-level split.

Writes data/processed/beats_{train,validation,test}.npz with:
    X        (n, 256) float32  band-passed MLII beats in mV (normalise at load time)
    y        (n,) int64        0=N, 1=S, 2=V
    record, sample, symbol     provenance of every beat
    rr_pre, rr_post, rr_local  RR intervals in seconds
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import build_split, save_split  # noqa: E402
from src.utils.config import ensure_dirs, load_config, load_split  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    split = load_split(cfg)
    for part in ("train", "validation", "test"):
        arrays = build_split(cfg["paths"]["raw_data"], split[part], cfg["data"])
        path = save_split(arrays, cfg["paths"]["processed_data"], part)
        counts = np.bincount(arrays["y"], minlength=3)
        print(f"{part:<10} X={arrays['X'].shape}  N={counts[0]} S={counts[1]} V={counts[2]}"
              f"  dropped_at_edges={int(arrays['n_dropped_edge'])}  -> {path.name}")


if __name__ == "__main__":
    main()
