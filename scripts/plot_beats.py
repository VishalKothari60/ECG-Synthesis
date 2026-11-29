"""Plot example beats and class averages from the processed training split.

Writes outputs/figures/beats_examples_{split}.png: one column per class (N, S, V),
top row = 20 random z-scored beats, bottom row = mean +/- 1 std.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import load_split_beats  # noqa: E402
from src.data.preprocess import INDEX_TO_CLASS  # noqa: E402
from src.utils.config import ensure_dirs, load_config  # noqa: E402

NAMES = {"N": "Normal (N)", "S": "Supraventricular (S)", "V": "Ventricular (V)"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--n", type=int, default=20)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    d = load_split_beats(cfg["paths"]["processed_data"], args.split, cfg["data"]["normalization"])
    X, y = d["X"], d["y"]
    fs, wb = cfg["data"]["sampling_rate"], cfg["data"]["window_before"]
    t = (np.arange(X.shape[1]) - wb) / fs * 1000  # ms relative to R-peak
    rng = np.random.default_rng(cfg["seed"])

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey="row")
    for c in range(3):
        name = INDEX_TO_CLASS[c]
        Xc = X[y == c]
        idx = rng.choice(len(Xc), size=min(args.n, len(Xc)), replace=False)
        ax = axes[0, c]
        ax.plot(t, Xc[idx].T, lw=0.7, alpha=0.6)
        ax.set_title(f"{NAMES[name]}  (n={len(Xc):,})")
        ax = axes[1, c]
        mu, sd = Xc.mean(0), Xc.std(0)
        ax.plot(t, mu, color="k", lw=1.5)
        ax.fill_between(t, mu - sd, mu + sd, color="gray", alpha=0.3)
        ax.set_xlabel("time from R-peak (ms)")
        for a in axes[:, c]:
            a.axvline(0, color="r", lw=0.6, ls="--")
            a.grid(alpha=0.3)
    axes[0, 0].set_ylabel(f"{args.n} random beats (z-score)")
    axes[1, 0].set_ylabel("mean ± 1 std")
    fig.suptitle(f"MIT-BIH MLII beats, {args.split} split (real data)")
    fig.tight_layout()

    out = cfg["paths"]["figures"] / f"beats_examples_{args.split}.png"
    fig.savefig(out, dpi=120)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
