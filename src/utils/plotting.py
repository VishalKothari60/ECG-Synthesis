"""Shared plotting helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


def sample_figure(generator, X_ref, y_ref, names, path, n: int = 6, seed: int = 0) -> None:
    """Real (top) vs generated (bottom) beats for each class.

    ``generator`` is anything with ``generate(labels) -> (n, T) tensor`` (GAN or VAE).
    """
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, len(names), figsize=(4.5 * len(names), 5.5), sharey=True)
    for c, name in enumerate(names):
        gen = generator.generate(torch.full((n,), c, dtype=torch.long)).numpy()
        real = X_ref[y_ref == c][rng.choice((y_ref == c).sum(), n, replace=False)]
        axes[0, c].plot(real.T, lw=0.8)
        axes[0, c].set_title(f"real {name}")
        axes[1, c].plot(gen.T, lw=0.8)
        axes[1, c].set_title(f"generated {name}")
        for a in axes[:, c]:
            a.grid(alpha=0.3)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)
