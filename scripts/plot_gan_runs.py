"""Compare the training curves of several GAN runs (per-epoch mean MMD² and R-peak placement).

    python scripts/plot_gan_runs.py                         # the ECG runs described in the README
    python scripts/plot_gan_runs.py --runs ecg_wgangp ecg_v2

Reads outputs/results/gan/<tag>.json and writes outputs/figures/gan/training_curves.png.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config  # noqa: E402

LABELS = {
    "ecg_bce": "paper GAN, BCE loss (60 ep.)",
    "ecg_wgangp": "paper GAN, WGAN-GP (60 ep.)",
    "ecg_wgangp_150": "paper GAN, WGAN-GP (150 ep.)",
    "ecg_v2": "GAN v2 (100 ep.)",
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--runs", nargs="+", default=list(LABELS))
    p.add_argument("--out", default=None)
    args = p.parse_args()
    cfg = load_config(args.config)
    res_dir = cfg["paths"]["results"] / "gan"

    fig, ax = plt.subplots(figsize=(9, 4.2))
    for tag in args.runs:
        path = res_dir / f"{tag}.json"
        if not path.exists():
            print(f"skipping {tag}: {path} not found")
            continue
        res = json.loads(path.read_text(encoding="utf-8"))
        h = [e for e in res["history"] if "mmd_mean" in e]
        line, = ax.plot([e["epoch"] for e in h], [e["mmd_mean"] for e in h], lw=1.4,
                        label=f"{LABELS.get(tag, tag)}: best {res['best_mmd_mean']:.3f}")
        ax.plot(res["best_epoch"], res["best_mmd_mean"], "o", color=line.get_color(), ms=5)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("mean MMD² vs real training beats (log)")
    ax.set_title("GAN training: per-epoch mean MMD² over N, S, V (dot = best checkpoint)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = Path(args.out) if args.out else cfg["paths"]["figures"] / "gan" / "training_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
