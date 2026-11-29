"""Train the 1D-CNN beat classifier with one augmentation method and evaluate it
on the unseen test patients.

Usage:
    python scripts/train_classifier.py --augment none --seeds 42
    python scripts/train_classifier.py --augment vae --seeds 0 1 2
    python scripts/train_classifier.py --augment gan --generator outputs/checkpoints/gan/ecg_v2/best.pt

Writes outputs/results/classifier/<label>_seed<seed>.json and the classifier
checkpoint, where <label> is the method (plus the generator run name for gan/vae).
For the full multi-seed comparison use scripts/run_experiments.py.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.classification import format_report  # noqa: E402
from src.training.experiments import load_data, run_one  # noqa: E402
from src.utils.config import ensure_dirs, load_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--augment", default="none", choices=["none", "oversample", "smote", "gan", "vae"])
    parser.add_argument("--generator", default=None, help="gan/vae checkpoint (default: from config)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None, help="override config epochs")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    data = load_data(cfg)
    for seed in args.seeds or [cfg["seed"]]:
        out = run_one(cfg, args.augment, seed, data, args.generator, args.epochs)
        print(format_report(out["test"]))


if __name__ == "__main__":
    main()
