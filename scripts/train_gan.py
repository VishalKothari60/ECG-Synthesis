"""Train the conditional BiLSTM-CNN GAN.

    python scripts/train_gan.py --data ecg                 # MIT-BIH N/S/V beats (use a GPU)
    python scripts/train_gan.py --data sine --epochs 20    # conditional sine sanity check
    python scripts/train_gan.py --data ecg --epochs 2 --iters 50 --tag smoke   # quick CPU check
    python scripts/train_gan.py --data ecg --loss wgan-gp --d-steps 5 --tag wgangp
    python scripts/train_gan.py --data ecg --preset v2 --tag ecg_v2   # stabilised WGAN-GP

Outputs (per run tag):
    outputs/checkpoints/gan/<tag>/{best,last}.pt
    outputs/results/gan/<tag>.json          history (losses, per-class MMD)
    outputs/figures/gan/<tag>/epoch_XXX.png generated vs real samples
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import load_split_beats  # noqa: E402
from src.data.sine import SINE_BANDS, dominant_frequency, make_sines  # noqa: E402
from src.models.gan import build_gan  # noqa: E402
from src.training.gan import GANConfig, GANTrainer  # noqa: E402
from src.utils.config import ensure_dirs, get_device, load_config, set_seed  # noqa: E402
from src.utils.plotting import sample_figure  # noqa: E402

# --preset v2: fixes for the paper-style WGAN-GP run, which placed R-peaks at random
# positions (no clock in the generator) and oscillated from epoch to epoch.
PRESETS = {
    "v2": {
        "model": {"pos_dim": 8,                 # time-position inputs to the generator
                  "latent_dim": 16,             # per-beat latent
                  "disc_layers": "wide_4cnn",   # wider critic
                  "minibatch_kernels": 0},      # batch-dependent critic breaks the per-sample GP
        "train": {"loss": "wgan-gp", "d_steps": 5, "lr_g": 1e-4, "lr_d": 1e-4,
                  "betas": [0.0, 0.9],          # Gulrajani et al. (2017) settings
                  "ema_decay": 0.999},
    },
}

CLASS_NAMES = {"ecg": ("N", "S", "V"), "sine": tuple(f"{lo}-{hi} rad" for lo, hi in SINE_BANDS)}


def load_data(cfg, which: str):
    if which == "sine":
        X, y = make_sines(3334, seed=cfg["seed"])        # ~10k training waves (paper)
        Xr, yr = make_sines(1000, seed=cfg["seed"] + 1)  # ~3k test waves (paper)
        return X, y, Xr, yr
    norm = cfg["gan"]["normalization"]
    pdir = cfg["paths"]["processed_data"]
    tr = load_split_beats(pdir, "train", norm)
    ref_split = cfg["gan"]["mmd_reference"]
    if ref_split == "train":
        return tr["X"], tr["y"], tr["X"], tr["y"]
    ref = load_split_beats(pdir, ref_split, norm)
    return tr["X"], tr["y"], ref["X"], ref["y"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--data", choices=["ecg", "sine"], default="ecg")
    p.add_argument("--tag", default=None, help="run name (default: data name)")
    p.add_argument("--epochs", type=int)
    p.add_argument("--iters", type=int, help="iterations per epoch")
    p.add_argument("--loss", choices=["bce", "wgan-gp"])
    p.add_argument("--d-steps", type=int)
    p.add_argument("--preset", choices=sorted(PRESETS), help="named set of model/train overrides")
    p.add_argument("--minibatch", type=int, help="minibatch-discrimination kernels (0 = off)")
    p.add_argument("--ema", type=float, help="EMA decay for generator weights (0 = off)")
    p.add_argument("--seed", type=int)
    p.add_argument("--fig-every", type=int, default=5, help="save a sample figure every N epochs")
    args = p.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    seed = args.seed if args.seed is not None else cfg["seed"]
    set_seed(seed)
    device = get_device()
    tag = args.tag or args.data

    model_cfg = dict(cfg["gan"]["model"])
    train_cfg = dict(cfg["gan"]["train"], seed=seed)
    if args.preset:
        model_cfg.update(PRESETS[args.preset]["model"])
        train_cfg.update(PRESETS[args.preset]["train"])
    if args.data == "sine":  # paper's best sine model: BiLSTM generator + 1CNN discriminator
        model_cfg["disc_layers"] = "paper_1cnn"
        train_cfg["batch_size"] = 50                     # paper: batches of 50 records
    overrides = {"epochs": args.epochs, "iters_per_epoch": args.iters, "loss": args.loss,
                 "d_steps": args.d_steps, "ema_decay": args.ema}
    train_cfg.update({k: v for k, v in overrides.items() if v is not None})
    if args.minibatch is not None:
        model_cfg["minibatch_kernels"] = args.minibatch

    if args.data == "ecg":
        train_cfg["rpeak_index"] = cfg["data"]["window_before"]
    if train_cfg["loss"] == "wgan-gp" and model_cfg["minibatch_kernels"] > 0:
        print("warning: minibatch discrimination makes the critic batch-dependent, which the "
              "per-sample gradient penalty of WGAN-GP assumes it is not (use --minibatch 0)")

    X, y, X_ref, y_ref = load_data(cfg, args.data)
    seq_len = X.shape[1]
    G, D = build_gan(seq_len, model_cfg)
    gcfg = GANConfig(**train_cfg)
    print(f"[{tag}] data={args.data} X={X.shape} device={device} "
          f"G params={sum(p.numel() for p in G.parameters()):,} "
          f"D params={sum(p.numel() for p in D.parameters()):,}\n  {gcfg}")

    names = CLASS_NAMES[args.data]
    fig_dir = cfg["paths"]["figures"] / "gan" / tag
    ckpt_dir = cfg["paths"]["checkpoints"] / "gan" / tag

    def on_eval(epoch, trainer):
        if epoch % args.fig_every == 0 or epoch == gcfg.epochs:
            sample_figure(trainer.G_eval, X_ref, y_ref, names, fig_dir / f"epoch_{epoch:03d}.png", seed=seed)

    extra = {"seq_len": seq_len, "n_classes": 3, "model_config": model_cfg, "data": args.data,
             "normalization": cfg["gan"]["normalization"] if args.data == "ecg" else None}
    trainer = GANTrainer(G, D, gcfg, device)
    hist = trainer.fit(X, y, X_ref, y_ref, ckpt_dir=ckpt_dir, extra=extra, on_eval=on_eval)
    print(f"done in {hist.seconds:.0f}s  best epoch {hist.best_epoch} (mean MMD {hist.best_score:.4f})"
          f"  diverged={hist.diverged}")

    result = {"tag": tag, "data": args.data, "model_config": model_cfg, "train_config": asdict(gcfg),
              "best_epoch": hist.best_epoch, "best_mmd_mean": hist.best_score,
              "diverged": hist.diverged, "seconds": hist.seconds, "history": hist.epochs}

    if args.data == "sine":  # conditioning check: dominant frequency of generated waves per class
        freq_acc = {}
        for c, (lo, hi) in enumerate(SINE_BANDS):
            f = dominant_frequency(trainer.G_eval.generate(torch.full((1000,), c, dtype=torch.long)).numpy())
            freq_acc[names[c]] = float(((f >= lo - 0.25) & (f <= hi + 0.25)).mean())
        result["frequency_in_band"] = freq_acc
        print("fraction of generated waves whose dominant frequency is in the class band:", freq_acc)

    out = cfg["paths"]["results"] / "gan"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{tag}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
