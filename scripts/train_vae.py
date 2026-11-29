"""Train the conditional convolutional VAE on MIT-BIH N/S/V beats.

    python scripts/train_vae.py                       # config defaults (runs fine on CPU)
    python scripts/train_vae.py --epochs 2 --iters 20 --tag smoke
    python scripts/train_vae.py --beta 4 --tag beta4

Outputs (per run tag):
    outputs/checkpoints/vae/<tag>/{best,last}.pt
    outputs/results/vae/<tag>.json
    outputs/figures/vae/<tag>/epoch_XXX.png
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import load_split_beats  # noqa: E402
from src.models.vae import ConvCVAE  # noqa: E402
from src.training.vae import VAEConfig, VAETrainer  # noqa: E402
from src.utils.config import ensure_dirs, get_device, load_config, set_seed  # noqa: E402
from src.utils.plotting import sample_figure  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--tag", default="vae")
    p.add_argument("--epochs", type=int)
    p.add_argument("--iters", type=int, help="iterations per epoch")
    p.add_argument("--beta", type=float)
    p.add_argument("--latent-dim", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--fig-every", type=int, default=5)
    args = p.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    seed = args.seed if args.seed is not None else cfg["seed"]
    set_seed(seed)
    device = get_device()

    vcfg = cfg["vae"]
    model_cfg = dict(vcfg["model"])
    if args.latent_dim is not None:
        model_cfg["latent_dim"] = args.latent_dim
    train_cfg = dict(vcfg["train"], seed=seed)
    overrides = {"epochs": args.epochs, "iters_per_epoch": args.iters, "beta": args.beta}
    train_cfg.update({k: v for k, v in overrides.items() if v is not None})

    pdir = cfg["paths"]["processed_data"]
    tr = load_split_beats(pdir, "train", vcfg["normalization"])
    va = load_split_beats(pdir, "validation", vcfg["normalization"])
    ref = tr if vcfg["mmd_reference"] == "train" else load_split_beats(pdir, vcfg["mmd_reference"], vcfg["normalization"])

    seq_len = tr["X"].shape[1]
    model = ConvCVAE(seq_len, 3, model_cfg["latent_dim"], tuple(model_cfg["channels"]))
    tcfg = VAEConfig(**train_cfg)
    print(f"[{args.tag}] X={tr['X'].shape} device={device} "
          f"params={sum(p.numel() for p in model.parameters()):,}\n  {tcfg}")

    fig_dir = cfg["paths"]["figures"] / "vae" / args.tag
    ckpt_dir = cfg["paths"]["checkpoints"] / "vae" / args.tag

    def on_eval(epoch, trainer):
        if epoch % args.fig_every == 0 or epoch == tcfg.epochs:
            sample_figure(trainer.model, ref["X"], ref["y"], ("N", "S", "V"),
                          fig_dir / f"epoch_{epoch:03d}.png", seed=seed)

    extra = {"seq_len": seq_len, "n_classes": 3,
             "model_config": {"latent_dim": model_cfg["latent_dim"], "channels": tuple(model_cfg["channels"])},
             "normalization": vcfg["normalization"]}
    trainer = VAETrainer(model, tcfg, device)
    hist = trainer.fit(tr["X"], tr["y"], ref["X"], ref["y"], va["X"], va["y"],
                       ckpt_dir=ckpt_dir, extra=extra, on_eval=on_eval)
    print(f"done in {hist.seconds:.0f}s  best epoch {hist.best_epoch} (mean MMD {hist.best_score:.4f})")

    out = cfg["paths"]["results"] / "vae"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{args.tag}.json", "w", encoding="utf-8") as f:
        json.dump({"tag": args.tag, "model_config": extra["model_config"], "train_config": asdict(tcfg),
                   "best_epoch": hist.best_epoch, "best_mmd_mean": hist.best_score,
                   "seconds": hist.seconds, "history": hist.epochs}, f, indent=2)


if __name__ == "__main__":
    main()
