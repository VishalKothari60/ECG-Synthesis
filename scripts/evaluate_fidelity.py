"""Fidelity and diversity evaluation of the generators (Iteration 6).

Compares, per class (N, S, V), several *sources* of beats with a real reference:

  real       a disjoint set of real beats: the floor a perfect generator would reach
             (vs train reference: other training beats; vs test reference: training
             beats, i.e. the natural inter-patient gap)
  vae        conditional VAE samples            (--vae checkpoint)
  gan        conditional GAN samples            (--gan checkpoint, skipped if missing)
  smote      SMOTE interpolations of training beats (S and V only)

against two references: training patients (what the models were fitted to) and
unseen test patients. All beats use the generators' [-1, 1] min-max scaling.

    python scripts/evaluate_fidelity.py
    python scripts/evaluate_fidelity.py --gan outputs/checkpoints/gan/ecg_wgangp/best.pt

Writes outputs/results/fidelity/fidelity.{json,csv} and figures in outputs/figures/fidelity/.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.augment import smote_oversample  # noqa: E402
from src.data.dataset import load_split_beats  # noqa: E402
from src.evaluation.fidelity import fidelity_report, mean_log_psd  # noqa: E402
from src.models.gan import load_generator  # noqa: E402
from src.models.vae import load_vae  # noqa: E402
from src.utils.config import ensure_dirs, load_config, set_seed  # noqa: E402

CLASSES = ("N", "S", "V")
COLORS = {"real": "black", "vae": "tab:blue", "gan": "tab:red", "smote": "tab:green"}


def smote_samples(X, y, c, n, seed):
    """n SMOTE-generated beats of class c (new rows only)."""
    Xr, yr = smote_oversample(X, y, {c: int((y == c).sum()) + n}, seed=seed)
    new = Xr[len(X):]
    assert len(new) == n and (yr[len(X):] == c).all()
    return new


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--vae", default=None, help="VAE checkpoint (default: config augmentation.vae_checkpoint)")
    p.add_argument("--gan", default=None, help="GAN checkpoint (default: config augmentation.gan_checkpoint)")
    p.add_argument("--n", type=int, default=1000, help="max beats per class and source")
    p.add_argument("--dtw-pairs", type=int, default=300)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    args.vae = args.vae or cfg["augmentation"]["vae_checkpoint"]
    args.gan = args.gan or cfg["augmentation"]["gan_checkpoint"]
    seed = cfg["seed"] if args.seed is None else args.seed
    set_seed(seed)
    rng = np.random.default_rng(seed)
    fs = cfg["data"]["sampling_rate"]
    pdir = cfg["paths"]["processed_data"]
    tr = load_split_beats(pdir, "train", "minmax")
    te = load_split_beats(pdir, "test", "minmax")

    root = cfg["paths"]["checkpoints"].parent.parent
    generators = {}
    for name, path, loader in (("vae", args.vae, load_vae), ("gan", args.gan, load_generator)):
        path = Path(path) if Path(path).is_absolute() else root / path
        if path.exists():
            generators[name] = loader(path)
            print(f"loaded {name}: {path}")
        else:
            print(f"skipping {name}: no checkpoint at {path}")

    # per class: two disjoint real training subsets (reference A, floor B), a test subset,
    # and n samples from every source
    sets = {}
    for c, name in enumerate(CLASSES):
        idx = rng.permutation(np.flatnonzero(tr["y"] == c))
        n = min(args.n, len(idx) // 2)
        te_idx = rng.choice(np.flatnonzero(te["y"] == c), min(n, (te["y"] == c).sum()), replace=False)
        s = {"ref_train": tr["X"][idx[:n]], "real": tr["X"][idx[n:2 * n]], "ref_test": te["X"][te_idx]}
        for g, model in generators.items():
            torch.manual_seed(seed + c)
            s[g] = model.generate(torch.full((n,), c, dtype=torch.long)).numpy()
        if name != "N":
            s["smote"] = smote_samples(tr["X"], tr["y"], c, n, seed)
        sets[name] = s
        print(f"class {name}: n={n} per source")

    sources = ["real"] + list(generators) + ["smote"]
    rows = []
    for name, s in sets.items():
        for ref_name in ("ref_train", "ref_test"):
            for src in sources:
                if src not in s:
                    continue
                gen = s[src]
                if src == "real" and ref_name == "ref_test":
                    gen = s["ref_train"]  # train patients vs test patients
                rep = fidelity_report(gen, s[ref_name], fs, args.dtw_pairs, seed=seed)
                rows.append({"class": name, "reference": ref_name.replace("ref_", ""), "source": src, **rep})
                print(f"  {name} vs {ref_name:<9} {src:<6} " + "  ".join(f"{k} {v:.4f}" for k, v in rep.items()))

    df = pd.DataFrame(rows)
    out = cfg["paths"]["results"] / "fidelity"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "fidelity.csv", index=False)
    with open(out / "fidelity.json", "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "n_per_class": {k: len(v["real"]) for k, v in sets.items()},
                   "checkpoints": {"vae": args.vae if "vae" in generators else None,
                                   "gan": args.gan if "gan" in generators else None},
                   "rows": rows}, f, indent=2)

    fig_dir = cfg["paths"]["figures"] / "fidelity"
    fig_dir.mkdir(parents=True, exist_ok=True)
    t_ms = (np.arange(tr["X"].shape[1]) - cfg["data"]["window_before"]) / fs * 1000

    # 1. class mean +/- std, real vs each source
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    for ax, (name, s) in zip(axes, sets.items()):
        for src in ["real"] + [g for g in sources[1:] if g in s]:
            X = s["ref_train"] if src == "real" else s[src]
            mu, sd = X.mean(0), X.std(0)
            ax.plot(t_ms, mu, color=COLORS[src], lw=1.6, label=src if src != "real" else "real (train)")
            ax.fill_between(t_ms, mu - sd, mu + sd, color=COLORS[src], alpha=0.12)
        ax.set_title(name); ax.set_xlabel("time from R-peak (ms)"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("min-max scaled amplitude (mean ± std)")
    axes[0].legend()
    fig.tight_layout(); fig.savefig(fig_dir / "class_means.png", dpi=110); plt.close(fig)

    # 2. average power spectra
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), sharey=True)
    for ax, (name, s) in zip(axes, sets.items()):
        for src in ["real"] + [g for g in sources[1:] if g in s]:
            f, pxx = mean_log_psd(s["ref_train"] if src == "real" else s[src], fs)
            ax.plot(f, pxx, color=COLORS[src], lw=1.4, label=src if src != "real" else "real (train)")
        ax.axvline(40, color="gray", ls=":", lw=1)
        ax.set_title(name); ax.set_xlabel("frequency (Hz)"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean log10 PSD"); axes[0].legend()
    fig.tight_layout(); fig.savefig(fig_dir / "power_spectra.png", dpi=110); plt.close(fig)

    # 3. example grid: rows = sources, columns = classes
    row_srcs = ["real"] + [g for g in sources[1:] if any(g in s for s in sets.values())]
    fig, axes = plt.subplots(len(row_srcs), 3, figsize=(15, 2.6 * len(row_srcs)), sharex=True, sharey=True,
                             squeeze=False)
    for r, src in enumerate(row_srcs):
        for c, (name, s) in enumerate(sets.items()):
            ax = axes[r, c]
            if src in s or src == "real":
                X = s["ref_train"] if src == "real" else s[src]
                ax.plot(t_ms, X[:5].T, lw=0.8)
            else:
                ax.text(0.5, 0.5, "n/a", ha="center", va="center", transform=ax.transAxes)
            if r == 0:
                ax.set_title(name)
            if c == 0:
                ax.set_ylabel(src)
            ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("time from R-peak (ms)")
    fig.tight_layout(); fig.savefig(fig_dir / "examples.png", dpi=100); plt.close(fig)

    print(f"\nSaved {out / 'fidelity.csv'} and figures in {fig_dir}")
    for ref in ("train", "test"):
        tab = df[df.reference == ref].pivot_table(index=["class", "source"], values=list(rep), sort=False)
        print(f"\nReference: {ref} patients\n{tab.round(4).to_string()}")


if __name__ == "__main__":
    main()
