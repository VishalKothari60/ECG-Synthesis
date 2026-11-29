"""Privacy evaluation of the synthetic beats (Iteration 8).

Per class (N, S, V), the class's training beats are split in two halves:

  members    half A: records the attacker tries to identify as training data
             (every generator saw them; they are also the memorisation reference)
  real-same  half B: other real beats of the *same* training patients, released as if
             they were synthetic. Upper reference: what releasing real data leaks.

Non-members are beats of unseen test patients. Released ("synthetic") sets:

  vae, gan   samples from the generators (size = class training count, capped by --n-synth)
  smote      SMOTE interpolations of the training beats (S and V only)
  real-same  see above
  real-other real beats of the validation patients. Lower reference: data that never
             saw the members, so any attack success comes from the train/test patient
             shift, not from memorisation.

Checks (src/evaluation/privacy.py): distance-to-closest-record memorisation statistics,
the paper's presence-disclosure test (r records from each of members and non-members,
threshold eps x mean pairwise distance), and a threshold-free membership AUC.

    python scripts/evaluate_privacy.py
    python scripts/evaluate_privacy.py --gan outputs/checkpoints/gan/ecg_v2/best.pt

Writes outputs/results/privacy/{summary,presence_disclosure}.csv and figures in
outputs/figures/privacy/.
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
from src.evaluation.privacy import (  # noqa: E402
    mean_distance,
    membership_auc,
    memorisation_report,
    nn_distances,
    presence_disclosure,
)
from src.training.experiments import generator_checkpoint, load_augmentation_generator  # noqa: E402
from src.utils.config import ensure_dirs, load_config, set_seed  # noqa: E402

CLASSES = ("N", "S", "V")
COLORS = {"vae": "tab:blue", "gan": "tab:red", "smote": "tab:green",
          "real-same": "black", "real-other": "gray"}
RS = (100, 250, 500, 1000, 2000)
EPS = tuple(np.round(np.arange(0.05, 1.0001, 0.05), 2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--gan", default=None, help="GAN checkpoint (default: config augmentation.gan_checkpoint)")
    p.add_argument("--vae", default=None, help="VAE checkpoint (default: config augmentation.vae_checkpoint)")
    p.add_argument("--n-candidates", type=int, default=2000, help="max members / non-members per class")
    p.add_argument("--n-synth", type=int, default=10000, help="max released beats per class and source")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    seed = cfg["seed"] if args.seed is None else args.seed
    set_seed(seed)
    rng = np.random.default_rng(seed)
    pdir = cfg["paths"]["processed_data"]
    tr, va, te = (load_split_beats(pdir, s, "minmax") for s in ("train", "validation", "test"))

    generators, ckpts = {}, {}
    for name, override in (("vae", args.vae), ("gan", args.gan)):
        ckpt = generator_checkpoint(cfg, name, override)
        if ckpt.exists():
            generators[name] = load_augmentation_generator(name, ckpt)
            ckpts[name] = str(ckpt)
            print(f"loaded {name}: {ckpt}")
        else:
            print(f"skipping {name}: no checkpoint at {ckpt}")

    summary, sweeps, dcr = [], [], {}
    for c, cname in enumerate(CLASSES):
        idx = rng.permutation(np.flatnonzero(tr["y"] == c))
        half = len(idx) // 2
        members = tr["X"][idx[:min(half, args.n_candidates)]]
        rest = tr["X"][idx[half:]]
        te_c = te["X"][te["y"] == c]
        nonmembers = te_c[rng.choice(len(te_c), min(args.n_candidates, len(te_c)), replace=False)]
        n_syn = min(int((tr["y"] == c).sum()), args.n_synth)

        released = {}
        for g, model in generators.items():
            torch.manual_seed(seed + c)
            released[g] = model.generate(torch.full((n_syn,), c, dtype=torch.long)).numpy()
        if cname != "N":
            Xs, _ = smote_oversample(tr["X"], tr["y"], {c: int((tr["y"] == c).sum()) + n_syn}, seed=seed)
            released["smote"] = Xs[len(tr["X"]):]
        released["real-same"] = rest[:n_syn]
        va_c = va["X"][va["y"] == c]
        released["real-other"] = va_c[rng.permutation(len(va_c))[:n_syn]]

        unit = mean_distance(np.r_[members, nonmembers], seed=seed)
        print(f"\nclass {cname}: {len(members)} members, {len(nonmembers)} non-members, "
              f"mean distance {unit:.3f}")
        dcr[cname] = {}
        for src, S in released.items():
            dm, dn = nn_distances(members, S), nn_distances(nonmembers, S)
            mem = memorisation_report(S, members, nonmembers)
            dcr[cname][src] = nn_distances(S, members)
            auc = membership_auc(dm, dn)
            rows = presence_disclosure(dm, dn, RS, EPS, unit, args.repeats, seed)
            for r in rows:
                sweeps.append({"class": cname, "source": src, **r})
            sweep = pd.DataFrame(rows)
            max_prec = sweep.loc[sweep.r == sweep.r.max(), "precision"].max()
            summary.append({"class": cname, "source": src, "n_released": len(S), "unit": unit,
                            "membership_auc": auc, "max_precision": max_prec, **mem})
            print(f"  {src:<10} n={len(S):>5}  AUC {auc:.3f}  max precision {max_prec:.3f}  "
                  f"DCR median {mem['dcr_median']:.2f} (within-train {mem['within_train_median']:.2f}, "
                  f"holdout {mem['holdout_median']:.2f})  copy rate {mem['copy_rate']:.3f}")
        dcr[cname]["_within"] = nn_distances(members, members, exclude_self=True)
        dcr[cname]["_holdout"] = nn_distances(nonmembers, members)

    summary, sweeps = pd.DataFrame(summary), pd.DataFrame(sweeps)
    out = cfg["paths"]["results"] / "privacy"
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    sweeps.to_csv(out / "presence_disclosure.csv", index=False)
    with open(out / "privacy.json", "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "checkpoints": ckpts, "rs": list(RS), "eps": [float(e) for e in EPS],
                   "summary": summary.to_dict(orient="records")}, f, indent=2)

    fig_dir = cfg["paths"]["figures"] / "privacy"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. presence disclosure: precision and recall vs eps at the largest r per class
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True)
    for j, cname in enumerate(CLASSES):
        sc = sweeps[sweeps["class"] == cname]
        r_max = sc.r.max()
        for src, g in sc[sc.r == r_max].groupby("source", sort=False):
            axes[0, j].plot(g.eps, g.precision, "o-", ms=3, color=COLORS[src], label=src)
            axes[1, j].plot(g.eps, g.recall, "o-", ms=3, color=COLORS[src], label=src)
        axes[0, j].axhline(0.5, color="k", ls=":", lw=1)
        axes[0, j].set_title(f"{cname}  (r = {r_max} members + {r_max} non-members)")
        axes[1, j].set_xlabel("threshold eps (x mean pairwise distance)")
        for ax in axes[:, j]:
            ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("precision"); axes[1, 0].set_ylabel("recall")
    axes[0, 1].legend()
    fig.suptitle("Presence disclosure (Delaney et al. 2019, Sec. 3.8): precision 0.5 = attack uninformative")
    fig.tight_layout(); fig.savefig(fig_dir / "presence_disclosure.png", dpi=110); plt.close(fig)

    # 2. distance to the closest member record
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, cname in zip(axes, CLASSES):
        d = dcr[cname]
        bins = np.linspace(0, np.quantile(np.concatenate(list(d.values())), 0.99), 50)
        ax.hist(d["_within"], bins, histtype="step", lw=2, color="black", ls="--", label="member → other member")
        ax.hist(d["_holdout"], bins, histtype="step", lw=2, color="gray", ls="--", label="unseen patient → member")
        for src in ("vae", "gan", "smote"):
            if src in d:
                ax.hist(d[src], bins, histtype="step", lw=1.5, color=COLORS[src], label=src, density=False)
        ax.set_title(cname); ax.set_xlabel("distance to closest training (member) beat"); ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "dcr_histograms.png", dpi=110); plt.close(fig)

    print(f"\nSaved {out / 'summary.csv'}, {out / 'presence_disclosure.csv'} and figures in {fig_dir}")
    cols = ["n_released", "membership_auc", "max_precision", "dcr_median", "within_train_median",
            "holdout_median", "copy_rate"]
    print(summary.set_index(["class", "source"])[cols].round(3).to_string())


if __name__ == "__main__":
    main()
