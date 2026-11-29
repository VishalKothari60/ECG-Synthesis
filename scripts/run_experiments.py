"""Augmentation comparison over several seeds (Iteration 7).

Trains the classifier for every (method, seed) in the config's ``experiments``
section, skipping runs whose result file already exists (so the script can be
interrupted and resumed, and new methods/checkpoints can be added later), then
writes the summary table and a plot.

    python scripts/run_experiments.py
    python scripts/run_experiments.py --methods gan --gan outputs/checkpoints/gan/ecg_v2/best.pt
    python scripts/run_experiments.py --summarize-only

Outputs:
    outputs/results/classifier/<label>_seed<seed>.json   one file per run
    outputs/results/experiments/runs.csv                 one row per run
    outputs/results/experiments/summary.csv              mean / std over seeds
    outputs/figures/experiments/augmentation_comparison.png
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.experiments import (  # noqa: E402
    flatten,
    generator_checkpoint,
    load_data,
    method_label,
    result_path,
    run_one,
    summarize,
)
from src.utils.config import ensure_dirs, load_config  # noqa: E402


def collect(cfg) -> pd.DataFrame:
    rows = []
    for f in sorted((cfg["paths"]["results"] / "classifier").glob("*_seed*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if "label" in r:  # skip pre-Iteration-7 files
            rows.append(flatten(r))
    return pd.DataFrame(rows)


def plot(summary: pd.DataFrame, labels: list[str], path: Path) -> None:
    metrics = [("macro_f1", "macro-F1"), ("S_f1", "S F1"), ("V_f1", "V F1"), ("S_se", "S sensitivity")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4.2))
    for ax, (m, title) in zip(axes, metrics):
        mean = summary.loc[labels, ("mean", m)]
        std = summary.loc[labels, ("std", m)].fillna(0)
        ax.bar(range(len(labels)), mean, yerr=std, capsize=4, color="tab:blue", alpha=0.8)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Test set (unseen patients): mean ± std over seeds")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--gan", default=None, help="GAN checkpoint (default: config)")
    p.add_argument("--vae", default=None, help="VAE checkpoint (default: config)")
    p.add_argument("--rerun", action="store_true", help="retrain even if a result exists")
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252 (no "Δ", "±")
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    methods = args.methods or cfg["experiments"]["methods"]
    seeds = args.seeds or cfg["experiments"]["seeds"]
    overrides = {"gan": args.gan, "vae": args.vae}

    labels = [method_label(m, generator_checkpoint(cfg, m, overrides.get(m))) for m in methods]
    if not args.summarize_only:
        data = None
        for method, label in zip(methods, labels):
            for seed in seeds:
                if result_path(cfg, label, seed).exists() and not args.rerun:
                    print(f"skip {label} seed {seed} (done)")
                    continue
                data = data or load_data(cfg)
                run_one(cfg, method, seed, data, overrides.get(method))

    rows = collect(cfg)
    rows = rows[rows.seed.isin(seeds)]
    order = [l for l in labels if l in set(rows.label)] + sorted(set(rows.label) - set(labels))
    rows = rows.set_index("label").loc[order].reset_index()
    summary = summarize(rows)

    out = cfg["paths"]["results"] / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "runs.csv", index=False)
    summary.to_csv(out / "summary.csv")
    plot(summary, order, cfg["paths"]["figures"] / "experiments" / "augmentation_comparison.png")

    show = pd.DataFrame({
        m: summary[("mean", m)].map("{:.3f}".format) + " ± " + summary[("std", m)].map("{:.3f}".format)
        for m in ("macro_f1", "S_f1", "V_f1", "S_se", "S_ppv", "V_se", "V_ppv")
    })
    show["Δ macro-F1 vs none"] = summary[("delta_vs_none", "macro_f1")].map("{:+.3f}".format)
    show["seeds"] = summary["n_seeds"]
    print("\n" + show.to_string())
    print(f"\nSaved {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
