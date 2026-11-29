"""Augmentation experiments: train the classifier with one augmentation method
and seed, evaluate on the unseen test patients, and aggregate over seeds.

Each run is identified by a *label*: the method name, plus the generator's
run name for generative methods (e.g. ``gan-ecg_wgangp``), so results from
different generator checkpoints never overwrite each other.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.augment import apply_augmentation
from src.data.dataset import load_split_beats
from src.evaluation.classification import CLASS_NAMES, classification_report
from src.models.classifier import BeatCNN
from src.training.classifier import TrainConfig, predict, train_classifier
from src.utils.config import PROJECT_ROOT, get_device, set_seed

GENERATIVE = ("gan", "vae")


def _abs(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _display_path(p: Path) -> str:
    """Project-relative path when inside the project, absolute otherwise."""
    try:
        return Path(p).relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(p)


def generator_checkpoint(cfg: dict, method: str, override=None) -> Path | None:
    if method not in GENERATIVE:
        return None
    return _abs(override or cfg["augmentation"][f"{method}_checkpoint"])


def method_label(method: str, ckpt: Path | None) -> str:
    """'gan' + outputs/checkpoints/gan/ecg_wgangp/best.pt -> 'gan-ecg_wgangp'."""
    return f"{method}-{ckpt.parent.name}" if ckpt is not None else method


def load_augmentation_generator(method: str, ckpt: Path):
    if not ckpt.exists():
        raise FileNotFoundError(f"No {method} checkpoint at {ckpt}")
    if method == "gan":
        from src.models.gan import load_generator
        return load_generator(ckpt)
    from src.models.vae import load_vae
    return load_vae(ckpt)


def load_data(cfg: dict) -> dict:
    norm = cfg["data"]["normalization"]
    pdir = cfg["paths"]["processed_data"]
    return {s: load_split_beats(pdir, s, norm) for s in ("train", "validation", "test")}


def run_one(cfg: dict, method: str, seed: int, data: dict | None = None, generator_ckpt=None,
            epochs: int | None = None, save: bool = True, log=print) -> dict:
    """Train + evaluate one (method, seed). Returns the result dict (also saved as JSON)."""
    data = data or load_data(cfg)
    ckpt = generator_checkpoint(cfg, method, generator_ckpt)
    label = method_label(method, ckpt)
    generator = load_augmentation_generator(method, ckpt) if ckpt else None

    set_seed(seed)
    device = get_device()
    X_tr, y_tr = apply_augmentation(method, data["train"]["X"], data["train"]["y"],
                                    cfg["augmentation"]["target_ratio"], seed,
                                    generator=generator, normalization=cfg["data"]["normalization"])
    counts = np.bincount(y_tr, minlength=3).tolist()
    log(f"[{label} | seed {seed}] train N/S/V = {counts}  device={device}")

    ccfg = dict(cfg["classifier"])
    if epochs is not None:
        ccfg["epochs"] = epochs
    tcfg = TrainConfig(seed=seed, **ccfg)
    set_seed(seed)  # same classifier init regardless of how much RNG augmentation used
    res = train_classifier(BeatCNN(), X_tr, y_tr, data["validation"]["X"], data["validation"]["y"],
                           tcfg, device, log=lambda *_: None)
    test_rep = classification_report(data["test"]["y"], predict(res.model, data["test"]["X"], device))
    log(f"  test macro-F1 {test_rep['macro_f1']:.4f}  S F1 {test_rep['S']['f1']:.4f}"
        f"  V F1 {test_rep['V']['f1']:.4f}  ({res.seconds:.0f}s)")

    out = {"label": label, "method": method, "seed": seed,
           "generator_checkpoint": _display_path(ckpt) if ckpt else None,
           "train_counts": counts, "train_config": tcfg.__dict__, "selected_epoch": res.selected_epoch,
           "seconds": res.seconds, "validation": res.val, "test": test_rep, "history": res.history}
    if save:
        tag = f"{label}_seed{seed}"
        ckpt_dir = cfg["paths"]["checkpoints"] / "classifier"
        res_dir = cfg["paths"]["results"] / "classifier"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        res_dir.mkdir(parents=True, exist_ok=True)
        torch.save(res.model.state_dict(), ckpt_dir / f"{tag}.pt")
        with open(res_dir / f"{tag}.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    return out


def result_path(cfg: dict, label: str, seed: int) -> Path:
    return cfg["paths"]["results"] / "classifier" / f"{label}_seed{seed}.json"


# --- aggregation ------------------------------------------------------------------

def flatten(result: dict) -> dict:
    """One row of test metrics per run."""
    t = result["test"]
    row = {"label": result["label"], "seed": result["seed"], "macro_f1": t["macro_f1"],
           "accuracy": t["accuracy"]}
    for c in CLASS_NAMES:
        row[f"{c}_f1"] = t[c]["f1"]
        row[f"{c}_se"] = t[c]["recall"]
        row[f"{c}_ppv"] = t[c]["precision"]
    return row


METRICS = ("macro_f1", "S_f1", "V_f1", "S_se", "S_ppv", "V_se", "V_ppv", "N_f1")


def summarize(rows: pd.DataFrame, baseline: str = "none") -> pd.DataFrame:
    """Mean and std over seeds per label, plus the mean paired difference to ``baseline``
    (computed over the seeds both labels share)."""
    g = rows.groupby("label", sort=False)
    summary = pd.concat({"mean": g[list(METRICS)].mean(), "std": g[list(METRICS)].std(ddof=1)}, axis=1)
    summary["n_seeds"] = g.size()
    if baseline in rows["label"].values:
        base = rows[rows.label == baseline].set_index("seed")
        diffs = {}
        for label, grp in rows.groupby("label", sort=False):
            shared = grp.set_index("seed").index.intersection(base.index)
            d = grp.set_index("seed").loc[shared, "macro_f1"] - base.loc[shared, "macro_f1"]
            diffs[label] = d.mean() if len(d) else np.nan
        summary[("delta_vs_" + baseline, "macro_f1")] = pd.Series(diffs)
    return summary
