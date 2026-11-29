"""Iteration 7: generative augmentation and the multi-seed experiment pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.augment import apply_augmentation, generative_oversample
from src.data.preprocess import normalize_beats
from src.models.vae import ConvCVAE
from src.training.experiments import method_label, run_one, summarize
from src.utils.config import load_config

L = 256


class DummyGenerator:
    """Returns min-max-like beats whose bump position encodes the class."""

    n_classes = 3

    def __init__(self):
        self.calls = []

    def generate(self, labels):
        self.calls.append(labels.clone())
        t = torch.arange(L, dtype=torch.float32)
        centres = torch.tensor([60.0, 128.0, 200.0])[labels]
        bump = torch.exp(-0.5 * ((t[None] - centres[:, None]) / 6) ** 2)
        return 2 * bump - 1  # in [-1, 1]


def zdata(n=(100, 5, 20), seed=0):
    rng = np.random.default_rng(seed)
    X = normalize_beats(rng.normal(size=(sum(n), L)), "zscore").astype(np.float32)
    y = np.concatenate([np.full(k, c) for c, k in enumerate(n)])
    return X, y


def test_generative_oversample_counts_labels_and_normalisation():
    X, y = zdata()
    g = DummyGenerator()
    Xa, ya = generative_oversample(X, y, {1: 25, 2: 25}, g, seed=0)
    assert np.bincount(ya).tolist() == [100, 25, 25]
    np.testing.assert_array_equal(Xa[: len(X)], X)          # real beats untouched, first
    new, new_y = Xa[len(X):], ya[len(X):]
    np.testing.assert_allclose(new.mean(1), 0, atol=1e-5)    # z-scored like the real input
    np.testing.assert_allclose(new.std(1), 1, atol=1e-3)
    peaks = new.argmax(1)
    assert (np.abs(peaks[new_y == 1] - 128) <= 1).all() and (np.abs(peaks[new_y == 2] - 200) <= 1).all()
    assert [len(c) for c in g.calls] == [20, 5]              # only the missing beats are generated


def test_zscore_of_minmax_equals_zscore_of_original():
    X = np.random.default_rng(1).normal(2, 3, size=(10, L))
    np.testing.assert_allclose(normalize_beats(normalize_beats(X, "minmax"), "zscore"),
                               normalize_beats(X, "zscore"), atol=1e-4)


def test_apply_augmentation_generative_requires_generator():
    X, y = zdata()
    with pytest.raises(ValueError):
        apply_augmentation("gan", X, y, 0.25)
    Xa, ya = apply_augmentation("vae", X, y, 0.25, generator=DummyGenerator())
    assert np.bincount(ya).tolist() == [100, 25, 25]


def test_all_methods_reach_the_same_targets():
    X, y = zdata(n=(200, 10, 30))
    counts = {m: np.bincount(apply_augmentation(m, X, y, 0.25, seed=0,
                                                generator=DummyGenerator())[1]).tolist()
              for m in ("oversample", "smote", "gan")}
    assert counts["oversample"] == counts["smote"] == counts["gan"] == [200, 50, 50]


def test_method_label():
    assert method_label("none", None) == "none"
    assert method_label("gan", Path("outputs/checkpoints/gan/ecg_wgangp/best.pt")) == "gan-ecg_wgangp"


def test_summarize_mean_std_and_paired_delta():
    rows = pd.DataFrame([
        {"label": l, "seed": s, "macro_f1": f, **{m: f for m in ("S_f1", "V_f1", "S_se", "S_ppv", "V_se", "V_ppv", "N_f1")}}
        for l, s, f in [("none", 0, 0.60), ("none", 1, 0.62), ("vae", 0, 0.65), ("vae", 1, 0.70), ("vae", 2, 0.9)]
    ])
    s = summarize(rows)
    assert s.loc["none", ("mean", "macro_f1")] == pytest.approx(0.61)
    assert s.loc["vae", ("std", "macro_f1")] == pytest.approx(np.std([0.65, 0.70, 0.9], ddof=1))
    # paired delta uses only shared seeds 0 and 1: ((0.65-0.60) + (0.70-0.62)) / 2
    assert s.loc["vae", ("delta_vs_none", "macro_f1")] == pytest.approx(0.065)
    assert s.loc["vae", "n_seeds"].item() == 3


def test_run_one_end_to_end_with_vae_checkpoint(tmp_path):
    cfg = load_config()
    ckpt = tmp_path / "vae_run" / "best.pt"
    ckpt.parent.mkdir()
    model = ConvCVAE(L)
    torch.save({"model": model.state_dict(), "seq_len": L, "n_classes": 3,
                "model_config": {"latent_dim": 16, "channels": (16, 32, 64, 64)}}, ckpt)
    X, y = zdata(n=(120, 6, 20))
    data = {s: {"X": X, "y": y} for s in ("train", "validation", "test")}

    out = run_one(cfg, "vae", seed=3, data=data, generator_ckpt=ckpt, epochs=1, save=False,
                  log=lambda *_: None)
    assert out["label"] == "vae-vae_run" and out["seed"] == 3
    assert out["train_counts"] == [120, 30, 30]
    assert 0 <= out["test"]["macro_f1"] <= 1 and len(out["history"]) == 1


def test_run_one_missing_checkpoint_raises(tmp_path):
    X, y = zdata()
    data = {s: {"X": X, "y": y} for s in ("train", "validation", "test")}
    with pytest.raises(FileNotFoundError):
        run_one(load_config(), "gan", 0, data, generator_ckpt=tmp_path / "nope.pt", epochs=1, save=False)
