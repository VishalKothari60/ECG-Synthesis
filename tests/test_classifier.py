"""Iteration 3: classifier, metrics, augmentation baselines and training loop."""

import numpy as np
import pytest
import torch

from src.data.augment import apply_augmentation, minority_targets, random_oversample, smote_oversample
from src.evaluation.classification import classification_report
from src.models.classifier import BeatCNN
from src.training.classifier import TrainConfig, predict, train_classifier
from src.utils.config import set_seed

L = 256


def toy_data(n_per_class=(200, 20, 40), seed=0):
    """Three easily separable classes: different bump positions in the window."""
    rng = np.random.default_rng(seed)
    t = np.arange(L)
    X, y = [], []
    for c, (n, centre) in enumerate(zip(n_per_class, (60, 128, 200))):
        bump = np.exp(-0.5 * ((t - centre) / 6.0) ** 2)
        X.append(bump + 0.05 * rng.standard_normal((n, L)))
        y.append(np.full(n, c))
    return np.concatenate(X).astype(np.float32), np.concatenate(y)


# --- model -----------------------------------------------------------------

@pytest.mark.parametrize("shape", [(8, L), (8, 1, L)])
def test_model_output_shape(shape):
    assert BeatCNN()(torch.randn(*shape)).shape == (8, 3)


def test_model_overfits_tiny_batch():
    set_seed(0)
    X, y = toy_data((8, 8, 8))
    model = BeatCNN(dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    xb, yb = torch.tensor(X), torch.tensor(y)
    for _ in range(150):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(xb), yb)
        loss.backward()
        opt.step()
    assert loss.item() < 0.05


# --- metrics ---------------------------------------------------------------

def test_classification_report_values():
    y_true = [0, 0, 0, 0, 1, 1, 2, 2]
    y_pred = [0, 0, 0, 1, 1, 0, 2, 2]
    rep = classification_report(y_true, y_pred)
    assert rep["S"]["precision"] == pytest.approx(0.5)
    assert rep["S"]["recall"] == pytest.approx(0.5)
    assert rep["V"]["f1"] == pytest.approx(1.0)
    assert rep["N"]["f1"] == pytest.approx(0.75)
    assert rep["macro_f1"] == pytest.approx((0.75 + 0.5 + 1.0) / 3)
    assert rep["confusion_matrix"] == [[3, 1, 0], [1, 1, 0], [0, 0, 2]]


def test_report_handles_missing_class_predictions():
    rep = classification_report([0, 1, 2], [0, 0, 0])
    assert rep["S"]["f1"] == 0.0 and rep["V"]["f1"] == 0.0


# --- augmentation baselines ------------------------------------------------

def test_minority_targets():
    y = np.array([0] * 100 + [1] * 5 + [2] * 30)
    assert minority_targets(y, 0.25) == {1: 25, 2: 30}  # V already above target: unchanged


@pytest.mark.parametrize("fn", [random_oversample, smote_oversample])
def test_oversamplers_hit_targets_and_keep_originals(fn):
    X, y = toy_data((200, 20, 40))
    targets = {1: 50, 2: 50}
    Xr, yr = fn(X, y, targets, seed=1)
    assert np.bincount(yr).tolist() == [200, 50, 50]
    assert Xr.shape == (300, L) and Xr.dtype == X.dtype
    # original rows come first and are untouched
    np.testing.assert_array_equal(Xr[: len(X)], X)
    np.testing.assert_array_equal(yr[: len(y)], y)


def test_random_oversample_only_duplicates_real_minority_beats():
    X, y = toy_data((50, 10, 10))
    Xr, yr = random_oversample(X, y, {1: 30}, seed=0)
    real_S = {r.tobytes() for r in X[y == 1]}
    assert all(r.tobytes() in real_S for r in Xr[len(X):])


def test_smote_creates_new_beats_between_neighbours():
    X, y = toy_data((50, 10, 10))
    Xr, yr = smote_oversample(X, y, {1: 30}, seed=0, k_neighbors=3)
    new = Xr[len(X):]
    real_S = {r.tobytes() for r in X[y == 1]}
    assert sum(r.tobytes() not in real_S for r in new) == len(new)
    # interpolations stay inside the per-sample range of the real S beats
    lo, hi = X[y == 1].min(0), X[y == 1].max(0)
    assert ((new >= lo - 1e-6) & (new <= hi + 1e-6)).all()


def test_apply_augmentation_none_is_identity_and_bad_method_raises():
    X, y = toy_data()
    Xa, ya = apply_augmentation("none", X, y, 0.25)
    assert Xa is X and ya is y
    with pytest.raises(ValueError):
        apply_augmentation("bogus", X, y, 0.25)


# --- training loop ---------------------------------------------------------

def test_fixed_budget_runs_all_epochs_and_returns_final_weights():
    X, y = toy_data((300, 60, 60), seed=0)
    Xv, yv = toy_data((100, 20, 20), seed=1)
    cfg = TrainConfig(epochs=6, batch_size=64, lr=3e-3, seed=0)  # default selection="last"
    set_seed(0)
    res = train_classifier(BeatCNN(), X, y, Xv, yv, cfg, log=lambda *_: None)
    assert len(res.history) == 6 and res.selected_epoch == 6
    assert res.val["macro_f1"] > 0.95
    # the returned model is the final one: its validation score equals the last logged epoch
    rep = classification_report(yv, predict(res.model, Xv, "cpu"))
    assert rep["macro_f1"] == pytest.approx(res.history[-1]["val_macro_f1"])


def test_best_val_selection_keeps_best_epoch():
    X, y = toy_data((300, 60, 60), seed=0)
    Xv, yv = toy_data((100, 20, 20), seed=1)
    cfg = TrainConfig(epochs=6, batch_size=64, lr=3e-3, selection="best_val", patience=3, seed=0)
    set_seed(0)
    res = train_classifier(BeatCNN(), X, y, Xv, yv, cfg, log=lambda *_: None)
    assert res.val["macro_f1"] == max(h["val_macro_f1"] for h in res.history)
    rep = classification_report(yv, predict(res.model, Xv, "cpu"))
    assert rep["macro_f1"] == pytest.approx(res.val["macro_f1"])


def test_unknown_selection_raises():
    X, y = toy_data((10, 5, 5))
    with pytest.raises(ValueError):
        train_classifier(BeatCNN(), X, y, X, y, TrainConfig(epochs=1, selection="bogus"))


def test_training_is_reproducible_with_seed():
    X, y = toy_data((100, 20, 20))
    cfg = TrainConfig(epochs=2, batch_size=32, seed=7)

    def once():
        set_seed(7)
        r = train_classifier(BeatCNN(), X, y, X, y, cfg, log=lambda *_: None)
        return [h["train_loss"] for h in r.history]

    assert once() == pytest.approx(once())
