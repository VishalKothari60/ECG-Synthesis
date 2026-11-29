"""Training loop for the beat classifier.

Model selection protocol (default ``selection="last"``): every augmentation
method is trained for the same fixed number of epochs and the final weights are
evaluated. Validation metrics are computed every epoch for monitoring only.

Rationale: the validation patients (101, 106, 118, 203, 207) are dominated by
atypical records (203: noisy, multiform PVCs; 118/207: S beats on bundle-branch-
block morphology), so "best validation epoch" was essentially noise and picked
epoch 1 for every method. ``selection="best_val"`` (with optional patience) is
kept for comparison.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.classification import classification_report


@dataclass
class TrainConfig:
    epochs: int = 15
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    selection: str = "last"          # "last" | "best_val"
    patience: int | None = None      # early stopping, only used with selection="best_val"
    seed: int = 42


@dataclass
class TrainResult:
    model: nn.Module
    selected_epoch: int
    val: dict                         # validation report of the selected weights
    history: list = field(default_factory=list)
    seconds: float = 0.0


def _loader(X, y, batch_size, shuffle, seed=0):
    ds = TensorDataset(torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long))
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g if shuffle else None)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    preds = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        preds.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(preds) if preds else np.empty(0, dtype=np.int64)


def train_classifier(model: nn.Module, X_train, y_train, X_val, y_val, cfg: TrainConfig,
                     device="cpu", log=print) -> TrainResult:
    """Train with Adam + cross-entropy and return the weights chosen by ``cfg.selection``."""
    if cfg.selection not in ("last", "best_val"):
        raise ValueError(f"Unknown selection: {cfg.selection}")
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    train_dl = _loader(X_train, y_train, cfg.batch_size, shuffle=True, seed=cfg.seed)

    best_f1, best_state, best_epoch, best_val = -1.0, None, 0, {}
    history, bad_epochs, t0 = [], 0, time.time()
    val = {}
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            n += len(yb)

        val = classification_report(y_val, predict(model, X_val, device))
        history.append({"epoch": epoch, "train_loss": total / n, "val_macro_f1": val["macro_f1"],
                        "val_f1_S": val["S"]["f1"], "val_f1_V": val["V"]["f1"]})
        log(f"epoch {epoch:3d}  loss {total / n:.4f}  val macro-F1 {val['macro_f1']:.4f}"
            f"  (S {val['S']['f1']:.3f}, V {val['V']['f1']:.3f})")

        if cfg.selection == "best_val":
            if val["macro_f1"] > best_f1:
                best_f1, best_epoch, best_val = val["macro_f1"], epoch, val
                best_state = copy.deepcopy(model.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
                if cfg.patience is not None and bad_epochs >= cfg.patience:
                    log(f"early stop: no improvement for {cfg.patience} epochs")
                    break

    if cfg.selection == "best_val":
        model.load_state_dict(best_state)
        return TrainResult(model, best_epoch, best_val, history, time.time() - t0)
    return TrainResult(model, len(history), val, history, time.time() - t0)
