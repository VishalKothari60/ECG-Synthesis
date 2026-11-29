"""Training loop for the conditional VAE.

Mirrors the GAN protocol so the two generators are comparable: same training
beats ([-1, 1] scaling), class-balanced batches, per-class MMD against real
training beats every epoch, and best (lowest mean MMD) / last checkpoints.
The KL weight is linearly warmed up from 0 to ``beta`` over the first
``kl_warmup_epochs`` epochs to avoid posterior collapse.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from src.evaluation.fidelity import mmd2
from src.models.vae import ConvCVAE, vae_loss
from src.training.gan import BatchSampler


@dataclass
class VAEConfig:
    epochs: int = 50
    batch_size: int = 128
    iters_per_epoch: int | None = None
    lr: float = 1e-3
    beta: float = 1.0
    kl_warmup_epochs: int = 10
    balanced: bool = True
    eval_every: int = 1
    n_eval_per_class: int = 500
    seed: int = 42


@dataclass
class VAEHistory:
    epochs: list = field(default_factory=list)
    best_epoch: int = 0
    best_score: float = math.inf
    seconds: float = 0.0


def kl_weight(epoch: int, beta: float, warmup: int) -> float:
    """Linear warm-up: epoch 1 -> beta/warmup, ..., epoch >= warmup -> beta."""
    if warmup <= 0:
        return beta
    return beta * min(1.0, epoch / warmup)


class VAETrainer:
    def __init__(self, model: ConvCVAE, cfg: VAEConfig, device="cpu"):
        self.model, self.cfg, self.device = model.to(device), cfg, device
        self.opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    @torch.no_grad()
    def evaluate_elbo(self, X: np.ndarray, y: np.ndarray, batch_size: int = 1024) -> dict:
        """Mean reconstruction error, KL and negative ELBO (beta = 1) on a dataset."""
        self.model.eval()
        tot = {"recon": 0.0, "kl": 0.0}
        for i in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=self.device)
            yb = torch.as_tensor(y[i:i + batch_size], device=self.device)
            mu, logvar = self.model.encode(xb, yb)
            x_hat = self.model.decode(mu, yb)  # posterior mean reconstruction
            _, r, k = vae_loss(xb, x_hat, mu, logvar)
            tot["recon"] += r.item() * len(xb)
            tot["kl"] += k.item() * len(xb)
        self.model.train()
        out = {k: v / len(X) for k, v in tot.items()}
        out["neg_elbo"] = out["recon"] + out["kl"]
        return out

    def evaluate_mmd(self, X_ref, y_ref, rng) -> dict:
        out = {}
        for c in range(self.model.n_classes):
            ref = X_ref[y_ref == c]
            n = min(self.cfg.n_eval_per_class, len(ref))
            ref = ref[rng.choice(len(ref), n, replace=False)]
            gen = self.model.generate(torch.full((n,), c, dtype=torch.long)).numpy()
            out[f"mmd_{c}"] = mmd2(gen, ref)
        out["mmd_mean"] = float(np.mean([out[f"mmd_{c}"] for c in range(self.model.n_classes)]))
        return out

    def fit(self, X, y, X_ref, y_ref, X_val=None, y_val=None, ckpt_dir=None, extra=None,
            log: Callable = print, on_eval: Callable | None = None) -> VAEHistory:
        cfg = self.cfg
        X_t = torch.as_tensor(X, dtype=torch.float32)
        sampler = BatchSampler(y, self.model.n_classes, cfg.balanced, cfg.seed)
        eval_rng = np.random.default_rng(cfg.seed + 1)
        iters = cfg.iters_per_epoch or max(1, len(X) // cfg.batch_size)
        hist, t0 = VAEHistory(), time.time()

        for epoch in range(1, cfg.epochs + 1):
            w = kl_weight(epoch, cfg.beta, cfg.kl_warmup_epochs)
            self.model.train()
            losses, recons, kls = [], [], []
            for _ in range(iters):
                idx, lab = sampler.batch(cfg.batch_size)
                xb = X_t[idx].to(self.device)
                yb = torch.as_tensor(lab, device=self.device)
                x_hat, mu, logvar = self.model(xb, yb)
                loss, r, k = vae_loss(xb, x_hat, mu, logvar, beta=w)
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                losses.append(loss.item()); recons.append(r.item()); kls.append(k.item())

            rec = {"epoch": epoch, "kl_weight": w, "loss": float(np.mean(losses)),
                   "recon": float(np.mean(recons)), "kl": float(np.mean(kls))}
            msg = f"epoch {epoch:3d}  w {w:.2f}  recon {rec['recon']:.3f}  KL {rec['kl']:.3f}"
            if X_val is not None:
                v = self.evaluate_elbo(X_val, y_val)
                rec.update({f"val_{k}": val for k, val in v.items()})
                msg += f"  val -ELBO {v['neg_elbo']:.3f}"
            if cfg.eval_every and epoch % cfg.eval_every == 0:
                rec.update(self.evaluate_mmd(X_ref, y_ref, eval_rng))
                msg += "  MMD " + " ".join(f"{rec[f'mmd_{c}']:.4f}" for c in range(self.model.n_classes))
                # only select checkpoints once the KL term is at full weight
                if epoch >= cfg.kl_warmup_epochs and rec["mmd_mean"] < hist.best_score:
                    hist.best_score, hist.best_epoch = rec["mmd_mean"], epoch
                    if ckpt_dir:
                        self.save(Path(ckpt_dir) / "best.pt", epoch, extra)
                    msg += "  *"
                if on_eval:
                    on_eval(epoch, self)
            hist.epochs.append(rec)
            log(msg)

        hist.seconds = time.time() - t0
        if ckpt_dir:
            self.save(Path(ckpt_dir) / "last.pt", len(hist.epochs), extra)
        return hist

    def save(self, path: Path, epoch: int, extra: dict | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.model.state_dict(), "epoch": epoch,
                    "train_config": asdict(self.cfg), **(extra or {})}, path)
