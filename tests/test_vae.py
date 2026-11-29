"""Iteration 5: conditional VAE model, loss, KL warm-up and training loop."""

import numpy as np
import pytest
import torch

from src.models.vae import ConvCVAE, kl_divergence, load_vae, vae_loss
from src.training.vae import VAEConfig, VAETrainer, kl_weight
from src.utils.config import load_config, set_seed

L = 256


def toy_beats(n_per_class=40, seed=0):
    """Three classes = Gaussian bumps at different positions, scaled to [-1, 1]."""
    rng = np.random.default_rng(seed)
    t = np.arange(L)
    X, y = [], []
    for c, centre in enumerate((60, 128, 200)):
        bump = np.exp(-0.5 * ((t - centre) / 8.0) ** 2) * 2 - 1
        X.append(np.clip(bump + 0.02 * rng.standard_normal((n_per_class, L)), -1, 1))
        y.append(np.full(n_per_class, c))
    return np.concatenate(X).astype(np.float32), np.concatenate(y)


def test_shapes_and_range():
    m = ConvCVAE(L)
    x, y = torch.randn(5, L).clamp(-1, 1), torch.tensor([0, 1, 2, 0, 1])
    x_hat, mu, logvar = m(x, y)
    assert x_hat.shape == (5, L) and mu.shape == logvar.shape == (5, 16)
    assert x_hat.abs().max() <= 1
    assert m(x.unsqueeze(1), y)[0].shape == (5, L)


def test_seq_len_must_be_divisible():
    with pytest.raises(ValueError):
        ConvCVAE(250)


def test_kl_zero_for_standard_normal_posterior_and_positive_otherwise():
    assert torch.allclose(kl_divergence(torch.zeros(3, 4), torch.zeros(3, 4)), torch.zeros(3))
    assert (kl_divergence(torch.ones(3, 4), torch.zeros(3, 4)) > 0).all()
    # analytic: mu=1, logvar=0 -> 0.5 * sum(mu^2) = 0.5 * 4
    assert kl_divergence(torch.ones(1, 4), torch.zeros(1, 4)).item() == pytest.approx(2.0)


def test_vae_loss_combines_terms_with_beta():
    x = torch.zeros(2, L)
    x_hat = torch.full((2, L), 0.5)
    mu, logvar = torch.ones(2, 4), torch.zeros(2, 4)
    total, recon, kl = vae_loss(x, x_hat, mu, logvar, beta=0.5)
    assert recon.item() == pytest.approx(0.25 * L)
    assert kl.item() == pytest.approx(2.0)
    assert total.item() == pytest.approx(0.25 * L + 0.5 * 2.0)


def test_kl_warmup_schedule():
    assert [kl_weight(e, 1.0, 4) for e in (1, 2, 4, 10)] == [0.25, 0.5, 1.0, 1.0]
    assert kl_weight(1, 2.0, 0) == 2.0


def test_decoder_depends_on_label():
    set_seed(0)
    m = ConvCVAE(L).eval()
    z = torch.randn(1, 16).repeat(3, 1)
    out = m.decode(z, torch.tensor([0, 1, 2]))
    assert not torch.allclose(out[0], out[1]) and not torch.allclose(out[1], out[2])


def test_generate_interface_matches_gan():
    m = ConvCVAE(L)
    m.train()
    out = m.generate(torch.tensor([0, 1, 2, 2]), batch_size=3)
    assert out.shape == (4, L) and m.training


def test_vae_learns_class_conditional_shapes(tmp_path):
    """After brief training, generated beats of each class peak near that class's bump."""
    set_seed(0)
    X, y = toy_beats(60)
    cfg = VAEConfig(epochs=15, batch_size=32, iters_per_epoch=20, lr=2e-3, kl_warmup_epochs=5,
                    n_eval_per_class=30)
    extra = {"seq_len": L, "n_classes": 3, "model_config": {"latent_dim": 16, "channels": (16, 32, 64, 64)}}
    trainer = VAETrainer(ConvCVAE(L), cfg)
    hist = trainer.fit(X, y, X, y, X, y, ckpt_dir=tmp_path, extra=extra, log=lambda *_: None)

    assert len(hist.epochs) == 15
    assert hist.epochs[-1]["recon"] < hist.epochs[0]["recon"]
    assert all(np.isfinite(e["mmd_mean"]) for e in hist.epochs)
    assert hist.best_epoch >= cfg.kl_warmup_epochs  # selection waits for full KL weight
    gen = trainer.model.generate(torch.tensor([0] * 20 + [1] * 20 + [2] * 20)).numpy()
    peaks = gen.argmax(1).reshape(3, 20)
    for c, centre in enumerate((60, 128, 200)):
        assert np.median(np.abs(peaks[c] - centre)) < 15

    m2 = load_vae(tmp_path / "last.pt")
    torch.manual_seed(3)
    a = m2.generate(torch.tensor([0, 1, 2]))
    torch.manual_seed(3)
    b = trainer.model.generate(torch.tensor([0, 1, 2]))
    torch.testing.assert_close(a, b)


def test_evaluate_elbo_finite():
    X, y = toy_beats(10)
    out = VAETrainer(ConvCVAE(L), VAEConfig()).evaluate_elbo(X, y)
    assert set(out) == {"recon", "kl", "neg_elbo"} and all(np.isfinite(list(out.values())))


def test_model_from_default_config():
    cfg = load_config()
    m = ConvCVAE(cfg["data"]["beat_length"], 3, cfg["vae"]["model"]["latent_dim"],
                 tuple(cfg["vae"]["model"]["channels"]))
    assert m.generate(torch.tensor([0, 1])).shape == (2, 256)
