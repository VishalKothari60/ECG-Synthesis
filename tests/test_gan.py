"""Iteration 4: conditional GAN components, MMD, sine data and the training loop."""

import numpy as np
import pytest
import torch

from src.data.sine import SINE_BANDS, dominant_frequency, make_sines
from src.evaluation.fidelity import mmd2
from src.models.gan import (
    PAPER_1CNN,
    PAPER_4CNN,
    WIDE_4CNN,
    BiLSTMGenerator,
    CNNDiscriminator,
    MinibatchDiscrimination,
    build_gan,
    load_generator,
    positional_features,
)
from src.training.gan import BatchSampler, GANConfig, GANTrainer, gradient_penalty
from src.utils.config import load_config, set_seed

# --- generator ---------------------------------------------------------------

def test_generator_shape_and_tanh_range():
    G = BiLSTMGenerator(seq_len=256)
    out = G(G.sample_noise(4), torch.tensor([0, 1, 2, 0]))
    assert out.shape == (4, 256)
    assert out.abs().max() <= 1.0


def test_generator_bilstm_structure_matches_paper():
    G = BiLSTMGenerator(seq_len=40)
    assert len(G.lstms) == 2
    assert all(l.bidirectional and l.hidden_size == 50 for l in G.lstms)
    assert G.lstms[1].input_size == 50  # directions summed, not concatenated
    assert G.fc.in_features == 50


def test_generator_output_depends_on_label():
    set_seed(0)
    G = BiLSTMGenerator(seq_len=64)
    z = G.sample_noise(1).repeat(3, 1, 1)
    out = G(z, torch.tensor([0, 1, 2]))
    assert not torch.allclose(out[0], out[1]) and not torch.allclose(out[1], out[2])


def test_generate_is_chunked_and_restores_train_mode():
    G = BiLSTMGenerator(seq_len=40)
    G.train()
    out = G.generate(torch.zeros(10, dtype=torch.long), batch_size=3)
    assert out.shape == (10, 40) and G.training


# --- discriminator -------------------------------------------------------------

@pytest.mark.parametrize("seq_len,layers,mb", [(256, PAPER_4CNN, 0), (256, PAPER_4CNN, 5), (40, PAPER_1CNN, 3)])
def test_discriminator_output_shape(seq_len, layers, mb):
    D = CNNDiscriminator(seq_len, layers=layers, minibatch_kernels=mb)
    assert D(torch.randn(6, seq_len), torch.tensor([0, 1, 2, 0, 1, 2])).shape == (6,)


def test_paper_4cnn_feature_size_for_256_samples():
    # 256 -C1-> 254 -P1-> 252 -C2-> 250 -P2-> 124 -C3-> 61 -P3-> 30 -C4-> 13 -P4-> 5 ; 12 maps
    assert CNNDiscriminator(256, layers=PAPER_4CNN).n_features == 12 * 5


def test_discriminator_output_depends_on_label():
    set_seed(0)
    D = CNNDiscriminator(256)
    x = torch.randn(1, 256).repeat(3, 1)
    out = D(x, torch.tensor([0, 1, 2]))
    assert len(set(out.tolist())) == 3


def test_minibatch_discrimination_flags_identical_samples():
    set_seed(0)
    mbd = MinibatchDiscrimination(in_features=8, n_kernels=4, kernel_dim=3)
    same = torch.ones(5, 8) * 0.1
    diverse = torch.randn(5, 8) * 5
    o_same, o_div = mbd(same)[:, 8:], mbd(diverse)[:, 8:]
    assert mbd(same).shape == (5, 12)
    # identical samples: every pairwise L1 distance is 0 -> each feature = n - 1 = 4
    assert torch.allclose(o_same, torch.full_like(o_same, 4.0))
    assert (o_div < o_same).all()


# --- losses -----------------------------------------------------------------------

class LinearCritic(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.w = torch.nn.Parameter(w)

    def forward(self, x, labels):
        return x @ self.w


def test_gradient_penalty_for_linear_critic():
    w = torch.tensor([3.0, 4.0])  # gradient norm 5 everywhere -> penalty (5 - 1)^2 = 16
    gp = gradient_penalty(LinearCritic(w), torch.randn(8, 2), torch.randn(8, 2), torch.zeros(8, dtype=torch.long))
    assert gp.item() == pytest.approx(16.0)


def test_unknown_loss_raises():
    G, D = BiLSTMGenerator(40), CNNDiscriminator(40, layers=PAPER_1CNN)
    with pytest.raises(ValueError):
        GANTrainer(G, D, GANConfig(loss="bogus"))


# --- MMD ------------------------------------------------------------------------

def test_mmd_near_zero_for_same_distribution_and_large_for_different():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(300, 20)), rng.normal(size=(300, 20))
    c = rng.normal(loc=1.0, size=(300, 20))
    assert abs(mmd2(a, b)) < 0.01
    assert mmd2(a, c) > 10 * abs(mmd2(a, b))


def test_mmd_is_symmetric_and_detects_mode_collapse():
    rng = np.random.default_rng(1)
    real = rng.normal(size=(200, 10))
    collapsed = np.repeat(real[:1], 200, axis=0)
    assert mmd2(real, collapsed) == pytest.approx(mmd2(collapsed, real))
    assert mmd2(real, collapsed) > mmd2(real, rng.normal(size=(200, 10))) + 0.1


# --- data helpers -------------------------------------------------------------------

def test_balanced_sampler_equalises_classes():
    y = np.array([0] * 1000 + [1] * 10 + [2] * 50)
    s = BatchSampler(y, 3, balanced=True, seed=0)
    idx, lab = s.batch(30000)
    assert (y[idx] == lab).all()
    np.testing.assert_allclose(np.bincount(lab) / 30000, 1 / 3, atol=0.02)


def test_sine_dataset_and_frequency_estimator():
    X, y = make_sines(200, seed=0)
    assert X.shape == (600, 40) and np.abs(X).max() <= 0.9
    f = dominant_frequency(X)
    for c, (lo, hi) in enumerate(SINE_BANDS):
        fc = f[y == c]
        assert ((fc >= lo - 0.25) & (fc <= hi + 0.25)).mean() > 0.95


# --- training loop ---------------------------------------------------------------

@pytest.mark.parametrize("loss", ["bce", "wgan-gp"])
def test_trainer_runs_updates_params_and_saves(tmp_path, loss):
    set_seed(0)
    X, y = make_sines(40, seed=0)
    G, D = BiLSTMGenerator(40, hidden=16), CNNDiscriminator(40, layers=PAPER_1CNN, minibatch_kernels=3)
    g0 = [p.detach().clone() for p in G.parameters()]
    cfg = GANConfig(epochs=2, batch_size=16, iters_per_epoch=3, d_steps=2, loss=loss, n_eval_per_class=20)
    extra = {"seq_len": 40, "n_classes": 3, "model_config": {
        "noise_dim": 1, "embed_dim": 8, "hidden": 16, "num_layers": 2,
        "disc_layers": "paper_1cnn", "minibatch_kernels": 3, "minibatch_kernel_dim": 3}}
    hist = GANTrainer(G, D, cfg).fit(X, y, X, y, ckpt_dir=tmp_path, extra=extra, log=lambda *_: None)

    assert len(hist.epochs) == 2 and not hist.diverged
    assert all(np.isfinite([e["d_loss"], e["g_loss"], e["mmd_mean"]]).all() for e in hist.epochs)
    assert any(not torch.equal(a, b) for a, b in zip(g0, G.parameters()))
    assert (tmp_path / "best.pt").exists() and (tmp_path / "last.pt").exists()
    G2 = load_generator(tmp_path / "last.pt")
    torch.manual_seed(5)
    a = G2.generate(torch.tensor([0, 1, 2]))
    torch.manual_seed(5)
    b = G.generate(torch.tensor([0, 1, 2]))
    torch.testing.assert_close(a, b)


def test_build_gan_from_default_config():
    cfg = load_config()
    G, D = build_gan(cfg["data"]["beat_length"], cfg["gan"]["model"])
    assert G(G.sample_noise(2), torch.tensor([1, 2])).shape == (2, 256)
    assert D(torch.randn(2, 256), torch.tensor([1, 2])).shape == (2,)


# --- v2 stabilising options --------------------------------------------------

def test_positional_features_distinguish_every_time_step():
    P = positional_features(256, 8)
    assert P.shape == (256, 8)
    assert torch.cdist(P, P).add(torch.eye(256) * 9).min() > 1e-3   # no two steps alike
    with pytest.raises(ValueError):
        positional_features(10, 3)


def test_generator_with_latent_and_position():
    G = BiLSTMGenerator(64, latent_dim=4, pos_dim=8)
    z, lab = G.sample_noise(3), torch.tensor([0, 1, 2])
    assert G.lstms[0].input_size == 1 + 8 + 4 + 8
    lat = torch.randn(3, 4)
    torch.testing.assert_close(G(z, lab, lat), G(z, lab, lat))     # deterministic given inputs
    assert not torch.allclose(G(z, lab, lat), G(z, lab, lat + 1))  # latent matters
    assert "pos" not in G.state_dict()                              # rebuilt, not stored


def test_wide_critic_shape():
    D = CNNDiscriminator(256, layers=WIDE_4CNN)
    assert D.n_features == 64 * 5
    assert D(torch.randn(4, 256), torch.tensor([0, 1, 2, 0])).shape == (4,)


def test_ema_generator_is_evaluated_saved_and_reloaded(tmp_path):
    set_seed(0)
    X, y = make_sines(40, seed=0)
    mc = {"noise_dim": 1, "embed_dim": 8, "hidden": 16, "num_layers": 2, "disc_layers": "paper_1cnn",
          "minibatch_kernels": 0, "minibatch_kernel_dim": 3, "latent_dim": 4, "pos_dim": 4}
    G, D = build_gan(40, mc)
    cfg = GANConfig(epochs=2, batch_size=16, iters_per_epoch=3, d_steps=2, loss="wgan-gp",
                    n_eval_per_class=20, ema_decay=0.9, rpeak_index=10, betas=(0.0, 0.9))
    tr = GANTrainer(G, D, cfg)
    assert tr.G_eval is tr.G_ema
    hist = tr.fit(X, y, X, y, ckpt_dir=tmp_path, extra={"seq_len": 40, "n_classes": 3, "model_config": mc},
                  log=lambda *_: None)
    assert all(0 <= e[f"rpeak_{c}"] <= 1 for e in hist.epochs for c in range(3))
    # EMA lags the raw weights after 6 generator steps
    assert any(not torch.equal(a, b) for a, b in zip(tr.G_ema.parameters(), tr.G.parameters()))
    ckpt = torch.load(tmp_path / "last.pt", weights_only=False)
    assert "G_raw" in ckpt
    G2 = load_generator(tmp_path / "last.pt")
    torch.manual_seed(3)
    a = G2.generate(torch.tensor([0, 1, 2]))
    torch.manual_seed(3)
    b = tr.G_ema.generate(torch.tensor([0, 1, 2]))
    torch.testing.assert_close(a, b)


def test_old_checkpoints_still_load(tmp_path):
    """Configs written before latent_dim / pos_dim existed build the paper generator."""
    mc = {"noise_dim": 1, "embed_dim": 8, "hidden": 16, "num_layers": 2, "disc_layers": "paper_1cnn",
          "minibatch_kernels": 3, "minibatch_kernel_dim": 3}
    G, _ = build_gan(40, mc)
    torch.save({"G": G.state_dict(), "seq_len": 40, "n_classes": 3, "model_config": mc}, tmp_path / "old.pt")
    G2 = load_generator(tmp_path / "old.pt")
    assert G2.latent_dim == 0 and G2.pos_dim == 0


def test_ema_warmup_tracks_raw_weights_early():
    """With decay 0.999 and no warm-up, the average would stay ~99.9% at the random init."""
    G, D = BiLSTMGenerator(40, hidden=16), CNNDiscriminator(40, layers=PAPER_1CNN)
    tr = GANTrainer(G, D, GANConfig(loss="wgan-gp", ema_decay=0.999))
    init = [p.detach().clone() for p in tr.G_ema.parameters()]
    with torch.no_grad():
        for p in G.parameters():
            p.add_(1.0)
    tr.update_ema()   # step 1: decay 2/11, so the average moves ~82% of the way
    for pe, p0 in zip(tr.G_ema.parameters(), init):
        torch.testing.assert_close(pe - p0, torch.full_like(p0, 9 / 11))
