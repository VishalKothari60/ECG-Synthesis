"""Iteration 9: demo backend (Gradio-free logic)."""

import numpy as np
import pytest
import torch

from src.demo.core import WARNING, DemoBackend, beats_to_csv, summary_markdown
from src.models.classifier import BeatCNN

L = 256


class BumpGenerator:
    """Beats whose bump position encodes the class (N 60, S 128, V 200)."""

    def generate(self, labels):
        t = torch.arange(L, dtype=torch.float32)
        centres = torch.tensor([60.0, 128.0, 200.0])[labels]
        noise = 0.01 * torch.randn(len(labels), L)
        return 2 * torch.exp(-0.5 * ((t[None] - centres[:, None]) / 6) ** 2) - 1 + noise


def real_bank(m=50, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(L)
    return {c: (2 * np.exp(-0.5 * ((t[None] - mu - rng.normal(0, 3, (m, 1))) / 6) ** 2) - 1).astype(np.float32)
            for c, mu in (("N", 60), ("S", 128), ("V", 200))}


@pytest.fixture
def backend():
    return DemoBackend({"bump": BumpGenerator()}, real_bank(), classifier=BeatCNN())


def test_run_returns_beats_checks_figure_and_csv(backend):
    res = backend.run("bump", "V", n=7, seed=1)
    assert res.beats.shape == (7, L)
    assert (np.abs(res.beats.argmax(1) - 200) <= 2).all()
    assert len(res.predicted) == 7 and set(res.predicted) <= {"N", "S", "V"}
    assert 0 <= res.agreement <= 1
    assert res.dcr.shape == (7,) and (res.dcr >= 0).all()
    assert res.figure.axes and "SYNTHETIC" in res.figure._suptitle.get_text()
    assert res.csv.count("\n") == 2 + 1 + 7


def test_same_seed_reproduces(backend):
    a = backend.run("bump", "S", 4, seed=5).beats
    b = backend.run("bump", "S", 4, seed=5).beats
    c = backend.run("bump", "S", 4, seed=6).beats
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_classifier_input_is_zscored(backend):
    seen = {}

    class Spy(torch.nn.Module):
        def forward(self, x):
            seen["x"] = x
            return torch.zeros(len(x), 3)

    backend.classifier = Spy()
    assert backend.classify(backend.generate("bump", "N", 3, 0)) == ["N", "N", "N"]
    np.testing.assert_allclose(seen["x"].mean(1), 0, atol=1e-5)
    np.testing.assert_allclose(seen["x"].std(1, unbiased=False), 1, atol=1e-3)


def test_without_classifier(backend):
    backend.classifier = None
    res = backend.run("bump", "N", 3, 0)
    assert res.predicted == [] and np.isnan(res.agreement)
    assert "recognised" not in summary_markdown(res, "N")


def test_csv_marks_data_as_synthetic():
    csv = beats_to_csv(np.zeros((2, L)), "S", "gen", 3)
    lines = csv.splitlines()
    assert lines[0] == f"# {WARNING}" and "not suitable for medical diagnosis" in lines[0]
    assert lines[2].startswith("beat,class,s0,") and lines[2].endswith(f"s{L - 1}")
    assert lines[3].startswith("0,S,0.00000")


def test_summary_singular_for_one_beat(backend):
    assert summary_markdown(backend.run("bump", "S", 1, 0), "S").startswith("**1 synthetic S - supraventricular ectopic beat**")


def test_summary_flags_near_copies():
    real = real_bank()
    backend = DemoBackend({"copy": type("G", (), {"generate": lambda self, y: torch.as_tensor(real["S"][:len(y)])})()},
                          real, classifier=None)
    md = summary_markdown(backend.run("copy", "S", 5, 0), "S")
    assert "5 of 5 beats are unusually close" in md and "possible near-copies" in md


def test_requires_a_generator():
    with pytest.raises(ValueError):
        DemoBackend({}, real_bank())
