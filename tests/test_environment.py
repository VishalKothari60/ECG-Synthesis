"""Iteration 0: the environment has every library the proposal lists."""

import importlib

import pytest

REQUIRED = [
    "numpy", "scipy", "pandas", "matplotlib", "wfdb", "neurokit2",
    "torch", "sklearn", "imblearn", "fastdtw", "yaml", "tqdm",
]


@pytest.mark.parametrize("module", REQUIRED)
def test_import(module):
    importlib.import_module(module)


def test_torch_conv1d_forward():
    import torch

    x = torch.randn(4, 1, 256)
    y = torch.nn.Conv1d(1, 8, kernel_size=3, padding=1)(x)
    assert y.shape == (4, 8, 256)
