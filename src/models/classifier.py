"""Small 1D-CNN heartbeat classifier used to measure downstream utility."""

from __future__ import annotations

import torch
from torch import nn


def conv_block(c_in: int, c_out: int, k: int, pool: bool = True) -> nn.Sequential:
    layers = [
        nn.Conv1d(c_in, c_out, kernel_size=k, padding=k // 2, bias=False),
        nn.BatchNorm1d(c_out),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool1d(2))
    return nn.Sequential(*layers)


class BeatCNN(nn.Module):
    """Four conv blocks + a small MLP head.

    The head pools to a fixed temporal size (not a global average) so the model
    keeps *where* features occur in the window, e.g. a premature next beat at
    ~380 ms, which is characteristic of many S beats.
    """

    def __init__(self, n_classes: int = 3, channels=(16, 32, 64, 64), pooled_len: int = 8,
                 hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.features = nn.Sequential(
            conv_block(1, c1, 7),
            conv_block(c1, c2, 5),
            conv_block(c2, c3, 5),
            conv_block(c3, c4, 3, pool=False),
            nn.AdaptiveAvgPool1d(pooled_len),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c4 * pooled_len, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:  # (batch, length) -> (batch, 1, length)
            x = x.unsqueeze(1)
        return self.head(self.features(x))
