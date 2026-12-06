"""A parameter-light flattened-feature baseline.

It ignores temporal order but is useful as an ablation: if the Transformer does
not beat this model on held-out signers, the extra temporal machinery is not
earning its place.
"""

from __future__ import annotations

import torch
from torch import nn

from signbridge.config import ModelConfig


class FrameMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        seq_len: int,
        n_classes: int,
        config: ModelConfig,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.n_classes = n_classes
        hidden = max(64, config.d_model * 2)
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim * seq_len, hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden, config.d_model),
            nn.GELU(),
            nn.Linear(config.d_model, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.seq_len:
            raise ValueError(f"expected (B, {self.seq_len}, D), got {tuple(x.shape)}")
        return self.network(x)
