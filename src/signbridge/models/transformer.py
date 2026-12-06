"""Compact temporal Transformer over normalized keypoint sequences."""

from __future__ import annotations

import torch
from torch import nn

from signbridge.config import ModelConfig


class SignTransformer(nn.Module):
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
        self.input_projection = nn.Linear(input_dim, config.d_model)
        self.position = nn.Parameter(torch.zeros(1, seq_len, config.d_model))
        self.dropout = nn.Dropout(config.dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.ff_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.n_layers)
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, n_classes)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.seq_len:
            raise ValueError(f"expected (B, {self.seq_len}, D), got {tuple(x.shape)}")
        hidden = self.input_projection(x) + self.position[:, : x.shape[1]]
        hidden = self.encoder(self.dropout(hidden))
        pooled = hidden.mean(dim=1)
        return self.head(self.norm(pooled))


def build_model(
    name: str,
    input_dim: int,
    seq_len: int,
    n_classes: int,
    config: ModelConfig,
) -> nn.Module:
    if name == "baseline":
        from signbridge.models.baseline import FrameMLP

        return FrameMLP(input_dim, seq_len, n_classes, config)
    if name == "transformer":
        return SignTransformer(input_dim, seq_len, n_classes, config)
    raise ValueError(f"unknown model: {name}")
