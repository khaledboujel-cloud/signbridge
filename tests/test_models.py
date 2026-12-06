from __future__ import annotations

import pytest
import torch

from signbridge.config import ModelConfig
from signbridge.models import FrameMLP, SignTransformer, build_model


def test_transformer_and_baseline_output_shapes():
    config = ModelConfig(d_model=32, n_layers=1, n_heads=4, ff_dim=64)
    x = torch.randn(3, 8, 173)
    transformer = SignTransformer(173, 8, 5, config)
    baseline = FrameMLP(173, 8, 5, config)
    assert transformer(x).shape == (3, 5)
    assert baseline(x).shape == (3, 5)
    assert build_model("transformer", 173, 8, 5, config).__class__ is SignTransformer


def test_transformer_rejects_wrong_sequence_length():
    model = SignTransformer(173, 8, 5, ModelConfig(d_model=32, n_heads=4, ff_dim=64))
    with pytest.raises(ValueError, match="expected"):
        model(torch.randn(2, 7, 173))
