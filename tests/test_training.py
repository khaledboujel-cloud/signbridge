from __future__ import annotations

import json

from signbridge.config import AugmentConfig, DataConfig, ModelConfig, SignConfig, TrainConfig
from signbridge.data.lsfb import build_cache
from signbridge.training import train_model
from tests.test_lsfb import make_fixture


def test_train_one_epoch_and_checkpoint_roundtrip(tmp_path):
    root = make_fixture(tmp_path)
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"classes": ["A", "B"]}), encoding="utf-8")
    cache = tmp_path / "cache"
    build_cache(root, ["A", "B"], cache, seq_len=8)
    config = SignConfig(
        data=DataConfig(
            root=root,
            labels=labels,
            cache=cache,
            seq_len=8,
            augment=AugmentConfig(noise_std=0.0),
        ),
        model=ModelConfig(d_model=32, n_layers=1, n_heads=4, ff_dim=64, dropout=0.0),
        train=TrainConfig(seed=3, batch_size=2, epochs=1, num_threads=1),
    )
    output = tmp_path / "model.pt"
    summary = train_model(config, output=output)
    assert output.is_file()
    assert summary["best_epoch"] == 1
    assert summary["labels"] == ["A", "B"]
    import torch

    payload = torch.load(output, map_location="cpu", weights_only=False)
    assert payload["format"] == "signbridge-checkpoint-v1"
    assert payload["seq_len"] == 8
    assert payload["config_fingerprint"] == config.fingerprint
