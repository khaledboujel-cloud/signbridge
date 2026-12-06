from __future__ import annotations

from pathlib import Path

import pytest

from signbridge.config import ConfigError, load_config


def write_config(tmp_path: Path, text: str) -> Path:
    labels = tmp_path / "labels.json"
    labels.write_text('{"classes": ["A", "B"]}', encoding="utf-8")
    text = text.replace("labels.json", str(labels).replace("\\", "/"))
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_nested_augment_config(tmp_path):
    path = write_config(
        tmp_path,
        """
data:
  labels: labels.json
  seq_len: 16
  augment:
    rotation_deg: 5
    mirror: false
train:
  epochs: 2
""",
    )
    config = load_config(path)
    assert config.data.seq_len == 16
    assert config.data.augment.rotation_deg == 5
    assert config.train.epochs == 2


def test_unknown_key_is_rejected(tmp_path):
    path = write_config(
        tmp_path,
        """
data:
  labels: labels.json
typo: true
""",
    )
    with pytest.raises(ConfigError, match="unknown top-level"):
        load_config(path)


def test_bad_head_dimension_is_rejected(tmp_path):
    path = write_config(
        tmp_path,
        """
data:
  labels: labels.json
model:
  d_model: 100
  n_heads: 3
""",
    )
    with pytest.raises(ConfigError, match="divisible"):
        load_config(path)
