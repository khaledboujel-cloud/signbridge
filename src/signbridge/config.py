"""Strict YAML configuration for reproducible runs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class AugmentConfig:
    rotation_deg: float = 10.0
    scale_range: float = 0.10
    noise_std: float = 0.01
    speed_min: float = 0.85
    speed_max: float = 1.15
    mirror: bool = False


@dataclass(frozen=True, slots=True)
class DataConfig:
    root: Path = Path("data/lsfb")
    labels: Path = Path("configs/labels_lsfb30.json")
    cache: Path = Path("data/lsfb/features")
    seq_len: int = 32
    use_z: bool = True
    augment: AugmentConfig = field(default_factory=AugmentConfig)


@dataclass(frozen=True, slots=True)
class ModelConfig:
    d_model: int = 96
    n_layers: int = 2
    n_heads: int = 4
    ff_dim: int = 192
    dropout: float = 0.15


@dataclass(frozen=True, slots=True)
class TrainConfig:
    seed: int = 42
    batch_size: int = 64
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 0.01
    label_smoothing: float = 0.05
    patience: int = 6
    num_threads: int = 4
    baseline: bool = False


@dataclass(frozen=True, slots=True)
class EvalConfig:
    robustness: bool = True


@dataclass(frozen=True, slots=True)
class SignConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["data"]["root"] = str(self.data.root)
        payload["data"]["labels"] = str(self.data.labels)
        payload["data"]["cache"] = str(self.data.cache)
        return payload

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(self.as_dict(), sort_keys=True, default=str).encode()
        return hashlib.sha256(encoded).hexdigest()


def _section(cls, payload: Any, name: str):
    if payload is None:
        return cls()
    if not isinstance(payload, dict):
        raise ConfigError(f"{name} must be a mapping")
    allowed = {item.name for item in fields(cls)}
    unknown = set(payload) - allowed
    if unknown:
        raise ConfigError(f"unknown key(s) in {name}: {sorted(unknown)}")
    try:
        return cls(**payload)
    except TypeError as exc:
        raise ConfigError(f"invalid {name}: {exc}") from exc


def load_config(path: Path) -> SignConfig:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigError("config must be a mapping")
    allowed = {"data", "model", "train", "eval"}
    unknown = set(payload) - allowed
    if unknown:
        raise ConfigError(f"unknown top-level key(s): {sorted(unknown)}")
    data_payload = payload.get("data") or {}
    if not isinstance(data_payload, dict):
        raise ConfigError("data must be a mapping")
    allowed_data = {item.name for item in fields(DataConfig)}
    unknown_data = set(data_payload) - allowed_data
    if unknown_data:
        raise ConfigError(f"unknown key(s) in data: {sorted(unknown_data)}")
    data_values = {key: value for key, value in data_payload.items() if key != "augment"}
    try:
        data = DataConfig(
            **data_values,
            augment=_section(AugmentConfig, data_payload.get("augment"), "data.augment"),
        )
    except TypeError as exc:
        raise ConfigError(f"invalid data: {exc}") from exc
    data = DataConfig(
        root=Path(data.root),
        labels=Path(data.labels),
        cache=Path(data.cache),
        seq_len=data.seq_len,
        use_z=data.use_z,
        augment=data.augment,
    )
    if data.seq_len < 2:
        raise ConfigError("data.seq_len must be at least 2")
    if not (0 <= data.augment.speed_min <= data.augment.speed_max):
        raise ConfigError("data.augment speed range must be ordered")
    model = _section(ModelConfig, payload.get("model"), "model")
    if model.d_model <= 0 or model.n_layers <= 0 or model.ff_dim <= 0:
        raise ConfigError("model dimensions must be positive")
    if model.d_model % model.n_heads:
        raise ConfigError("model.d_model must be divisible by model.n_heads")
    train = _section(TrainConfig, payload.get("train"), "train")
    if train.batch_size < 1 or train.epochs < 1:
        raise ConfigError("train batch_size and epochs must be positive")
    settings = SignConfig(
        data=data,
        model=model,
        train=train,
        eval=_section(EvalConfig, payload.get("eval"), "eval"),
    )
    if not settings.data.labels.is_file():
        raise ConfigError(f"labels file does not exist: {settings.data.labels}")
    return settings


def save_config(config: SignConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config.as_dict(), sort_keys=False), encoding="utf-8")
