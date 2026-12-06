"""LSFB-ISOL metadata, splits, raw clips and feature caches.

The LSFB corpus is *French Belgian Sign Language*, not LSF of France. The
official folds are signer-disjoint; this module preserves that protocol:

    train = folds 3 and 4
    val   = fold 2
    test  = folds 0 and 1

No signer appears in more than one split. Do not replace this with a random
clip split: the resulting numbers would be inflated by signer leakage.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from signbridge.keypoints import PoseClip, normalize_clip

SPLIT_FOLDS = {"train": (3, 4), "val": (2,), "test": (0, 1)}
REQUIRED_LANDMARKS = ("pose", "left_hand", "right_hand")


@dataclass(frozen=True, slots=True)
class ClipRecord:
    id: str
    sign: str
    signer: str
    start: int
    end: int


def read_json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_labels(path: Path) -> list[str]:
    payload = read_json(path)
    labels = payload["classes"] if isinstance(payload, dict) else payload
    if not isinstance(labels, list) or not labels:
        raise ValueError("label file must contain a non-empty 'classes' list")
    if len(labels) != len(set(labels)):
        raise ValueError("label file contains duplicates")
    return [str(label) for label in labels]


def load_instances(root: Path) -> list[ClipRecord]:
    path = root / "instances.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle)
        return [
            ClipRecord(
                id=row["id"],
                sign=row["sign"],
                signer=row["signer"],
                start=int(row["start"]),
                end=int(row["end"]),
            )
            for row in rows
        ]


def fold_ids(root: Path, split: str) -> set[str]:
    ids: set[str] = set()
    for fold in SPLIT_FOLDS[split]:
        ids.update(read_json(root / "metadata" / "splits" / f"fold_{fold}.json"))
    return ids


def split_records(
    root: Path,
    labels: Sequence[str],
    split: str | None = None,
) -> list[tuple[ClipRecord, str]]:
    """Return ``(record, split)`` for selected classes, preserving folds."""

    wanted = set(labels)
    instances = [item for item in load_instances(root) if item.sign in wanted]
    split_sets = {name: fold_ids(root, name) for name in SPLIT_FOLDS}
    selected: list[tuple[ClipRecord, str]] = []
    for record in instances:
        for name, ids in split_sets.items():
            if record.id in ids:
                if split is None or split == name:
                    selected.append((record, name))
                break
    return selected


def assert_signer_disjoint(root: Path) -> dict[str, set[str]]:
    signers = {
        split: {
            item.signer
            for item, assigned in split_records(root, _all_labels(root))
            if assigned == split
        }
        for split in SPLIT_FOLDS
    }
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = signers[first] & signers[second]
        if overlap:
            raise ValueError(f"signer leakage between {first} and {second}: {sorted(overlap)[:5]}")
    return signers


def _all_labels(root: Path) -> list[str]:
    index = root / "metadata" / "sign_to_index.csv"
    with index.open(newline="", encoding="utf-8") as handle:
        return [row["sign"] for row in csv.DictReader(handle)]


def load_clip(root: Path, instance_id: str) -> PoseClip:
    arrays = {}
    for landmark in REQUIRED_LANDMARKS:
        path = root / "poses" / landmark / f"{instance_id}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}; run scripts/download_lsfb.py")
        arrays[landmark] = np.load(path, allow_pickle=False)
    return PoseClip(
        pose=arrays["pose"],
        left_hand=arrays["left_hand"],
        right_hand=arrays["right_hand"],
    )


def build_cache(
    root: Path,
    labels: Sequence[str],
    cache_dir: Path,
    *,
    seq_len: int = 32,
    use_z: bool = True,
    limit_per_split: int = 0,
) -> dict[str, object]:
    """Convert raw pose clips into one compressed feature matrix per split."""

    cache_dir.mkdir(parents=True, exist_ok=True)
    assert_signer_disjoint(root)
    label_to_index = {label: index for index, label in enumerate(labels)}
    manifest: dict[str, object] = {
        "dataset": "LSFB-ISOL",
        "variant": "LSFB (Belgian French Sign Language), not LSF France",
        "license": "CC BY-NC-SA 4.0",
        "split_folds": {key: list(value) for key, value in SPLIT_FOLDS.items()},
        "seq_len": seq_len,
        "use_z": use_z,
        "labels": list(labels),
        "splits": {},
    }
    for split in SPLIT_FOLDS:
        records = [record for record, assigned in split_records(root, labels, split)]
        if limit_per_split:
            records = records[:limit_per_split]
        length = seq_len if seq_len else 1
        features = np.zeros((len(records), length, _dim(use_z)), dtype=np.float16)
        targets = np.zeros(len(records), dtype=np.int64)
        signers = np.empty(len(records), dtype="<U4")
        ids = np.empty(len(records), dtype="<U96")
        for index, record in enumerate(records):
            clip = load_clip(root, record.id)
            normalized = normalize_clip(clip, seq_len=seq_len, use_z=use_z)
            features[index] = normalized.astype(np.float16)
            targets[index] = label_to_index[record.sign]
            signers[index] = record.signer
            ids[index] = record.id
        np.savez(
            cache_dir / f"{split}.npz",
            x=features,
            y=targets,
            signer=signers,
            instance_id=ids,
        )
        manifest["splits"][split] = {
            "clips": len(records),
            "signers": len(set(signers.tolist())),
            "classes": len(set(targets.tolist())),
            "features": list(features.shape),
        }
        print(f"{split}: {len(records)} clips, {manifest['splits'][split]['signers']} signers")
    (cache_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def _dim(use_z: bool) -> int:
    from signbridge.keypoints import feature_dim

    return feature_dim(use_z)


def load_cache(cache_dir: Path, split: str) -> dict[str, np.ndarray]:
    path = cache_dir / f"{split}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}; run scripts/prepare_lsfb.py")
    with np.load(path, allow_pickle=False) as payload:
        return {key: payload[key] for key in payload.files}


class LSFBDataset:
    """Torch-compatible dataset over a prepared feature cache."""

    def __init__(
        self,
        cache_dir: Path,
        split: str,
        *,
        augment: bool = False,
        seed: int = 0,
        use_z: bool = True,
    ) -> None:
        payload = load_cache(cache_dir, split)
        self.x = payload["x"]
        self.y = payload["y"]
        self.signer = payload["signer"]
        self.instance_id = payload["instance_id"]
        self.augment = augment
        self.seed = seed
        self.use_z = use_z
        self.epoch = 0

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, index: int):
        import torch

        from signbridge.keypoints import augment_features

        features = self.x[index].astype(np.float32)
        if self.augment:
            rng = np.random.default_rng(self.seed + self.epoch * 100_000 + index)
            features = augment_features(features, rng, use_z=self.use_z)
        return torch.from_numpy(features), torch.tensor(int(self.y[index]), dtype=torch.long)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


def class_counts(cache_dir: Path, split: str, n_classes: int) -> np.ndarray:
    payload = load_cache(cache_dir, split)
    return np.bincount(payload["y"], minlength=n_classes)
