from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from signbridge.data.lsfb import (
    assert_signer_disjoint,
    build_cache,
    fold_ids,
    load_clip,
    split_records,
)


def make_fixture(tmp_path: Path) -> Path:
    root = tmp_path / "lsfb"
    (root / "metadata" / "splits").mkdir(parents=True)
    (root / "poses" / "pose").mkdir(parents=True)
    (root / "poses" / "left_hand").mkdir(parents=True)
    (root / "poses" / "right_hand").mkdir(parents=True)
    rows = [
        ("clip_a_s1", "A", "S001", 0, 200),
        ("clip_a_s2", "A", "S002", 0, 200),
        ("clip_a_s3", "A", "S003", 0, 200),
        ("clip_a_s4", "A", "S004", 0, 200),
        ("clip_b_s1", "B", "S001", 0, 200),
        ("clip_b_s2", "B", "S002", 0, 200),
        ("clip_b_s3", "B", "S003", 0, 200),
        ("clip_b_s4", "B", "S004", 0, 200),
    ]
    with (root / "instances.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "sign", "signer", "start", "end"])
        writer.writerows(rows)
    with (root / "metadata" / "sign_to_index.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["sign", "class"])
        writer.writerow(["A", 0])
        writer.writerow(["B", 1])
    folds = {
        "fold_0": ["clip_a_s3", "clip_b_s3"],
        "fold_1": ["clip_a_s4", "clip_b_s4"],
        "fold_2": ["clip_a_s2", "clip_b_s2"],
        "fold_3": ["clip_a_s1", "clip_b_s1"],
        "fold_4": [],
    }
    for name, ids in folds.items():
        (root / "metadata" / "splits" / f"{name}.json").write_text(
            json.dumps(ids), encoding="utf-8"
        )
    for row in rows:
        clip_id = row[0]
        pose = np.zeros((4, 33, 3), dtype=np.float32)
        pose[:, 11, 0] = 0.4
        pose[:, 12, 0] = 0.6
        pose[:, 11, 1] = 0.5
        pose[:, 12, 1] = 0.5
        for landmark in ("pose", "left_hand", "right_hand"):
            array = pose if landmark == "pose" else np.zeros((4, 21, 3), dtype=np.float32)
            np.save(root / "poses" / landmark / f"{clip_id}.npy", array)
    return root


def test_fold_ids_and_split_records(tmp_path):
    root = make_fixture(tmp_path)
    assert fold_ids(root, "train") == {"clip_a_s1", "clip_b_s1"}
    records = split_records(root, ["A", "B"], "test")
    assert {record.signer for record, _ in records} == {"S003", "S004"}


def test_signers_are_disjoint(tmp_path):
    root = make_fixture(tmp_path)
    signers = assert_signer_disjoint(root)
    assert signers["train"] == {"S001"}
    assert signers["val"] == {"S002"}
    assert signers["test"] == {"S003", "S004"}
    assert not (signers["train"] & signers["test"])


def test_load_clip_validates_missing_files(tmp_path):
    root = make_fixture(tmp_path)
    clip = load_clip(root, "clip_a_s1")
    assert clip.pose.shape == (4, 33, 3)
    with pytest.raises(FileNotFoundError, match="missing"):
        load_clip(root, "absent")


def test_build_cache_has_expected_shapes(tmp_path):
    root = make_fixture(tmp_path)
    cache = tmp_path / "cache"
    manifest = build_cache(root, ["A", "B"], cache, seq_len=8)
    assert manifest["splits"]["train"]["clips"] == 2
    assert manifest["splits"]["test"]["clips"] == 4
    payload = np.load(cache / "test.npz", allow_pickle=False)
    assert payload["x"].shape == (4, 8, 173)
    assert payload["y"].tolist() == [0, 0, 1, 1]
    assert (cache / "manifest.json").is_file()
